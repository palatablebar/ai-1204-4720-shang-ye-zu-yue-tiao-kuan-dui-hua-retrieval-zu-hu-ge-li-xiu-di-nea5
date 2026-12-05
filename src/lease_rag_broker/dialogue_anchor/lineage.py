"""Stale anchor lineage adjudication for cross-turn unit withdrawal and edition replacement.

连续追问在单元退租（ACL 席位核减）或协议换版（补充协议失效/被替代）后，旧改写会把
旧单元号与旧版号带进新问题。本模块在检索之前对会话锚点做裁决：

1. 权限先判越权：当前问题**显式**提及的楼宇/单元/租约仍受现行 ACL 约束，越权引用原样
   保留给行级隔离层拒答；仅来自历史继承的失效单元锚点会被剥离，不污染改写。
2. 链条唯一性：从被锚定版本出发，沿 ``supersedes_id`` 与失效墓碑 ``superseded_by``
   行走替代链，只接受在 ``as_of`` 半开窗内仍生效且在授权租约内的唯一现行后继。
3. 主题仍属原条款：用 ``Clause X.Y`` 条款族与 M2 主题轴判断追问主题是否延续到替代版
   对应条款；链条唯一但主题漂移时不放行改写。

裁决结果只有三种业务出口：``keep``（锚点仍有效）、``auto_redirect``（唯一链+主题延续，
自动改锚到替代版，少打断）、``reask``（链不唯一/断链/主题漂移，拒绝沿用旧锚并把追问
退回起点，要求重问）。本模块只依赖标准库与 M2 自身契约/改写工具，不导入 SQLite 或其他
业务子包，保持 M2 的无跨模块依赖 DAG 边界；所有持久化记录均以数据形式传入。
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Iterable

from lease_rag_broker.dialogue_anchor.contracts import (
    AnchorLineageDecision,
    DialogueState,
    DialogueTurn,
)
from lease_rag_broker.dialogue_anchor.coref_rewriter import (
    CLAUSE_PRONOUNS,
    EDITION_PRONOUNS,
    extract_slot_mentions,
    extract_topics,
    normalize_question_text,
)

# Strong anaphoric cues that mark a genuine continuation of the session thread. Bare topic
# nouns such as "保证金" are topic words, not continuation anchors, and must not pin a fresh
# standalone question to the previous turn's edition.
STRONG_ANAPHORA_MARKERS = tuple(
    dict.fromkeys(
        list(EDITION_PRONOUNS)
        + list(CLAUSE_PRONOUNS)
        + ["那个", "上述", "前述", "前面提到", "上文"]
    )
)

BUILDING_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])(TOWER-[A-Z0-9]+)(?![A-Za-z0-9-])", re.IGNORECASE)
SUITE_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]-\d{4})(?![A-Za-z0-9])")
LEASE_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])(LEASE-[A-Z0-9-]+)(?![A-Za-z0-9-])", re.IGNORECASE)
CLAUSE_FAMILY_RE = re.compile(r"Clause\s+([0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)


def parse_iso_utc(ts: str) -> datetime:
    cleaned = str(ts or "").strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def edition_is_effective_at(edition: dict[str, Any], as_of: str) -> bool:
    """Mirror the half-open [start, end) + stored-status rule without importing M4."""
    stored_status = str(edition.get("status", "active"))
    if stored_status in ("expired", "superseded", "revoked"):
        return False
    try:
        start = parse_iso_utc(str(edition["effective_start"]))
        end = parse_iso_utc(str(edition["effective_end"]))
        target = parse_iso_utc(as_of)
    except (KeyError, ValueError):
        return False
    if end <= start:
        return False
    return start <= target < end


def clause_family_keys(clause_ref: str) -> set[str]:
    """Return stable ``Clause <major>.<minor>`` family roots (e.g. ``7.3`` from ``Clause 7.3(c)``)."""
    keys: set[str] = set()
    for match in CLAUSE_FAMILY_RE.finditer(clause_ref or ""):
        parts = match.group(1).split(".")
        if len(parts) >= 2:
            keys.add(".".join(parts[:2]))
        else:
            keys.add(parts[0])
    return keys


def detect_explicit_permission_violations(
    question: str,
    grant: Any | None,
    requested_building: str,
) -> tuple[str, ...]:
    """Permission-first check on references explicitly present in the current question."""
    text = normalize_question_text(question)
    allowed_buildings = set(getattr(grant, "allowed_buildings", ()) or ()) if grant is not None else set()
    allowed_suites = set(getattr(grant, "allowed_suites", ()) or ()) if grant is not None else set()
    allowed_leases = set(getattr(grant, "allowed_lease_ids", ()) or ()) if grant is not None else set()
    reasons: list[str] = []

    for building in BUILDING_MENTION_RE.findall(text):
        upper = building.upper()
        if upper not in allowed_buildings and upper != str(requested_building or "").upper():
            reasons.append(f"unauthorized_building_ref:{upper}")

    for suite in SUITE_MENTION_RE.findall(text):
        if allowed_suites:
            if suite not in allowed_suites:
                reasons.append(f"unauthorized_suite_ref:{suite}")
        elif grant is None:
            reasons.append(f"unauthorized_suite_ref:{suite}")

    for lease_id in LEASE_MENTION_RE.findall(text):
        upper = lease_id.upper()
        if allowed_leases and upper not in allowed_leases:
            reasons.append(f"unauthorized_lease_ref:{upper}")

    return tuple(dict.fromkeys(reasons))


class AnchorLineageAdjudicator:
    """Adjudicate inherited session anchors against live ACL and edition replacement graph."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = ((policy or {}).get("dialogue_anchor", {}) or {}).get("anchor_lineage", {}) or {}
        self.enabled = bool(cfg.get("enabled", True))
        self.auto_redirect_unique_chain = bool(cfg.get("auto_redirect_unique_chain", True))
        self.reask_on_chain_drift = bool(cfg.get("reask_on_chain_drift", True))
        self.require_topic_continuity = bool(cfg.get("require_topic_continuity", True))

    # ------------------------------------------------------------------ public
    def adjudicate(
        self,
        *,
        session_id: str,
        tenant_id: str,
        building_id: str,
        as_of: str,
        question: str,
        state: DialogueState,
        history_turns: Iterable[DialogueTurn] = (),
        prior_conclusion: dict[str, Any] | None = None,
        editions: Iterable[dict[str, Any]] = (),
        tombstones: Iterable[dict[str, Any]] = (),
        grant: Any | None = None,
        chunks: Iterable[Any] = (),
    ) -> AnchorLineageDecision:
        editions_list = list(editions)
        chunks_list = list(chunks)
        history_list = list(history_turns)
        edition_by_id: dict[str, dict[str, Any]] = {
            str(ed["edition_id"]): ed for ed in editions_list if ed.get("edition_id")
        }

        norm_q = normalize_question_text(question)
        slots = extract_slot_mentions(norm_q)
        current_topics = tuple(extract_topics(norm_q))
        violations = detect_explicit_permission_violations(question, grant, building_id)

        is_continuation = bool(history_list) or any(marker in norm_q for marker in STRONG_ANAPHORA_MARKERS)

        allowed_suites = set(getattr(grant, "allowed_suites", ()) or ()) if grant is not None else set()
        allowed_leases = set(getattr(grant, "allowed_lease_ids", ()) or ()) if grant is not None else set()

        # --- Suite anchor: only inherited context can be stripped; explicit refs stay gated.
        stripped_suites: list[str] = []
        inherited_suite = state.active_suite_ref or ""
        if inherited_suite and not slots["suite"] and is_continuation:
            if grant is None or not allowed_suites or inherited_suite not in allowed_suites:
                stripped_suites.append(inherited_suite)

        # --- Edition anchor provenance: explicit current mention > prior receipt conclusion > history state > year.
        anchor_edition = self._resolve_anchor_edition(
            slots=slots,
            state=state,
            prior_conclusion=prior_conclusion or {},
            editions_list=editions_list,
            as_of=as_of,
            tenant_id=tenant_id,
            is_continuation=is_continuation,
        )
        anchor_clause = self._resolve_anchor_clause(
            slots=slots,
            state=state,
            history_turns=history_list,
            prior_conclusion=prior_conclusion or {},
            anchor_edition=anchor_edition,
        )

        base = AnchorLineageDecision(
            permission_violations=tuple(violations),
            stripped_suites=tuple(stripped_suites),
            anchor_clause_ref=anchor_clause,
        )

        if not anchor_edition:
            return self._finish(base, action="none", reason_code="no_edition_anchor",
                                message="当前追问没有可裁决的版本锚点，按原问题独立检索。")

        anchor_ed = edition_by_id.get(anchor_edition)
        if anchor_ed is not None and edition_is_effective_at(anchor_ed, as_of) and self._lease_allowed(anchor_ed, allowed_leases):
            return self._finish(
                base,
                action="keep",
                reason_code="anchor_still_effective",
                message=f"会话锚点 {anchor_edition} 在 {as_of} 仍处于生效窗且在授权范围内，沿用原结论。",
                anchor_edition_id=anchor_edition,
                resolved_edition_id=anchor_edition,
                chain=(anchor_edition,),
                chain_unique=True,
                topic_preserved=True,
                clause_family_match=bool(clause_family_keys(anchor_clause)),
                matched_topics=current_topics or tuple(state.active_topics),
            )

        # --- Invalid anchor: walk the replacement graph and adjudicate chain uniqueness.
        edges = self._build_replacement_edges(editions_list, tombstones)
        paths = self._walk_chain(anchor_edition, edges)
        live_successors: list[str] = []
        chain_path: tuple[str, ...] = (anchor_edition,)
        for path in paths:
            for node in path[1:]:
                ed = edition_by_id.get(node)
                if ed is not None and edition_is_effective_at(ed, as_of) and self._lease_allowed(ed, allowed_leases):
                    if node not in live_successors:
                        live_successors.append(node)
                    if len(path) >= len(chain_path):
                        chain_path = tuple(path)

        if len(live_successors) == 1 and self.auto_redirect_unique_chain:
            target = live_successors[0]
            chain_path = self._shortest_path(anchor_edition, target, edges) or chain_path
            family_match, remapped_clause, matched_topics, topic_preserved = self._judge_topic_continuity(
                anchor_edition=anchor_edition,
                anchor_edition_record=anchor_ed,
                anchor_clause=anchor_clause,
                target_edition=edition_by_id.get(target, {}),
                chunks_list=chunks_list,
                demand_topics=current_topics or tuple(state.active_topics),
            )
            if topic_preserved or not self.require_topic_continuity or not self.reask_on_chain_drift:
                return self._finish(
                    base,
                    action="auto_redirect",
                    reason_code="unique_chain_topic_preserved",
                    message=(
                        f"旧锚点 {anchor_edition} 已失效，替代链唯一落到现行版本 {target}"
                        f"（链：{' → '.join(chain_path)}；条款族延续={family_match}），自动改锚并沿用同一裁决结论。"
                    ),
                    anchor_edition_id=anchor_edition,
                    resolved_edition_id=target,
                    remapped_clause_ref=remapped_clause,
                    chain=chain_path,
                    chain_unique=True,
                    topic_preserved=topic_preserved,
                    clause_family_match=family_match,
                    matched_topics=matched_topics,
                )
            return self._finish(
                base,
                action="reask",
                reason_code="topic_drift_to_unrelated_clause",
                message=(
                    f"替代版 {target} 虽为唯一后继，但追问主题 {('、'.join(matched_topics) or '未知')} "
                    f"已不属原条款 {anchor_clause or anchor_edition} 的条款族，自动改锚会答错条款。"
                ),
                anchor_edition_id=anchor_edition,
                resolved_edition_id=target,
                chain=chain_path,
                chain_unique=True,
                topic_preserved=False,
                clause_family_match=family_match,
                matched_topics=matched_topics,
                reset_to_start=True,
            )

        if len(live_successors) > 1:
            return self._finish(
                base,
                action="reask",
                reason_code="replacement_chain_not_unique",
                message=(
                    f"旧锚点 {anchor_edition} 的替代链存在 {len(live_successors)} 个在效现行版本"
                    f"（{'、'.join(live_successors)}），链条不唯一，拒绝猜测改锚。"
                ),
                anchor_edition_id=anchor_edition,
                resolved_edition_id="",
                chain=tuple(dict.fromkeys(node for path in paths for node in path)),
                chain_unique=False,
                reset_to_start=True,
            )

        return self._finish(
            base,
            action="reask",
            reason_code="no_live_replacement_in_chain",
            message=(
                f"旧锚点 {anchor_edition} 已失效且替代链上没有 {as_of} 在效的授权后继版本，"
                "已废版本不能再冒充现行依据。"
            ),
            anchor_edition_id=anchor_edition,
            chain=tuple(dict.fromkeys(node for path in paths for node in path)) or (anchor_edition,),
            chain_unique=False,
            reset_to_start=True,
        )

    # ------------------------------------------------------------- internals
    @staticmethod
    def _finish(base: AnchorLineageDecision, **overrides: Any) -> AnchorLineageDecision:
        return AnchorLineageDecision(
            action=overrides.get("action", base.action),
            reason_code=overrides.get("reason_code", base.reason_code),
            message=overrides.get("message", base.message),
            anchor_edition_id=overrides.get("anchor_edition_id", base.anchor_edition_id),
            resolved_edition_id=overrides.get("resolved_edition_id", base.resolved_edition_id),
            anchor_clause_ref=overrides.get("anchor_clause_ref", base.anchor_clause_ref),
            remapped_clause_ref=overrides.get("remapped_clause_ref", base.remapped_clause_ref),
            chain=overrides.get("chain", base.chain),
            chain_unique=overrides.get("chain_unique", base.chain_unique),
            topic_preserved=overrides.get("topic_preserved", base.topic_preserved),
            clause_family_match=overrides.get("clause_family_match", base.clause_family_match),
            matched_topics=overrides.get("matched_topics", base.matched_topics),
            stripped_suites=overrides.get("stripped_suites", base.stripped_suites),
            permission_violations=overrides.get("permission_violations", base.permission_violations),
            reset_to_start=overrides.get("reset_to_start", base.reset_to_start),
        )

    @staticmethod
    def _lease_allowed(edition: dict[str, Any], allowed_leases: set[str]) -> bool:
        if not allowed_leases:
            return True
        return str(edition.get("lease_id", "")) in allowed_leases

    @staticmethod
    def _resolve_anchor_edition(
        *,
        slots: dict[str, str],
        state: DialogueState,
        prior_conclusion: dict[str, Any],
        editions_list: list[dict[str, Any]],
        as_of: str,
        tenant_id: str,
        is_continuation: bool,
    ) -> str:
        if slots.get("edition"):
            return slots["edition"]
        if is_continuation:
            prior_resolved = str(prior_conclusion.get("resolved_edition_id") or "")
            prior_action = str(prior_conclusion.get("action") or "")
            if prior_resolved and prior_action in ("keep", "auto_redirect"):
                return prior_resolved
            if state.active_edition_ref:
                return state.active_edition_ref
        year = slots.get("year") or (state.active_year_ref if is_continuation else "")
        if year:
            candidates = [
                str(ed["edition_id"])
                for ed in editions_list
                if str(ed.get("tenant_id", "")) == tenant_id and year in str(ed["edition_id"])
            ]
            live = [
                eid for eid in candidates
                if edition_is_effective_at(next(ed for ed in editions_list if str(ed["edition_id"]) == eid), as_of)
            ]
            if len(live) == 1:
                return live[0]
            if len(candidates) == 1:
                return candidates[0]
        return ""

    @staticmethod
    def _resolve_anchor_clause(
        *,
        slots: dict[str, str],
        state: DialogueState,
        history_turns: list[DialogueTurn],
        prior_conclusion: dict[str, Any],
        anchor_edition: str,
    ) -> str:
        if slots.get("clause"):
            return slots["clause"]
        prior_clause = str(prior_conclusion.get("remapped_clause_ref") or prior_conclusion.get("anchor_clause_ref") or "")
        if prior_clause:
            return prior_clause
        if state.active_clause_ref:
            return state.active_clause_ref
        for turn in reversed(history_turns):
            if turn.cited_clause_no and (not anchor_edition or turn.cited_edition_id in ("", anchor_edition)):
                return turn.cited_clause_no
        return ""

    @staticmethod
    def _build_replacement_edges(
        editions: list[dict[str, Any]],
        tombstones: Iterable[dict[str, Any]],
    ) -> dict[str, list[str]]:
        edges: dict[str, list[str]] = {}

        def add_edge(old: str, new: str) -> None:
            if old and new and old != new:
                bucket = edges.setdefault(old, [])
                if new not in bucket:
                    bucket.append(new)

        for ed in editions:
            supersedes = ed.get("supersedes_id")
            if supersedes:
                add_edge(str(supersedes), str(ed["edition_id"]))
        for tomb in tombstones:
            superseded_by = tomb.get("superseded_by")
            if superseded_by:
                add_edge(str(tomb.get("edition_id", "")), str(superseded_by))
        return edges

    @staticmethod
    def _walk_chain(start: str, edges: dict[str, list[str]]) -> list[tuple[str, ...]]:
        """Enumerate simple forward paths from ``start`` (branching = chain drift risk)."""
        paths: list[tuple[str, ...]] = []

        def dfs(node: str, trail: tuple[str, ...], seen: set[str]) -> None:
            successors = edges.get(node, [])
            if not successors:
                paths.append(trail)
                return
            for nxt in successors:
                if nxt in seen:  # defensive against replacement cycles
                    paths.append(trail + (nxt,))
                    continue
                dfs(nxt, trail + (nxt,), seen | {nxt})

        dfs(start, (start,), {start})
        return paths or [(start,)]

    @staticmethod
    def _shortest_path(start: str, target: str, edges: dict[str, list[str]]) -> tuple[str, ...] | None:
        if start == target:
            return (start,)
        queue: list[tuple[str, tuple[str, ...]]] = [(start, (start,))]
        seen = {start}
        while queue:
            node, path = queue.pop(0)
            for nxt in edges.get(node, []):
                if nxt == target:
                    return path + (nxt,)
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, path + (nxt,)))
        return None

    def _judge_topic_continuity(
        self,
        *,
        anchor_edition: str,
        anchor_edition_record: dict[str, Any] | None,
        anchor_clause: str,
        target_edition: dict[str, Any],
        chunks_list: list[Any],
        demand_topics: tuple[str, ...],
    ) -> tuple[bool, str, tuple[str, ...], bool]:
        """Return (preserved, remapped_clause_no, matched_topics, family_match)."""
        original_families = clause_family_keys(anchor_clause)
        anchor_chunks = [c for c in chunks_list if getattr(c, "edition_id", "") == anchor_edition]
        target_chunks = [c for c in chunks_list if getattr(c, "edition_id", "") == str(target_edition.get("edition_id", ""))]

        original_excerpt_parts: list[str] = []
        for chunk in anchor_chunks:
            clause_no = getattr(chunk, "clause_no", "") or ""
            families = clause_family_keys(clause_no)
            if not anchor_clause or families & original_families or anchor_clause in clause_no:
                original_excerpt_parts.append(getattr(chunk, "raw_excerpt", ""))
        if not original_excerpt_parts and anchor_edition_record is not None:
            original_excerpt_parts.append(str(anchor_edition_record.get("raw_text", "")))
        original_text = "\n".join(part for part in original_excerpt_parts if part) or "\n".join(
            getattr(c, "raw_excerpt", "") for c in anchor_chunks
        )

        target_text_parts = [str(target_edition.get("raw_text", ""))]
        target_text_parts.extend(getattr(c, "raw_excerpt", "") for c in target_chunks)
        target_text = "\n".join(part for part in target_text_parts if part)

        family_match = False
        remapped_clause = ""
        best_family_overlap = 0
        for chunk in target_chunks:
            clause_no = getattr(chunk, "clause_no", "") or ""
            families = clause_family_keys(clause_no)
            overlap = len(families & original_families)
            if overlap > best_family_overlap:
                best_family_overlap = overlap
                remapped_clause = clause_no
            if overlap > 0:
                family_match = True
        if not remapped_clause and target_chunks:
            # Fall back to the topic-most-related successor chunk for the audit label.
            q_topics = set(demand_topics)
            best_chunk = max(
                target_chunks,
                key=lambda c: len(q_topics & set(getattr(c, "topic_tags", ()) or ())),
            )
            remapped_clause = getattr(best_chunk, "clause_no", "") or ""

        original_topics = set(extract_topics(original_text))
        successor_topics = set(extract_topics(target_text))
        demand = set(demand_topics)
        matched = tuple(sorted(demand & successor_topics))
        topic_chain_overlap = bool(demand & successor_topics & original_topics)
        topic_direct_overlap = bool(demand & successor_topics) and bool(demand & original_topics)

        preserved = family_match or topic_chain_overlap or topic_direct_overlap
        return preserved, remapped_clause, matched, family_match


def adjudicate_anchor_lineage(**kwargs: Any) -> AnchorLineageDecision:
    """Convenience functional entry point used by the orchestrator and tests."""
    return AnchorLineageAdjudicator().adjudicate(**kwargs)
