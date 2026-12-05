"""Coreference resolution, topic slot extraction, and OOD legal scope screening."""

from __future__ import annotations

import re
import unicodedata

from lease_rag_broker.dialogue_anchor.contracts import (
    AnchorGovernance,
    DialogueState,
    DialogueTurn,
    ResolvedReference,
)

CLAUSE_REF_RE = re.compile(
    r"(第\s*[一二三四五六七八九十百0-9\.]+条|补充条款\s*[0-9\.]+|Clause\s+[0-9\.]+(?:\([a-z0-9]+\))?|Article\s+[IVXLCDM0-9\.]+)",
    re.IGNORECASE,
)
EDITION_REF_RE = re.compile(r"(?<![A-Za-z0-9-])(ED-[A-Z0-9-]+|LEASE-[A-Z0-9-]+)(?![A-Za-z0-9-])")
YEAR_REF_RE = re.compile(r"(20[2-3][0-9])年?")
SUITE_REF_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]-\d{4})(?![A-Za-z0-9])")

EDITION_PRONOUNS = (
    "那份补充协议",
    "这份补充协议",
    "该补充协议",
    "该版本",
    "这个版本",
    "新版本",
    "这份合同",
    "原租约",
    "主合同",
    "它",
)

CLAUSE_PRONOUNS = (
    "上一条",
    "前面提到的条款",
    "该条款",
    "这条规定",
    "上述条款",
    "前面说的",
)

TOPIC_PRONOUNS = (
    "上述免租期",
    "该免租期",
    "那个违约金",
    "前面说的押金",
    "保证金",
    "那个递增",
    "空调加时",
)

TOPIC_PATTERNS: dict[str, tuple[str, ...]] = {
    "rent": ("租金", "月租金", "保底", "抽成", "递增", "销售额", "美元", "rent", "pos"),
    "rent_free": ("免租", "装修期", "免租期", "fit-out"),
    "deposit": ("保证金", "押金", "没收", "退还"),
    "termination": ("提前解约", "退租", "违约金", "通知期", "锁定期", "解约"),
    "hvac_cam": ("空调", "加时费", "物业管理费", "排风", "维保费", "水电"),
    "renewal": ("续租", "选择权", "优先续租"),
    "sublease": ("转租", "分租", "股权变更", "转让"),
    "premises": ("面积", "单元", "商铺", "实验室", "荷载", "业态"),
}

OOD_LEGAL_KEYWORDS: dict[str, str] = {
    "刑事": "criminal_law",
    "量刑": "criminal_sentencing",
    "犯罪": "criminal_offense",
    "逃税": "tax_evasion",
    "偷税": "tax_evasion",
    "加密货币": "crypto_regulation",
    "比特币": "crypto_regulation",
    "离婚": "family_law",
    "抚养权": "family_law",
    "专利侵权": "ip_litigation",
    "医疗事故": "medical_tort",
    "股票内幕": "securities_fraud",
    "走私": "customs_criminal",
}


def normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "")).strip()


def replace_reference_tokens(text: str, remap: dict[str, str]) -> str:
    """Whole-token replacement of stale edition/clause IDs, preserving ID boundary safety."""
    result = text
    for old, new in sorted(remap.items(), key=lambda kv: -len(kv[0])):
        if not old or old == new:
            continue
        pattern = re.compile(
            r"(?<![A-Za-z0-9-])" + re.escape(old) + r"(?![A-Za-z0-9-])",
            re.IGNORECASE,
        )
        result = pattern.sub(new, result)
    return result


def extract_topics(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    hits: list[str] = []
    for topic, words in TOPIC_PATTERNS.items():
        if any(w in lowered for w in words):
            hits.append(topic)
    return tuple(hits)


def extract_slot_mentions(text: str) -> dict[str, str]:
    clause_match = CLAUSE_REF_RE.search(text)
    edition_match = EDITION_REF_RE.search(text)
    year_match = YEAR_REF_RE.search(text)
    suite_match = SUITE_REF_RE.search(text)
    return {
        "clause": clause_match.group(1) if clause_match else "",
        "edition": edition_match.group(1) if edition_match else "",
        "year": year_match.group(1) if year_match else "",
        "suite": suite_match.group(1) if suite_match else "",
    }


def build_dialogue_state(
    session_id: str,
    history: list[DialogueTurn],
    max_history_turns: int = 6,
) -> tuple[DialogueState, dict[str, int]]:
    """Aggregate recent turns into active reference slots and record provenance turn IDs."""
    window = history[-max_history_turns:] if max_history_turns > 0 else []
    active_edition = ""
    active_clause = ""
    active_year = ""
    active_suite = ""
    active_topics: list[str] = []
    source_turns: dict[str, int] = {}

    for turn in window:
        combined = f"{turn.question} {turn.answer_summary}"
        norm = normalize_question_text(combined)
        slots = extract_slot_mentions(norm)
        if turn.cited_edition_id:
            active_edition = turn.cited_edition_id
            source_turns["edition"] = turn.turn_id
        elif slots["edition"]:
            active_edition = slots["edition"]
            source_turns["edition"] = turn.turn_id

        if turn.cited_clause_no:
            active_clause = turn.cited_clause_no
            source_turns["clause"] = turn.turn_id
        elif slots["clause"]:
            active_clause = slots["clause"]
            source_turns["clause"] = turn.turn_id

        if slots["year"]:
            active_year = slots["year"]
            source_turns["year"] = turn.turn_id
        if slots["suite"]:
            active_suite = slots["suite"]
            source_turns["suite"] = turn.turn_id

        turn_topics = turn.topics or extract_topics(norm)
        if turn_topics:
            active_topics = list(dict.fromkeys(list(turn_topics) + active_topics))[:3]
            source_turns["topic"] = turn.turn_id

    state = DialogueState(
        session_id=session_id,
        active_edition_ref=active_edition,
        active_clause_ref=active_clause,
        active_year_ref=active_year,
        active_topics=tuple(active_topics),
        active_suite_ref=active_suite,
        turn_count=len(window),
    )
    return state, source_turns


def score_ood_scope(normalized_question: str, inferred_topics: tuple[str, ...]) -> tuple[float, tuple[str, ...]]:
    """Compute out-of-domain risk score based on non-lease legal cues vs lease domain hits."""
    ood_reasons: list[str] = []
    for kw, reason_code in OOD_LEGAL_KEYWORDS.items():
        if kw in normalized_question and reason_code not in ood_reasons:
            ood_reasons.append(reason_code)
    if not ood_reasons:
        return (0.0, ())
    domain_hits = len(inferred_topics)
    base_score = min(1.0, 0.55 + 0.22 * len(ood_reasons))
    adjusted = max(0.0, base_score - 0.25 * domain_hits)
    return (round(adjusted, 4), tuple(ood_reasons))


def resolve_anaphora_and_rewrite(
    question: str,
    state: DialogueState,
    source_turns: dict[str, int],
    inherit_clause_ref: bool = True,
    inherit_amendment_ref: bool = True,
    governance: AnchorGovernance | None = None,
) -> tuple[str, tuple[ResolvedReference, ...], tuple[str, ...], DialogueState]:
    """Expand pronouns/ellipses using dialogue state to produce a standalone retrieval query.

    ``governance`` carries post-adjudication anchor corrections (revoked-suite suppression,
    stale->replacement edition/clause remaps, or a full reset that drops every inherited
    anchor so a drifted follow-up returns to its own starting point).
    """
    norm_q = normalize_question_text(question)
    gov = governance or AnchorGovernance()
    reset_all = bool(gov.reset_inherited_anchors)
    edition_remap = dict(gov.edition_remap)
    clause_remap = dict(gov.clause_remap)
    suppress_suites = set(gov.suppress_suites)

    # Apply adjudicated remaps to explicit mentions inside the current question itself,
    # so a stale version number typed by the user no longer survives as the current basis.
    work_q = norm_q
    if not reset_all:
        if edition_remap:
            work_q = replace_reference_tokens(work_q, edition_remap)
        if clause_remap:
            for old_clause, new_clause in sorted(clause_remap.items(), key=lambda kv: -len(kv[0])):
                work_q = work_q.replace(old_clause, new_clause)

    cur_slots = extract_slot_mentions(work_q)
    cur_topics = extract_topics(work_q)
    resolved: list[ResolvedReference] = []
    anchor_prefixes: list[str] = []

    if not reset_all and inherit_amendment_ref and not cur_slots["edition"]:
        matched_pronoun = next((p for p in EDITION_PRONOUNS if p in norm_q), "")
        if matched_pronoun and (state.active_edition_ref or state.active_year_ref):
            anchor_val = state.active_edition_ref or f"{state.active_year_ref}年补充协议"
            anchor_val = edition_remap.get(anchor_val, anchor_val)
            resolved.append(
                ResolvedReference(
                    pronoun=matched_pronoun,
                    anchor_type="edition",
                    resolved_value=anchor_val,
                    source_turn_id=source_turns.get("edition", source_turns.get("year", 0)),
                )
            )
            anchor_prefixes.append(anchor_val)
            if state.active_year_ref and state.active_year_ref not in work_q:
                anchor_prefixes.append(f"{state.active_year_ref}年")

    if not reset_all and inherit_clause_ref and not cur_slots["clause"]:
        matched_clause_p = next((p for p in CLAUSE_PRONOUNS if p in norm_q), "")
        if matched_clause_p and state.active_clause_ref:
            clause_val = clause_remap.get(state.active_clause_ref, state.active_clause_ref)
            resolved.append(
                ResolvedReference(
                    pronoun=matched_clause_p,
                    anchor_type="clause",
                    resolved_value=clause_val,
                    source_turn_id=source_turns.get("clause", 0),
                )
            )
            anchor_prefixes.append(clause_val)

    inferred_topics = list(cur_topics)
    has_implicit_followup = any(p in norm_q for p in EDITION_PRONOUNS + CLAUSE_PRONOUNS + TOPIC_PRONOUNS)
    if not reset_all and (not inferred_topics or has_implicit_followup) and state.active_topics:
        for topic in state.active_topics:
            if topic not in inferred_topics:
                inferred_topics.append(topic)
                if not cur_topics or "它" in norm_q:
                    topic_label = TOPIC_PATTERNS.get(topic, (topic,))[0]
                    resolved.append(
                        ResolvedReference(
                            pronoun="隐式主题追问",
                            anchor_type="topic",
                            resolved_value=topic_label,
                            source_turn_id=source_turns.get("topic", 0),
                        )
                    )
                    anchor_prefixes.append(topic_label)

    if (
        not reset_all
        and state.active_suite_ref
        and not cur_slots["suite"]
        and has_implicit_followup
        and state.active_suite_ref not in suppress_suites
    ):
        anchor_prefixes.append(state.active_suite_ref)

    if reset_all:
        # 追问退回起点：只保留当前问题自身的显式内容，不携带任何历史锚点。
        rewritten = norm_q
    else:
        dedup_prefixes = list(dict.fromkeys(p for p in anchor_prefixes if p and p not in work_q))
        rewritten = f"[锚定: {' '.join(dedup_prefixes)}] {work_q}" if dedup_prefixes else work_q

    effective_edition = cur_slots["edition"] or state.active_edition_ref
    effective_edition = edition_remap.get(effective_edition, effective_edition)
    effective_clause = cur_slots["clause"] or state.active_clause_ref
    effective_clause = clause_remap.get(effective_clause, effective_clause)
    effective_suite = cur_slots["suite"] or (
        state.active_suite_ref if state.active_suite_ref not in suppress_suites else ""
    )
    next_state = DialogueState(
        session_id=state.session_id,
        active_edition_ref=effective_edition,
        active_clause_ref=effective_clause,
        active_year_ref=cur_slots["year"] or state.active_year_ref,
        active_topics=tuple(inferred_topics[:4]),
        active_suite_ref=effective_suite,
        turn_count=state.turn_count + 1,
    )
    return rewritten, tuple(resolved), tuple(inferred_topics), next_state
