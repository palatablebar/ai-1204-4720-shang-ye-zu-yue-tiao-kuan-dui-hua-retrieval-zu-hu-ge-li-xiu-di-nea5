"""Service facade for calibrated evidence binding, offset verification, and refusal gating."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.evidence_binder.calibrator import (
    apply_temperature,
    fit_temperature_scaling,
    locate_best_sentence_span,
)
from lease_rag_broker.evidence_binder.contracts import (
    BoundCitation,
    CalibrationReport,
    EvidenceBindRequest,
    EvidenceBindResult,
)


class EvidenceBinderService:
    """Calibrates clause support scores, binds exact sentence offsets, and enforces explicit refusal."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("evidence_binder", {})
        self.temperature = float(cfg.get("default_temperature", 1.85))
        self.ece_bins = int(cfg.get("ece_bins", 8))
        self.min_support_probability = float(cfg.get("min_support_probability", 0.52))
        self.min_sentence_overlap = float(cfg.get("min_sentence_overlap", 0.18))
        self.require_exact_offset_match = bool(cfg.get("require_exact_offset_match", True))

    def calibrate_from_validation(self, pairs: list[dict[str, Any]]) -> CalibrationReport:
        logits = [float(item["raw_logit"]) for item in pairs]
        labels = [int(item["label"]) for item in pairs]
        report = fit_temperature_scaling(logits, labels, num_bins=self.ece_bins)
        if report.sample_count > 0:
            self.temperature = report.temperature
        return report

    def bind_and_verify(self, request: EvidenceBindRequest) -> EvidenceBindResult:
        if request.isolation_empty_code:
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_TENANT_FORBIDDEN",
                refusal_reason=f"当前租户或楼宇无可用授权条款（{request.isolation_empty_code}），拒绝回答。",
                answer_text="拒答：当前账号在指定楼宇下未获得有效租约条款授权。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        if request.ood_flagged:
            reasons = "、".join(request.ood_reasons) or "out_of_domain"
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_OOD_LEGAL_SCOPE",
                refusal_reason=f"问题超出商业租约条款核查范围（识别到越界主题：{reasons}），系统显式拒答。",
                answer_text="拒答：该法律问询超出商业地产租约条款依据范围，请咨询专项律师。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        # Permission is adjudicated before anchor lineage recovery: an explicit current-turn
        # reference outside the live ACL is an over-authorization probe and must be refused
        # even if the session anchor also looks stale.
        if request.cross_tenant_probe_detected:
            probe_str = "、".join(request.probe_reasons) or "unauthorized_reference"
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason=f"问询涉及未授权跨租户/跨楼宇/已退租单元标的（{probe_str}），权限先判越权并阻断。",
                answer_text="拒答：您请求的楼宇或单元条款不在当前租户的有效授权范围内，无法提供他方租约或已退租单元信息。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        if request.window_empty_code:
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_NO_ACTIVE_EDITION",
                refusal_reason=f"查询时间点无生效租约或补充协议版本（{request.window_empty_code}）。",
                answer_text="拒答：指定查询时间点没有处于有效半开时间窗内的条款版本。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        if request.anchor_reask:
            detail = request.anchor_reask_reason or "会话沿用的单元/版本锚点已失效且替代链无法唯一裁决"
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_STALE_ANCHOR_REASK",
                refusal_reason=(
                    f"追问沿用的旧单元/旧版号锚点已失效：{detail}。"
                    "按链条唯一性与主题归属裁决后拒绝沿用旧锚，追问退回起点并请用户重问。"
                ),
                answer_text=(
                    "重问提示：您此前对话引用的单元已退租或协议版本已换版，系统无法唯一确定现行替代依据"
                    "（或追问主题已不属原条款）。为避免替代链漂移答错条款，请重新告知当前单元编号、"
                    "协议版本号或具体条款号后再提问。"
                ),
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        if not request.ranked_hits:
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason="授权且生效条款中未检索到支撑依据。",
                answer_text="拒答：在当前租户的有效租约条款中未找到足够支撑证据。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        # Sentence-level binding follows what the user actually asked (original question);
        # the anchor-enriched rewritten query drives retrieval ranking instead, so inherited
        # edition/topic prefixes cannot drag the selected sentence toward a heading fragment.
        query_for_overlap = request.query_text or request.rewritten_query
        bound: list[BoundCitation] = []
        for idx, hit in enumerate(request.ranked_hits[:3], start=1):
            raw_prob = apply_temperature(hit.raw_support_logit, 1.0)
            cal_prob = apply_temperature(hit.raw_support_logit, self.temperature)
            g_start, g_end, quote, overlap = locate_best_sentence_span(
                hit.raw_excerpt,
                hit.char_start,
                query_for_overlap,
            )
            source_text = request.edition_raw_texts.get(hit.edition_id, "")
            offset_ok = (
                0 <= g_start < g_end <= len(source_text)
                and source_text[g_start:g_end] == quote
            )
            if self.require_exact_offset_match and not offset_ok:
                continue
            bound.append(
                BoundCitation(
                    citation_id=f"CIT-{idx:02d}",
                    edition_id=hit.edition_id,
                    lease_id=hit.lease_id,
                    clause_no=hit.clause_no,
                    char_start=g_start,
                    char_end=g_end,
                    exact_quote=quote,
                    offset_verified=offset_ok,
                    raw_probability=round(raw_prob, 4),
                    calibrated_probability=round(cal_prob, 4),
                    query_overlap=overlap,
                )
            )

        if not bound:
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason="候选条款未通过原文字符级 Offset 还原校验。",
                answer_text="拒答：候选条款无法完成原文偏移核验，拒绝输出无依据结论。",
                temperature_used=self.temperature,
                top_raw_probability=0.0,
                top_calibrated_probability=0.0,
                verified_citation_count=0,
                citations=(),
            )

        top = bound[0]

        # Gate on the strongest sentence-level binding across the top candidates rather than
        # blindly on the rank-1 chunk: a unit-ID-heavy premises chunk can rank first while the
        # actual shared clause (deposit/termination) binds with higher overlap further down.
        qualified = [
            cit
            for cit in bound
            if cit.calibrated_probability >= self.min_support_probability
            and cit.query_overlap >= self.min_sentence_overlap
        ]
        if not qualified:
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason=(
                    f"校准后条款支撑概率 {top.calibrated_probability:.4f} 或句级重叠度 "
                    f"{top.query_overlap:.4f} 低于核证阈值（共核验 {len(bound)} 条逐句偏移引用）。"
                ),
                answer_text="拒答：当前授权条款对问题的校准支撑度不足，请补充具体条款号或核对协议版本。",
                temperature_used=self.temperature,
                top_raw_probability=top.raw_probability,
                top_calibrated_probability=top.calibrated_probability,
                verified_citation_count=0,
                citations=(),
            )

        # When lineage adjudication auto-redirected a stale anchor to a unique replacement
        # edition/clause, bind the headline answer to that successor: the retrieval already
        # landed there and the chain/topic verdict makes it the authoritative current basis.
        preferred = [
            cit
            for cit in qualified
            if request.preferred_edition_id and cit.edition_id == request.preferred_edition_id
        ]
        if preferred and request.preferred_clause_no:
            clause_exact = [cit for cit in preferred if cit.clause_no == request.preferred_clause_no]
            if clause_exact:
                preferred = clause_exact

        def _support_key(cit: BoundCitation) -> tuple[float, float]:
            return (cit.query_overlap, cit.calibrated_probability)

        primary_pool = preferred if preferred else qualified
        primary = max(primary_pool, key=_support_key)
        answer_lines = [
            f"核证依据 [{primary.edition_id} / {primary.clause_no} @ {primary.char_start}:{primary.char_end}]：{primary.exact_quote}"
        ]
        for sec in bound:
            if sec is primary:
                continue
            if sec.calibrated_probability >= self.min_support_probability:
                answer_lines.append(
                    f"补充核证 [{sec.edition_id} / {sec.clause_no} @ {sec.char_start}:{sec.char_end}]：{sec.exact_quote}"
                )
                break
        return EvidenceBindResult(
            refused=False,
            refusal_code="",
            refusal_reason="",
            answer_text="\n".join(answer_lines),
            temperature_used=self.temperature,
            top_raw_probability=primary.raw_probability,
            top_calibrated_probability=primary.calibrated_probability,
            verified_citation_count=len(bound),
            citations=tuple(bound),
        )
