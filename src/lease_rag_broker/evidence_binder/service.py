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

        query_for_overlap = request.rewritten_query or request.query_text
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
        if request.cross_tenant_probe_detected:
            probe_str = "、".join(request.probe_reasons)
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason=f"问询涉及未授权跨租户或跨楼宇标的（{probe_str}），已阻断并拒答。",
                answer_text="拒答：您请求的楼宇或单元条款不在当前租户授权范围内，无法提供他方租约信息。",
                temperature_used=self.temperature,
                top_raw_probability=top.raw_probability,
                top_calibrated_probability=top.calibrated_probability,
                verified_citation_count=0,
                citations=(),
            )

        if (
            top.calibrated_probability < self.min_support_probability
            or top.query_overlap < self.min_sentence_overlap
        ):
            return EvidenceBindResult(
                refused=True,
                refusal_code="REFUSE_INSUFFICIENT_EVIDENCE",
                refusal_reason=(
                    f"校准后条款支撑概率 {top.calibrated_probability:.4f} 或句级重叠度 "
                    f"{top.query_overlap:.4f} 低于核证阈值。"
                ),
                answer_text="拒答：当前授权条款对问题的校准支撑度不足，请补充具体条款号或核对协议版本。",
                temperature_used=self.temperature,
                top_raw_probability=top.raw_probability,
                top_calibrated_probability=top.calibrated_probability,
                verified_citation_count=0,
                citations=(),
            )

        answer_lines = [
            f"核证依据 [{top.edition_id} / {top.clause_no} @ {top.char_start}:{top.char_end}]：{top.exact_quote}"
        ]
        if len(bound) > 1 and bound[1].calibrated_probability >= self.min_support_probability:
            sec = bound[1]
            answer_lines.append(
                f"补充核证 [{sec.edition_id} / {sec.clause_no} @ {sec.char_start}:{sec.char_end}]：{sec.exact_quote}"
            )
        return EvidenceBindResult(
            refused=False,
            refusal_code="",
            refusal_reason="",
            answer_text="\n".join(answer_lines),
            temperature_used=self.temperature,
            top_raw_probability=top.raw_probability,
            top_calibrated_probability=top.calibrated_probability,
            verified_citation_count=len(bound),
            citations=tuple(bound),
        )
