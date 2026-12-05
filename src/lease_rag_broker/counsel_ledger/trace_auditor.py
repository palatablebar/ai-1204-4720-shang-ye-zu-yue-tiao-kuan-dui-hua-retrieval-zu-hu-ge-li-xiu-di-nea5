"""Multi-hop trace assembler, receipt integrity hashing, and ledger aggregation."""

from __future__ import annotations

import uuid
from typing import Any

from lease_rag_broker.amendment_expiry.contracts import WindowResolutionResult
from lease_rag_broker.core import compute_sha256_digest, utc_now_iso
from lease_rag_broker.counsel_ledger.contracts import (
    CounselQueryRequest,
    CounselReceipt,
    HopTrace,
    LedgerSummary,
)
from lease_rag_broker.cross_reranker.contracts import RerankResult
from lease_rag_broker.dialogue_anchor.contracts import AnchorResolution
from lease_rag_broker.evidence_binder.contracts import EvidenceBindResult
from lease_rag_broker.tenant_isolator.contracts import IsolationDecision


def build_hop_traces(
    total_sliced_chunks: int,
    anchor: AnchorResolution,
    isolation: IsolationDecision,
    window: WindowResolutionResult,
    rerank: RerankResult,
    evidence: EvidenceBindResult,
) -> tuple[HopTrace, ...]:
    """Assemble an ordered 6-hop audit trail from slicing through calibrated evidence binding."""
    return (
        HopTrace(
            hop_index=1,
            stage="section_slicer",
            status="ok",
            summary=f"Structured corpus sliced into {total_sliced_chunks} verified clause chunks",
            metrics={"total_chunks": total_sliced_chunks},
        ),
        HopTrace(
            hop_index=2,
            stage="dialogue_anchor",
            status="ood_flagged" if anchor.ood_flagged else (
                "anchor_reask" if anchor.lineage is not None and anchor.lineage.action == "reask" else "ok"
            ),
            summary=(
                f"Expanded {len(anchor.resolved_references)} references; OOD={anchor.ood_flagged}"
                + (
                    f"; lineage={anchor.lineage.action} ({anchor.lineage.reason_code})"
                    if anchor.lineage is not None
                    else ""
                )
            ),
            metrics={
                "resolved_count": len(anchor.resolved_references),
                "inferred_topics": list(anchor.inferred_topics),
                "ood_score": round(anchor.ood_score, 4),
                "anchor_action": anchor.lineage.action if anchor.lineage is not None else "none",
                "anchor_reason_code": anchor.lineage.reason_code if anchor.lineage is not None else "",
                "anchor_chain": list(anchor.lineage.chain) if anchor.lineage is not None else [],
                "chain_unique": anchor.lineage.chain_unique if anchor.lineage is not None else False,
                "topic_preserved": anchor.lineage.topic_preserved if anchor.lineage is not None else False,
                "redirected_edition_id": (
                    anchor.lineage.resolved_edition_id
                    if anchor.lineage is not None and anchor.lineage.action == "auto_redirect"
                    else ""
                ),
                "stripped_suites": list(anchor.lineage.stripped_suites) if anchor.lineage is not None else [],
                "permission_violations": list(anchor.lineage.permission_violations) if anchor.lineage is not None else [],
            },
        ),
        HopTrace(
            hop_index=3,
            stage="tenant_isolator",
            status="empty" if isolation.is_empty else "ok",
            summary=(
                f"Retained {len(isolation.allowed_chunks)}/{isolation.total_input_chunks} chunks; "
                f"blocked {isolation.blocked_chunk_count}"
            ),
            metrics={
                "acl_digest": isolation.acl_digest,
                "acl_version": isolation.acl_version,
                "blocked_tenants": list(isolation.blocked_tenants),
                "empty_state_code": isolation.empty_state_code,
                "cross_tenant_probe": isolation.cross_tenant_probe_detected,
            },
        ),
        HopTrace(
            hop_index=4,
            stage="amendment_expiry",
            status="conflict_flagged" if window.overlap_conflicts else ("empty" if window.empty_state_code else "ok"),
            summary=(
                f"Active editions={len(window.active_edition_ids)}, "
                f"excluded={len(window.excluded_edition_ids)}, "
                f"overlaps={len(window.overlap_conflicts)}"
            ),
            metrics={
                "amendment_digest": window.amendment_digest,
                "active_editions": list(window.active_edition_ids),
                "excluded_editions": list(window.excluded_edition_ids),
                "overlap_count": len(window.overlap_conflicts),
            },
        ),
        HopTrace(
            hop_index=5,
            stage="cross_reranker",
            status=rerank.cache_status,
            summary=f"Returned {len(rerank.hits)} ranked hits ({rerank.cache_status})",
            metrics={
                "cache_status": rerank.cache_status,
                "hit_count": len(rerank.hits),
                "corpus_size": rerank.metrics.corpus_size,
                "empty_state_code": rerank.empty_state_code,
            },
        ),
        HopTrace(
            hop_index=6,
            stage="evidence_binder",
            status="refused" if evidence.refused else "certified",
            summary=(
                f"Refused ({evidence.refusal_code})"
                if evidence.refused
                else f"Certified {evidence.verified_citation_count} offset-verified citations"
            ),
            metrics={
                "temperature": round(evidence.temperature_used, 4),
                "top_raw_probability": round(evidence.top_raw_probability, 4),
                "top_calibrated_probability": round(evidence.top_calibrated_probability, 4),
                "verified_citations": evidence.verified_citation_count,
            },
        ),
    )


def compute_receipt_hash(body: dict[str, Any]) -> str:
    canonical = {k: v for k, v in body.items() if k != "receipt_hash"}
    return compute_sha256_digest(canonical)[:32]


def assemble_counsel_receipt(
    request: CounselQueryRequest,
    total_sliced_chunks: int,
    anchor: AnchorResolution,
    isolation: IsolationDecision,
    window: WindowResolutionResult,
    rerank: RerankResult,
    evidence: EvidenceBindResult,
) -> CounselReceipt:
    trace_id = f"TRC-{uuid.uuid4().hex[:12].upper()}"
    created_at = utc_now_iso()
    hops = build_hop_traces(
        total_sliced_chunks=total_sliced_chunks,
        anchor=anchor,
        isolation=isolation,
        window=window,
        rerank=rerank,
        evidence=evidence,
    )
    citations_dicts = tuple(c.to_dict() for c in evidence.citations)
    overlaps_dicts = tuple(c.to_dict() for c in window.overlap_conflicts)

    anchor_decision = anchor.lineage.to_dict() if anchor.lineage is not None else {}
    anchor_aliases = {
        "anchor_action": anchor_decision.get("action", "none"),
        "anchor_reask_required": anchor_decision.get("action") == "reask",
        "redirected_edition_id": (
            anchor_decision.get("resolved_edition_id", "")
            if anchor_decision.get("action") == "auto_redirect"
            else ""
        ),
        "stripped_suites": list(anchor_decision.get("stripped_suites", ())),
        "anchor_chain": list(anchor_decision.get("chain", ())),
    }

    draft_payload = {
        "trace_id": trace_id,
        "session_id": request.session_id,
        "turn_id": request.turn_id,
        "tenant_id": request.tenant_id,
        "building_id": request.building_id,
        "as_of": request.as_of,
        "original_question": request.question,
        "rewritten_query": anchor.rewritten_query,
        "acl_digest": isolation.acl_digest,
        "amendment_digest": window.amendment_digest,
        "cache_status": rerank.cache_status,
        "refused": evidence.refused,
        "refusal_code": evidence.refusal_code,
        "refusal_reason": evidence.refusal_reason,
        "answer_text": evidence.answer_text,
        "top_calibrated_probability": round(evidence.top_calibrated_probability, 4),
        "active_edition_ids": list(window.active_edition_ids),
        "excluded_edition_ids": list(window.excluded_edition_ids),
        "overlap_conflicts": list(overlaps_dicts),
        "citations": list(citations_dicts),
        "hops": [h.to_dict() for h in hops],
        "created_at": created_at,
        "anchor_decision": anchor_decision,
        **anchor_aliases,
    }
    receipt_hash = compute_receipt_hash(draft_payload)
    return CounselReceipt(
        trace_id=trace_id,
        session_id=request.session_id,
        turn_id=request.turn_id,
        tenant_id=request.tenant_id,
        building_id=request.building_id,
        as_of=request.as_of,
        original_question=request.question,
        rewritten_query=anchor.rewritten_query,
        acl_digest=isolation.acl_digest,
        amendment_digest=window.amendment_digest,
        cache_status=rerank.cache_status,
        refused=evidence.refused,
        refusal_code=evidence.refusal_code,
        refusal_reason=evidence.refusal_reason,
        answer_text=evidence.answer_text,
        top_calibrated_probability=evidence.top_calibrated_probability,
        active_edition_ids=window.active_edition_ids,
        excluded_edition_ids=window.excluded_edition_ids,
        overlap_conflicts=overlaps_dicts,
        citations=citations_dicts,
        hops=hops,
        receipt_hash=receipt_hash,
        created_at=created_at,
        anchor_decision=anchor_decision,
    )


def summarize_receipts(receipts: list[dict[str, Any]]) -> LedgerSummary:
    refusal_counts: dict[str, int] = {}
    tenants: set[str] = set()
    answered = 0
    refused = 0
    cache_hits = 0
    stale_rejects = 0

    for rec in receipts:
        tenants.add(str(rec.get("tenant_id", "")))
        if rec.get("refused"):
            refused += 1
            code = str(rec.get("refusal_code", "UNKNOWN"))
            refusal_counts[code] = refusal_counts.get(code, 0) + 1
        else:
            answered += 1
        cstatus = str(rec.get("cache_status", ""))
        if cstatus == "hit":
            cache_hits += 1
        elif cstatus == "stale_rejected_recomputed":
            stale_rejects += 1

    return LedgerSummary(
        total_receipts=len(receipts),
        answered_count=answered,
        refused_count=refused,
        cache_hit_count=cache_hits,
        stale_cache_rejections=stale_rejects,
        refusal_code_counts=refusal_counts,
        tenants_seen=tuple(sorted(t for t in tenants if t)),
    )


def verify_receipt_hash(receipt_dict: dict[str, Any]) -> bool:
    stored = str(receipt_dict.get("receipt_hash", ""))
    if not stored:
        return False
    return stored == compute_receipt_hash(receipt_dict)
