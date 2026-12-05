"""End-to-end commercial lease counsel broker orchestrator and persistent ledger service."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.amendment_expiry import (
    AmendmentExpiryService,
    ExpiryMutationRequest,
    ExpiryMutationResult,
)
from lease_rag_broker.core import LeaseStore, load_policy_config
from lease_rag_broker.counsel_ledger.contracts import (
    CounselQueryRequest,
    CounselReceipt,
    LedgerSummary,
)
from lease_rag_broker.counsel_ledger.trace_auditor import (
    assemble_counsel_receipt,
    summarize_receipts,
    verify_receipt_hash,
)
from lease_rag_broker.cross_reranker import CrossRerankerService, RerankRequest
from lease_rag_broker.dialogue_anchor import DialogueAnchorService
from lease_rag_broker.evidence_binder import (
    CalibrationReport,
    EvidenceBindRequest,
    EvidenceBinderService,
)
from lease_rag_broker.section_slicer import ClauseChunk, SectionSlicerService
from lease_rag_broker.tenant_isolator import (
    AclUpdateRequest,
    AclUpdateResult,
    TenantIsolatorService,
)


class CounselLedgerService:
    """Orchestrates M1..M6 over shared SQLite WAL state and records certified audit receipts."""

    def __init__(
        self,
        store: LeaseStore,
        policy: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.policy = policy if policy is not None else load_policy_config()
        self.slicer = SectionSlicerService(self.policy)
        self.anchor = DialogueAnchorService(self.policy)
        self.isolator = TenantIsolatorService(self.store, self.policy)
        self.expiry = AmendmentExpiryService(self.store, self.policy)
        self.reranker = CrossRerankerService(self.store, self.policy)
        self.binder = EvidenceBinderService(self.policy)

    def calibrate_evidence_temperature(self, pairs: list[dict[str, Any]]) -> CalibrationReport:
        return self.binder.calibrate_from_validation(pairs)

    def ask(self, request: CounselQueryRequest) -> CounselReceipt:
        all_editions = self.store.list_all_editions()
        all_chunks: list[ClauseChunk] = []
        edition_raw_texts: dict[str, str] = {}
        for ed in all_editions:
            edition_raw_texts[str(ed["edition_id"])] = str(ed["raw_text"])
            sliced = self.slicer.slice_edition_record(ed)
            all_chunks.extend(sliced.chunks)

        anchor_res = self.anchor.anchor_question(
            session_id=request.session_id,
            question=request.question,
            history=list(request.history),
        )

        isolation_res = self.isolator.filter_chunks(
            tenant_id=request.tenant_id,
            building_id=request.building_id,
            chunks=all_chunks,
            query_text=anchor_res.rewritten_query,
        )

        window_res = self.expiry.resolve_active_chunks(
            tenant_id=request.tenant_id,
            as_of=request.as_of,
            isolated_chunks=isolation_res.allowed_chunks,
        )

        cache_bundle = self.expiry.build_cache_bundle(
            tenant_id=request.tenant_id,
            building_id=request.building_id,
            as_of=request.as_of,
            rewritten_query=anchor_res.rewritten_query,
            acl_digest=isolation_res.acl_digest,
            amendment_digest=window_res.amendment_digest,
        )

        rerank_res = self.reranker.rerank(
            RerankRequest(
                tenant_id=request.tenant_id,
                building_id=request.building_id,
                query_text=anchor_res.rewritten_query,
                inferred_topics=anchor_res.inferred_topics,
                candidate_chunks=window_res.active_chunks,
                cache_bundle=cache_bundle,
                top_k=request.top_k,
                bm25_scale=request.bm25_scale,
                semantic_scale=request.semantic_scale,
            )
        )

        evidence_res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text=request.question,
                rewritten_query=anchor_res.rewritten_query,
                ranked_hits=rerank_res.hits,
                edition_raw_texts=edition_raw_texts,
                ood_flagged=anchor_res.ood_flagged,
                ood_reasons=anchor_res.ood_reasons,
                isolation_empty_code=isolation_res.empty_state_code,
                window_empty_code="" if isolation_res.is_empty else window_res.empty_state_code,
                cross_tenant_probe_detected=isolation_res.cross_tenant_probe_detected,
                probe_reasons=isolation_res.probe_reasons,
            )
        )

        receipt = assemble_counsel_receipt(
            request=request,
            total_sliced_chunks=len(all_chunks),
            anchor=anchor_res,
            isolation=isolation_res,
            window=window_res,
            rerank=rerank_res,
            evidence=evidence_res,
        )
        self.store.record_counsel_receipt(receipt.to_dict())
        return receipt

    def expire_amendment(self, request: ExpiryMutationRequest) -> ExpiryMutationResult:
        return self.expiry.expire_amendment(request)

    def update_tenant_acl(self, request: AclUpdateRequest) -> AclUpdateResult:
        return self.isolator.update_tenant_acl(request)

    def get_receipt(self, trace_id: str) -> dict[str, Any] | None:
        return self.store.get_counsel_receipt(trace_id)

    def list_receipts(self, tenant_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        return self.store.list_counsel_receipts(tenant_id=tenant_id, limit=limit)

    def summarize_ledger(self, tenant_id: str | None = None, limit: int = 200) -> LedgerSummary:
        receipts = self.store.list_counsel_receipts(tenant_id=tenant_id, limit=limit)
        return summarize_receipts(receipts)

    def verify_receipt_integrity(self, trace_id: str) -> bool:
        rec = self.store.get_counsel_receipt(trace_id)
        return verify_receipt_hash(rec) if rec is not None else False
