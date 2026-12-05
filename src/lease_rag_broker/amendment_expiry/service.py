"""Service facade for amendment effective window resolution, overlap flagging, and expiry."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.amendment_expiry.contracts import (
    CacheDigestBundle,
    ExpiryMutationRequest,
    ExpiryMutationResult,
    WindowOverlapConflict,
    WindowResolutionResult,
)
from lease_rag_broker.amendment_expiry.window_ledger import (
    derive_cache_digest_bundle,
    detect_amendment_overlaps,
    evaluate_edition_statuses,
)
from lease_rag_broker.core import LeaseStore, compute_sha256_digest
from lease_rag_broker.section_slicer.contracts import ClauseChunk


class AmendmentExpiryService:
    """Manages half-open amendment windows, conflict flags, optimistic-lock expiry, and cache digests."""

    def __init__(self, store: LeaseStore, policy: dict[str, Any] | None = None) -> None:
        self.store = store
        self.policy = policy or {}
        self.config_digest = compute_sha256_digest(self.policy)[:24]

    def scan_and_flag_overlaps(self, lease_id: str | None = None) -> tuple[WindowOverlapConflict, ...]:
        editions = (
            self.store.list_editions_for_lease(lease_id)
            if lease_id
            else self.store.list_all_editions()
        )
        conflicts = detect_amendment_overlaps(editions)
        flagged_ids: set[str] = set()
        for conflict in conflicts:
            flagged_ids.add(conflict.edition_a)
            flagged_ids.add(conflict.edition_b)
        for ed in editions:
            ed_id = str(ed["edition_id"])
            should_flag = ed_id in flagged_ids
            if bool(ed.get("conflict_flag")) != should_flag:
                self.store.set_edition_conflict_flag(ed_id, should_flag)
        return tuple(conflicts)

    def resolve_active_chunks(
        self,
        tenant_id: str,
        as_of: str,
        isolated_chunks: list[ClauseChunk] | tuple[ClauseChunk, ...],
    ) -> WindowResolutionResult:
        tenant_editions = [
            ed for ed in self.store.list_all_editions() if ed["tenant_id"] == tenant_id
        ]
        conflicts = detect_amendment_overlaps(tenant_editions)
        conflict_ids = {c.edition_a for c in conflicts} | {c.edition_b for c in conflicts}
        for ed in tenant_editions:
            ed_id = str(ed["edition_id"])
            if ed_id in conflict_ids and not bool(ed.get("conflict_flag")):
                self.store.set_edition_conflict_flag(ed_id, True)

        statuses = evaluate_edition_statuses(tenant_editions, as_of, conflict_ids)
        active_ids = {s.edition_id for s in statuses if s.is_effective_at_ts}
        excluded_ids = [s.edition_id for s in statuses if not s.is_effective_at_ts]

        active_chunks = tuple(c for c in isolated_chunks if c.edition_id in active_ids)
        amendment_digest = self.store.compute_tenant_amendment_digest(tenant_id, as_of)
        empty_code = "NO_ACTIVE_AMENDMENT_EDITION" if not active_chunks else ""

        return WindowResolutionResult(
            tenant_id=tenant_id,
            as_of=as_of,
            amendment_digest=amendment_digest,
            active_chunks=active_chunks,
            active_edition_ids=tuple(sorted(active_ids)),
            excluded_edition_ids=tuple(excluded_ids),
            edition_statuses=tuple(statuses),
            overlap_conflicts=tuple(conflicts),
            empty_state_code=empty_code,
        )

    def expire_amendment(self, request: ExpiryMutationRequest) -> ExpiryMutationResult:
        before = self.store.get_edition(request.edition_id)
        if before is None:
            raise KeyError(f"Amendment edition not found: '{request.edition_id}'")
        prev_version = int(before["version"])
        updated = self.store.expire_amendment_optimistic(
            edition_id=request.edition_id,
            expected_version=request.expected_version,
            reason=request.reason,
            superseded_by=request.superseded_by,
            expired_at=request.expired_at,
        )
        # Re-scan overlap flags on the lease after expiry
        self.scan_and_flag_overlaps(str(updated["lease_id"]))
        new_digest = self.store.compute_tenant_amendment_digest(
            str(updated["tenant_id"]),
            str(request.expired_at or updated["effective_start"]),
        )
        return ExpiryMutationResult(
            edition_id=str(updated["edition_id"]),
            lease_id=str(updated["lease_id"]),
            tenant_id=str(updated["tenant_id"]),
            previous_version=prev_version,
            new_version=int(updated["version"]),
            new_status=str(updated["status"]),
            superseded_by=request.superseded_by,
            new_amendment_digest=new_digest,
            caches_invalidated=True,
        )

    def build_cache_bundle(
        self,
        tenant_id: str,
        building_id: str,
        as_of: str,
        rewritten_query: str,
        acl_digest: str,
        amendment_digest: str,
    ) -> CacheDigestBundle:
        return derive_cache_digest_bundle(
            tenant_id=tenant_id,
            building_id=building_id,
            as_of=as_of,
            rewritten_query=rewritten_query,
            acl_digest=acl_digest,
            amendment_digest=amendment_digest,
            config_digest=self.config_digest,
        )
