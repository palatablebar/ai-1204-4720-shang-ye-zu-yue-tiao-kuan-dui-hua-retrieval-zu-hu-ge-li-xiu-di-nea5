"""Service facade for tenant isolation pre-filtering and optimistic-lock ACL updates."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.core import LeaseStore
from lease_rag_broker.section_slicer.contracts import ClauseChunk
from lease_rag_broker.tenant_isolator.acl_gate import evaluate_row_level_isolation
from lease_rag_broker.tenant_isolator.contracts import (
    AclUpdateRequest,
    AclUpdateResult,
    IsolationDecision,
    TenantGrant,
)


def _row_to_grant(row: dict[str, Any]) -> TenantGrant:
    return TenantGrant(
        tenant_id=str(row["tenant_id"]),
        grant_id=str(row["grant_id"]),
        tenant_name=str(row["tenant_name"]),
        allowed_buildings=tuple(row["allowed_buildings"]),
        allowed_suites=tuple(row["allowed_suites"]),
        allowed_lease_ids=tuple(row["allowed_lease_ids"]),
        role_scope=str(row["role_scope"]),
        version=int(row["version"]),
        policy_digest=str(row["policy_digest"]),
    )


class TenantIsolatorService:
    """Enforces row-level tenant and building ACL isolation backed by SQLite WAL."""

    def __init__(self, store: LeaseStore, policy: dict[str, Any] | None = None) -> None:
        self.store = store
        cfg = (policy or {}).get("tenant_isolator", {})
        self.strict_building_match = bool(cfg.get("strict_building_match", True))
        self.empty_state_code = str(cfg.get("empty_state_code", "EMPTY_TENANT_SCOPE"))

    def get_grant(self, tenant_id: str) -> TenantGrant | None:
        row = self.store.get_tenant_grant(tenant_id)
        return _row_to_grant(row) if row is not None else None

    def filter_chunks(
        self,
        tenant_id: str,
        building_id: str,
        chunks: list[ClauseChunk] | tuple[ClauseChunk, ...],
        query_text: str = "",
    ) -> IsolationDecision:
        grant = self.get_grant(tenant_id)
        return evaluate_row_level_isolation(
            chunks=chunks,
            grant=grant,
            tenant_id=tenant_id,
            building_id=building_id,
            query_text=query_text,
            strict_building_match=self.strict_building_match,
            empty_state_code=self.empty_state_code,
        )

    def update_tenant_acl(self, request: AclUpdateRequest) -> AclUpdateResult:
        existing = self.get_grant(request.tenant_id)
        if existing is None:
            raise KeyError(f"Tenant ACL grant not found for '{request.tenant_id}'")
        previous_version = existing.version
        previous_digest = existing.policy_digest
        updated_row = self.store.update_tenant_acl_optimistic(
            tenant_id=request.tenant_id,
            expected_version=request.expected_version,
            allowed_buildings=list(request.allowed_buildings),
            allowed_suites=list(request.allowed_suites),
            allowed_lease_ids=list(request.allowed_lease_ids),
            role_scope=request.role_scope,
        )
        updated_grant = _row_to_grant(updated_row)
        return AclUpdateResult(
            tenant_id=request.tenant_id,
            previous_version=previous_version,
            new_version=updated_grant.version,
            previous_digest=previous_digest,
            new_digest=updated_grant.policy_digest,
            grant=updated_grant,
            caches_invalidated=True,
        )

    def current_acl_digest(self, tenant_id: str) -> str:
        grant = self.get_grant(tenant_id)
        return grant.policy_digest if grant is not None else "NO_GRANT_REVOKED"
