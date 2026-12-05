"""Public contracts for multi-tenant row-level commercial lease isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from lease_rag_broker.section_slicer.contracts import ClauseChunk


@dataclass(frozen=True)
class TenantGrant:
    """Authorized building, suite, and lease scope for a commercial tenant."""

    tenant_id: str
    grant_id: str
    tenant_name: str
    allowed_buildings: tuple[str, ...]
    allowed_suites: tuple[str, ...]
    allowed_lease_ids: tuple[str, ...]
    role_scope: str
    version: int
    policy_digest: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["allowed_buildings"] = list(self.allowed_buildings)
        payload["allowed_suites"] = list(self.allowed_suites)
        payload["allowed_lease_ids"] = list(self.allowed_lease_ids)
        return payload


@dataclass(frozen=True)
class IsolationDecision:
    """Pre-retrieval isolation outcome with zero-safe ratios and leakage audit counts."""

    tenant_id: str
    building_id: str
    acl_digest: str
    acl_version: int
    allowed_chunks: tuple[ClauseChunk, ...]
    blocked_chunk_count: int
    blocked_tenants: tuple[str, ...]
    total_input_chunks: int
    retention_ratio: float
    empty_state_code: str = ""
    cross_tenant_probe_detected: bool = False
    probe_reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_empty(self) -> bool:
        return len(self.allowed_chunks) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "building_id": self.building_id,
            "acl_digest": self.acl_digest,
            "acl_version": self.acl_version,
            "allowed_chunk_count": len(self.allowed_chunks),
            "blocked_chunk_count": self.blocked_chunk_count,
            "blocked_tenants": list(self.blocked_tenants),
            "total_input_chunks": self.total_input_chunks,
            "retention_ratio": round(self.retention_ratio, 4),
            "empty_state_code": self.empty_state_code,
            "cross_tenant_probe_detected": self.cross_tenant_probe_detected,
            "probe_reasons": list(self.probe_reasons),
        }


@dataclass(frozen=True)
class AclUpdateRequest:
    """Optimistic-lock mutation request for tenant isolation grants."""

    tenant_id: str
    expected_version: int
    allowed_buildings: tuple[str, ...]
    allowed_suites: tuple[str, ...]
    allowed_lease_ids: tuple[str, ...]
    reason: str = ""
    role_scope: str | None = None


@dataclass(frozen=True)
class AclUpdateResult:
    """Result of updating tenant ACL grants with digest transition details."""

    tenant_id: str
    previous_version: int
    new_version: int
    previous_digest: str
    new_digest: str
    grant: TenantGrant
    caches_invalidated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "previous_version": self.previous_version,
            "new_version": self.new_version,
            "previous_digest": self.previous_digest,
            "new_digest": self.new_digest,
            "caches_invalidated": self.caches_invalidated,
            "grant": self.grant.to_dict(),
        }
