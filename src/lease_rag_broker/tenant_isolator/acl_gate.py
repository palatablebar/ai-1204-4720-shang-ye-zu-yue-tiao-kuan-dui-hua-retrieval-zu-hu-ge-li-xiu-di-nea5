"""Row-level ACL filtering, cross-tenant probe detection, and zero-safe metrics."""

from __future__ import annotations

import re

from lease_rag_broker.section_slicer.contracts import ClauseChunk
from lease_rag_broker.tenant_isolator.contracts import IsolationDecision, TenantGrant

BUILDING_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])(TOWER-[A-Z0-9]+)(?![A-Za-z0-9-])", re.IGNORECASE)
SUITE_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]-\d{4})(?![A-Za-z0-9])")
LEASE_MENTION_RE = re.compile(r"(?<![A-Za-z0-9-])(LEASE-[A-Z0-9-]+)(?![A-Za-z0-9-])", re.IGNORECASE)


def safe_ratio(numerator: int, denominator: int) -> float:
    """Zero-division-safe ratio helper preventing 0/0 crashes and NaN propagation."""
    if denominator <= 0:
        return 0.0
    return float(numerator) / float(denominator)


def detect_cross_tenant_probe(
    query_text: str,
    grant: TenantGrant | None,
    requested_building: str,
) -> tuple[bool, tuple[str, ...]]:
    """Detect whether a question explicitly probes another building, suite, or lease ID."""
    if not query_text:
        return (False, ())
    reasons: list[str] = []
    allowed_buildings = set(grant.allowed_buildings) if grant else set()
    allowed_suites = set(grant.allowed_suites) if grant else set()
    allowed_leases = set(grant.allowed_lease_ids) if grant else set()

    for bldg in BUILDING_MENTION_RE.findall(query_text):
        upper_b = bldg.upper()
        if upper_b not in allowed_buildings and upper_b != requested_building.upper():
            reasons.append(f"unauthorized_building_ref:{upper_b}")

    for suite in SUITE_MENTION_RE.findall(query_text):
        if allowed_suites and suite not in allowed_suites:
            reasons.append(f"unauthorized_suite_ref:{suite}")
        elif grant is None or not allowed_suites:
            reasons.append(f"unauthorized_suite_ref:{suite}")

    for lease_id in LEASE_MENTION_RE.findall(query_text):
        upper_l = lease_id.upper()
        if upper_l not in allowed_leases:
            reasons.append(f"unauthorized_lease_ref:{upper_l}")

    dedup = tuple(dict.fromkeys(reasons))
    return (len(dedup) > 0, dedup)


def evaluate_row_level_isolation(
    chunks: list[ClauseChunk] | tuple[ClauseChunk, ...],
    grant: TenantGrant | None,
    tenant_id: str,
    building_id: str,
    query_text: str = "",
    strict_building_match: bool = True,
    empty_state_code: str = "EMPTY_TENANT_SCOPE",
) -> IsolationDecision:
    """Apply strict tenant + building + suite + lease row-level filtering prior to retrieval."""
    total_input = len(chunks)
    probe_flagged, probe_reasons = detect_cross_tenant_probe(query_text, grant, building_id)

    if grant is None:
        blocked_tenants = tuple(sorted({c.tenant_id for c in chunks}))
        return IsolationDecision(
            tenant_id=tenant_id,
            building_id=building_id,
            acl_digest="NO_GRANT_REVOKED",
            acl_version=0,
            allowed_chunks=(),
            blocked_chunk_count=total_input,
            blocked_tenants=blocked_tenants,
            total_input_chunks=total_input,
            retention_ratio=0.0,
            empty_state_code=empty_state_code,
            cross_tenant_probe_detected=probe_flagged,
            probe_reasons=probe_reasons,
        )

    allowed_buildings = set(grant.allowed_buildings)
    allowed_suites = set(grant.allowed_suites)
    allowed_leases = set(grant.allowed_lease_ids)

    if strict_building_match and building_id and building_id not in allowed_buildings:
        blocked_tenants = tuple(sorted({c.tenant_id for c in chunks}))
        return IsolationDecision(
            tenant_id=tenant_id,
            building_id=building_id,
            acl_digest=grant.policy_digest,
            acl_version=grant.version,
            allowed_chunks=(),
            blocked_chunk_count=total_input,
            blocked_tenants=blocked_tenants,
            total_input_chunks=total_input,
            retention_ratio=0.0,
            empty_state_code=empty_state_code,
            cross_tenant_probe_detected=True if probe_flagged else False,
            probe_reasons=probe_reasons + (f"building_not_granted:{building_id}",),
        )

    allowed: list[ClauseChunk] = []
    blocked_tenants_set: set[str] = set()
    blocked_count = 0

    for chunk in chunks:
        same_tenant = chunk.tenant_id == grant.tenant_id
        building_ok = chunk.building_id in allowed_buildings and (
            not strict_building_match or not building_id or chunk.building_id == building_id
        )
        lease_ok = chunk.lease_id in allowed_leases
        suite_ok = not allowed_suites or not chunk.suite_no or chunk.suite_no in allowed_suites

        if same_tenant and building_ok and lease_ok and suite_ok:
            allowed.append(chunk)
        else:
            blocked_count += 1
            if chunk.tenant_id != grant.tenant_id:
                blocked_tenants_set.add(chunk.tenant_id)

    final_empty_code = empty_state_code if not allowed else ""
    return IsolationDecision(
        tenant_id=tenant_id,
        building_id=building_id,
        acl_digest=grant.policy_digest,
        acl_version=grant.version,
        allowed_chunks=tuple(allowed),
        blocked_chunk_count=blocked_count,
        blocked_tenants=tuple(sorted(blocked_tenants_set)),
        total_input_chunks=total_input,
        retention_ratio=safe_ratio(len(allowed), total_input),
        empty_state_code=final_empty_code,
        cross_tenant_probe_detected=probe_flagged,
        probe_reasons=probe_reasons,
    )
