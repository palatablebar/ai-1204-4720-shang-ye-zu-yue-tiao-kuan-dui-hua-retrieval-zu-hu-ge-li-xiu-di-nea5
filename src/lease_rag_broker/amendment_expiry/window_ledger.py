"""Half-open effective window math, overlap conflict detection, and cache key derivation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from lease_rag_broker.amendment_expiry.contracts import (
    AmendmentWindowStatus,
    CacheDigestBundle,
    WindowOverlapConflict,
)
from lease_rag_broker.core import compute_sha256_digest


def parse_iso_utc(ts: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp into a timezone-aware datetime object."""
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def is_in_half_open_window(as_of: str, start_ts: str, end_ts: str) -> bool:
    """Evaluate half-open interval membership: start_ts <= as_of < end_ts."""
    target = parse_iso_utc(as_of)
    start = parse_iso_utc(start_ts)
    end = parse_iso_utc(end_ts)
    if end <= start:
        return False
    return start <= target < end


def detect_amendment_overlaps(editions: list[dict[str, Any]]) -> list[WindowOverlapConflict]:
    """Detect half-open interval overlaps among active supplemental amendments of the same lease."""
    by_lease: dict[str, list[dict[str, Any]]] = {}
    for ed in editions:
        if ed.get("edition_type") != "amendment":
            continue
        if ed.get("status") != "active":
            continue
        by_lease.setdefault(str(ed["lease_id"]), []).append(ed)

    conflicts: list[WindowOverlapConflict] = []
    for lease_id, items in sorted(by_lease.items()):
        ordered = sorted(items, key=lambda x: (x["effective_start"], x["edition_id"]))
        for i in range(len(ordered)):
            s1 = parse_iso_utc(ordered[i]["effective_start"])
            e1 = parse_iso_utc(ordered[i]["effective_end"])
            if e1 <= s1:
                continue
            for j in range(i + 1, len(ordered)):
                s2 = parse_iso_utc(ordered[j]["effective_start"])
                e2 = parse_iso_utc(ordered[j]["effective_end"])
                if e2 <= s2:
                    continue
                overlap_s = max(s1, s2)
                overlap_e = min(e1, e2)
                # Strict inequality: touching boundary e1 == s2 is NOT an overlap in [start, end)
                if overlap_s < overlap_e:
                    conflicts.append(
                        WindowOverlapConflict(
                            lease_id=lease_id,
                            edition_a=str(ordered[i]["edition_id"]),
                            edition_b=str(ordered[j]["edition_id"]),
                            overlap_start=format_iso_utc(overlap_s),
                            overlap_end=format_iso_utc(overlap_e),
                            severity="HIGH",
                        )
                    )
    return conflicts


def evaluate_edition_statuses(
    editions: list[dict[str, Any]],
    as_of: str,
    conflict_edition_ids: set[str],
) -> list[AmendmentWindowStatus]:
    """Classify each edition as active or excluded at timestamp as_of."""
    statuses: list[AmendmentWindowStatus] = []
    for ed in editions:
        ed_id = str(ed["edition_id"])
        stored_status = str(ed.get("status", "active"))
        start_ts = str(ed["effective_start"])
        end_ts = str(ed["effective_end"])
        version = int(ed.get("version", 1))
        in_window = is_in_half_open_window(as_of, start_ts, end_ts)

        exclusion_reason = ""
        is_effective = False
        if stored_status in ("expired", "superseded", "revoked"):
            exclusion_reason = f"status_{stored_status}"
        elif parse_iso_utc(end_ts) <= parse_iso_utc(start_ts):
            exclusion_reason = "invalid_empty_window"
        elif not in_window:
            target = parse_iso_utc(as_of)
            if target < parse_iso_utc(start_ts):
                exclusion_reason = "not_yet_effective"
            else:
                exclusion_reason = "window_elapsed"
        else:
            is_effective = True

        statuses.append(
            AmendmentWindowStatus(
                edition_id=ed_id,
                lease_id=str(ed["lease_id"]),
                edition_type=str(ed.get("edition_type", "amendment")),
                effective_start=start_ts,
                effective_end=end_ts,
                stored_status=stored_status,
                version=version,
                is_effective_at_ts=is_effective,
                exclusion_reason=exclusion_reason,
                conflict_flagged=ed_id in conflict_edition_ids or bool(ed.get("conflict_flag")),
            )
        )
    return statuses


def derive_cache_digest_bundle(
    tenant_id: str,
    building_id: str,
    as_of: str,
    rewritten_query: str,
    acl_digest: str,
    amendment_digest: str,
    config_digest: str,
) -> CacheDigestBundle:
    """Compute a query slot key and a version-sensitive digest key for stale cache detection."""
    slot_key = compute_sha256_digest(
        {
            "tenant_id": tenant_id,
            "building_id": building_id,
            "as_of": as_of,
            "rewritten_query": rewritten_query,
        }
    )[:32]
    digest_key = compute_sha256_digest(
        {
            "slot_key": slot_key,
            "acl_digest": acl_digest,
            "amendment_digest": amendment_digest,
            "config_digest": config_digest,
        }
    )[:32]
    return CacheDigestBundle(
        query_slot_key=slot_key,
        cache_digest_key=digest_key,
        acl_digest=acl_digest,
        amendment_digest=amendment_digest,
        config_digest=config_digest,
    )
