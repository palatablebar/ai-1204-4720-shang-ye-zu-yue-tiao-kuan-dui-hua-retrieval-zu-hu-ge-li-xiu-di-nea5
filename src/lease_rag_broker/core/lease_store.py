"""SQLite WAL state store for commercial leases, amendments, tenant ACLs, cache, and ledger."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when an optimistic-lock version check fails on amendment or ACL mutation."""

    def __init__(self, entity_type: str, entity_id: str, expected_version: int, actual_version: int) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on {entity_type} '{entity_id}': "
            f"expected version {expected_version}, actual version {actual_version}"
        )


class PolicyConfigError(ValueError):
    """Raised when lease_policy.json is missing or malformed."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_sha256_digest(payload: Any) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_policy_config(policy_path: str | Path | None = None) -> dict[str, Any]:
    if policy_path is None:
        candidate = Path(__file__).resolve().parents[3] / "configs" / "lease_policy.json"
    else:
        candidate = Path(policy_path)
    if not candidate.is_file():
        raise PolicyConfigError(f"Policy configuration file not found: {candidate}")
    try:
        data = json.loads(candidate.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyConfigError(f"Invalid JSON in policy configuration: {exc}") from exc
    if not isinstance(data, dict) or "policy_version" not in data:
        raise PolicyConfigError("Policy configuration must be a JSON object with 'policy_version'")
    return data


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS lease_agreements (
    lease_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    building_id TEXT NOT NULL,
    suite_no TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS amendment_editions (
    edition_id TEXT PRIMARY KEY,
    lease_id TEXT NOT NULL,
    edition_type TEXT NOT NULL,
    effective_start TEXT NOT NULL,
    effective_end TEXT NOT NULL,
    status TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    supersedes_id TEXT,
    raw_text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    conflict_flag INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (lease_id) REFERENCES lease_agreements(lease_id)
);

CREATE TABLE IF NOT EXISTS tenant_acl_grants (
    tenant_id TEXT PRIMARY KEY,
    grant_id TEXT NOT NULL,
    tenant_name TEXT NOT NULL,
    allowed_buildings_json TEXT NOT NULL,
    allowed_suites_json TEXT NOT NULL,
    allowed_lease_ids_json TEXT NOT NULL,
    role_scope TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    policy_digest TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS amendment_tombstones (
    tombstone_id INTEGER PRIMARY KEY AUTOINCREMENT,
    edition_id TEXT NOT NULL,
    lease_id TEXT NOT NULL,
    previous_version INTEGER NOT NULL,
    new_version INTEGER NOT NULL,
    superseded_by TEXT,
    reason TEXT NOT NULL,
    expired_at TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS retrieval_cache (
    query_slot_key TEXT PRIMARY KEY,
    cache_digest_key TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    building_id TEXT NOT NULL,
    acl_digest TEXT NOT NULL,
    amendment_digest TEXT NOT NULL,
    config_digest TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    invalidated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS counsel_receipts (
    trace_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    turn_id INTEGER NOT NULL,
    tenant_id TEXT NOT NULL,
    building_id TEXT NOT NULL,
    as_of TEXT NOT NULL,
    rewritten_query TEXT NOT NULL,
    acl_digest TEXT NOT NULL,
    amendment_digest TEXT NOT NULL,
    cache_status TEXT NOT NULL,
    refused INTEGER NOT NULL,
    refusal_code TEXT NOT NULL,
    receipt_hash TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_editions_lease ON amendment_editions(lease_id);
CREATE INDEX IF NOT EXISTS idx_cache_tenant ON retrieval_cache(tenant_id, building_id);
CREATE INDEX IF NOT EXISTS idx_receipts_tenant ON counsel_receipts(tenant_id, created_at);
"""


class LeaseStore:
    """Thread-safe SQLite WAL persistence gateway shared across broker services."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._init_schema()

    def _configure_pragmas(self) -> None:
        cur = self._conn.cursor()
        if self.db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.close()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]) if row else "unknown"

    def upsert_tenant_grant(self, grant: dict[str, Any]) -> dict[str, Any]:
        buildings = sorted(set(grant.get("allowed_buildings") or []))
        suites = sorted(set(grant.get("allowed_suites") or []))
        lease_ids = sorted(set(grant.get("allowed_lease_ids") or []))
        version = int(grant.get("version", 1))
        role_scope = str(grant.get("role_scope", "tenant_counsel"))
        digest_input = {
            "tenant_id": grant["tenant_id"],
            "allowed_buildings": buildings,
            "allowed_suites": suites,
            "allowed_lease_ids": lease_ids,
            "role_scope": role_scope,
            "version": version,
        }
        policy_digest = compute_sha256_digest(digest_input)[:24]
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tenant_acl_grants (
                    tenant_id, grant_id, tenant_name,
                    allowed_buildings_json, allowed_suites_json, allowed_lease_ids_json,
                    role_scope, version, policy_digest, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id) DO UPDATE SET
                    grant_id=excluded.grant_id,
                    tenant_name=excluded.tenant_name,
                    allowed_buildings_json=excluded.allowed_buildings_json,
                    allowed_suites_json=excluded.allowed_suites_json,
                    allowed_lease_ids_json=excluded.allowed_lease_ids_json,
                    role_scope=excluded.role_scope,
                    version=excluded.version,
                    policy_digest=excluded.policy_digest,
                    updated_at=excluded.updated_at
                """,
                (
                    grant["tenant_id"],
                    grant.get("grant_id", f"ACL-{grant['tenant_id']}"),
                    grant.get("tenant_name", grant["tenant_id"]),
                    json.dumps(buildings, ensure_ascii=False),
                    json.dumps(suites, ensure_ascii=False),
                    json.dumps(lease_ids, ensure_ascii=False),
                    role_scope,
                    version,
                    policy_digest,
                    now,
                ),
            )
        return self.get_tenant_grant(grant["tenant_id"]) or {}

    def get_tenant_grant(self, tenant_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM tenant_acl_grants WHERE tenant_id = ?", (tenant_id,)
        ).fetchone()
        if row is None:
            return None
        return {
            "tenant_id": row["tenant_id"],
            "grant_id": row["grant_id"],
            "tenant_name": row["tenant_name"],
            "allowed_buildings": json.loads(row["allowed_buildings_json"]),
            "allowed_suites": json.loads(row["allowed_suites_json"]),
            "allowed_lease_ids": json.loads(row["allowed_lease_ids_json"]),
            "role_scope": row["role_scope"],
            "version": int(row["version"]),
            "policy_digest": row["policy_digest"],
            "updated_at": row["updated_at"],
        }

    def list_tenant_grants(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT tenant_id FROM tenant_acl_grants ORDER BY tenant_id"
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            grant = self.get_tenant_grant(row["tenant_id"])
            if grant is not None:
                result.append(grant)
        return result

    def update_tenant_acl_optimistic(
        self,
        tenant_id: str,
        expected_version: int,
        allowed_buildings: list[str],
        allowed_suites: list[str],
        allowed_lease_ids: list[str],
        role_scope: str | None = None,
    ) -> dict[str, Any]:
        existing = self.get_tenant_grant(tenant_id)
        if existing is None:
            raise KeyError(f"Unknown tenant_id '{tenant_id}'")
        actual_version = existing["version"]
        if actual_version != expected_version:
            raise OptimisticLockError("tenant_acl_grant", tenant_id, expected_version, actual_version)
        new_version = actual_version + 1
        buildings = sorted(set(allowed_buildings))
        suites = sorted(set(allowed_suites))
        leases = sorted(set(allowed_lease_ids))
        next_role = role_scope or existing["role_scope"]
        policy_digest = compute_sha256_digest(
            {
                "tenant_id": tenant_id,
                "allowed_buildings": buildings,
                "allowed_suites": suites,
                "allowed_lease_ids": leases,
                "role_scope": next_role,
                "version": new_version,
            }
        )[:24]
        now = utc_now_iso()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE tenant_acl_grants
                SET allowed_buildings_json = ?,
                    allowed_suites_json = ?,
                    allowed_lease_ids_json = ?,
                    role_scope = ?,
                    version = ?,
                    policy_digest = ?,
                    updated_at = ?
                WHERE tenant_id = ? AND version = ?
                """,
                (
                    json.dumps(buildings, ensure_ascii=False),
                    json.dumps(suites, ensure_ascii=False),
                    json.dumps(leases, ensure_ascii=False),
                    next_role,
                    new_version,
                    policy_digest,
                    now,
                    tenant_id,
                    expected_version,
                ),
            )
            if cursor.rowcount != 1:
                current = self.get_tenant_grant(tenant_id)
                cur_ver = current["version"] if current else -1
                raise OptimisticLockError("tenant_acl_grant", tenant_id, expected_version, cur_ver)
            self._conn.execute(
                "UPDATE retrieval_cache SET invalidated = 1 WHERE tenant_id = ?",
                (tenant_id,),
            )
        return self.get_tenant_grant(tenant_id) or {}

    def upsert_lease_agreement(self, lease: dict[str, Any]) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO lease_agreements (
                    lease_id, tenant_id, building_id, suite_no, title, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(lease_id) DO UPDATE SET
                    tenant_id=excluded.tenant_id,
                    building_id=excluded.building_id,
                    suite_no=excluded.suite_no,
                    title=excluded.title
                """,
                (
                    lease["lease_id"],
                    lease["tenant_id"],
                    lease["building_id"],
                    lease["suite_no"],
                    lease["title"],
                    now,
                ),
            )

    def upsert_amendment_edition(self, edition: dict[str, Any]) -> dict[str, Any]:
        raw_text = str(edition["raw_text"])
        content_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:24]
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO amendment_editions (
                    edition_id, lease_id, edition_type, effective_start, effective_end,
                    status, version, supersedes_id, raw_text, content_sha256, conflict_flag, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(edition_id) DO UPDATE SET
                    edition_type=excluded.edition_type,
                    effective_start=excluded.effective_start,
                    effective_end=excluded.effective_end,
                    status=excluded.status,
                    version=excluded.version,
                    supersedes_id=excluded.supersedes_id,
                    raw_text=excluded.raw_text,
                    content_sha256=excluded.content_sha256,
                    conflict_flag=excluded.conflict_flag,
                    updated_at=excluded.updated_at
                """,
                (
                    edition["edition_id"],
                    edition["lease_id"],
                    edition.get("edition_type", "amendment"),
                    edition["effective_start"],
                    edition["effective_end"],
                    edition.get("status", "active"),
                    int(edition.get("version", 1)),
                    edition.get("supersedes_id"),
                    raw_text,
                    content_sha,
                    int(edition.get("conflict_flag", 0)),
                    now,
                ),
            )
            lease_row = self._conn.execute(
                "SELECT tenant_id FROM lease_agreements WHERE lease_id = ?",
                (edition["lease_id"],),
            ).fetchone()
            if lease_row is not None:
                self._conn.execute(
                    "UPDATE retrieval_cache SET invalidated = 1 WHERE tenant_id = ?",
                    (lease_row["tenant_id"],),
                )
        return self.get_edition(edition["edition_id"]) or {}

    def get_edition(self, edition_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT e.*, l.tenant_id, l.building_id, l.suite_no, l.title AS lease_title
            FROM amendment_editions e
            JOIN lease_agreements l ON e.lease_id = l.lease_id
            WHERE e.edition_id = ?
            """,
            (edition_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def list_all_editions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT e.*, l.tenant_id, l.building_id, l.suite_no, l.title AS lease_title
            FROM amendment_editions e
            JOIN lease_agreements l ON e.lease_id = l.lease_id
            ORDER BY e.lease_id, e.effective_start, e.edition_id
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def list_editions_for_lease(self, lease_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT e.*, l.tenant_id, l.building_id, l.suite_no, l.title AS lease_title
            FROM amendment_editions e
            JOIN lease_agreements l ON e.lease_id = l.lease_id
            WHERE e.lease_id = ?
            ORDER BY e.effective_start, e.edition_id
            """,
            (lease_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def set_edition_conflict_flag(self, edition_id: str, flagged: bool) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE amendment_editions SET conflict_flag = ?, updated_at = ? WHERE edition_id = ?",
                (1 if flagged else 0, utc_now_iso(), edition_id),
            )

    def expire_amendment_optimistic(
        self,
        edition_id: str,
        expected_version: int,
        reason: str,
        superseded_by: str | None = None,
        expired_at: str | None = None,
    ) -> dict[str, Any]:
        current = self.get_edition(edition_id)
        if current is None:
            raise KeyError(f"Unknown edition_id '{edition_id}'")
        actual_version = int(current["version"])
        if actual_version != expected_version:
            raise OptimisticLockError("amendment_edition", edition_id, expected_version, actual_version)
        new_version = actual_version + 1
        new_status = "superseded" if superseded_by else "expired"
        exp_ts = expired_at or utc_now_iso()
        now = utc_now_iso()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE amendment_editions
                SET status = ?, version = ?, updated_at = ?
                WHERE edition_id = ? AND version = ?
                """,
                (new_status, new_version, now, edition_id, expected_version),
            )
            if cursor.rowcount != 1:
                latest = self.get_edition(edition_id)
                cur_ver = int(latest["version"]) if latest else -1
                raise OptimisticLockError("amendment_edition", edition_id, expected_version, cur_ver)
            self._conn.execute(
                """
                INSERT INTO amendment_tombstones (
                    edition_id, lease_id, previous_version, new_version,
                    superseded_by, reason, expired_at, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    edition_id,
                    current["lease_id"],
                    actual_version,
                    new_version,
                    superseded_by,
                    reason,
                    exp_ts,
                    now,
                ),
            )
            self._conn.execute(
                "UPDATE retrieval_cache SET invalidated = 1 WHERE tenant_id = ?",
                (current["tenant_id"],),
            )
        return self.get_edition(edition_id) or {}

    def list_tombstones(self, lease_id: str | None = None) -> list[dict[str, Any]]:
        if lease_id:
            rows = self._conn.execute(
                "SELECT * FROM amendment_tombstones WHERE lease_id = ? ORDER BY tombstone_id",
                (lease_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM amendment_tombstones ORDER BY tombstone_id"
            ).fetchall()
        return [dict(r) for r in rows]

    def compute_tenant_amendment_digest(self, tenant_id: str, as_of: str) -> str:
        rows = self._conn.execute(
            """
            SELECT e.edition_id, e.lease_id, e.status, e.version, e.effective_start,
                   e.effective_end, e.content_sha256, e.conflict_flag
            FROM amendment_editions e
            JOIN lease_agreements l ON e.lease_id = l.lease_id
            WHERE l.tenant_id = ?
            ORDER BY e.edition_id
            """,
            (tenant_id,),
        ).fetchall()
        tomb_rows = self._conn.execute(
            """
            SELECT t.edition_id, t.new_version, t.superseded_by, t.expired_at
            FROM amendment_tombstones t
            JOIN lease_agreements l ON t.lease_id = l.lease_id
            WHERE l.tenant_id = ?
            ORDER BY t.tombstone_id
            """,
            (tenant_id,),
        ).fetchall()
        payload = {
            "tenant_id": tenant_id,
            "as_of": as_of,
            "editions": [dict(r) for r in rows],
            "tombstones": [dict(r) for r in tomb_rows],
        }
        return compute_sha256_digest(payload)[:24]

    def lookup_cache(
        self,
        query_slot_key: str,
        expected_cache_digest: str,
    ) -> tuple[str, dict[str, Any] | None]:
        """Return ('hit', payload), ('stale_rejected', None), or ('miss', None)."""
        row = self._conn.execute(
            "SELECT * FROM retrieval_cache WHERE query_slot_key = ?",
            (query_slot_key,),
        ).fetchone()
        if row is None:
            return ("miss", None)
        if int(row["invalidated"]) == 1 or row["cache_digest_key"] != expected_cache_digest:
            return ("stale_rejected", None)
        return ("hit", json.loads(row["payload_json"]))

    def write_cache(
        self,
        query_slot_key: str,
        cache_digest_key: str,
        tenant_id: str,
        building_id: str,
        acl_digest: str,
        amendment_digest: str,
        config_digest: str,
        payload: dict[str, Any],
    ) -> None:
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO retrieval_cache (
                    query_slot_key, cache_digest_key, tenant_id, building_id,
                    acl_digest, amendment_digest, config_digest, payload_json,
                    invalidated, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(query_slot_key) DO UPDATE SET
                    cache_digest_key=excluded.cache_digest_key,
                    acl_digest=excluded.acl_digest,
                    amendment_digest=excluded.amendment_digest,
                    config_digest=excluded.config_digest,
                    payload_json=excluded.payload_json,
                    invalidated=0,
                    created_at=excluded.created_at
                """,
                (
                    query_slot_key,
                    cache_digest_key,
                    tenant_id,
                    building_id,
                    acl_digest,
                    amendment_digest,
                    config_digest,
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )

    def record_counsel_receipt(self, receipt: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO counsel_receipts (
                    trace_id, session_id, turn_id, tenant_id, building_id, as_of,
                    rewritten_query, acl_digest, amendment_digest, cache_status,
                    refused, refusal_code, receipt_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    receipt["trace_id"],
                    receipt["session_id"],
                    int(receipt["turn_id"]),
                    receipt["tenant_id"],
                    receipt["building_id"],
                    receipt["as_of"],
                    receipt["rewritten_query"],
                    receipt["acl_digest"],
                    receipt["amendment_digest"],
                    receipt["cache_status"],
                    1 if receipt["refused"] else 0,
                    receipt["refusal_code"],
                    receipt["receipt_hash"],
                    json.dumps(receipt, ensure_ascii=False),
                    receipt["created_at"],
                ),
            )

    def get_counsel_receipt(self, trace_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM counsel_receipts WHERE trace_id = ?",
            (trace_id,),
        ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def get_latest_receipt_for_session(
        self,
        session_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return the most recently recorded receipt for a session (the durable conclusion).

        Insertion order (``rowid``) is used because ``created_at`` is second-precision and
        several turns can be recorded within the same second.
        """
        if tenant_id:
            row = self._conn.execute(
                """
                SELECT payload_json FROM counsel_receipts
                WHERE session_id = ? AND tenant_id = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (session_id, tenant_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                """
                SELECT payload_json FROM counsel_receipts
                WHERE session_id = ?
                ORDER BY rowid DESC LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def list_counsel_receipts(
        self,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        if tenant_id:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM counsel_receipts
                WHERE tenant_id = ?
                ORDER BY created_at DESC, trace_id DESC
                LIMIT ?
                """,
                (tenant_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT payload_json FROM counsel_receipts
                ORDER BY created_at DESC, trace_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def load_baseline_dataset(self, json_path: str | Path) -> dict[str, int]:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        grants_loaded = 0
        leases_loaded = 0
        editions_loaded = 0
        for grant in data.get("tenant_grants", []):
            self.upsert_tenant_grant(grant)
            grants_loaded += 1
        for lease in data.get("leases", []):
            self.upsert_lease_agreement(lease)
            leases_loaded += 1
            for edition in lease.get("editions", []):
                self.upsert_amendment_edition(edition)
                editions_loaded += 1
        return {
            "grants_loaded": grants_loaded,
            "leases_loaded": leases_loaded,
            "editions_loaded": editions_loaded,
        }
