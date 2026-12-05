"""Pure-stdlib ThreadingHTTPServer API for the commercial lease RAG and expiry broker."""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from lease_rag_broker.amendment_expiry import ExpiryMutationRequest
from lease_rag_broker.core import LeaseStore, OptimisticLockError, load_policy_config, utc_now_iso
from lease_rag_broker.counsel_ledger import CounselLedgerService, CounselQueryRequest
from lease_rag_broker.tenant_isolator import AclUpdateRequest

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service and SQLite WAL liveness probe"},
    {"method": "GET", "path": "/routes", "description": "List available diagnostic and API routes"},
    {"method": "POST", "path": "/api/ask", "description": "Execute tenant-isolated commercial lease RAG query"},
    {"method": "POST", "path": "/api/leases/ingest", "description": "Upsert lease agreement and amendment edition"},
    {"method": "POST", "path": "/api/amendments/expire", "description": "Optimistic-lock amendment expiry/supersession"},
    {"method": "POST", "path": "/api/acl/update", "description": "Optimistic-lock tenant ACL isolation update"},
    {"method": "GET", "path": "/api/ledger", "description": "List counsel audit receipts and summary metrics"},
    {"method": "GET", "path": "/api/ledger/<trace_id>", "description": "Fetch a single counsel receipt with hash check"},
)


def dispatch_request(
    broker: CounselLedgerService,
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    query_params: dict[str, list[str]] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Pure request router used by ThreadingHTTPServer and direct in-process integration tests."""
    verb = method.upper()
    clean_path = path.rstrip("/") or "/"
    params = query_params or {}
    payload = body or {}

    if verb == "GET" and clean_path == "/healthz":
        return (
            200,
            {
                "status": "ok",
                "service": "lease-rag-broker",
                "journal_mode": broker.store.journal_mode(),
                "edition_count": len(broker.store.list_all_editions()),
                "timestamp": utc_now_iso(),
            },
        )

    if verb == "GET" and clean_path == "/routes":
        return (200, {"service": "lease-rag-broker", "routes": list(API_ROUTES)})

    if verb == "POST" and clean_path == "/api/ask":
        required = ("tenant_id", "building_id", "as_of", "question")
        missing = [field for field in required if not payload.get(field)]
        if missing:
            return (400, {"error": f"Missing required fields: {', '.join(missing)}"})
        history_turns = broker.anchor.build_turns_from_dicts(payload.get("history"))
        req = CounselQueryRequest(
            session_id=str(payload.get("session_id", "API-SESSION")),
            turn_id=int(payload.get("turn_id", len(history_turns) + 1)),
            tenant_id=str(payload["tenant_id"]),
            building_id=str(payload["building_id"]),
            as_of=str(payload["as_of"]),
            question=str(payload["question"]),
            history=tuple(history_turns),
            top_k=int(payload.get("top_k", 5)),
        )
        receipt = broker.ask(req)
        return (200, receipt.to_dict())

    if verb == "POST" and clean_path == "/api/leases/ingest":
        lease = payload.get("lease")
        edition = payload.get("edition")
        if lease:
            broker.store.upsert_lease_agreement(lease)
        if not edition:
            return (400, {"error": "Missing required 'edition' object"})
        stored = broker.store.upsert_amendment_edition(edition)
        overlaps = broker.expiry.scan_and_flag_overlaps(str(stored["lease_id"]))
        return (
            200,
            {
                "status": "ingested",
                "edition_id": stored["edition_id"],
                "lease_id": stored["lease_id"],
                "version": stored["version"],
                "overlap_conflicts": [c.to_dict() for c in overlaps],
            },
        )

    if verb == "POST" and clean_path == "/api/amendments/expire":
        required = ("edition_id", "expected_version", "reason")
        missing = [field for field in required if field not in payload]
        if missing:
            return (400, {"error": f"Missing required fields: {', '.join(missing)}"})
        try:
            res = broker.expire_amendment(
                ExpiryMutationRequest(
                    edition_id=str(payload["edition_id"]),
                    expected_version=int(payload["expected_version"]),
                    reason=str(payload["reason"]),
                    superseded_by=payload.get("superseded_by"),
                    expired_at=payload.get("expired_at"),
                )
            )
        except KeyError as exc:
            return (404, {"error": str(exc)})
        except OptimisticLockError as exc:
            return (
                409,
                {
                    "error": str(exc),
                    "code": "OPTIMISTIC_LOCK_CONFLICT",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        return (200, res.to_dict())

    if verb == "POST" and clean_path == "/api/acl/update":
        required = ("tenant_id", "expected_version", "allowed_buildings", "allowed_suites", "allowed_lease_ids")
        missing = [field for field in required if field not in payload]
        if missing:
            return (400, {"error": f"Missing required fields: {', '.join(missing)}"})
        try:
            res = broker.update_tenant_acl(
                AclUpdateRequest(
                    tenant_id=str(payload["tenant_id"]),
                    expected_version=int(payload["expected_version"]),
                    allowed_buildings=tuple(payload["allowed_buildings"]),
                    allowed_suites=tuple(payload["allowed_suites"]),
                    allowed_lease_ids=tuple(payload["allowed_lease_ids"]),
                    reason=str(payload.get("reason", "api_acl_update")),
                    role_scope=payload.get("role_scope"),
                )
            )
        except KeyError as exc:
            return (404, {"error": str(exc)})
        except OptimisticLockError as exc:
            return (
                409,
                {
                    "error": str(exc),
                    "code": "OPTIMISTIC_LOCK_CONFLICT",
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        return (200, res.to_dict())

    if verb == "GET" and clean_path == "/api/ledger":
        tenant_id = (params.get("tenant_id") or [None])[0]
        limit = int((params.get("limit") or ["50"])[0])
        return (
            200,
            {
                "summary": broker.summarize_ledger(tenant_id=tenant_id, limit=limit).to_dict(),
                "receipts": broker.list_receipts(tenant_id=tenant_id, limit=limit),
            },
        )

    if verb == "GET" and clean_path.startswith("/api/ledger/"):
        trace_id = clean_path.split("/api/ledger/", 1)[1]
        rec = broker.get_receipt(trace_id)
        if rec is None:
            return (404, {"error": f"Receipt not found: {trace_id}"})
        return (
            200,
            {
                "receipt": rec,
                "integrity_verified": broker.verify_receipt_integrity(trace_id),
            },
        )

    return (404, {"error": f"Route not found: {verb} {clean_path}"})


def create_server(
    host: str,
    port: int,
    broker: CounselLedgerService,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given CounselLedgerService instance."""

    class LeaseBrokerHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            status, body = dispatch_request(
                broker=broker,
                method="GET",
                path=parsed.path,
                query_params=parse_qs(parsed.query),
            )
            self._send_json(status, body)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON request body: {exc}"})
                return
            status, body = dispatch_request(
                broker=broker,
                method="POST",
                path=parsed.path,
                body=parsed_body if isinstance(parsed_body, dict) else {},
                query_params=parse_qs(parsed.query),
            )
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), LeaseBrokerHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Commercial lease RAG broker HTTP server")
    parser.add_argument("--host", default=os.environ.get("LEASE_BROKER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("LEASE_BROKER_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("LEASE_BROKER_DB", "data/lease_broker.sqlite3"))
    parser.add_argument("--policy", default=os.environ.get("LEASE_BROKER_POLICY"))
    parser.add_argument("--samples", default=os.environ.get("LEASE_BROKER_SAMPLES"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    policy_path = Path(args.policy) if args.policy else root / "configs" / "lease_policy.json"
    sample_dir = Path(args.samples) if args.samples else root / "sample_data"

    store = LeaseStore(args.db)
    if not store.list_all_editions():
        baseline = sample_dir / "commercial_leases_baseline.json"
        if baseline.is_file():
            store.load_baseline_dataset(baseline)
    broker = CounselLedgerService(store=store, policy=load_policy_config(policy_path))
    eval_file = sample_dir / "legal_queries_eval.json"
    if eval_file.is_file():
        eval_data = json.loads(eval_file.read_text(encoding="utf-8"))
        pairs = eval_data.get("calibration_validation_pairs", [])
        if pairs:
            broker.calibrate_evidence_temperature(pairs)

    httpd = create_server(args.host, args.port, broker)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
