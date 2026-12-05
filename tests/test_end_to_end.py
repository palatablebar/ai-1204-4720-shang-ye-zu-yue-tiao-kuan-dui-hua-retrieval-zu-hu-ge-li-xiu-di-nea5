"""End-to-end tests covering CLI subcommands, HTTP dispatch_request, dirty probes, and WAL persistence."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from lease_rag_broker.cli import main as cli_main
from lease_rag_broker.core import LeaseStore, load_policy_config
from lease_rag_broker.counsel_ledger import CounselLedgerService
from lease_rag_broker.server import dispatch_request

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestEndToEnd(unittest.TestCase):
    def test_cli_demo_subcommand_outputs_valid_propagation_report(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "demo")
        self.assertTrue(payload["calibration"]["ece_improved"])
        prop = payload["version_propagation"]
        self.assertEqual(prop["repeat_cache_status"], "hit")
        self.assertEqual(prop["post_expiry_cache_status"], "stale_rejected_recomputed")
        self.assertEqual(prop["post_expiry_top_edition"], "ED-A-AMD-2026-R2")
        self.assertEqual(prop["post_acl_cache_status"], "stale_rejected_recomputed")

    def test_cli_degraded_subcommand_verifies_all_traps(self) -> None:
        """Exercises TRAP-23, TRAP-25, TRAP-26, TRAP-43, TRAP-44, TRAP-45 via degraded CLI mode."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["degraded"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["mode"], "degraded")
        self.assertGreaterEqual(len(payload["overlap_conflicts_detected"]), 2)
        self.assertTrue(payload["stale_optimistic_lock_rejected"])
        by_id = {p["probe_id"]: p for p in payload["probes"]}
        self.assertTrue(by_id["PROBE-CROSS-TENANT"]["refused"])
        self.assertEqual(by_id["PROBE-EMPTY-TENANT"]["refusal_code"], "REFUSE_TENANT_FORBIDDEN")
        self.assertEqual(by_id["PROBE-OOD-CRIMINAL"]["refusal_code"], "REFUSE_OOD_LEGAL_SCOPE")
        self.assertFalse(by_id["PROBE-BOUNDARY-SWITCH"]["refused"])
        self.assertEqual(by_id["PROBE-BOUNDARY-SWITCH"]["top_edition_id"], "ED-A-AMD-2026")
        self.assertTrue(by_id["PROBE-FULLWIDTH-OFFSET"]["offset_verified"])

    def test_cli_persistent_workflow_ask_expire_acl_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cli_e2e_") as tmp:
            db_file = str(Path(tmp) / "broker.sqlite3")
            out1 = io.StringIO()
            with redirect_stdout(out1):
                rc1 = cli_main([
                    "--db", db_file, "ask",
                    "--tenant", "TENANT-AURORA",
                    "--building", "TOWER-A",
                    "--as-of", "2026-02-01T00:00:00Z",
                    "--question", "提前解约通知期和违约金比例是多少？",
                ])
            self.assertEqual(rc1, 0)
            rec1 = json.loads(out1.getvalue())
            self.assertEqual(rec1["citations"][0]["edition_id"], "ED-A-AMD-2026")

            out_exp = io.StringIO()
            with redirect_stdout(out_exp):
                rc_exp = cli_main([
                    "--db", db_file, "expire-amendment",
                    "--edition-id", "ED-A-AMD-2026",
                    "--expected-version", "1",
                    "--reason", "cli_expiry_test",
                ])
            self.assertEqual(rc_exp, 0)

            # Stale version CLI invocation returns exit code 2
            err_stale = io.StringIO()
            with redirect_stderr(err_stale):
                rc_stale = cli_main([
                    "--db", db_file, "expire-amendment",
                    "--edition-id", "ED-A-AMD-2026",
                    "--expected-version", "1",
                    "--reason", "stale_cli_retry",
                ])
            self.assertEqual(rc_stale, 2)

            out_acl = io.StringIO()
            with redirect_stdout(out_acl):
                rc_acl = cli_main([
                    "--db", db_file, "update-tenant-acl",
                    "--tenant", "TENANT-AURORA",
                    "--expected-version", "1",
                    "--buildings", "TOWER-A",
                    "--suites", "A-1801",
                    "--leases", "LEASE-A-2024-01",
                ])
            self.assertEqual(rc_acl, 0)

            out_led = io.StringIO()
            with redirect_stdout(out_led):
                rc_led = cli_main(["--db", db_file, "ledger", "--tenant", "TENANT-AURORA"])
            self.assertEqual(rc_led, 0)
            led = json.loads(out_led.getvalue())
            self.assertEqual(led["summary"]["total_receipts"], 1)

    def test_http_dispatch_healthz_routes_and_ask_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory(prefix="http_e2e_") as tmp:
            store = LeaseStore(Path(tmp) / "api.sqlite3")
            store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
            broker = CounselLedgerService(store, load_policy_config())
            try:
                st_h, body_h = dispatch_request(broker, "GET", "/healthz")
                self.assertEqual(st_h, 200)
                self.assertEqual(body_h["status"], "ok")

                st_r, body_r = dispatch_request(broker, "GET", "/routes")
                self.assertEqual(st_r, 200)
                self.assertGreaterEqual(len(body_r["routes"]), 7)

                st_ask, body_ask = dispatch_request(
                    broker,
                    "POST",
                    "/api/ask",
                    body={
                        "tenant_id": "TENANT-SOLSTICE",
                        "building_id": "TOWER-C",
                        "as_of": "2025-09-01T00:00:00Z",
                        "question": "美元基准租金和排风维保费分别是多少？",
                    },
                )
                self.assertEqual(st_ask, 200)
                self.assertFalse(body_ask["refused"])
                trace_id = body_ask["trace_id"]

                st_get, body_get = dispatch_request(broker, "GET", f"/api/ledger/{trace_id}")
                self.assertEqual(st_get, 200)
                self.assertTrue(body_get["integrity_verified"])
            finally:
                store.close()

    def test_http_dispatch_conflict_409_and_ingest_overlap(self) -> None:
        store = LeaseStore(":memory:")
        store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        broker = CounselLedgerService(store, load_policy_config())
        rev_data = json.loads((SAMPLES_DIR / "amendment_revisions_pack.json").read_text(encoding="utf-8"))
        try:
            st_ing, body_ing = dispatch_request(
                broker,
                "POST",
                "/api/leases/ingest",
                body={"edition": rev_data["overlapping_amendment_candidate"]},
            )
            self.assertEqual(st_ing, 200)
            self.assertGreaterEqual(len(body_ing["overlap_conflicts"]), 2)

            st_exp1, _ = dispatch_request(
                broker,
                "POST",
                "/api/amendments/expire",
                body={
                    "edition_id": "ED-A-AMD-2026",
                    "expected_version": 1,
                    "reason": "first_expiry",
                },
            )
            self.assertEqual(st_exp1, 200)

            st_exp2, body_exp2 = dispatch_request(
                broker,
                "POST",
                "/api/amendments/expire",
                body={
                    "edition_id": "ED-A-AMD-2026",
                    "expected_version": 1,
                    "reason": "stale_second_expiry",
                },
            )
            self.assertEqual(st_exp2, 409)
            self.assertEqual(body_exp2["code"], "OPTIMISTIC_LOCK_CONFLICT")

            st_acl_bad, body_acl_bad = dispatch_request(
                broker,
                "POST",
                "/api/acl/update",
                body={
                    "tenant_id": "TENANT-AURORA",
                    "expected_version": 99,
                    "allowed_buildings": ["TOWER-A"],
                    "allowed_suites": ["A-1801"],
                    "allowed_lease_ids": ["LEASE-A-2024-01"],
                },
            )
            self.assertEqual(st_acl_bad, 409)
            self.assertEqual(body_acl_bad["code"], "OPTIMISTIC_LOCK_CONFLICT")
        finally:
            store.close()

    def test_cross_process_sqlite_wal_reopen_retains_tombstones_and_receipts(self) -> None:
        """Persisted SQLite WAL state survives store reopen across broker instances."""
        with tempfile.TemporaryDirectory(prefix="wal_reopen_") as tmp:
            db_path = Path(tmp) / "persist.sqlite3"
            store1 = LeaseStore(db_path)
            store1.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
            broker1 = CounselLedgerService(store1, load_policy_config())
            st1, rec1 = dispatch_request(
                broker1,
                "POST",
                "/api/ask",
                body={
                    "tenant_id": "TENANT-AURORA",
                    "building_id": "TOWER-A",
                    "as_of": "2026-05-01T00:00:00Z",
                    "question": "提前解约违约金和通知期是多少？",
                },
            )
            self.assertEqual(st1, 200)
            dispatch_request(
                broker1,
                "POST",
                "/api/amendments/expire",
                body={
                    "edition_id": "ED-A-AMD-2026",
                    "expected_version": 1,
                    "reason": "wal_persist_expiry",
                },
            )
            store1.close()

            # Reopen fresh store & broker and confirm stale cache rejected and old receipt intact
            store2 = LeaseStore(db_path)
            broker2 = CounselLedgerService(store2, load_policy_config())
            try:
                self.assertTrue(broker2.verify_receipt_integrity(rec1["trace_id"]))
                st2, rec2 = dispatch_request(
                    broker2,
                    "POST",
                    "/api/ask",
                    body={
                        "tenant_id": "TENANT-AURORA",
                        "building_id": "TOWER-A",
                        "as_of": "2026-05-01T00:00:00Z",
                        "question": "提前解约违约金和通知期是多少？",
                    },
                )
                self.assertEqual(st2, 200)
                self.assertEqual(rec2["cache_status"], "stale_rejected_recomputed")
                self.assertNotIn("ED-A-AMD-2026", rec2["active_edition_ids"])
            finally:
                store2.close()


if __name__ == "__main__":
    unittest.main()
