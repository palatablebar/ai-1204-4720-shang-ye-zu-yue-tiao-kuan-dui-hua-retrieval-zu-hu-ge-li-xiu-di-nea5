"""Unit tests for M7 counsel_ledger orchestration, multi-hop traces, and SQLite WAL persistence."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lease_rag_broker.amendment_expiry import ExpiryMutationRequest
from lease_rag_broker.core import LeaseStore, load_policy_config
from lease_rag_broker.counsel_ledger import CounselLedgerService, CounselQueryRequest
from lease_rag_broker.dialogue_anchor import DialogueTurn
from lease_rag_broker.tenant_isolator import AclUpdateRequest

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestCounselLedger(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="counsel_ledger_test_")
        self.db_path = Path(self.tmp_dir.name) / "ledger.sqlite3"
        self.store = LeaseStore(self.db_path)
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.broker = CounselLedgerService(self.store, load_policy_config())
        eval_data = json.loads((SAMPLES_DIR / "legal_queries_eval.json").read_text(encoding="utf-8"))
        self.broker.calibrate_evidence_temperature(eval_data["calibration_validation_pairs"])

    def tearDown(self) -> None:
        self.store.close()
        self.tmp_dir.cleanup()

    def test_wal_mode_enabled_and_six_hop_trace_recorded(self) -> None:
        self.assertEqual(self.store.journal_mode().lower(), "wal")
        rec = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRACE",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2025-06-15T12:00:00Z",
                question="2025年的基准月租金是多少？",
            )
        )
        self.assertFalse(rec.refused)
        self.assertEqual(len(rec.hops), 6)
        self.assertEqual(
            [h.stage for h in rec.hops],
            [
                "section_slicer",
                "dialogue_anchor",
                "tenant_isolator",
                "amendment_expiry",
                "cross_reranker",
                "evidence_binder",
            ],
        )
        self.assertTrue(self.broker.verify_receipt_integrity(rec.trace_id))

    def test_multi_turn_dialogue_chain_resolves_and_cites_amendment(self) -> None:
        t1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-CHAIN",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question="2026年生效的新版本里，提前解约通知期和违约金比例怎么规定的？",
            )
        )
        self.assertFalse(t1.refused)
        self.assertEqual(t1.citations[0]["edition_id"], "ED-A-AMD-2026")
        history = (
            DialogueTurn(
                turn_id=1,
                question=t1.original_question,
                answer_summary=t1.answer_text,
                cited_clause_no=t1.citations[0]["clause_no"],
                cited_edition_id=t1.citations[0]["edition_id"],
            ),
        )
        t2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-CHAIN",
                turn_id=2,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question="它还要求没收全部保证金吗？",
                history=history,
            )
        )
        self.assertFalse(t2.refused)
        self.assertIn("ED-A-AMD-2026", t2.rewritten_query)
        self.assertEqual(t2.citations[0]["edition_id"], "ED-A-AMD-2026")

    def test_trap54_amendment_expiry_propagates_to_reject_stale_cache(self) -> None:
        """TRAP-54: expiring ED-A-AMD-2026 invalidates cache and recomputes against replacement edition."""
        req = CounselQueryRequest(
            session_id="SES-PROP-EXP",
            turn_id=1,
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of="2026-05-01T00:00:00Z",
            question="提前解约书面通知期和违约金比例是多少？",
        )
        r1 = self.broker.ask(req)
        r2 = self.broker.ask(req)
        self.assertEqual(r1.cache_status, "miss_computed")
        self.assertEqual(r2.cache_status, "hit")
        self.assertEqual(r2.citations[0]["edition_id"], "ED-A-AMD-2026")

        rev_data = json.loads((SAMPLES_DIR / "amendment_revisions_pack.json").read_text(encoding="utf-8"))
        self.broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026",
                expected_version=1,
                reason="superseded_by_r2",
                superseded_by="ED-A-AMD-2026-R2",
                expired_at="2026-04-01T00:00:00Z",
            )
        )
        self.store.upsert_amendment_edition(rev_data["replacement_edition"])

        r3 = self.broker.ask(req)
        self.assertEqual(r3.cache_status, "stale_rejected_recomputed")
        self.assertNotEqual(r2.amendment_digest, r3.amendment_digest)
        self.assertEqual(r3.citations[0]["edition_id"], "ED-A-AMD-2026-R2")
        self.assertIn("１２０日", r3.answer_text)

    def test_trap54_and_trap26_acl_revocation_propagates_and_blocks_tenant(self) -> None:
        """TRAP-54 & TRAP-26: ACL revocation invalidates cache and turns subsequent query into refusal."""
        req = CounselQueryRequest(
            session_id="SES-PROP-ACL",
            turn_id=1,
            tenant_id="TENANT-HARBOR",
            building_id="TOWER-B",
            as_of="2025-08-01T00:00:00Z",
            question="商铺的保底租金和营业额抽成比例分别是多少？",
        )
        r1 = self.broker.ask(req)
        self.assertFalse(r1.refused)
        self.assertEqual(r1.citations[0]["edition_id"], "ED-B-BASE-V1")

        self.broker.update_tenant_acl(
            AclUpdateRequest(
                tenant_id="TENANT-HARBOR",
                expected_version=1,
                allowed_buildings=(),
                allowed_suites=(),
                allowed_lease_ids=(),
                reason="lease_surrender_revocation",
            )
        )
        r2 = self.broker.ask(req)
        self.assertEqual(r2.cache_status, "stale_rejected_recomputed")
        self.assertTrue(r2.refused)
        self.assertEqual(r2.refusal_code, "REFUSE_TENANT_FORBIDDEN")

    def test_tampered_receipt_detected_by_hash_verifier(self) -> None:
        rec = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-HASH",
                turn_id=1,
                tenant_id="TENANT-SOLSTICE",
                building_id="TOWER-C",
                as_of="2025-09-01T00:00:00Z",
                question="实验室美元基准租金和排风维保费是多少？",
            )
        )
        self.assertTrue(self.broker.verify_receipt_integrity(rec.trace_id))
        stored = self.broker.get_receipt(rec.trace_id)
        stored["answer_text"] = "被篡改的租金结论"
        self.store.record_counsel_receipt(stored)
        self.assertFalse(self.broker.verify_receipt_integrity(rec.trace_id))

    def test_ledger_summary_aggregates_refusals_and_cache_stats(self) -> None:
        req_ok = CounselQueryRequest(
            session_id="SES-SUM",
            turn_id=1,
            tenant_id="TENANT-HARBOR",
            building_id="TOWER-B",
            as_of="2025-08-01T00:00:00Z",
            question="商铺保底租金和营业额抽成比例？",
        )
        self.broker.ask(req_ok)
        self.broker.ask(req_ok)
        self.broker.ask(
            CounselQueryRequest(
                session_id="SES-SUM-OOD",
                turn_id=1,
                tenant_id="TENANT-HARBOR",
                building_id="TOWER-B",
                as_of="2025-08-01T00:00:00Z",
                question="用加密货币逃税如何刑事量刑？",
            )
        )
        summary = self.broker.summarize_ledger()
        self.assertEqual(summary.total_receipts, 3)
        self.assertEqual(summary.answered_count, 2)
        self.assertEqual(summary.refused_count, 1)
        self.assertEqual(summary.cache_hit_count, 1)
        self.assertEqual(summary.refusal_code_counts.get("REFUSE_OOD_LEGAL_SCOPE"), 1)


if __name__ == "__main__":
    unittest.main()
