"""TRAP-55 regression tests: stale anchor adjudication across unit withdrawal / edition replacement.

覆盖任务契约：
- 连续追问在单元退租（ACL 核减席位）与协议换版（补充协议失效+唯一替代链）后，
  改写不得再携带旧单元/旧版号；唯一链且主题仍属原条款时自动改锚到替代版（少打断），
  回执与后续追问沿用同一裁决结论；
- 当前问题显式提及已退租单元时权限先判越权，仍然显式拒答；
- 留租单元的共有条款照常答得出；
- 替代链不唯一或主题漂移时拒绝沿用旧锚，追问退回起点并返回 REFUSE_STALE_ANCHOR_REASK。
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from lease_rag_broker.amendment_expiry import ExpiryMutationRequest
from lease_rag_broker.core import LeaseStore, load_policy_config
from lease_rag_broker.counsel_ledger import CounselLedgerService, CounselQueryRequest
from lease_rag_broker.dialogue_anchor import (
    AnchorLineageAdjudicator,
    DialogueState,
    DialogueTurn,
    clause_family_keys,
)
from lease_rag_broker.server import dispatch_request
from lease_rag_broker.tenant_isolator import AclUpdateRequest

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"

Q_BREAK_2026 = "2026年生效的新版本里，提前解约通知期和违约金比例怎么规定的？"
Q_DEPOSIT_FOLLOWUP = "它还要求没收全部保证金吗？"


class TestStaleAnchorLineage(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory(prefix="stale_anchor_test_")
        self.db_path = Path(self.tmp_dir.name) / "stale.sqlite3"
        self.store = LeaseStore(self.db_path)
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.broker = CounselLedgerService(self.store, load_policy_config())
        eval_data = json.loads((SAMPLES_DIR / "legal_queries_eval.json").read_text(encoding="utf-8"))
        self.broker.calibrate_evidence_temperature(eval_data["calibration_validation_pairs"])
        self.rev = json.loads((SAMPLES_DIR / "amendment_revisions_pack.json").read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.store.close()
        self.tmp_dir.cleanup()

    def _turn_from_receipt(self, receipt, question: str, turn_id: int) -> DialogueTurn:
        top = receipt.citations[0] if receipt.citations else {}
        return DialogueTurn(
            turn_id=turn_id,
            question=question,
            answer_summary=receipt.answer_text,
            cited_clause_no=str(top.get("clause_no", "")),
            cited_edition_id=str(top.get("edition_id", "")),
        )

    def _apply_revision_pack_mutations(self, *, acl_suites=("A-1801",)) -> None:
        cfg = self.rev["expiry_mutation"]
        self.broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id=cfg["edition_id"],
                expected_version=int(cfg["expected_version"]),
                reason=cfg["reason"],
                superseded_by=cfg["superseded_by"],
                expired_at=cfg["expired_at"],
            )
        )
        self.store.upsert_amendment_edition(self.rev["replacement_edition"])
        acl = self.rev["acl_revocation_mutation"]
        self.broker.update_tenant_acl(
            AclUpdateRequest(
                tenant_id=acl["tenant_id"],
                expected_version=int(acl["expected_version"]),
                allowed_buildings=tuple(acl["allowed_buildings"]),
                allowed_suites=tuple(acl_suites),
                allowed_lease_ids=tuple(acl["allowed_lease_ids"]),
                reason=acl["reason"],
            )
        )

    def test_trap55_unique_chain_auto_redirect_strips_withdrawn_suite(self) -> None:
        """唯一替代链 + 主题延续：旧版号/旧单元从改写中消失，答案落到 R2 现行条款。"""
        q1 = "我们A-1802单元如果提前退租，2026年新版本里通知期和违约金怎么规定？"
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-CHAIN",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question=q1,
            )
        )
        self.assertFalse(r1.refused)
        self.assertEqual(r1.citations[0]["edition_id"], "ED-A-AMD-2026")
        self.assertEqual(r1.anchor_decision["action"], "keep")

        self._apply_revision_pack_mutations()
        history = (self._turn_from_receipt(r1, q1, 1),)

        r2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-CHAIN",
                turn_id=2,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-05-01T00:00:00Z",
                question=Q_DEPOSIT_FOLLOWUP,
                history=history,
            )
        )

        # The follow-up is answered from the unique replacement edition, not refused.
        self.assertFalse(r2.refused, msg=f"unexpected refusal: {r2.refusal_code} {r2.refusal_reason}")
        self.assertEqual(r2.refusal_code, "")
        self.assertEqual(r2.citations[0]["edition_id"], "ED-A-AMD-2026-R2")
        self.assertIn("１２０日", r2.answer_text)
        self.assertIn("２０％", r2.answer_text)
        self.assertIn("１．５个月", r2.answer_text)

        decision = r2.anchor_decision
        self.assertEqual(decision["action"], "auto_redirect")
        self.assertEqual(decision["reason_code"], "unique_chain_topic_preserved")
        self.assertTrue(decision["chain_unique"])
        self.assertTrue(decision["topic_preserved"])
        self.assertEqual(decision["chain"], ["ED-A-AMD-2026", "ED-A-AMD-2026-R2"])
        self.assertEqual(decision["resolved_edition_id"], "ED-A-AMD-2026-R2")
        self.assertEqual(decision["stripped_suites"], ["A-1802"])
        self.assertEqual(r2.anchor_action, "auto_redirect")
        self.assertEqual(r2.redirected_edition_id, "ED-A-AMD-2026-R2")
        self.assertFalse(r2.anchor_reask_required)

        # The rewrite carries neither the dead edition id (as a whole token) nor the withdrawn suite.
        self.assertIn("ED-A-AMD-2026-R2", r2.rewritten_query)
        self.assertIsNone(
            re.search(r"(?<![A-Za-z0-9-])ED-A-AMD-2026(?![A-Za-z0-9-])", r2.rewritten_query)
        )
        self.assertNotIn("A-1802", r2.rewritten_query)

        # Receipt is tamper-evident and the persisted conclusion matches the returned one.
        self.assertTrue(self.broker.verify_receipt_integrity(r2.trace_id))
        stored = self.broker.get_receipt(r2.trace_id)
        self.assertEqual(stored["anchor_decision"]["action"], "auto_redirect")
        session_latest = self.store.get_latest_receipt_for_session("SES-TRAP55-CHAIN", "TENANT-AURORA")
        self.assertEqual(session_latest["trace_id"], r2.trace_id)

    def test_trap55_explicit_withdrawn_suite_is_permission_refused_first(self) -> None:
        """当前问题显式点名已退租单元：权限先判越权，不得被自动改锚放行。"""
        q1 = "我们A-1802单元提前退租的通知期怎么算？"
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-PERM",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question=q1,
            )
        )
        self._apply_revision_pack_mutations()
        history = (self._turn_from_receipt(r1, q1, 1),)

        r2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-PERM",
                turn_id=2,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-05-01T00:00:00Z",
                question="A-1802单元现在的通知期是多少？",
                history=history,
            )
        )
        self.assertTrue(r2.refused)
        self.assertEqual(r2.refusal_code, "REFUSE_INSUFFICIENT_EVIDENCE")
        self.assertTrue(any("unauthorized_suite_ref:A-1802" in v for v in r2.anchor_decision["permission_violations"]))
        # Explicit current-turn reference is preserved for the permission gate.
        self.assertIn("A-1802", r2.rewritten_query)
        self.assertTrue(self.broker.verify_receipt_integrity(r2.trace_id))

    def test_trap55_remaining_unit_still_answers_shared_clauses(self) -> None:
        """A-1802 退租核减后，留租单元 A-1801 仍可答得出租约共有条款。"""
        self._apply_revision_pack_mutations()
        r = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-COMMON",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-05-01T00:00:00Z",
                question="A-1801单元的物业管理费和免租期是怎么约定的？",
            )
        )
        self.assertFalse(r.refused, msg=f"common clause must remain answerable: {r.refusal_code}")
        self.assertTrue(any(c["edition_id"] == "ED-A-BASE-V1" for c in r.citations))
        self.assertIn("３２．００", r.answer_text)
        self.assertTrue(all(c["offset_verified"] for c in r.citations))

    def test_trap55_non_unique_replacement_chain_triggers_reask_reset(self) -> None:
        """替代链分叉出两个在效后继：链条不唯一 -> 拒绝猜测改锚，退回起点并要求重问。"""
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-BRANCH",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question=Q_BREAK_2026,
            )
        )
        history = (self._turn_from_receipt(r1, Q_BREAK_2026, 1),)
        self.broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026", expected_version=1, reason="branch",
                superseded_by="ED-A-AMD-2026-R2", expired_at="2026-04-01T00:00:00Z",
            )
        )
        self.store.upsert_amendment_edition(self.rev["replacement_edition"])
        branch = dict(self.rev["replacement_edition"])
        branch["edition_id"] = "ED-A-AMD-2026-R3-BRANCH"
        branch["supersedes_id"] = "ED-A-AMD-2026"
        self.store.upsert_amendment_edition(branch)

        r2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-BRANCH",
                turn_id=2,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-05-01T00:00:00Z",
                question=Q_DEPOSIT_FOLLOWUP,
                history=history,
            )
        )
        self.assertTrue(r2.refused)
        self.assertEqual(r2.refusal_code, "REFUSE_STALE_ANCHOR_REASK")
        self.assertEqual(r2.anchor_decision["action"], "reask")
        self.assertEqual(r2.anchor_decision["reason_code"], "replacement_chain_not_unique")
        self.assertFalse(r2.anchor_decision["chain_unique"])
        self.assertTrue(r2.anchor_reask_required)
        # 追问退回起点：改写只剩当前问题，不携带任何继承锚点/旧版号。
        self.assertNotIn("[锚定", r2.rewritten_query)
        self.assertNotIn("ED-A-AMD-2026", r2.rewritten_query)
        self.assertEqual(r2.citations, ())
        self.assertTrue(self.broker.verify_receipt_integrity(r2.trace_id))

    def test_trap55_unique_chain_but_topic_drift_triggers_reask(self) -> None:
        """唯一替代版只覆盖空调加时主题、不再属原提前解约条款族 -> 主题漂移，重问更稳。"""
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-DRIFT",
                turn_id=1,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question=Q_BREAK_2026,
            )
        )
        history = (self._turn_from_receipt(r1, Q_BREAK_2026, 1),)
        drift_edition = {
            "edition_id": "ED-A-AMD-2026-DRIFT",
            "lease_id": "LEASE-A-2024-01",
            "edition_type": "amendment",
            "effective_start": "2026-04-01T00:00:00Z",
            "effective_end": "2027-01-01T00:00:00Z",
            "status": "active",
            "version": 1,
            "supersedes_id": "ED-A-AMD-2026",
            "raw_text": (
                "补充条款 9.1 / Clause 9.1 空调加时费计费修订\n"
                "自２０２６年４月１日起，工作日晚间空调加时费调整为每小时￥４２０．００元，"
                "月度封顶￥１２，０００．００元，与提前解约条款无关。"
            ),
        }
        self.broker.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026", expected_version=1, reason="topic_drift",
                superseded_by="ED-A-AMD-2026-DRIFT", expired_at="2026-04-01T00:00:00Z",
            )
        )
        self.store.upsert_amendment_edition(drift_edition)

        r2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-DRIFT",
                turn_id=2,
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-05-01T00:00:00Z",
                question=Q_DEPOSIT_FOLLOWUP,
                history=history,
            )
        )
        self.assertTrue(r2.refused)
        self.assertEqual(r2.refusal_code, "REFUSE_STALE_ANCHOR_REASK")
        self.assertEqual(r2.anchor_decision["reason_code"], "topic_drift_to_unrelated_clause")
        self.assertFalse(r2.anchor_decision["topic_preserved"])
        self.assertFalse(r2.anchor_decision["clause_family_match"])
        self.assertNotIn("[锚定", r2.rewritten_query)

    def test_trap55_later_followups_reuse_same_redirect_conclusion(self) -> None:
        """回执落库的改锚结论被后续追问沿用：第三轮仍裁决到 R2 并答出１２０日。"""
        q1 = "我们A-1802单元提前退租，2026年新版本里通知期和违约金怎么规定？"
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-CONSIST", turn_id=1, tenant_id="TENANT-AURORA",
                building_id="TOWER-A", as_of="2026-02-01T00:00:00Z", question=q1,
            )
        )
        self._apply_revision_pack_mutations()
        h1 = self._turn_from_receipt(r1, q1, 1)
        q2 = Q_DEPOSIT_FOLLOWUP
        r2 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-CONSIST", turn_id=2, tenant_id="TENANT-AURORA",
                building_id="TOWER-A", as_of="2026-05-01T00:00:00Z", question=q2, history=(h1,),
            )
        )
        self.assertEqual(r2.anchor_decision["action"], "auto_redirect")
        h2 = self._turn_from_receipt(r2, q2, 2)

        r3 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-CONSIST", turn_id=3, tenant_id="TENANT-AURORA",
                building_id="TOWER-A", as_of="2026-05-01T00:00:00Z",
                question="那现在的书面通知期是多少天？",
                history=(h1, h2),
            )
        )
        self.assertFalse(r3.refused, msg=r3.refusal_reason)
        self.assertEqual(r3.anchor_decision["resolved_edition_id"], "ED-A-AMD-2026-R2")
        self.assertIn("ED-A-AMD-2026-R2", [c["edition_id"] for c in r3.citations])
        self.assertIn("１２０日", r3.answer_text)
        for rec in (r1, r2, r3):
            self.assertTrue(self.broker.verify_receipt_integrity(rec.trace_id))

    def test_trap55_http_api_history_dicts_returns_lineage_conclusion(self) -> None:
        """HTTP /api/ask 走 dict history 时同样返回裁决结论与别名字段。"""
        q1 = "我们A-1802单元提前退租，2026年新版本里通知期怎么规定？"
        r1 = self.broker.ask(
            CounselQueryRequest(
                session_id="SES-TRAP55-HTTP", turn_id=1, tenant_id="TENANT-AURORA",
                building_id="TOWER-A", as_of="2026-02-01T00:00:00Z", question=q1,
            )
        )
        self._apply_revision_pack_mutations()
        history_payload = [
            {
                "turn_id": 1,
                "question": q1,
                "answer_summary": r1.answer_text,
                "cited_clause_no": r1.citations[0]["clause_no"],
                "cited_edition_id": r1.citations[0]["edition_id"],
            }
        ]
        status, body = dispatch_request(
            self.broker,
            "POST",
            "/api/ask",
            body={
                "session_id": "SES-TRAP55-HTTP",
                "tenant_id": "TENANT-AURORA",
                "building_id": "TOWER-A",
                "as_of": "2026-05-01T00:00:00Z",
                "question": Q_DEPOSIT_FOLLOWUP,
                "history": history_payload,
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(body["refused"], msg=body.get("refusal_reason", ""))
        self.assertEqual(body["anchor_decision"]["action"], "auto_redirect")
        self.assertEqual(body["redirected_edition_id"], "ED-A-AMD-2026-R2")
        self.assertNotIn("A-1802", body["rewritten_query"])

        st_get, body_get = dispatch_request(self.broker, "GET", f"/api/ledger/{body['trace_id']}")
        self.assertEqual(st_get, 200)
        self.assertTrue(body_get["integrity_verified"])


class TestLineageAdjudicatorPrimitives(unittest.TestCase):
    def test_clause_family_keys_strip_letter_suffix(self) -> None:
        self.assertEqual(clause_family_keys("补充条款 3.1 / Clause 7.3(b)"), {"7.3"})
        self.assertEqual(clause_family_keys("补充条款 3.2 / Clause 7.3(c)"), {"7.3"})
        self.assertEqual(clause_family_keys("Clause 9.1"), {"9.1"})

    def test_adjudicator_keeps_live_anchor_without_store_mutation(self) -> None:
        store = LeaseStore(":memory:")
        store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        broker = CounselLedgerService(store, load_policy_config())
        try:
            state = DialogueState(
                session_id="S",
                active_edition_ref="ED-A-AMD-2026",
                active_clause_ref="补充条款 3.1 / Clause 7.3(b)",
                active_year_ref="2026",
                active_topics=("termination", "deposit"),
                active_suite_ref="A-1802",
            )
            decision = AnchorLineageAdjudicator().adjudicate(
                session_id="S",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                as_of="2026-02-01T00:00:00Z",
                question="它还要求没收全部保证金吗？",
                state=state,
                history_turns=(DialogueTurn(turn_id=1, question="2026年新版本解约条款",
                                            cited_edition_id="ED-A-AMD-2026",
                                            cited_clause_no="补充条款 3.1 / Clause 7.3(b)"),),
                editions=store.list_all_editions(),
                tombstones=store.list_tombstones(),
                grant=broker.isolator.get_grant("TENANT-AURORA"),
                chunks=[],
            )
            self.assertEqual(decision.action, "keep")
            self.assertEqual(decision.resolved_edition_id, "ED-A-AMD-2026")
            # Baseline ACL still grants A-1802, so nothing is stripped.
            self.assertEqual(decision.stripped_suites, ())
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
