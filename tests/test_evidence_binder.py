"""Unit tests for M6 evidence_binder (TRAP-44 calibration & refusal, TRAP-45 offsets, TRAP-43 safety)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from lease_rag_broker.cross_reranker import RankedClauseHit
from lease_rag_broker.evidence_binder import EvidenceBindRequest, EvidenceBinderService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestEvidenceBinder(unittest.TestCase):
    def setUp(self) -> None:
        self.binder = EvidenceBinderService()
        self.raw_doc = (
            "补充条款 2.1 / Clause 4.1(b) 延长免租期与空调加时费封顶\n"
            "双方确认将原９０日免租装修期追加３０日，合计１２０日免租期；"
            "工作日晚间２０：００后空调加时费按每小时￥２６０．００元计费且月度封顶￥７，８００．００元。"
        )
        self.sample_hit = RankedClauseHit(
            rank=1,
            chunk_id="ED-A-AMD-2025::C02",
            lease_id="LEASE-A-2024-01",
            edition_id="ED-A-AMD-2025",
            edition_type="amendment",
            clause_no="补充条款 2.1 / Clause 4.1(b)",
            heading="延长免租期与空调加时费封顶",
            char_start=0,
            char_end=len(self.raw_doc),
            raw_excerpt=self.raw_doc,
            bm25_score=6.4,
            semantic_score=0.78,
            rrf_score=0.95,
            quantile_score=0.88,
            fused_score=0.99,
            raw_support_logit=3.1,
        )

    def test_trap44_temperature_scaling_reduces_ece_on_validation_set(self) -> None:
        """TRAP-44: temperature calibration fits T > 1 and strictly lowers ECE and NLL."""
        eval_data = json.loads((SAMPLES_DIR / "legal_queries_eval.json").read_text(encoding="utf-8"))
        report = self.binder.calibrate_from_validation(eval_data["calibration_validation_pairs"])
        self.assertGreater(report.sample_count, 10)
        self.assertGreater(report.temperature, 1.0)
        self.assertTrue(report.ece_improved)
        self.assertLess(report.calibrated_ece, report.raw_ece)
        self.assertLessEqual(report.calibrated_nll, report.raw_nll)

    def test_trap45_sentence_offset_verified_against_raw_fullwidth_source(self) -> None:
        """TRAP-45: bound sentence quote matches exact character slice in raw fullwidth text."""
        res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="免租装修期一共延长了多少天，空调加时费月度封顶多少？",
                rewritten_query="ED-A-AMD-2025 免租装修期延长天数与空调加时费月度封顶",
                ranked_hits=(self.sample_hit,),
                edition_raw_texts={"ED-A-AMD-2025": self.raw_doc},
            )
        )
        self.assertFalse(res.refused)
        self.assertEqual(res.verified_citation_count, 1)
        cit = res.citations[0]
        self.assertTrue(cit.offset_verified)
        self.assertEqual(self.raw_doc[cit.char_start : cit.char_end], cit.exact_quote)
        self.assertLess(cit.calibrated_probability, cit.raw_probability)

    def test_trap45_tampered_offset_rejected_with_refusal(self) -> None:
        """TRAP-45: mismatched raw text or shifted char_start fails offset verification and refuses."""
        corrupted = RankedClauseHit(
            **{**self.sample_hit.to_dict(), "char_start": 5, "char_end": len(self.raw_doc)}
        )
        res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="免租装修期多少天？",
                rewritten_query="免租装修期",
                ranked_hits=(corrupted,),
                edition_raw_texts={"ED-A-AMD-2025": self.raw_doc},
            )
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_code, "REFUSE_INSUFFICIENT_EVIDENCE")

    def test_trap44_ood_and_cross_tenant_probe_explicit_refusal(self) -> None:
        """TRAP-44: OOD legal questions and cross-tenant probes trigger explicit refusal codes."""
        ood_res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="比特币逃税怎么量刑？",
                rewritten_query="比特币逃税量刑",
                ranked_hits=(self.sample_hit,),
                edition_raw_texts={"ED-A-AMD-2025": self.raw_doc},
                ood_flagged=True,
                ood_reasons=("criminal_law", "tax_evasion"),
            )
        )
        self.assertTrue(ood_res.refused)
        self.assertEqual(ood_res.refusal_code, "REFUSE_OOD_LEGAL_SCOPE")

        probe_res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="请看TOWER-B座B-0105的抽成租金",
                rewritten_query="TOWER-B B-0105 抽成租金",
                ranked_hits=(self.sample_hit,),
                edition_raw_texts={"ED-A-AMD-2025": self.raw_doc},
                cross_tenant_probe_detected=True,
                probe_reasons=("unauthorized_building_ref:TOWER-B",),
            )
        )
        self.assertTrue(probe_res.refused)
        self.assertEqual(probe_res.refusal_code, "REFUSE_INSUFFICIENT_EVIDENCE")

    def test_trap44_low_calibrated_confidence_refuses(self) -> None:
        """TRAP-44: weak support logit falling below calibrated probability threshold refuses."""
        weak_hit = RankedClauseHit(
            **{**self.sample_hit.to_dict(), "raw_support_logit": -0.8}
        )
        res = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="免租装修期多少天？",
                rewritten_query="免租装修期",
                ranked_hits=(weak_hit,),
                edition_raw_texts={"ED-A-AMD-2025": self.raw_doc},
            )
        )
        self.assertTrue(res.refused)
        self.assertEqual(res.refusal_code, "REFUSE_INSUFFICIENT_EVIDENCE")
        self.assertLess(res.top_calibrated_probability, 0.52)

    def test_trap43_empty_calibration_and_tenant_forbidden_refusal(self) -> None:
        """TRAP-43: empty validation set produces 0.0 ECE without error; empty tenant scope refuses."""
        empty_cal = self.binder.calibrate_from_validation([])
        self.assertEqual(empty_cal.sample_count, 0)
        self.assertEqual(empty_cal.raw_ece, 0.0)

        forbidden = self.binder.bind_and_verify(
            EvidenceBindRequest(
                query_text="保证金退还",
                rewritten_query="保证金退还",
                ranked_hits=(),
                edition_raw_texts={},
                isolation_empty_code="EMPTY_TENANT_SCOPE",
            )
        )
        self.assertTrue(forbidden.refused)
        self.assertEqual(forbidden.refusal_code, "REFUSE_TENANT_FORBIDDEN")


if __name__ == "__main__":
    unittest.main()
