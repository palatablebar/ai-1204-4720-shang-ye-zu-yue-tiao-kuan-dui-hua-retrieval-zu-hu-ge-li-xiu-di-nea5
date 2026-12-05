"""Unit tests for M1 section_slicer (including TRAP-45 exact raw offset verification)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from lease_rag_broker.section_slicer import SectionSlicerService, SliceRequest

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestSectionSlicer(unittest.TestCase):
    def setUp(self) -> None:
        self.slicer = SectionSlicerService()

    def test_trap45_fullwidth_currency_and_bilingual_clause_offsets(self) -> None:
        """TRAP-45: fullwidth symbols/digits and mixed CN/EN headings preserve exact raw offsets."""
        raw = (
            "第一条 租赁标的\n"
            "TOWER-A座A-1801单元，计租面积１，２５０．００平方米。\n\n"
            "第 3.2 条 / Clause 3.2(a) 基准月租金与递增\n"
            "首年月租金￥１２８，５００．００元，物业费￥３２．００元／㎡，次年起每年上调５％。\n\n"
            "Article II / Clause 2.4 外币折算条款\n"
            "月基准租金为＄２８，４００．００美元等值人民币。"
        )
        res = self.slicer.slice_edition(
            SliceRequest(
                lease_id="LEASE-TEST-01",
                edition_id="ED-TEST-V1",
                edition_type="master_lease",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                suite_no="A-1801",
                raw_text=raw,
            )
        )
        self.assertEqual(len(res.chunks), 3)
        self.assertTrue(res.all_offsets_verified)
        self.assertGreater(res.fullwidth_char_count, 20)
        for chunk in res.chunks:
            self.assertEqual(raw[chunk.char_start : chunk.char_end], chunk.raw_excerpt)
            for mention in chunk.currency_mentions:
                self.assertEqual(raw[mention.char_start : mention.char_end], mention.raw_token)
        # Verify normalized amounts parsed cleanly while raw_excerpt stays unmodified
        amounts = [m.normalized_amount for c in res.chunks for m in c.currency_mentions]
        self.assertIn(128500.0, amounts)
        self.assertIn(28400.0, amounts)
        self.assertIn("￥１２８，５００．００", res.chunks[1].raw_excerpt)
        self.assertIn("¥128,500.00", res.chunks[1].normalized_text)

    def test_long_clause_subpartition_preserves_exact_source_slice(self) -> None:
        body = "。".join(f"第{i}项附加物业维修与消防巡检费用按实际发生额分摊至承租人账户" for i in range(1, 14)) + "。"
        raw = f"补充条款 4.1 / Clause 4.1(c) 附加维保分摊\n{body}"
        res = self.slicer.slice_edition(
            SliceRequest(
                lease_id="LEASE-LONG",
                edition_id="ED-LONG-1",
                edition_type="amendment",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                suite_no="A-1801",
                raw_text=raw,
                max_chunk_chars=120,
                min_chunk_chars=30,
            )
        )
        self.assertGreater(len(res.chunks), 2)
        self.assertTrue(res.all_offsets_verified)
        for chunk in res.chunks:
            self.assertEqual(raw[chunk.char_start : chunk.char_end], chunk.raw_excerpt)
            self.assertLessEqual(len(chunk.raw_excerpt), 120)

    def test_preamble_and_supplemental_headings_parsed(self) -> None:
        raw = (
            "本补充协议由甲方与极光智算科技有限公司于2025年签署。\n\n"
            "补充条款 1.1 / Clause 3.2(b) 阶梯减免\n"
            "月租金暂按￥１２１，０００．００元执行。"
        )
        res = self.slicer.slice_edition(
            SliceRequest(
                lease_id="LEASE-A-2024-01",
                edition_id="ED-PRE-1",
                edition_type="amendment",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                suite_no="A-1801",
                raw_text=raw,
            )
        )
        self.assertEqual(len(res.chunks), 2)
        self.assertEqual(res.chunks[0].clause_no, "PREAMBLE")
        self.assertIn("补充条款 1.1", res.chunks[1].clause_no)
        self.assertEqual(raw[res.chunks[0].char_start : res.chunks[0].char_end], res.chunks[0].raw_excerpt)

    def test_empty_and_whitespace_text_safe_return(self) -> None:
        res = self.slicer.slice_edition(
            SliceRequest(
                lease_id="LEASE-EMPTY",
                edition_id="ED-EMPTY",
                edition_type="amendment",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                suite_no="A-1801",
                raw_text="   \n\t  ",
            )
        )
        self.assertEqual(len(res.chunks), 0)
        self.assertFalse(res.all_offsets_verified)
        self.assertGreater(len(res.warnings), 0)

    def test_baseline_sample_dataset_all_offsets_round_trip(self) -> None:
        data = json.loads((SAMPLES_DIR / "commercial_leases_baseline.json").read_text(encoding="utf-8"))
        total_chunks = 0
        for lease in data["leases"]:
            for ed in lease["editions"]:
                row = {
                    **ed,
                    "tenant_id": lease["tenant_id"],
                    "building_id": lease["building_id"],
                    "suite_no": lease["suite_no"],
                }
                res = self.slicer.slice_edition_record(row)
                self.assertTrue(res.all_offsets_verified, f"Offset verification failed for {ed['edition_id']}")
                for chunk in res.chunks:
                    self.assertTrue(
                        self.slicer.verify_excerpt_offset(
                            ed["raw_text"], chunk.char_start, chunk.char_end, chunk.raw_excerpt
                        )
                    )
                total_chunks += len(res.chunks)
        self.assertGreaterEqual(total_chunks, 10)

    def test_topic_tags_assigned_accurately(self) -> None:
        raw = "第 7.3 条 提前退租与违约金\n单方提前解约须提前１８０日通知并支付违约金，没收租赁保证金。"
        res = self.slicer.slice_edition(
            SliceRequest(
                lease_id="LEASE-T",
                edition_id="ED-T",
                edition_type="master_lease",
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                suite_no="A-1801",
                raw_text=raw,
            )
        )
        tags = res.chunks[0].topic_tags
        self.assertIn("termination", tags)
        self.assertIn("deposit", tags)


if __name__ == "__main__":
    unittest.main()
