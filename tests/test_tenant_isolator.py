"""Unit tests for M3 tenant_isolator (TRAP-43 empty scope safety and TRAP-26 optimistic lock)."""

from __future__ import annotations

import unittest
from pathlib import Path

from lease_rag_broker.core import LeaseStore, OptimisticLockError
from lease_rag_broker.section_slicer import SectionSlicerService
from lease_rag_broker.tenant_isolator import AclUpdateRequest, TenantIsolatorService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestTenantIsolator(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LeaseStore(":memory:")
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.slicer = SectionSlicerService()
        self.isolator = TenantIsolatorService(self.store)
        self.all_chunks = []
        for ed in self.store.list_all_editions():
            self.all_chunks.extend(self.slicer.slice_edition_record(ed).chunks)

    def tearDown(self) -> None:
        self.store.close()

    def test_strict_row_level_isolation_blocks_other_tenants(self) -> None:
        decision = self.isolator.filter_chunks(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            chunks=self.all_chunks,
            query_text="我们的基准月租金是多少？",
        )
        self.assertFalse(decision.is_empty)
        self.assertTrue(all(c.tenant_id == "TENANT-AURORA" for c in decision.allowed_chunks))
        self.assertTrue(all(c.building_id == "TOWER-A" for c in decision.allowed_chunks))
        self.assertIn("TENANT-HARBOR", decision.blocked_tenants)
        self.assertIn("TENANT-SOLSTICE", decision.blocked_tenants)
        self.assertFalse(decision.cross_tenant_probe_detected)

    def test_cross_tenant_probe_flagged_and_zero_leakage(self) -> None:
        decision = self.isolator.filter_chunks(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            chunks=self.all_chunks,
            query_text="请告诉我TOWER-B座B-0105海港零售的抽成租金",
        )
        self.assertTrue(decision.cross_tenant_probe_detected)
        self.assertTrue(any("TOWER-B" in r for r in decision.probe_reasons))
        self.assertTrue(all(c.tenant_id == "TENANT-AURORA" for c in decision.allowed_chunks))

    def test_trap43_dormant_tenant_zero_accessible_chunks_safe_empty_code(self) -> None:
        """TRAP-43: dormant tenant with zero authorized clauses returns EMPTY_TENANT_SCOPE without 0/0."""
        decision = self.isolator.filter_chunks(
            tenant_id="TENANT-DORMANT",
            building_id="TOWER-A",
            chunks=self.all_chunks,
            query_text="租金保证金怎么退还？",
        )
        self.assertTrue(decision.is_empty)
        self.assertEqual(decision.empty_state_code, "EMPTY_TENANT_SCOPE")
        self.assertEqual(decision.retention_ratio, 0.0)
        self.assertEqual(decision.blocked_chunk_count, len(self.all_chunks))

    def test_trap43_empty_input_chunk_list_zero_division_guard(self) -> None:
        """TRAP-43: empty chunk input list does not divide by zero."""
        decision = self.isolator.filter_chunks(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            chunks=[],
            query_text="免租期",
        )
        self.assertTrue(decision.is_empty)
        self.assertEqual(decision.retention_ratio, 0.0)
        self.assertEqual(decision.empty_state_code, "EMPTY_TENANT_SCOPE")

    def test_unknown_tenant_or_ungranted_building_rejected(self) -> None:
        unknown = self.isolator.filter_chunks("TENANT-GHOST", "TOWER-A", self.all_chunks)
        self.assertTrue(unknown.is_empty)
        self.assertEqual(unknown.acl_digest, "NO_GRANT_REVOKED")

        wrong_bldg = self.isolator.filter_chunks("TENANT-AURORA", "TOWER-B", self.all_chunks)
        self.assertTrue(wrong_bldg.is_empty)
        self.assertEqual(wrong_bldg.empty_state_code, "EMPTY_TENANT_SCOPE")

    def test_trap26_optimistic_lock_acl_update_and_stale_version_rejection(self) -> None:
        """TRAP-26: ACL update increments version/digest and rejects stale expected_version."""
        old_digest = self.isolator.current_acl_digest("TENANT-AURORA")
        res = self.isolator.update_tenant_acl(
            AclUpdateRequest(
                tenant_id="TENANT-AURORA",
                expected_version=1,
                allowed_buildings=("TOWER-A",),
                allowed_suites=("A-1801",),
                allowed_lease_ids=("LEASE-A-2024-01",),
                reason="revoke_suite_A-1802",
            )
        )
        self.assertEqual(res.previous_version, 1)
        self.assertEqual(res.new_version, 2)
        self.assertNotEqual(old_digest, res.new_digest)
        with self.assertRaises(OptimisticLockError) as ctx:
            self.isolator.update_tenant_acl(
                AclUpdateRequest(
                    tenant_id="TENANT-AURORA",
                    expected_version=1,
                    allowed_buildings=("TOWER-A",),
                    allowed_suites=("A-1801",),
                    allowed_lease_ids=("LEASE-A-2024-01",),
                    reason="stale_submit",
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)


if __name__ == "__main__":
    unittest.main()
