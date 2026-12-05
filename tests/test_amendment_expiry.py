"""Unit tests for M4 amendment_expiry (TRAP-23, TRAP-25, TRAP-26, TRAP-54)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from lease_rag_broker.amendment_expiry import AmendmentExpiryService, ExpiryMutationRequest
from lease_rag_broker.core import LeaseStore, OptimisticLockError
from lease_rag_broker.section_slicer import SectionSlicerService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestAmendmentExpiry(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LeaseStore(":memory:")
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.slicer = SectionSlicerService()
        self.expiry = AmendmentExpiryService(self.store)
        self.aurora_chunks = []
        for ed in self.store.list_all_editions():
            if ed["tenant_id"] == "TENANT-AURORA":
                self.aurora_chunks.extend(self.slicer.slice_edition_record(ed).chunks)

    def tearDown(self) -> None:
        self.store.close()

    def test_trap23_half_open_boundary_switchover_no_overlap_no_gap(self) -> None:
        """TRAP-23: [start, end) boundary partitions 2025 vs 2026 amendments cleanly."""
        before = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2025-12-31T23:59:59Z",
            isolated_chunks=self.aurora_chunks,
        )
        at_switch = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2026-01-01T00:00:00Z",
            isolated_chunks=self.aurora_chunks,
        )
        self.assertIn("ED-A-AMD-2025", before.active_edition_ids)
        self.assertNotIn("ED-A-AMD-2026", before.active_edition_ids)

        self.assertIn("ED-A-AMD-2026", at_switch.active_edition_ids)
        self.assertNotIn("ED-A-AMD-2025", at_switch.active_edition_ids)
        self.assertEqual(len(at_switch.overlap_conflicts), 0)

    def test_trap23_end_boundary_excluded_after_lease_expiration(self) -> None:
        """TRAP-23: exact effective_end timestamp is excluded from [start, end)."""
        after_end = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2027-01-01T00:00:00Z",
            isolated_chunks=self.aurora_chunks,
        )
        self.assertEqual(after_end.active_edition_ids, ())
        self.assertEqual(after_end.empty_state_code, "NO_ACTIVE_AMENDMENT_EDITION")

    def test_trap25_overlapping_amendments_detected_and_flagged(self) -> None:
        """TRAP-25: overlapping active amendments on same lease trigger conflict records and DB flag."""
        rev_pack = json.loads((SAMPLES_DIR / "amendment_revisions_pack.json").read_text(encoding="utf-8"))
        self.store.upsert_amendment_edition(rev_pack["overlapping_amendment_candidate"])
        conflicts = self.expiry.scan_and_flag_overlaps("LEASE-A-2024-01")
        self.assertGreaterEqual(len(conflicts), 2)
        pair_sets = [{c.edition_a, c.edition_b} for c in conflicts]
        self.assertIn({"ED-A-AMD-2025", "ED-A-AMD-2025-CONFLICT"}, pair_sets)
        self.assertIn({"ED-A-AMD-2026", "ED-A-AMD-2025-CONFLICT"}, pair_sets)
        flagged = self.store.get_edition("ED-A-AMD-2025-CONFLICT")
        self.assertEqual(int(flagged["conflict_flag"]), 1)

    def test_trap26_optimistic_lock_amendment_expiry_rejects_stale_version(self) -> None:
        """TRAP-26: expiring amendment requires matching version and rejects stale concurrent commit."""
        res = self.expiry.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026",
                expected_version=1,
                reason="renegotiated_q2",
                superseded_by="ED-A-AMD-2026-R2",
                expired_at="2026-04-01T00:00:00Z",
            )
        )
        self.assertEqual(res.previous_version, 1)
        self.assertEqual(res.new_version, 2)
        self.assertEqual(res.new_status, "superseded")
        tombstones = self.store.list_tombstones("LEASE-A-2024-01")
        self.assertEqual(len(tombstones), 1)
        self.assertEqual(tombstones[0]["edition_id"], "ED-A-AMD-2026")

        with self.assertRaises(OptimisticLockError) as ctx:
            self.expiry.expire_amendment(
                ExpiryMutationRequest(
                    edition_id="ED-A-AMD-2026",
                    expected_version=1,
                    reason="stale_retry",
                )
            )
        self.assertEqual(ctx.exception.actual_version, 2)

    def test_trap54_cache_digest_mutates_and_invalidates_after_expiry(self) -> None:
        """TRAP-54: expiring an amendment alters amendment_digest and invalidates SQLite cache entries."""
        as_of = "2026-05-01T00:00:00Z"
        win_before = self.expiry.resolve_active_chunks("TENANT-AURORA", as_of, self.aurora_chunks)
        bundle_before = self.expiry.build_cache_bundle(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of=as_of,
            rewritten_query="提前解约违约金",
            acl_digest="ACL-DIGEST-V1",
            amendment_digest=win_before.amendment_digest,
        )
        self.store.write_cache(
            query_slot_key=bundle_before.query_slot_key,
            cache_digest_key=bundle_before.cache_digest_key,
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            acl_digest="ACL-DIGEST-V1",
            amendment_digest=win_before.amendment_digest,
            config_digest=bundle_before.config_digest,
            payload={"hits": []},
        )
        self.assertEqual(
            self.store.lookup_cache(bundle_before.query_slot_key, bundle_before.cache_digest_key)[0],
            "hit",
        )

        self.expiry.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026",
                expected_version=1,
                reason="superseded",
            )
        )
        win_after = self.expiry.resolve_active_chunks("TENANT-AURORA", as_of, self.aurora_chunks)
        self.assertNotEqual(win_before.amendment_digest, win_after.amendment_digest)
        bundle_after = self.expiry.build_cache_bundle(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of=as_of,
            rewritten_query="提前解约违约金",
            acl_digest="ACL-DIGEST-V1",
            amendment_digest=win_after.amendment_digest,
        )
        self.assertNotEqual(bundle_before.cache_digest_key, bundle_after.cache_digest_key)
        status, payload = self.store.lookup_cache(bundle_after.query_slot_key, bundle_after.cache_digest_key)
        self.assertEqual(status, "stale_rejected")
        self.assertIsNone(payload)

    def test_expired_edition_excluded_from_active_chunks(self) -> None:
        self.expiry.expire_amendment(
            ExpiryMutationRequest(
                edition_id="ED-A-AMD-2026",
                expected_version=1,
                reason="terminated_early",
            )
        )
        res = self.expiry.resolve_active_chunks(
            tenant_id="TENANT-AURORA",
            as_of="2026-06-01T00:00:00Z",
            isolated_chunks=self.aurora_chunks,
        )
        self.assertNotIn("ED-A-AMD-2026", res.active_edition_ids)
        self.assertIn("ED-A-AMD-2026", res.excluded_edition_ids)
        self.assertTrue(all(c.edition_id != "ED-A-AMD-2026" for c in res.active_chunks))


if __name__ == "__main__":
    unittest.main()
