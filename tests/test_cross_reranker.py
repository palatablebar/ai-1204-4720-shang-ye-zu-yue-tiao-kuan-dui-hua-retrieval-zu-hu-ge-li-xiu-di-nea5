"""Unit tests for M5 cross_reranker (TRAP-50 scale invariance, TRAP-43 empty safety, TRAP-54 cache)."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from lease_rag_broker.amendment_expiry import AmendmentExpiryService
from lease_rag_broker.core import LeaseStore
from lease_rag_broker.cross_reranker import CrossRerankerService, RerankRequest
from lease_rag_broker.section_slicer import SectionSlicerService

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "sample_data"


class TestCrossReranker(unittest.TestCase):
    def setUp(self) -> None:
        self.store = LeaseStore(":memory:")
        self.store.load_baseline_dataset(SAMPLES_DIR / "commercial_leases_baseline.json")
        self.slicer = SectionSlicerService()
        self.expiry = AmendmentExpiryService(self.store)
        self.reranker = CrossRerankerService(self.store)
        self.aurora_chunks = []
        for ed in self.store.list_all_editions():
            if ed["tenant_id"] == "TENANT-AURORA":
                self.aurora_chunks.extend(self.slicer.slice_edition_record(ed).chunks)
        self.active_2025 = self.expiry.resolve_active_chunks(
            "TENANT-AURORA", "2025-06-15T00:00:00Z", self.aurora_chunks
        ).active_chunks

    def tearDown(self) -> None:
        self.store.close()

    def test_hybrid_reranking_prioritizes_active_amendment_for_rent_free(self) -> None:
        res = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="2025年补充协议免租装修期延长以及空调加时费月度封顶是多少？",
                inferred_topics=("rent_free", "hvac_cam"),
                candidate_chunks=self.active_2025,
                top_k=4,
            )
        )
        self.assertGreater(len(res.hits), 0)
        self.assertEqual(res.hits[0].edition_id, "ED-A-AMD-2025")
        self.assertIn("１２０日", res.hits[0].raw_excerpt)
        self.assertEqual(res.empty_state_code, "")

    def test_trap50_positive_constant_scaling_invariance(self) -> None:
        """TRAP-50: multiplying BM25 or semantic scores by any c > 0 preserves exact order & fused scores."""
        base = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="基准月租金递增与租赁保证金",
                inferred_topics=("rent", "deposit"),
                candidate_chunks=self.active_2025,
                bm25_scale=1.0,
                semantic_scale=1.0,
            )
        )
        scaled_bm25 = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="基准月租金递增与租赁保证金",
                inferred_topics=("rent", "deposit"),
                candidate_chunks=self.active_2025,
                bm25_scale=500.0,
                semantic_scale=1.0,
            )
        )
        scaled_sem = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="基准月租金递增与租赁保证金",
                inferred_topics=("rent", "deposit"),
                candidate_chunks=self.active_2025,
                bm25_scale=0.01,
                semantic_scale=250.0,
            )
        )
        base_order = [h.chunk_id for h in base.hits]
        self.assertEqual(base_order, [h.chunk_id for h in scaled_bm25.hits])
        self.assertEqual(base_order, [h.chunk_id for h in scaled_sem.hits])
        for h0, h1, h2 in zip(base.hits, scaled_bm25.hits, scaled_sem.hits):
            self.assertAlmostEqual(h0.fused_score, h1.fused_score, places=6)
            self.assertAlmostEqual(h0.fused_score, h2.fused_score, places=6)

    def test_trap50_anti_naive_linear_sum_counterexample(self) -> None:
        """TRAP-50 counterexample: naive linear sum flips winner under 100x channel scaling, RRF/quantile does not."""
        # Doc A: strong BM25 (10.0), weak semantic (0.10); Doc B: weaker BM25 (3.0), strong semantic (0.95)
        bm25_raw = [10.0, 3.0]
        sem_raw = [0.10, 0.95]
        naive_unscaled = [0.5 * b + 0.5 * s for b, s in zip(bm25_raw, sem_raw)]
        naive_sem_x100 = [0.5 * b + 0.5 * (100.0 * s) for b, s in zip(bm25_raw, sem_raw)]
        # Naive sum flips from Doc 0 winning (5.05 vs 1.975) to Doc 1 winning (10.0 vs 49.0)
        self.assertGreater(naive_unscaled[0], naive_unscaled[1])
        self.assertLess(naive_sem_x100[0], naive_sem_x100[1])

        # Meanwhile our service with bm25_scale=1 vs semantic_scale=100 keeps order invariant
        r1 = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="免租期空调加时费",
                inferred_topics=("rent_free",),
                candidate_chunks=self.active_2025,
                bm25_scale=1.0,
                semantic_scale=1.0,
            )
        )
        r2 = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="免租期空调加时费",
                inferred_topics=("rent_free",),
                candidate_chunks=self.active_2025,
                bm25_scale=1.0,
                semantic_scale=100.0,
            )
        )
        self.assertEqual([h.chunk_id for h in r1.hits], [h.chunk_id for h in r2.hits])

    def test_trap43_empty_corpus_returns_explicit_empty_code_no_nan(self) -> None:
        """TRAP-43: empty post-isolation corpus returns EMPTY_CORPUS and finite zero metrics."""
        res = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-DORMANT",
                building_id="TOWER-A",
                query_text="基准月租金",
                inferred_topics=("rent",),
                candidate_chunks=(),
            )
        )
        self.assertEqual(res.hits, ())
        self.assertEqual(res.empty_state_code, "EMPTY_CORPUS")
        self.assertEqual(res.metrics.hit_ratio, 0.0)
        self.assertFalse(math.isnan(res.metrics.mean_fused_score))

    def test_trap43_zero_match_query_returns_no_retrieval_hit(self) -> None:
        """TRAP-43: completely unrelated query against active corpus yields NO_RETRIEVAL_HIT safely."""
        res = self.reranker.rerank(
            RerankRequest(
                tenant_id="TENANT-AURORA",
                building_id="TOWER-A",
                query_text="量子纠缠天文望远镜轨道参数",
                inferred_topics=(),
                candidate_chunks=self.active_2025,
            )
        )
        self.assertEqual(res.hits, ())
        self.assertEqual(res.empty_state_code, "NO_RETRIEVAL_HIT")
        self.assertEqual(res.metrics.matched_candidate_count, 0)

    def test_trap54_cache_hit_and_digest_mismatch_recomputation(self) -> None:
        """TRAP-54: identical digest hits SQLite cache; changed ACL/amendment digest forces stale rejection."""
        bundle_v1 = self.expiry.build_cache_bundle(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of="2025-06-15T00:00:00Z",
            rewritten_query="基准月租金",
            acl_digest="ACL-V1",
            amendment_digest="AMD-V1",
        )
        req1 = RerankRequest(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            query_text="基准月租金",
            inferred_topics=("rent",),
            candidate_chunks=self.active_2025,
            cache_bundle=bundle_v1,
        )
        first = self.reranker.rerank(req1)
        second = self.reranker.rerank(req1)
        self.assertEqual(first.cache_status, "miss_computed")
        self.assertEqual(second.cache_status, "hit")

        bundle_v2 = self.expiry.build_cache_bundle(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            as_of="2025-06-15T00:00:00Z",
            rewritten_query="基准月租金",
            acl_digest="ACL-V2-CHANGED",
            amendment_digest="AMD-V1",
        )
        req2 = RerankRequest(
            tenant_id="TENANT-AURORA",
            building_id="TOWER-A",
            query_text="基准月租金",
            inferred_topics=("rent",),
            candidate_chunks=self.active_2025,
            cache_bundle=bundle_v2,
        )
        third = self.reranker.rerank(req2)
        self.assertEqual(third.cache_status, "stale_rejected_recomputed")


if __name__ == "__main__":
    unittest.main()
