"""Service facade for cache-aware, scale-invariant hybrid clause retrieval and reranking."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.core import LeaseStore
from lease_rag_broker.cross_reranker.contracts import (
    RankedClauseHit,
    RerankMetrics,
    RerankRequest,
    RerankResult,
)
from lease_rag_broker.cross_reranker.hybrid_fusion import (
    build_semantic_sparse_vector,
    compute_bm25_scores,
    fuse_heterogeneous_channels,
    sparse_cosine_similarity,
    tokenize_legal_text,
)


class CrossRerankerService:
    """Combines BM25 lexical and legal semantic sparse channels with SQLite digest caching."""

    def __init__(self, store: LeaseStore | None = None, policy: dict[str, Any] | None = None) -> None:
        self.store = store
        cfg = (policy or {}).get("cross_reranker", {})
        self.bm25_k1 = float(cfg.get("bm25_k1", 1.4))
        self.bm25_b = float(cfg.get("bm25_b", 0.72))
        self.rrf_k = int(cfg.get("rrf_k", 32))
        self.rrf_weight = float(cfg.get("rrf_weight", 0.6))
        self.quantile_weight = float(cfg.get("quantile_weight", 0.4))
        self.lexical_weight = float(cfg.get("lexical_channel_weight", 0.55))
        self.semantic_weight = float(cfg.get("semantic_channel_weight", 0.45))
        self.default_top_k = int(cfg.get("top_k", 5))
        self.min_channel_hit_score = float(cfg.get("min_channel_hit_score", 0.05))

    def rerank(self, request: RerankRequest) -> RerankResult:
        cache_status = "bypassed"
        if self.store is not None and request.cache_bundle is not None:
            status, cached = self.store.lookup_cache(
                request.cache_bundle.query_slot_key,
                request.cache_bundle.cache_digest_key,
            )
            if status == "hit" and cached is not None:
                hits = tuple(RankedClauseHit.from_dict(item) for item in cached.get("hits", []))
                m = cached.get("metrics", {})
                metrics = RerankMetrics(
                    corpus_size=int(m.get("corpus_size", 0)),
                    matched_candidate_count=int(m.get("matched_candidate_count", 0)),
                    hit_ratio=float(m.get("hit_ratio", 0.0)),
                    mean_fused_score=float(m.get("mean_fused_score", 0.0)),
                    top_bm25_score=float(m.get("top_bm25_score", 0.0)),
                    top_semantic_score=float(m.get("top_semantic_score", 0.0)),
                )
                return RerankResult(
                    hits=hits,
                    metrics=metrics,
                    cache_status="hit",
                    empty_state_code=str(cached.get("empty_state_code", "")),
                )
            cache_status = "stale_rejected_recomputed" if status == "stale_rejected" else "miss_computed"

        chunks = request.candidate_chunks
        corpus_size = len(chunks)
        if corpus_size == 0:
            empty_metrics = RerankMetrics(0, 0, 0.0, 0.0, 0.0, 0.0)
            result = RerankResult(
                hits=(),
                metrics=empty_metrics,
                cache_status=cache_status,
                empty_state_code="EMPTY_CORPUS",
            )
            self._save_cache(request, result)
            return result

        query_tokens = tokenize_legal_text(request.query_text)
        doc_tokens = [
            tokenize_legal_text(f"{c.clause_no} {c.heading} {c.normalized_text} {c.edition_id}")
            for c in chunks
        ]
        raw_bm25 = compute_bm25_scores(query_tokens, doc_tokens, k1=self.bm25_k1, b=self.bm25_b)

        query_vec = build_semantic_sparse_vector(request.query_text, request.inferred_topics)
        raw_sem = [
            sparse_cosine_similarity(
                query_vec,
                build_semantic_sparse_vector(
                    f"{c.clause_no} {c.heading} {c.normalized_text}",
                    c.topic_tags,
                ),
            )
            for c in chunks
        ]

        # Apply optional scale multipliers (used in invariance checks; must not alter ranking)
        bm25_scale = max(1e-9, float(request.bm25_scale))
        sem_scale = max(1e-9, float(request.semantic_scale))
        scaled_bm25 = [s * bm25_scale for s in raw_bm25]
        scaled_sem = [s * sem_scale for s in raw_sem]

        # Zero-out negligible noise before scale-invariant fusion (evaluated on unscaled semantic/bm25)
        filtered_bm25 = [scaled_bm25[i] if raw_bm25[i] >= self.min_channel_hit_score else 0.0 for i in range(corpus_size)]
        filtered_sem = [scaled_sem[i] if raw_sem[i] >= self.min_channel_hit_score else 0.0 for i in range(corpus_size)]

        fused_rows = fuse_heterogeneous_channels(
            lexical_scores=filtered_bm25,
            semantic_scores=filtered_sem,
            chunks=chunks,
            rrf_k=self.rrf_k,
            rrf_weight=self.rrf_weight,
            quantile_weight=self.quantile_weight,
            lexical_weight=self.lexical_weight,
            semantic_weight=self.semantic_weight,
        )

        ranked_indices = [
            idx for idx in range(corpus_size) if fused_rows[idx]["fused"] > 0.0
        ]
        ranked_indices.sort(
            key=lambda i: (
                -round(fused_rows[i]["fused"], 10),
                -round(fused_rows[i]["rrf"], 10),
                chunks[i].chunk_id,
            )
        )

        top_k = max(1, request.top_k or self.default_top_k)
        selected = ranked_indices[:top_k]
        hits: list[RankedClauseHit] = []
        for rank_pos, idx in enumerate(selected, start=1):
            c = chunks[idx]
            row = fused_rows[idx]
            hits.append(
                RankedClauseHit(
                    rank=rank_pos,
                    chunk_id=c.chunk_id,
                    lease_id=c.lease_id,
                    edition_id=c.edition_id,
                    edition_type=c.edition_type,
                    clause_no=c.clause_no,
                    heading=c.heading,
                    char_start=c.char_start,
                    char_end=c.char_end,
                    raw_excerpt=c.raw_excerpt,
                    bm25_score=round(filtered_bm25[idx], 6),
                    semantic_score=round(filtered_sem[idx], 6),
                    rrf_score=round(row["rrf"], 6),
                    quantile_score=round(row["quantile"], 6),
                    fused_score=round(row["fused"], 6),
                    raw_support_logit=round(row["raw_logit"], 6),
                )
            )

        matched_count = len(ranked_indices)
        mean_fused = (
            sum(h.fused_score for h in hits) / float(len(hits)) if hits else 0.0
        )
        metrics = RerankMetrics(
            corpus_size=corpus_size,
            matched_candidate_count=matched_count,
            hit_ratio=round(matched_count / float(corpus_size), 4) if corpus_size > 0 else 0.0,
            mean_fused_score=round(mean_fused, 6),
            top_bm25_score=round(hits[0].bm25_score, 6) if hits else 0.0,
            top_semantic_score=round(hits[0].semantic_score, 6) if hits else 0.0,
        )
        empty_code = "NO_RETRIEVAL_HIT" if not hits else ""
        result = RerankResult(
            hits=tuple(hits),
            metrics=metrics,
            cache_status=cache_status,
            empty_state_code=empty_code,
        )
        self._save_cache(request, result)
        return result

    def _save_cache(self, request: RerankRequest, result: RerankResult) -> None:
        if self.store is None or request.cache_bundle is None:
            return
        bundle = request.cache_bundle
        self.store.write_cache(
            query_slot_key=bundle.query_slot_key,
            cache_digest_key=bundle.cache_digest_key,
            tenant_id=request.tenant_id,
            building_id=request.building_id,
            acl_digest=bundle.acl_digest,
            amendment_digest=bundle.amendment_digest,
            config_digest=bundle.config_digest,
            payload={
                "hits": [h.to_dict() for h in result.hits],
                "metrics": result.metrics.to_dict(),
                "empty_state_code": result.empty_state_code,
            },
        )
