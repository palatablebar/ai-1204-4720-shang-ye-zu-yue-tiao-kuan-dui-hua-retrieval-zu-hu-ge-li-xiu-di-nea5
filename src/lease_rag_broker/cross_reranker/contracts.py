"""Public contracts for scale-invariant hybrid lexical/semantic clause reranking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from lease_rag_broker.amendment_expiry.contracts import CacheDigestBundle
from lease_rag_broker.section_slicer.contracts import ClauseChunk


@dataclass(frozen=True)
class RankedClauseHit:
    """Single ranked clause candidate with decomposed lexical, semantic, and fused scores."""

    rank: int
    chunk_id: str
    lease_id: str
    edition_id: str
    edition_type: str
    clause_no: str
    heading: str
    char_start: int
    char_end: int
    raw_excerpt: str
    bm25_score: float
    semantic_score: float
    rrf_score: float
    quantile_score: float
    fused_score: float
    raw_support_logit: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RankedClauseHit:
        return cls(
            rank=int(payload["rank"]),
            chunk_id=str(payload["chunk_id"]),
            lease_id=str(payload["lease_id"]),
            edition_id=str(payload["edition_id"]),
            edition_type=str(payload["edition_type"]),
            clause_no=str(payload["clause_no"]),
            heading=str(payload["heading"]),
            char_start=int(payload["char_start"]),
            char_end=int(payload["char_end"]),
            raw_excerpt=str(payload["raw_excerpt"]),
            bm25_score=float(payload["bm25_score"]),
            semantic_score=float(payload["semantic_score"]),
            rrf_score=float(payload["rrf_score"]),
            quantile_score=float(payload["quantile_score"]),
            fused_score=float(payload["fused_score"]),
            raw_support_logit=float(payload["raw_support_logit"]),
        )


@dataclass(frozen=True)
class RerankMetrics:
    """Zero-division-safe retrieval telemetry."""

    corpus_size: int
    matched_candidate_count: int
    hit_ratio: float
    mean_fused_score: float
    top_bm25_score: float
    top_semantic_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RerankRequest:
    """Input payload for hybrid reranking over isolated active clause chunks."""

    tenant_id: str
    building_id: str
    query_text: str
    inferred_topics: tuple[str, ...]
    candidate_chunks: tuple[ClauseChunk, ...]
    cache_bundle: CacheDigestBundle | None = None
    top_k: int = 5
    bm25_scale: float = 1.0
    semantic_scale: float = 1.0


@dataclass(frozen=True)
class RerankResult:
    """Ranked clauses, cache provenance, and empty-state signaling."""

    hits: tuple[RankedClauseHit, ...]
    metrics: RerankMetrics
    cache_status: str
    empty_state_code: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit_count": len(self.hits),
            "cache_status": self.cache_status,
            "empty_state_code": self.empty_state_code,
            "metrics": self.metrics.to_dict(),
            "hits": [h.to_dict() for h in self.hits],
        }
