"""Public contracts for multi-hop legal counsel audit receipts and ledger queries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from lease_rag_broker.dialogue_anchor.contracts import DialogueTurn


@dataclass(frozen=True)
class HopTrace:
    """Single stage telemetry node inside a multi-hop legal retrieval execution trace."""

    hop_index: int
    stage: str
    status: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CounselQueryRequest:
    """End-to-end commercial lease counsel question with tenant context and effective timestamp."""

    session_id: str
    turn_id: int
    tenant_id: str
    building_id: str
    as_of: str
    question: str
    history: tuple[DialogueTurn, ...] = ()
    top_k: int = 5
    bm25_scale: float = 1.0
    semantic_scale: float = 1.0


@dataclass(frozen=True)
class CounselReceipt:
    """Tamper-evident certification receipt linking tenant isolation, amendment expiry, and citations."""

    trace_id: str
    session_id: str
    turn_id: int
    tenant_id: str
    building_id: str
    as_of: str
    original_question: str
    rewritten_query: str
    acl_digest: str
    amendment_digest: str
    cache_status: str
    refused: bool
    refusal_code: str
    refusal_reason: str
    answer_text: str
    top_calibrated_probability: float
    active_edition_ids: tuple[str, ...]
    excluded_edition_ids: tuple[str, ...]
    overlap_conflicts: tuple[dict[str, Any], ...]
    citations: tuple[dict[str, Any], ...]
    hops: tuple[HopTrace, ...]
    receipt_hash: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "tenant_id": self.tenant_id,
            "building_id": self.building_id,
            "as_of": self.as_of,
            "original_question": self.original_question,
            "rewritten_query": self.rewritten_query,
            "acl_digest": self.acl_digest,
            "amendment_digest": self.amendment_digest,
            "cache_status": self.cache_status,
            "refused": self.refused,
            "refusal_code": self.refusal_code,
            "refusal_reason": self.refusal_reason,
            "answer_text": self.answer_text,
            "top_calibrated_probability": round(self.top_calibrated_probability, 4),
            "active_edition_ids": list(self.active_edition_ids),
            "excluded_edition_ids": list(self.excluded_edition_ids),
            "overlap_conflicts": list(self.overlap_conflicts),
            "citations": list(self.citations),
            "hops": [h.to_dict() for h in self.hops],
            "receipt_hash": self.receipt_hash,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class LedgerSummary:
    """Aggregate audit statistics across recorded legal counsel receipts."""

    total_receipts: int
    answered_count: int
    refused_count: int
    cache_hit_count: int
    stale_cache_rejections: int
    refusal_code_counts: dict[str, int]
    tenants_seen: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["tenants_seen"] = list(self.tenants_seen)
        return payload
