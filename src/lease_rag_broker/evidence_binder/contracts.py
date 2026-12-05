"""Public contracts for calibrated legal evidence binding and explicit refusal."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from lease_rag_broker.cross_reranker.contracts import RankedClauseHit


@dataclass(frozen=True)
class CalibrationReport:
    """Temperature scaling fit diagnostics comparing uncalibrated vs calibrated ECE and NLL."""

    temperature: float
    raw_ece: float
    calibrated_ece: float
    raw_nll: float
    calibrated_nll: float
    sample_count: int
    ece_improved: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BoundCitation:
    """Single sentence-level legal citation verified by exact raw character offsets."""

    citation_id: str
    edition_id: str
    lease_id: str
    clause_no: str
    char_start: int
    char_end: int
    exact_quote: str
    offset_verified: bool
    raw_probability: float
    calibrated_probability: float
    query_overlap: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceBindRequest:
    """Inputs for evidence calibration, sentence offset verification, and refusal gating."""

    query_text: str
    rewritten_query: str
    ranked_hits: tuple[RankedClauseHit, ...]
    edition_raw_texts: dict[str, str]
    ood_flagged: bool = False
    ood_reasons: tuple[str, ...] = ()
    isolation_empty_code: str = ""
    window_empty_code: str = ""
    cross_tenant_probe_detected: bool = False
    probe_reasons: tuple[str, ...] = ()
    anchor_reask: bool = False
    anchor_reask_reason: str = ""
    preferred_edition_id: str = ""
    preferred_clause_no: str = ""


@dataclass(frozen=True)
class EvidenceBindResult:
    """Final verified answer or explicit refusal with calibrated support confidence."""

    refused: bool
    refusal_code: str
    refusal_reason: str
    answer_text: str
    temperature_used: float
    top_raw_probability: float
    top_calibrated_probability: float
    verified_citation_count: int
    citations: tuple[BoundCitation, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "refused": self.refused,
            "refusal_code": self.refusal_code,
            "refusal_reason": self.refusal_reason,
            "answer_text": self.answer_text,
            "temperature_used": round(self.temperature_used, 4),
            "top_raw_probability": round(self.top_raw_probability, 4),
            "top_calibrated_probability": round(self.top_calibrated_probability, 4),
            "verified_citation_count": self.verified_citation_count,
            "citations": [c.to_dict() for c in self.citations],
        }
