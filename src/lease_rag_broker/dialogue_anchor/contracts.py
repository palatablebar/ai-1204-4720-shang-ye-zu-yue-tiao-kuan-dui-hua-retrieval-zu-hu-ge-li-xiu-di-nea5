"""Public contracts for multi-turn legal dialogue anchoring and rewrite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DialogueTurn:
    """Single historical dialogue turn in a legal counsel session."""

    turn_id: int
    question: str
    answer_summary: str = ""
    cited_clause_no: str = ""
    cited_edition_id: str = ""
    topics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["topics"] = list(self.topics)
        return payload


@dataclass(frozen=True)
class DialogueState:
    """Tracked conversational slots carried into the current legal question."""

    session_id: str
    active_edition_ref: str = ""
    active_clause_ref: str = ""
    active_year_ref: str = ""
    active_topics: tuple[str, ...] = ()
    active_suite_ref: str = ""
    turn_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["active_topics"] = list(self.active_topics)
        return payload


@dataclass(frozen=True)
class ResolvedReference:
    """Audit record of a pronoun or ellipsis expanded from prior dialogue context."""

    pronoun: str
    anchor_type: str
    resolved_value: str
    source_turn_id: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnchorResolution:
    """Result of coreference rewriting and domain scope screening."""

    session_id: str
    original_question: str
    rewritten_query: str
    inferred_topics: tuple[str, ...]
    resolved_references: tuple[ResolvedReference, ...]
    updated_state: DialogueState
    ood_score: float
    ood_flagged: bool
    ood_reasons: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "original_question": self.original_question,
            "rewritten_query": self.rewritten_query,
            "inferred_topics": list(self.inferred_topics),
            "resolved_references": [r.to_dict() for r in self.resolved_references],
            "updated_state": self.updated_state.to_dict(),
            "ood_score": round(self.ood_score, 4),
            "ood_flagged": self.ood_flagged,
            "ood_reasons": list(self.ood_reasons),
        }
