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
class AnchorGovernance:
    """Post-adjudication rewrite governance injected into the pure coreference rewriter.

    All fields are data only: the rewriter stays free of SQLite/ACL dependencies and the
    adjudication service (M7 orchestration or the lineage adjudicator) decides which inherited
    anchors may survive a unit withdrawal or edition replacement.
    """

    suppress_suites: tuple[str, ...] = ()
    edition_remap: dict[str, str] = field(default_factory=dict)
    clause_remap: dict[str, str] = field(default_factory=dict)
    reset_inherited_anchors: bool = False


@dataclass(frozen=True)
class AnchorLineageDecision:
    """Verdict on a stale session anchor after unit withdrawal / edition supersession.

    ``action`` is one of:
    - ``none``: no edition/clause lineage anchor needed adjudication;
    - ``keep``: the anchored edition is still effective at ``as_of`` and authorized;
    - ``auto_redirect``: the old anchor is invalid but the replacement chain is unique and the
      follow-up topic still belongs to the original clause family -> rewrite onto the successor;
    - ``reask``: the chain is non-unique/broken or the topic drifted -> refuse to carry the old
      anchor, reset the follow-up to its own starting point and ask the user to re-state.
    """

    action: str = "none"
    reason_code: str = "no_anchor"
    message: str = ""
    anchor_edition_id: str = ""
    resolved_edition_id: str = ""
    anchor_clause_ref: str = ""
    remapped_clause_ref: str = ""
    chain: tuple[str, ...] = ()
    chain_unique: bool = False
    topic_preserved: bool = False
    clause_family_match: bool = False
    matched_topics: tuple[str, ...] = ()
    stripped_suites: tuple[str, ...] = ()
    permission_violations: tuple[str, ...] = ()
    reset_to_start: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason_code": self.reason_code,
            "message": self.message,
            "anchor_edition_id": self.anchor_edition_id,
            "resolved_edition_id": self.resolved_edition_id,
            "anchor_clause_ref": self.anchor_clause_ref,
            "remapped_clause_ref": self.remapped_clause_ref,
            "chain": list(self.chain),
            "chain_unique": self.chain_unique,
            "topic_preserved": self.topic_preserved,
            "clause_family_match": self.clause_family_match,
            "matched_topics": list(self.matched_topics),
            "stripped_suites": list(self.stripped_suites),
            "permission_violations": list(self.permission_violations),
            "reset_to_start": self.reset_to_start,
        }

    def to_governance(self) -> AnchorGovernance | None:
        """Translate the verdict into rewrite governance; ``None`` means the plain rewrite."""
        suppress = tuple(self.stripped_suites)
        edition_remap: dict[str, str] = {}
        clause_remap: dict[str, str] = {}
        reset = bool(self.reset_to_start and self.action == "reask")
        if self.action == "auto_redirect" and self.anchor_edition_id and self.resolved_edition_id:
            edition_remap[self.anchor_edition_id] = self.resolved_edition_id
            if (
                self.anchor_clause_ref
                and self.remapped_clause_ref
                and self.anchor_clause_ref != self.remapped_clause_ref
            ):
                clause_remap[self.anchor_clause_ref] = self.remapped_clause_ref
        if not suppress and not edition_remap and not clause_remap and not reset:
            return None
        return AnchorGovernance(
            suppress_suites=suppress,
            edition_remap=edition_remap,
            clause_remap=clause_remap,
            reset_inherited_anchors=reset,
        )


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
    lineage: AnchorLineageDecision | None = None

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
            "lineage": self.lineage.to_dict() if self.lineage is not None else None,
        }
