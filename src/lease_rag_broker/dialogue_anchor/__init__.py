"""Dialogue anchor module for multi-turn legal coreference and topic resolution."""

from lease_rag_broker.dialogue_anchor.contracts import (
    AnchorGovernance,
    AnchorLineageDecision,
    AnchorResolution,
    DialogueState,
    DialogueTurn,
    ResolvedReference,
)
from lease_rag_broker.dialogue_anchor.lineage import (
    AnchorLineageAdjudicator,
    adjudicate_anchor_lineage,
    clause_family_keys,
    detect_explicit_permission_violations,
    edition_is_effective_at,
)
from lease_rag_broker.dialogue_anchor.service import DialogueAnchorService

__all__ = [
    "AnchorGovernance",
    "AnchorLineageAdjudicator",
    "AnchorLineageDecision",
    "AnchorResolution",
    "DialogueAnchorService",
    "DialogueState",
    "DialogueTurn",
    "ResolvedReference",
    "adjudicate_anchor_lineage",
    "clause_family_keys",
    "detect_explicit_permission_violations",
    "edition_is_effective_at",
]
