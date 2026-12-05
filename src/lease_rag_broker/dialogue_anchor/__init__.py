"""Dialogue anchor module for multi-turn legal coreference and topic resolution."""

from lease_rag_broker.dialogue_anchor.contracts import (
    AnchorResolution,
    DialogueState,
    DialogueTurn,
    ResolvedReference,
)
from lease_rag_broker.dialogue_anchor.service import DialogueAnchorService

__all__ = [
    "AnchorResolution",
    "DialogueAnchorService",
    "DialogueState",
    "DialogueTurn",
    "ResolvedReference",
]
