"""Service facade for multi-turn legal dialogue coreference anchoring."""

from __future__ import annotations

from typing import Any

from lease_rag_broker.dialogue_anchor.contracts import (
    AnchorGovernance,
    AnchorResolution,
    DialogueTurn,
)
from lease_rag_broker.dialogue_anchor.coref_rewriter import (
    build_dialogue_state,
    normalize_question_text,
    resolve_anaphora_and_rewrite,
    score_ood_scope,
)


class DialogueAnchorService:
    """Rewrites follow-up legal questions with explicit clause/edition/topic anchors."""

    def __init__(self, policy: dict[str, Any] | None = None) -> None:
        cfg = (policy or {}).get("dialogue_anchor", {})
        self.max_history_turns = int(cfg.get("max_history_turns", 6))
        self.inherit_clause_ref = bool(cfg.get("inherit_clause_ref", True))
        self.inherit_amendment_ref = bool(cfg.get("inherit_amendment_ref", True))
        self.ood_threshold = float(cfg.get("ood_threshold", 0.65))

    def anchor_question(
        self,
        session_id: str,
        question: str,
        history: list[DialogueTurn] | None = None,
        governance: AnchorGovernance | None = None,
    ) -> AnchorResolution:
        turns = list(history or [])
        state, source_turns = build_dialogue_state(
            session_id=session_id,
            history=turns,
            max_history_turns=self.max_history_turns,
        )
        rewritten, resolved_refs, inferred_topics, updated_state = resolve_anaphora_and_rewrite(
            question=question,
            state=state,
            source_turns=source_turns,
            inherit_clause_ref=self.inherit_clause_ref,
            inherit_amendment_ref=self.inherit_amendment_ref,
            governance=governance,
        )
        norm_q = normalize_question_text(question)
        ood_score, ood_reasons = score_ood_scope(norm_q, inferred_topics)
        return AnchorResolution(
            session_id=session_id,
            original_question=question,
            rewritten_query=rewritten,
            inferred_topics=inferred_topics,
            resolved_references=resolved_refs,
            updated_state=updated_state,
            ood_score=ood_score,
            ood_flagged=ood_score >= self.ood_threshold,
            ood_reasons=ood_reasons,
        )

    def build_turns_from_dicts(self, raw_history: list[dict[str, Any]] | None) -> list[DialogueTurn]:
        turns: list[DialogueTurn] = []
        for idx, item in enumerate(raw_history or [], start=1):
            turns.append(
                DialogueTurn(
                    turn_id=int(item.get("turn_id", idx)),
                    question=str(item.get("question", "")),
                    answer_summary=str(item.get("answer_summary", "")),
                    cited_clause_no=str(item.get("cited_clause_no", "")),
                    cited_edition_id=str(item.get("cited_edition_id", "")),
                    topics=tuple(item.get("topics") or ()),
                )
            )
        return turns
