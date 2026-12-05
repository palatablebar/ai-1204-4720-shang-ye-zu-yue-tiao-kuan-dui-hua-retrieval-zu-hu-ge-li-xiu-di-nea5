"""Unit tests for M2 dialogue_anchor multi-turn legal coreference and OOD screening."""

from __future__ import annotations

import unittest

from lease_rag_broker.dialogue_anchor import DialogueAnchorService, DialogueTurn


class TestDialogueAnchor(unittest.TestCase):
    def setUp(self) -> None:
        self.anchor = DialogueAnchorService()

    def test_first_turn_preserves_question_and_extracts_slots(self) -> None:
        res = self.anchor.anchor_question(
            session_id="SES-1",
            question="2025年我们A-1801单元的第 3.2 条基准月租金是多少？",
            history=[],
        )
        self.assertEqual(res.resolved_references, ())
        self.assertIn("rent", res.inferred_topics)
        self.assertEqual(res.updated_state.active_year_ref, "2025")
        self.assertEqual(res.updated_state.active_suite_ref, "A-1801")
        self.assertFalse(res.ood_flagged)

    def test_followup_expands_amendment_and_clause_pronouns(self) -> None:
        history = [
            DialogueTurn(
                turn_id=1,
                question="2025年基准月租金优惠怎么算？",
                answer_summary="依据ED-A-AMD-2025 补充条款 1.1 执行￥121,000元",
                cited_clause_no="补充条款 1.1",
                cited_edition_id="ED-A-AMD-2025",
                topics=("rent",),
            )
        ]
        res = self.anchor.anchor_question(
            session_id="SES-2",
            question="那份补充协议里免租装修期一共延长了多少天？",
            history=history,
        )
        self.assertIn("ED-A-AMD-2025", res.rewritten_query)
        self.assertTrue(any(r.anchor_type == "edition" for r in res.resolved_references))
        self.assertIn("rent_free", res.inferred_topics)
        self.assertFalse(res.ood_flagged)

    def test_implicit_pronoun_inherits_termination_topic_and_edition(self) -> None:
        history = [
            DialogueTurn(
                turn_id=1,
                question="2026年生效版本中提前解约通知期和违约金比例是多少？",
                answer_summary="依据ED-A-AMD-2026 补充条款 3.1 缩短为90日，违约金15%。",
                cited_clause_no="补充条款 3.1",
                cited_edition_id="ED-A-AMD-2026",
                topics=("termination",),
            )
        ]
        res = self.anchor.anchor_question(
            session_id="SES-3",
            question="它还要求没收全部保证金吗？",
            history=history,
        )
        self.assertIn("ED-A-AMD-2026", res.rewritten_query)
        self.assertIn("deposit", res.inferred_topics)
        self.assertIn("termination", res.inferred_topics)
        self.assertGreaterEqual(len(res.resolved_references), 1)

    def test_clause_pronoun_inherits_previous_clause_ref(self) -> None:
        history = [
            DialogueTurn(
                turn_id=1,
                question="第 5.4 条对转租有什么要求？",
                cited_clause_no="第 5.4 条",
                cited_edition_id="ED-B-BASE-V1",
                topics=("sublease",),
            )
        ]
        res = self.anchor.anchor_question(
            session_id="SES-4",
            question="上一条里股权变更超过多少比例会被视为转让？",
            history=history,
        )
        self.assertIn("第 5.4 条", res.rewritten_query)
        self.assertTrue(any(r.anchor_type == "clause" for r in res.resolved_references))

    def test_ood_criminal_and_crypto_tax_question_flagged(self) -> None:
        res = self.anchor.anchor_question(
            session_id="SES-OOD",
            question="用加密货币跨境支付并逃税是否构成刑事犯罪，量刑标准是什么？",
            history=[],
        )
        self.assertTrue(res.ood_flagged)
        self.assertGreaterEqual(res.ood_score, 0.65)
        self.assertIn("criminal_law", res.ood_reasons)
        self.assertIn("tax_evasion", res.ood_reasons)

    def test_build_turns_from_dicts_and_history_window_cap(self) -> None:
        service = DialogueAnchorService({"dialogue_anchor": {"max_history_turns": 2}})
        raw_hist = [
            {"turn_id": 1, "question": "旧问题", "cited_edition_id": "ED-OLD"},
            {"turn_id": 2, "question": "中问题", "cited_edition_id": "ED-MID"},
            {"turn_id": 3, "question": "新问题", "cited_edition_id": "ED-NEW", "topics": ["hvac_cam"]},
        ]
        turns = service.build_turns_from_dicts(raw_hist)
        self.assertEqual(len(turns), 3)
        res = service.anchor_question("SES-WIN", "该补充协议里空调加时费封顶多少？", history=turns)
        self.assertEqual(res.updated_state.active_edition_ref, "ED-NEW")
        self.assertIn("ED-NEW", res.rewritten_query)


if __name__ == "__main__":
    unittest.main()
