"""Memory across questions: what is kept, how a follow-up is rewritten, and that nothing changes while it is off."""

import json
import tempfile
import unittest
from pathlib import Path

from ai_ta import llm, memory, tutor
from ai_ta.ingest import Chunk
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import FIELDS, TutorLog, verify

TEMPLATE = "{earlier}|{question}"


def turn(question, reply="提示", tier=1):
    return tutor.Turn("想法", question, reply, tier)


class MemoryTest(unittest.TestCase):
    def test_finished_keeps_the_last_hint_of_each_question(self):
        kept = memory.finished([turn("甲", "一"), turn("甲", "二", 2), turn("乙", "三", 2)])
        self.assertEqual([(t.question, t.reply) for t in kept], [("甲", "二"), ("乙", "三")])

    def test_standalone_without_earlier_questions_does_not_ask(self):
        self.assertEqual(memory.standalone([], "那個呢？", TEMPLATE, lambda p: self.fail("asked")), "那個呢？")

    def test_labels_and_quotes_are_removed(self):
        self.assertEqual(memory.clean("改寫後的問題：「每天上傳有上限嗎？」", "那個？"), "每天上傳有上限嗎？")
        self.assertEqual(memory.clean("\n**問題：** 每天上傳有上限嗎？\n說明：…", "那個？"), "每天上傳有上限嗎？")

    def test_an_unusable_rewrite_falls_back_to_the_question(self):
        for bad in ("", "  \n", "長" * 500):
            self.assertEqual(memory.standalone(["甲"], "那個？", TEMPLATE, lambda p: bad), "那個？")

        def broken(prompt):
            raise llm.OllamaError("down")
        self.assertEqual(memory.standalone(["甲"], "那個？", TEMPLATE, broken), "那個？")


class SessionMemoryTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        self.calls, self.queries = [], []

    def session(self, **kwargs):
        test = self

        class Retriever:
            def search(self, query, k=5):
                test.queries.append(query)
                return [Hit(Chunk("d#1", "heading", "doc.md", ("Doc", "1"), 2, 1, 0, 10, "內容", ()), 1.0)]

        def chat(messages, purpose="", **options):
            test.calls.append((purpose, messages))
            return llm.ChatResult("每天可以上傳幾次？" if purpose == "tutor-query" else f"提示{len(test.calls)} [1]", "", 0.01, 1, 1)
        log = TutorLog(self.path)
        log._commit = "test"
        return tutor.TutorSession(Retriever(), log=log, chat=chat, **kwargs)

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_off_by_default_nothing_is_remembered_or_rewritten(self):
        s = self.session()
        s.ask("想法", "上傳有什麼規則？")
        s.new_question()
        s.ask("想法", "那每天呢？")
        self.assertEqual([purpose for purpose, _ in self.calls], ["tutor", "tutor"])
        self.assertNotIn("上傳有什麼規則？", self.calls[-1][1][1]["content"])
        self.assertEqual(self.queries[-1], "那每天呢？\n想法")
        self.assertTrue(all(set(row) == set(FIELDS) for row in self.rows()))   # the log line is unchanged

    def test_on_a_follow_up_after_new_question_is_understood(self):
        s = self.session(remember=True)
        s.ask("想法", "上傳有什麼規則？")
        s.new_question()
        s.ask("我猜三次", "那每天呢？")
        self.assertEqual(self.queries[-1], "每天可以上傳幾次？\n我猜三次")         # searched with the rewrite
        prompt = self.calls[-1][1][1]["content"]
        self.assertIn("上傳有什麼規則？", prompt)
        self.assertIn("學生的問題：那每天呢？", prompt)                           # answered in the student's words
        self.assertEqual(s.tier, 1)
        self.assertEqual(self.rows()[-1]["extras"], {"remembered": ["上傳有什麼規則？"], "search_query": "每天可以上傳幾次？"})
        self.assertTrue(verify(self.path).ok)

    def test_only_the_last_four_questions_are_kept(self):
        s = self.session(remember=True)
        for i in range(6):
            s.ask("想法", f"第{i}題")
            s.new_question()
        self.assertEqual([t.question for t in s.remembered()], ["第2題", "第3題", "第4題", "第5題"])

    def test_forget_and_switching_off(self):
        s = self.session(remember=True)
        s.ask("想法", "甲")
        s.new_question()
        s.remember = False
        self.assertEqual(s.remembered(), [])
        s.remember = True
        self.assertEqual(len(s.remembered()), 1)
        s.forget()
        self.assertEqual(s.remembered(), [])


if __name__ == "__main__":
    unittest.main()
