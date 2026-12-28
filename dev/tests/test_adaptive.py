"""Exercise optional tier decisions using the real session and a scripted chat."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ai_ta import llm, tutor
from ai_ta.tutorlog import TutorLog


class AdaptiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = TutorLog(Path(tmp.name) / "log.jsonl")
        log._commit = "test"
        self.decision = '{"state":"still_stuck","focus":""}'
        self.calls = []

        def chat(messages, *, purpose, **kwargs):
            self.calls.append((purpose, messages))
            text = "試著比較兩個角落的位置。"
            if purpose == "tutor-hint-plan":
                if isinstance(self.decision, Exception):
                    raise self.decision
                text = self.decision
            return llm.ChatResult(text, "", 0.01, 10, 10)

        search = Mock()
        search.search.return_value = []
        self.s = tutor.TutorSession(search, log=log, chat=chat)

    def test_opt_in_and_reset(self):
        s = self.s
        self.assertFalse(s.adaptive_hints)
        s.ask("resize", "alignment?")
        self.assertEqual(s.ask("resize", "still stuck").tier, 1)
        s.adaptive_hints = True
        self.assertEqual(s.more().tier, 2)
        s.new_question()
        self.assertEqual(s.ask("idea", "new").tier, 1)
        self.assertNotIn("tutor-hint-plan", [p for p, _ in self.calls])

    def test_stuck_uses_latest_input_and_caps_at_three(self):
        s = self.s
        s.adaptive_hints = True
        s.ask("resize", "alignment?")
        self.assertEqual(s.ask("overlay", "still stuck").tier, 2)
        self.assertIn("still stuck", s.retriever.search.call_args.args[0])
        self.assertEqual(s.ask("A", "help").tier, 3)
        self.assertEqual(s.ask("B", "again").tier, 3)
        self.assertFalse(s.more().called_model)

    def test_maintain_and_clarify(self):
        s = self.s
        s.adaptive_hints = True
        s.ask("A", "B")
        s.more()
        for state in ("same_problem", "uncertain"):
            self.decision = json.dumps({"state": state, "focus": ""})
            self.assertEqual(s.ask("C", "D").tier, 2)
            self.assertEqual("澄清問題" in self.calls[-1][1][0]["content"], state == "uncertain")

    def test_failure_preserves_ask(self):
        s = self.s
        s.adaptive_hints = True
        s.ask("A", "B")
        for invalid in ("bad", '{"state":"invalid","tier":3}', '[]', llm.OllamaError("offline")):
            self.decision = invalid
            self.assertEqual(s.ask("C", "D").tier, 1)
            self.assertEqual(self.calls[-1][0], "tutor")
        self.assertEqual(len(json.loads(self.calls[-2][1][-1]["content"])["history"]), 3)
