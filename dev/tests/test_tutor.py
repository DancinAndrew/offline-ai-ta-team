"""Tutor rules (decision 0008 §4) with a fake model: tiers, required idea, threads, Output Check, logging."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_ta import llm, tutor
from ai_ta.ingest import Chunk
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import TutorLog, verify


def chunk(name: str) -> Chunk:
    return Chunk(f"doc.md#{name}", "heading", "doc.md", ("Doc", name), 2, 1, 0, 10, f"{name} 的內容", ())


class FakeRetriever:
    def __init__(self):
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return [Hit(chunk(f"s{i}"), 1.0) for i in range(1, 5)][:k]


class FakeChat:
    """Replies from a list, in order; records every call's messages."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else "提示 [1]。你打算怎麼做？"
        return llm.ChatResult(text, "", 0.01, 10, 10)


LONG_CODE = "```python\n" + "".join(f"a{i} = {i}\n" for i in range(14)) + "```"


class SessionCase(unittest.TestCase):
    def setUp(self):
        self.log_path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        self.log = TutorLog(self.log_path)
        self.log._commit = "test"

    def session(self, *replies):
        chat = FakeChat(*replies)
        return tutor.TutorSession(FakeRetriever(), source="cli", log=self.log, chat=chat), chat

    def rows(self):
        return [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines()]


class AdvancedTutorTest(SessionCase):
    @staticmethod
    def result(text):
        return llm.ChatResult(text, "", 0.01, 1, 1)

    def test_dialogue_decides_when_to_raise_keep_or_reset_tier(self):
        plans = iter(["still_stuck", "same_problem", "still_stuck", "still_stuck", "new_problem"])
        hints = []

        def chat(messages, purpose, **kwargs):
            if purpose == "tutor-hint-plan":
                return self.result(json.dumps({"state": next(plans), "focus": "比較兩次小樣本結果"}))
            if purpose == "tutor-solution-check":
                return self.result('{"complete_solution":false}')
            hints.append(messages[-1]["content"])
            return self.result("請用少量樣本確認。")

        session = tutor.TutorSession(FakeRetriever(), log=self.log, chat=chat, advanced=True)
        turns = [session.ask("我想看資料", "前一題"), session.ask("我試過了", "還卡住怎麼辦？"),
                 session.ask("我知道了", "需要記錄哪些結果？"), session.ask("還沒成功", "怎麼查？"),
                 session.ask("還是卡住", "下一步？"), session.ask("換一題", "新問題")]
        self.assertEqual([r.tier for r in turns], [1, 2, 2, 3, 3, 1])
        self.assertIn("比較兩次小樣本結果", hints[1])
        self.assertNotIn("前一題", hints[-1])
        self.assertEqual(self.rows()[1]["extras"]["hint_state"], "still_stuck")
        self.assertFalse(session.more().called_model)

    def test_full_solution_below_line_limit_is_rewritten_and_rechecked(self):
        original = "直接套用 `mask = image > threshold`，這就是這一題的完整輸出。"
        hint = "先拿幾個已知像素，檢查亮的像素應對應到什麼輸出。"
        checked = []

        def chat(messages, purpose, **kwargs):
            if purpose == "tutor-solution-check":
                candidate = json.loads(messages[-1]["content"])["candidate"]
                checked.append(candidate)
                return self.result(json.dumps({"complete_solution": candidate == original}))
            return self.result(hint if purpose == "tutor-rewrite" else original)

        session = tutor.TutorSession(FakeRetriever(), log=self.log, chat=chat, advanced=True)
        reply = session.ask("我打算選出亮像素", "怎麼得到閾值遮罩？")
        self.assertFalse(tutor.outputcheck.check(original).blocked)
        self.assertEqual(checked, [original, hint])
        self.assertEqual(reply.text, hint)
        self.assertTrue(reply.check.blocked and reply.check.rewritten)
        self.assertNotIn(original, self.log_path.read_text(encoding="utf-8"))

    def test_judge_unavailable_keeps_unverified_answer_out_of_chat(self):
        def chat(messages, purpose, **kwargs):
            if purpose == "tutor-solution-check":
                return self.result("Invalid JSON")
            return self.result("這是未檢查的答案。")

        session = tutor.TutorSession(FakeRetriever(), log=self.log, chat=chat, advanced=True)
        reply = session.ask("想法", "問題")
        self.assertEqual(reply.text, tutor.outputcheck.ADVANCED_FALLBACK)
        self.assertTrue(reply.check.fallback)
        self.assertFalse(reply.check.rewritten)


class TutorTest(SessionCase):
    def test_next_tier_interface(self):
        self.assertEqual(tutor.next_tier(1, "ask"), 1)
        self.assertEqual(tutor.next_tier(2, "ask"), 2)
        self.assertEqual(tutor.next_tier(1, "more"), 2)
        self.assertEqual(tutor.next_tier(3, "more"), 3)
        self.assertEqual(tutor.next_tier(3, "new"), 1)

    def test_idea_is_required(self):
        s, chat = self.session()
        for idea in ("", "   "):
            with self.assertRaises(tutor.IdeaRequired):
                s.ask(idea, "怎麼做？")
        self.assertEqual(chat.calls, [])
        self.assertFalse(self.log_path.exists())

    def test_more_raises_tier_and_reanswers_without_new_text(self):
        s, chat = self.session("第一層 [1]", "第二層 [2]", "第三層 [3]")
        self.assertEqual(s.ask("我想先看資料", "下一步？").tier, 1)
        second = s.more()
        self.assertEqual((second.tier, second.text), (2, "第二層 [2]"))
        self.assertIn("第 2 層", chat.calls[1][0]["content"])
        self.assertIn("下一步？", chat.calls[1][1]["content"])
        self.assertEqual(s.more().tier, 3)
        self.assertIn("第 3 層", chat.calls[2][0]["content"])

    def test_more_at_tier_three_does_not_call_the_model(self):
        s, chat = self.session()
        s.ask("想法", "問題")
        s.more(), s.more()
        before = len(chat.calls)
        reply = s.more()
        self.assertEqual((reply.text, reply.called_model, reply.tier), (tutor.LAST_TIER, False, 3))
        self.assertEqual(len(chat.calls), before)

    def test_more_before_any_question(self):
        s, chat = self.session()
        reply = s.more()
        self.assertEqual((reply.text, reply.called_model), (tutor.NO_QUESTION_YET, False))
        self.assertEqual(chat.calls, [])

    def test_same_thread_keeps_tier(self):
        s, _ = self.session()
        s.ask("想法", "問題一")
        s.more()
        self.assertEqual(s.ask("新的想法", "接著問").tier, 2)

    def test_new_question_resets_tier_and_thread_but_not_stage(self):
        s, chat = self.session()
        s.set_stage("modeling")
        s.ask("想法", "問題一")
        s.more()
        self.assertEqual(s.new_question(), tutor.NEW_THREAD)
        self.assertEqual((s.tier, s.thread, s.stage), (1, [], "modeling"))
        s.ask("想法二", "問題二")
        self.assertNotIn("問題一", chat.calls[-1][1]["content"])

    def test_history_is_the_last_three_turns(self):
        s, chat = self.session()
        for i in range(5):
            s.ask(f"想法{i}", f"問題{i}")
        last = chat.calls[-1][1]["content"]   # asking 問題4: the three turns before it are in the prompt
        self.assertNotIn("問題0", last)
        for i in (1, 2, 3):
            self.assertIn(f"學生的問題：問題{i}\n助教", last)
        self.assertEqual(last.count("助教（第"), tutor.HISTORY_TURNS)

    def test_prompt_order(self):
        s, chat = self.session()
        s.set_stage("data")
        s.ask("我的想法", "我的問題")
        system, user = chat.calls[0][0]["content"], chat.calls[0][1]["content"]
        self.assertLess(system.index("硬性規則"), system.index("目前層級：第 1 層"))
        self.assertLess(system.index("目前層級：第 1 層"), system.index("範例 1"))
        self.assertNotIn("目前層級：第 2 層", system)
        self.assertLess(user.index("[1] Doc > s1"), user.index("目前階段：資料"))
        self.assertLess(user.index("目前階段"), user.index("學生的想法：我的想法"))
        self.assertEqual(user.count("[4] Doc > s4"), 1)

    def test_wrong_citation_is_retried_once(self):
        s, chat = self.session("錯的出處 [7]", "對的出處 [2]")
        reply = s.ask("想法", "問題")
        self.assertEqual((reply.text, reply.citation_retry, reply.citations_ok), ("對的出處 [2]", True, True))
        self.assertEqual(len(chat.calls), 2)

    def test_search_filters_weak_passages_and_keeps_the_threshold(self):
        s, chat = self.session("提示 [1]")
        hits = [Hit(chunk("符合門檻"), tutor.MIN_PASSAGE_SIMILARITY),
                Hit(chunk("低分段落"), tutor.MIN_PASSAGE_SIMILARITY - 0.01)]
        with patch.object(s.retriever, "search", return_value=hits):
            reply = s.ask("想法", "問題")

        self.assertEqual(reply.passages, [hits[0].chunk])
        self.assertNotIn("低分段落", chat.calls[0][1]["content"])
        self.assertEqual([p["chunk_id"] for p in self.rows()[0]["passages"]], [hits[0].chunk.chunk_id])

    def test_no_relevant_passages_prompts_for_an_answer_without_citations(self):
        s, chat = self.session("錯的出處 [1]", "文件資料不足，先確認題目的範圍。")
        with patch.object(s.retriever, "search", return_value=[Hit(chunk("低分段落"), 0.0)]):
            reply = s.ask("想法", "問題")

        self.assertEqual(reply.sources(), [])
        self.assertIn("沒有找到足夠相關的文件段落", chat.calls[0][1]["content"])
        self.assertIn("請不要標出處編號", chat.calls[1][-1]["content"])
        self.assertTrue(reply.citation_retry and reply.citations_ok)

    def test_long_code_is_rewritten(self):
        s, chat = self.session(LONG_CODE, "改寫後：先記住最好的分數 [1]。")
        reply = s.ask("想法", "給我完整程式")
        self.assertEqual(reply.text, "改寫後：先記住最好的分數 [1]。")
        self.assertTrue(reply.check.blocked and reply.check.rewritten and not reply.check.fallback)
        self.assertIn("程式碼有 14 行", chat.calls[1][-1]["content"])
        self.assertIn("第 1 層", chat.calls[1][-1]["content"])

    def test_rewrite_that_still_fails_falls_back(self):
        s, chat = self.session(LONG_CODE, LONG_CODE)
        reply = s.ask("想法", "給我完整程式")
        self.assertTrue(reply.check.fallback)
        self.assertEqual(len(chat.calls), 2)   # no third call
        self.assertNotIn("a0 = 0", reply.text)

    def test_every_event_is_logged_and_the_chain_verifies(self):
        s, _ = self.session("回答一 [1]", "回答二 [1]")
        s.set_stage("review")
        s.ask("想法", "問題")
        s.more()
        s.new_question()
        rows = self.rows()
        self.assertEqual([r["event"] for r in rows], ["ask", "more", "new"])
        self.assertEqual([r["tier"] for r in rows], [1, 2, 1])
        self.assertEqual(rows[0]["stage"], "review")
        self.assertEqual(rows[0]["reply"], "回答一 [1]")
        self.assertEqual(len(rows[0]["passages"]), tutor.K)
        self.assertEqual(set(rows[0]["check"]), {"code_lines", "full_definition", "blocked", "rewritten", "fallback"})
        self.assertTrue(verify(self.log_path).ok)

    def test_logged_reply_is_what_the_student_sees(self):
        s, _ = self.session(LONG_CODE, "改寫後的版本 [1]")
        s.ask("想法", "問題")
        self.assertEqual(self.rows()[0]["reply"], "改寫後的版本 [1]")

    def test_passages_are_one_per_top_level_section(self):
        def c(file, *path):
            return Chunk(f"{file}#{'>'.join(path)}", "heading", file, ("T",) + path, 2, 1, 0, 1, "x", ())
        hits = [Hit(c("a.md", "log", "p1"), 1), Hit(c("a.md", "log", "p2"), 1), Hit(c("a.md", "rules"), 1),
                Hit(c("b.md", "log"), 1), Hit(c("a.md", "log", "p3"), 1), Hit(c("c.md"), 1), Hit(c("d.md", "x"), 1)]
        picked = tutor.diverse(hits, 4)
        self.assertEqual([x.chunk_id for x in picked], ["a.md#log>p1", "a.md#rules", "b.md#log", "c.md#"])

    def test_more_sends_the_previous_reply_as_the_assistant_turn(self):
        s, chat = self.session()
        first = s.ask("想法", "問題一")
        s.more()
        messages = chat.calls[-1]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[2]["content"], first.text)
        self.assertIn("現在是第 2 層", messages[3]["content"])
        self.assertNotIn(first.text, messages[1]["content"])

    def test_more_note_names_the_new_tier_and_forbids_repeating(self):
        note = tutor.more_note(2)
        self.assertIn("現在是第 2 層", note)
        self.assertIn("不要重複", note)
        self.assertIn("說出一到兩個可以試的方法", note)

    def test_unknown_stage(self):
        s, _ = self.session()
        with self.assertRaises(ValueError):
            s.set_stage("final")

    def test_harness_sections(self):
        for tier in (1, 2, 3):
            self.assertIn(f"第 {tier} 層", tutor.system_prompt(tier))
        prompt = tutor.rewrite_prompt(["含有完整的函式或 class 定義"], 2)
        self.assertIn("含有完整的函式", prompt)
        self.assertIn("第 2 層", prompt)
        self.assertNotIn("{", prompt)


def html_reply(body: str) -> str:
    return f"```html\n<!DOCTYPE html><html><body>{body}</body></html>\n```"


class PageTest(SessionCase):
    """Show as a page: the last hint as an HTML page, at the same tier and under the same Output Check."""

    def test_the_page_shows_the_last_hint_without_raising_the_tier(self):
        s, chat = self.session("第一層 [1]", html_reply("<p>方向 [1]</p>"))
        s.ask("我想先看資料", "下一步？")
        reply = s.page()
        self.assertIn("<p>方向 [1]</p>", reply.page)
        self.assertEqual((reply.tier, s.tier, reply.attempts), (1, 1, 1))
        messages = chat.calls[1]
        self.assertEqual([m["role"] for m in messages], ["user"])
        self.assertIn("第一層 [1]", messages[0]["content"])
        self.assertNotIn("s1 的內容", messages[0]["content"])     # no passages: a page cannot show what the hint left out

    def test_the_page_stays_out_of_the_thread(self):
        s, chat = self.session("第一層 [1]", html_reply("<p>圖</p>"), "第二層 [2]")
        s.ask("想法", "問題")
        s.page()
        self.assertEqual(len(s.thread), 1)
        self.assertEqual(s.more().tier, 2)
        self.assertNotIn("<p>圖</p>", json.dumps(chat.calls[2], ensure_ascii=False))

    def test_before_any_question_there_is_nothing_to_show(self):
        s, chat = self.session()
        reply = s.page()
        self.assertEqual((reply.page, reply.text, reply.called_model), (None, tutor.NO_HINT_YET, False))
        self.assertEqual(chat.calls, [])
        self.assertFalse(self.log_path.exists())

    def test_a_reply_without_a_page_is_retried_with_the_reason(self):
        s, chat = self.session("第一層 [1]", "只有文字", html_reply("<p>圖</p>"))
        s.ask("想法", "問題")
        reply = s.page()
        self.assertIn("<p>圖</p>", reply.page)
        self.assertEqual(reply.attempts, 2)
        self.assertEqual(chat.calls[2][-2]["content"], "只有文字")       # at temperature 0 the same request would
        self.assertIn(tutor.PAGE_MISSING, chat.calls[2][-1]["content"])   # give the same reply, so say what is wrong

    def test_a_page_with_too_much_code_is_retried_then_held_back(self):
        code = html_reply("<pre>" + "\n".join(f"a{i} = {i}" for i in range(14)) + "</pre>")
        s, chat = self.session("第一層 [1]", code, code)
        s.ask("想法", "問題")
        reply = s.page()
        self.assertEqual((reply.page, reply.text), (None, tutor.PAGE_FAILED))
        self.assertIn("超過 10 行", chat.calls[2][-1]["content"])
        row = self.rows()[-1]
        self.assertEqual((row["check"]["blocked"], row["check"]["code_lines"], row["check"]["fallback"]), (True, 14, True))
        self.assertNotIn("a13", row["reply"])                              # the log holds what the student saw

    def test_a_block_on_the_second_try_is_logged_too(self):
        code = html_reply("<pre>" + "\n".join(f"a{i} = {i}" for i in range(14)) + "</pre>")
        s, _ = self.session("第一層 [1]", "只有文字", code)
        s.ask("想法", "問題")
        self.assertIsNone(s.page().page)
        check = self.rows()[-1]["check"]
        self.assertEqual((check["blocked"], check["code_lines"]), (True, 14))

    def test_a_wrong_citation_on_the_page_is_retried(self):
        s, chat = self.session("第一層 [1]", html_reply("<p>見 [9]</p>"), html_reply("<p>見 [2]</p>"))
        s.ask("想法", "問題")
        self.assertIn("[2]", s.page().page)
        self.assertIn("[9]", chat.calls[2][-1]["content"])

    def test_the_page_is_logged_and_the_chain_holds(self):
        s, _ = self.session("第一層 [1]", html_reply("<p>圖</p>"))
        s.ask("想法", "問題")
        s.page()
        row = self.rows()[-1]
        self.assertEqual((row["event"], row["tier"], row["idea"], row["question"]), ("page", 1, "想法", "問題"))
        self.assertIn("<p>圖</p>", row["reply"])
        self.assertTrue(verify(self.log_path).ok)


class ThinkingTest(SessionCase):
    def session(self, *results, **kwargs):
        self.calls, results = [], list(results)

        def chat(messages, **options):
            self.calls.append(options)
            content, thinking = results.pop(0)
            return llm.ChatResult(content, thinking, 0.01, 1, 1)
        return tutor.TutorSession(FakeRetriever(), log=self.log, chat=chat, **kwargs)

    def test_off_by_default(self):
        s = self.session(("提示 [1]", ""))
        self.assertEqual(s.ask("想法", "問題").thinking, "")
        self.assertEqual((self.calls[0]["think"], self.calls[0]["options"]), (False, tutor.OPTIONS))

    def test_the_reasoning_is_returned_and_logged_but_not_sent_back(self):
        s = self.session(("提示 [1]", "先看學生的想法"), ("第二層 [1]", "再想想"), think=True)
        self.assertEqual(s.ask("想法", "問題").thinking, "先看學生的想法")
        self.assertTrue(self.calls[0]["think"])
        self.assertEqual(self.rows()[-1]["extras"], {"thinking": "先看學生的想法"})
        self.assertEqual(s.thread[0].reply, "提示 [1]")

    def test_code_in_the_reasoning_follows_the_output_check(self):
        s = self.session(("提示 [1]", f"完整解法是：\n{LONG_CODE}\n但只能給提示"), think=True)
        thinking = s.ask("想法", "問題").thinking
        self.assertNotIn("a13", thinking)
        self.assertIn("但只能給提示", thinking)
        self.assertIn(tutor.THINKING_NOTE, thinking)

    def test_thinking_that_never_answers_is_asked_again_without_it(self):
        s = self.session(("", "想個不停"), ("提示 [1]", ""), think=True)
        reply = s.ask("想法", "問題")
        self.assertEqual(reply.text, "提示 [1]")
        self.assertEqual(reply.thinking, f"{tutor.THINKING_CUT}\n\n想個不停")      # shown, and marked as unfinished
        self.assertEqual([c["think"] for c in self.calls], [True, False])


if __name__ == "__main__":
    unittest.main()
