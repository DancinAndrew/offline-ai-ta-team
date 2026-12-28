"""Tests for the web page's offline settings and links, without starting a server. Run from the repo root:

    PYTHONPATH=dev/src ../.venv/bin/python -m unittest discover -s dev/tests
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

from ai_ta import config, llm, tutor, web
from ai_ta.ingest import Chunk, PageLink
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import TutorLog


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = dict(enumerate(chunks))


def chunk(*links: PageLink) -> Chunk:
    return Chunk("a", "heading", "note.md", ("Note", "a"), 2, 1, 0, 10, "text", links)


class WebTest(unittest.TestCase):
    def test_analytics_and_the_version_check_are_off(self):
        self.assertEqual(os.environ.get("GRADIO_ANALYTICS_ENABLED"), "False")

    def test_message_text_unwraps_gradio_message_parts(self):
        # What Gradio 6's Chatbot hands back for a typed 「放棄」.
        self.assertEqual(web.message_text([{"text": "放棄", "type": "text"}]), "放棄")
        self.assertEqual(web.message_text("放棄"), "放棄")
        self.assertEqual(web.message_text({"text": "提示", "type": "text"}), "提示")
        self.assertEqual(web.message_text([{"text": "a", "type": "text"}, {"path": "x." + "png", "type": "file"},
                                           {"text": "b", "type": "text"}]), "ab")

    def test_a_slide_link_opens_the_pdf_page(self):
        url = web.page_url(PageLink("Week5、6/課程PPT/1. Classification.pdf", 21, "分類講義 p.21"))
        self.assertTrue(url.startswith("/gradio_api/file="))
        self.assertTrue(url.endswith("#page=21"))
        self.assertEqual(unquote(url[len("/gradio_api/file="):-len("#page=21")]),
                         str(config.VAULT_ROOT / "Week5、6/課程PPT/1. Classification.pdf"))

    def test_only_the_slide_folders_are_served(self):
        retriever = FakeRetriever([chunk(PageLink("Week1/a.pdf", 1, "p.1"), PageLink("Week1/b.pdf", 2, "p.2")),
                                   chunk(PageLink("Week5、6/課程PPT/c.pdf", 3, "p.3"))])
        self.assertEqual(web.slide_folders(retriever),
                         sorted([str(config.VAULT_ROOT / "Week1"), str(config.VAULT_ROOT / "Week5、6/課程PPT")]))

    def test_the_page_builds_without_starting_a_server(self):
        demo = web.build(FakeRetriever([chunk()]))
        self.assertEqual(demo.title, "AI TA 複習")


class FakeTutorRetriever(FakeRetriever):
    def search(self, query, k=5):
        return [Hit(Chunk(f"d#{i}", "heading", "AICUP2026/doc.md", ("Doc", str(i)), 2, 1, 0, 10,
                          "段落內容 ![圖](http://example.com/x)", ()), 1.0) for i in range(1, k + 1)]


def fake_chat(messages, **kwargs):
    return llm.ChatResult("先看評分方式 [1]。你覺得呢？", "", 0.01, 1, 1)


def config_text(demo) -> str:
    return json.dumps(demo.get_config_file(), ensure_ascii=False)


class TutorTabTest(unittest.TestCase):
    def setUp(self):
        self.log_path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        self.demo = web.build(FakeRetriever([chunk()]), tutor_retriever=FakeTutorRetriever([chunk()]),
                              tutor_log=TutorLog(self.log_path), tutor_chat=fake_chat)
        self.request = SimpleNamespace(session_hash="test-session")

    def fn(self, api_name):
        return next(f.fn for f in self.demo.fns.values() if f.api_name == api_name)

    def test_title_and_both_tabs(self):
        self.assertEqual(self.demo.title, "AI TA 複習")
        text = config_text(self.demo)
        self.assertIn('"複習"', text)
        self.assertIn(web.TUTOR_TAB, text)

    def test_api_names_for_the_offline_check(self):
        names = {f.api_name for f in self.demo.fns.values()}
        self.assertTrue({"tutor_ask", "tutor_more", "tutor_new"} <= names)

    def test_without_an_aicup_index_the_tab_says_how_to_build_it(self):
        demo = web.build(FakeRetriever([chunk()]))
        self.assertIn("index --kb aicup", config_text(demo))
        self.assertEqual(demo.title, "AI TA 複習")

    def test_without_course_notes_only_the_tutor_tab_is_shown(self):
        demo = web.build(None, tutor_retriever=FakeTutorRetriever([chunk()]), tutor_log=TutorLog(self.log_path),
                         tutor_chat=fake_chat)
        tabs = {b.label: b.visible for b in demo.blocks.values() if type(b).__name__ == "Tab"}
        self.assertEqual(tabs, {"複習": False, web.TUTOR_TAB: True})
        self.assertEqual([b.selected for b in demo.blocks.values() if type(b).__name__ == "Tabs"], ["tutor"])

    def test_options_reach_the_session(self):
        demo = web.build(FakeRetriever([chunk()]), tutor_retriever=FakeTutorRetriever([chunk()]),
                         tutor_log=TutorLog(self.log_path), tutor_can_think=lambda: False,
                         tutor_chat=lambda messages, **kw: llm.ChatResult(f"提示 [1] {len(messages[1]['content'])}", "", 0.01, 1, 1))
        fn = {f.api_name: f.fn for f in demo.fns.values()}
        self.assertFalse(fn["tutor_think"](True, self.request))        # the box goes back when the model cannot think
        fn["tutor_remember"](True, self.request)
        fn["tutor_ask"]("task", "想法", "第一題", [], self.request)
        photo_view, thought_box, thinking = fn["tutor_extras"](self.request)
        self.assertEqual((photo_view["visible"], thought_box["visible"], thinking), (False, False, ""))
        fn["tutor_new"](self.request)
        fn["tutor_ask"]("task", "想法", "那個呢？", [], self.request)
        row = json.loads(self.log_path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(row["extras"]["remembered"], ["第一題"])

    def test_idea_is_required(self):
        history, *_ = self.fn("tutor_ask")("task", "  ", "怎麼做？", [], self.request)
        self.assertEqual(history[-1]["content"], tutor.IDEA_REQUIRED)
        self.assertFalse(self.log_path.exists())

    def test_ask_more_new(self):
        history, idea, question, tier, sources, _ = self.fn("tutor_ask")("modeling", "我覺得是 F1", "分數怎麼算？", [],
                                                                         self.request)
        self.assertIn("（第 1 層）", history[-1]["content"])
        self.assertEqual((idea, question), ("", ""))
        self.assertIn("```text", sources)           # passage text shown in a code block
        self.assertIn("AICUP2026/doc.md", sources)
        history, tier, _, _ = self.fn("tutor_more")(history, self.request)
        self.assertIn("第 2 層", tier)
        history, tier, _, _ = self.fn("tutor_new")(self.request)
        self.assertIn("第 1 層", tier)
        rows = [json.loads(l) for l in self.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(r["event"], r["source"], r["stage"]) for r in rows],
                         [("ask", "web", "modeling"), ("more", "web", "modeling"), ("new", "web", "modeling")])

    def test_advanced_web_raises_the_tier_on_a_follow_up(self):
        def advanced_chat(messages, purpose, **kwargs):
            response = {
                "tutor-hint-plan": '{"state":"still_stuck","focus":"試過閾值但沒有改善"}',
                "tutor-solution-check": '{"complete_solution":false}',
            }.get(purpose, "請用小樣本驗證 [1]。")
            return llm.ChatResult(response, "", 0.01, 1, 1)

        demo = web.build(None, tutor_retriever=FakeTutorRetriever([chunk()]),
                         tutor_log=TutorLog(self.log_path), tutor_chat=advanced_chat, tutor_advanced=True)
        more = next(c for c in demo.get_config_file()["components"] if c["type"] == "button"
                    and c["props"].get("value") == "More hints")
        self.assertTrue(more["props"].get("visible", True))
        fn = {f.api_name: f.fn for f in demo.fns.values()}
        ask = fn["tutor_ask"]
        history, *_ = ask("modeling", "我想試閾值", "怎麼驗證？", [], self.request)
        history, _, _, tier, *_ = ask("modeling", "試了但還是沒改善", "接下來看哪裡？", history, self.request)
        self.assertIn("第 1 層", tier)
        fn["tutor_adaptive"](True, self.request)
        history, _, _, tier, *_ = ask("modeling", "試了但還是沒改善", "接下來看哪裡？", history, self.request)
        self.assertIn("第 2 層", tier)
        self.assertIn("第 2 層", history[-1]["content"])
        _, tier, *_ = fn["tutor_more"](history, self.request)
        self.assertIn("第 3 層", tier)

    def test_show_as_a_page(self):
        replies = iter(["先看評分方式 [1]。", "```html\n<p>圖解 [1]</p>\n```"])
        demo = web.build(FakeRetriever([chunk()]), tutor_retriever=FakeTutorRetriever([chunk()]),
                         tutor_log=TutorLog(self.log_path),
                         tutor_chat=lambda messages, **kw: llm.ChatResult(next(replies), "", 0.01, 1, 1))
        fn = {f.api_name: f.fn for f in demo.fns.values()}
        history, view = fn["tutor_page"]([], self.request)
        self.assertEqual(history[-1]["content"], tutor.NO_HINT_YET)
        self.assertFalse(view["visible"])
        history, *_ = fn["tutor_ask"]("task", "想法", "問題", history, self.request)
        history, view = fn["tutor_page"](history, self.request)
        self.assertIn("第 1 層", history[-1]["content"])
        self.assertTrue(view["visible"])
        self.assertIn('sandbox=""', view["value"])
        self.assertIn("圖解 [1]", view["value"])

    def test_aicup_folder_is_not_served(self):
        self.assertFalse(any("AICUP2026" in folder for folder in web.slide_folders(FakeTutorRetriever([chunk()]))))


if __name__ == "__main__":
    unittest.main()
