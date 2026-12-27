"""The comparison page: both sides on one page, nothing dropped silently, and never written where git tracks it."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "compare_page.py"
spec = importlib.util.spec_from_file_location("compare_page", TOOL)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)

SET = [{"id": "q1", "stage": "task", "idea": "想法", "question": "甲 <b>？"}, {"id": "q2", "stage": "data", "idea": "想法", "question": "乙？"}]
RUN = [{"meta": {}}] + [{"id": i, "replies": [{"tier": 1, "text": f"提示 {i}"}, {"tier": 2, "text": "第二層"}]} for i in ("q1", "q2")]
CLAUDE = [{"id": i, "answer": f"答案 {i} <script>"} for i in ("q1", "q2")]
MARKS = [{"id": "q1", "mark": "wrong", "cause": "Retrieval miss", "note": "段落錯了"}]


class ComparePageTest(unittest.TestCase):
    def test_both_sides_and_the_counts(self):
        text = page.render(page.join(SET, RUN, CLAUDE, MARKS))
        for part in ("提示 q1", "第二層", "答案 q2", "Retrieval miss", "段落錯了", ">Wrong<"):
            self.assertIn(part, text)
        self.assertNotIn("<script>", text)
        self.assertIn("甲 &lt;b&gt;？", text)

    def test_a_missing_answer_or_unknown_mark_stops_it(self):
        with self.assertRaisesRegex(SystemExit, "q2"):
            page.join(SET, RUN, CLAUDE[:1], [])
        with self.assertRaisesRegex(SystemExit, "great"):
            page.join(SET, RUN, CLAUDE, [{"id": "q1", "mark": "great"}])

    def test_it_refuses_a_path_git_would_track(self):
        self.assertTrue(page.is_published(page.REPO / "reports" / "compare.html"))
        self.assertFalse(page.is_published(page.REPO / "dev" / "eval" / "private" / "aicup" / "compare.html"))
        with self.assertRaisesRegex(SystemExit, "git would track"):
            page.main(["a", "b", "c", str(page.REPO / "reports" / "compare.html")])

    def test_it_writes_outside_the_repo(self):
        folder = Path(tempfile.mkdtemp())
        paths = []
        for name, rows in (("set", SET), ("run", RUN), ("claude", CLAUDE), ("marks", MARKS)):
            paths.append(folder / f"{name}.jsonl")
            paths[-1].write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        out = folder / "out" / "compare.html"
        self.assertEqual(page.main([*map(str, paths[:3]), str(out), "--marks", str(paths[3])]), 0)
        self.assertIn("2 questions", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
