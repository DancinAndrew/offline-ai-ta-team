"""Example photos: found by name or by label in a made-up folder, shown to the student, never sent to the model."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_ta import llm, photos, tutor
from ai_ta.ingest import Chunk
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import TutorLog

JPG = "." + "jpg"


def dataset() -> Path:
    """Two variants of a made-up set: cup-1 is clean, cup-2 has a chip, cup-3 a chip and a stain."""
    root = Path(tempfile.mkdtemp()) / "set"
    for variant in ("day", "night"):
        (root / variant / "image").mkdir(parents=True)
        (root / variant / "label").mkdir()
        for name, labels in {"cup-1": [], "cup-2": ["chip", "chip"], "cup-3": ["chip", "stain"]}.items():
            Image.new("RGB", (30, 20), "white").save(root / variant / "image" / (name + JPG))
            shapes = [{"label": label} for label in labels]
            (root / variant / "label" / f"{name}.json").write_text(json.dumps({"shapes": shapes}))
    return root


class PhotoLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = dataset()
        cls.library = photos.PhotoLibrary([cls.root])

    def names(self, question, reply=""):
        return [(p.name, p.variant) for p in self.library.select(question, reply).photos]

    def test_a_named_photo_shows_every_variant(self):
        self.assertEqual(self.names("cup-2 是什麼？"), [("cup-2", "day"), ("cup-2", "night")])

    def test_a_variant_in_the_text_narrows_it_down(self):
        self.assertEqual(self.names("CUP-2 (night) 是什麼？"), [("cup-2", "night")])

    def test_ordinary_words_and_numbers_name_nothing(self):
        self.assertEqual(self.names("day 1 的 cup 有 2 個"), [])

    def test_a_tag_picks_a_photo_with_only_that_label(self):
        first = self.names("chip 長怎樣？", "看看這張：\n[[photo: Chip]]")
        self.assertEqual([name for name, _ in first], ["cup-2"])
        self.assertEqual(first, self.names("chip 長怎樣？", "[[photo:chip]]"))   # the same question, the same photo

    def test_an_unknown_label_is_reported(self):
        chosen = self.library.select("問題", "[[photo: crackle]]")
        self.assertEqual((chosen.photos, len(chosen.notes)), ([], 1))

    def test_at_most_four(self):
        chosen = self.library.select("cup-1 cup-2 cup-3", "")
        self.assertEqual((len(chosen.photos), len(chosen.notes)), (4, 1))

    def test_a_link_out_of_the_folder_is_not_followed(self):
        outside = Path(tempfile.mkdtemp()) / ("secret-1" + JPG)
        Image.new("RGB", (5, 5)).save(outside)
        root = dataset()
        (root / "day" / "image" / ("secret-1" + JPG)).symlink_to(outside)
        self.assertEqual(photos.PhotoLibrary([root]).select("secret-1", "").photos, [])

    def test_tags_are_taken_out_of_the_text(self):
        self.assertEqual(photos.strip_tags("看這裡。\n\n[[photo: chip]]\n\n你看到什麼？"), "看這裡。\n\n你看到什麼？")
        self.assertEqual(photos.strip_tags("看這裡。\n`[[photo: chip]]`"), "看這裡。")   # written as code
        self.assertEqual(photos.strip_tags("沒有標記 [1]"), "沒有標記 [1]")

    def test_figures_carry_the_data_and_no_path(self):
        page = photos.figures(self.library.select("cup-3 day", ""))
        self.assertIn("data:image/jpeg;base64,", page)
        self.assertIn("chip ×1、stain ×1", page)
        self.assertNotIn(str(self.root), page)

    def test_off_without_a_folder(self):
        for value in ("", "/no/such/folder"):
            with mock.patch.dict(os.environ, {"AI_TA_PHOTO_DIR": value}):
                self.assertIsNone(photos.from_environment())
        with mock.patch.dict(os.environ, {"AI_TA_PHOTO_DIR": str(self.root)}):
            self.assertEqual(photos.from_environment().labels, ["chip", "stain"])


class SessionPhotosTest(unittest.TestCase):
    def ask(self, library, reply="找亮的地方 [1]。\n[[photo: chip]]\n你看到什麼？"):
        self.calls = []

        class Retriever:
            def search(self, query, k=5):
                return [Hit(Chunk("d#1", "heading", "doc.md", ("Doc", "1"), 2, 1, 0, 10, "內容", ()), 1.0)]

        def chat(messages, **kwargs):
            self.calls.append(messages)
            return llm.ChatResult(reply, "", 0.01, 1, 1)
        self.path = Path(tempfile.mkdtemp()) / "turns.jsonl"
        log = TutorLog(self.path)
        log._commit = "test"
        return tutor.TutorSession(Retriever(), log=log, chat=chat, library=library).ask("想法", "chip 長怎樣？")

    def test_the_student_gets_the_photo_and_the_model_only_the_rule(self):
        reply = self.ask(photos.PhotoLibrary([dataset()]))
        self.assertEqual([p.name for p in reply.photos.photos], ["cup-2"])
        self.assertNotIn("[[", reply.text)
        self.assertIn("chip、stain", self.calls[0][0]["content"])
        self.assertNotIn("images", self.calls[0][1])
        row = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertTrue(row["extras"]["photos"][0].endswith("/cup-2"))
        self.assertNotIn("[[", row["reply"])

    def test_a_tag_on_a_page_is_not_shown(self):
        s = tutor.TutorSession(None, log=TutorLog(Path(tempfile.mkdtemp()) / "t.jsonl"), library=photos.PhotoLibrary([dataset()]),
                               chat=lambda *a, **k: llm.ChatResult("```html\n<p>看照片</p>[[photo: chip]]\n```", "", 0.01, 1, 1))
        s.log._commit = "test"
        s.thread = [tutor.Turn("想法", "問題", "提示", 1)]
        self.assertEqual(s.page().page, "<p>看照片</p>")

    def test_without_a_library_the_prompt_is_unchanged(self):
        reply = self.ask(None, reply="提示 [1]")
        self.assertIsNone(reply.photos)
        self.assertEqual(self.calls[0][0]["content"], tutor.system_prompt(1))


if __name__ == "__main__":
    unittest.main()
