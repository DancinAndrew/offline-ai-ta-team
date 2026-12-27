"""Images on a tutor question: checked and scaled down, sent with the question, and never written to a log."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_ta import config, images, llm, tutor
from ai_ta.ingest import Chunk
from ai_ta.retrieve import Hit
from ai_ta.tutorlog import TutorLog, verify

PNG, JPG = "." + "png", "." + "jpg"


class Retriever:
    def search(self, query, k=5):
        return [Hit(Chunk("d#1", "heading", "doc.md", ("Doc", "1"), 2, 1, 0, 10, "內容", ()), 1.0)]


class ImageCase(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def file(self, name="圖" + PNG, size=(40, 20), mode="RGB", color="red"):
        path = self.dir / name
        Image.new(mode, size, color).save(path)
        return str(path)


class ImagesTest(ImageCase):
    def test_a_large_image_is_scaled_down(self):
        [image] = images.load([self.file(size=(4000, 1000))])
        self.assertEqual(Image.open(io.BytesIO(image.data)).size, (1600, 400))

    def test_transparent_parts_become_white(self):
        [image] = images.load([self.file(mode="RGBA", color=(0, 0, 0, 0))])
        self.assertGreater(min(Image.open(io.BytesIO(image.data)).getpixel((5, 5))), 250)

    def test_files_that_cannot_be_used(self):
        broken = self.dir / ("broken" + JPG)
        broken.write_bytes(b"not an image")
        text = self.dir / "note.txt"
        text.write_text("x")
        for paths in ([broken], [text], [self.dir / ("missing" + PNG)], [self.file(f"{i}" + PNG) for i in range(4)]):
            with self.assertRaises(images.ImageError):
                images.load(paths)


class SessionImagesTest(ImageCase):
    def setUp(self):
        super().setUp()
        self.path, self.calls = self.dir / "turns.jsonl", []

    def session(self, sees=True):
        def chat(messages, **kwargs):
            self.calls.append(messages)
            return llm.ChatResult(f"提示{len(self.calls)} [1]", "", 0.01, 1, 1)
        log = TutorLog(self.path)
        log._commit = "test"
        return tutor.TutorSession(Retriever(), log=log, chat=chat, can_see=lambda: sees)

    def test_the_image_goes_with_the_question_and_stays_for_the_thread(self):
        s = self.session()
        s.attach([self.file()])
        s.ask("看起來有亮點", "這張圖要注意什麼？")
        s.more()
        s.ask("想法", "旁邊那塊呢？")
        for messages in self.calls:
            sent = [m for m in messages if m.get("images")]
            self.assertEqual([(m["role"], len(m["images"])) for m in sent], [("user", 1)])
        self.assertIn("學生附了 1 張圖片", self.calls[0][1]["content"])
        s.new_question()
        s.ask("想法", "別的問題")
        self.assertNotIn("images", self.calls[-1][1])

    def test_a_question_without_images_is_sent_as_before(self):
        s = self.session()
        s.ask("想法", "問題")
        self.assertEqual(set(self.calls[0][1]), {"role", "content"})
        self.assertNotIn("圖片", self.calls[0][1]["content"].split("學生的想法")[-1])

    def test_a_model_that_cannot_see_gets_no_image(self):
        s = self.session(sees=False)
        with self.assertRaisesRegex(images.ImageError, "看不懂圖片"):
            s.attach([self.file()])
        s.ask("想法", "問題")
        self.assertNotIn("images", self.calls[0][1])

    def test_the_tutor_log_keeps_the_name_and_checksum_only(self):
        s = self.session()
        [image] = s.attach([self.file("板子" + PNG)])
        s.ask("想法", "問題")
        text = self.path.read_text(encoding="utf-8")
        self.assertEqual(json.loads(text)["extras"]["images"], [{"name": "板子" + PNG, "sha256": image.sha256}])
        self.assertNotIn(image.base64()[:60], text)
        self.assertTrue(verify(self.path).ok)

    def test_the_call_log_leaves_the_image_out(self):
        log = self.dir / "calls.jsonl"
        reply = {"message": {"content": "好"}}
        with mock.patch.object(llm, "CALL_LOG", log), mock.patch.object(llm, "_post", return_value=reply) as post:
            llm.chat([{"role": "user", "content": "看圖", "images": ["QUJD" * 50]}])
        self.assertEqual(post.call_args.args[1]["messages"][0]["images"], ["QUJD" * 50])   # the model does get it
        self.assertNotIn("QUJD", log.read_text(encoding="utf-8"))

    def test_can_see_reads_the_capabilities(self):
        for capabilities, expected in ((["completion", "vision"], True), (["completion"], False), (None, False)):
            with mock.patch.object(llm, "_post", return_value={"capabilities": capabilities}):
                self.assertEqual(llm.can_see(config.GENERATION_MODEL), expected)


if __name__ == "__main__":
    unittest.main()
