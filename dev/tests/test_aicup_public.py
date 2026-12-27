"""The public notes and their question sets: readable from this repo alone, with every gold section present."""

import json
import re
import unittest

from ai_ta import config, index, ingest

KB = "aicup-public"
SETS = ("aicup-public.jsonl", "aicup-public-followups.jsonl")


def rows(name):
    return [json.loads(line) for line in (config.EVAL_DIR / name).read_text(encoding="utf-8").splitlines()]


class PublicNotesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = ingest.load_chunks(ingest.load_manifest(config.manifest_path(KB)), config.source_root(KB))

    def test_the_notes_are_the_only_source(self):
        self.assertEqual({c.file for c in self.chunks}, {"data/knowledge/aicup-public.md"})

    def test_every_gold_section_exists(self):
        known = {c.chunk_id for c in self.chunks if c.chunking == "heading"}
        for name in SETS:
            for row in rows(name):
                self.assertTrue(row["gold"], row["id"])
                self.assertLessEqual(set(row["gold"]), known, row["id"])

    def test_ids_are_unique(self):
        ids = [row["id"] for name in SETS for row in rows(name)]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_scores_or_addresses(self):
        text = (config.REPO_ROOT / "data/knowledge/aicup-public.md").read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"\d\.\d{3,}|\S@\S", text))

    def test_it_uses_the_aicup_query_and_keeps_results_private(self):
        self.assertEqual(index.query_text("qwen3-embedding:0.6b", "q", KB), index.query_text("qwen3-embedding:0.6b", "q", "aicup"))
        self.assertIn("private", config.runs_dir(KB).parts)
        self.assertEqual(config.source_root("aicup"), config.VAULT_ROOT)


if __name__ == "__main__":
    unittest.main()
