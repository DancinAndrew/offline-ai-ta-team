"""Does rewriting a follow-up question help the search? Scores three queries for each question of a set file.

    alone:     the follow-up as typed
    joined:    the earlier questions and the follow-up together (no model call)
    rewritten: what the tutor searches with when memory is on (memory.standalone)

A hit is any gold section in the top k. The set holds id, earlier (list), question and gold (heading chunk ids).

    PYTHONPATH=dev/src ../.venv/bin/python dev/tools/followup_eval.py [--set FILE] [--kb aicup-public]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ai_ta import config, explain, index, llm, memory, tutor
from ai_ta.retrieve import Retriever

DEFAULT_SET = config.EVAL_DIR / "aicup-public-followups.jsonl"
CUTOFFS = (1, tutor.K)


def rank_of(retriever: Retriever, query: str, gold: list[str]) -> int | None:
    hits = retriever.search(query, k=max(CUTOFFS))
    return next((n for n, hit in enumerate(hits, start=1) if hit.chunk.chunk_id in gold), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default=str(DEFAULT_SET))
    parser.add_argument("--kb", default="aicup-public", choices=config.KNOWLEDGE_BASES)
    args = parser.parse_args()
    items = [json.loads(line) for line in Path(args.set).read_text(encoding="utf-8").splitlines() if line.strip()]
    retriever = Retriever(index.connect(config.index_path(args.kb)), kb=args.kb)
    template = explain.harness_text(f"{tutor.TUTOR_DIR}/rewrite.md")
    options = {**tutor.OPTIONS, "num_predict": memory.REWRITE_TOKENS}

    def ask(prompt: str) -> str:
        return llm.chat([{"role": "user", "content": prompt}], options=options, purpose="tutor-query").content

    ranks: dict[str, list[int | None]] = {"alone": [], "joined": [], "rewritten": []}
    for item in items:
        rewritten = memory.standalone(item["earlier"], item["question"], template, ask)
        queries = {"alone": item["question"], "joined": "\n".join([*item["earlier"], item["question"]]), "rewritten": rewritten}
        for name, query in queries.items():
            ranks[name].append(rank_of(retriever, query, item["gold"]))
        print(f"{item['id']}: {item['question']} -> {rewritten}  " + "  ".join(f"{n} {r[-1] or 'miss'}" for n, r in ranks.items()))
    print(f"\n{len(items)} questions, kb {args.kb}, {config.EMBEDDING_MODEL}, {config.GENERATION_MODEL}")
    for name, found in ranks.items():
        print(f"{name:10}" + "".join(f"  top {k}: {sum(bool(r) and r <= k for r in found)}/{len(items)}" for k in CUTOFFS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
