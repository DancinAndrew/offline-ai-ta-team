"""One page with the tutor's answers next to Claude's, for the stage-2 comparison: marks, causes and every question.

    ../.venv/bin/python dev/tools/compare_page.py SET.jsonl RUN.jsonl CLAUDE.jsonl OUT.html [--marks MARKS.jsonl]

SET     id, stage, idea, question           the questions, as for `ai_ta eval-tutor --set`
RUN     what `ai_ta eval-tutor` wrote       the tutor's replies, one per tier
CLAUDE  id, answer                          the answers to the same questions
MARKS   id, mark, cause, note               optional; mark is correct, partly or wrong, about the tutor's answer

The answers restate AI CUP material, so OUT must be a place git does not track, such as dev/eval/private/aicup/, or
outside the repo; anything else is refused. The page is one file with no scripts and no outside requests.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MARKS = {"correct": "Correct", "partly": "Partly correct", "wrong": "Wrong"}
STYLE = """body{font:16px/1.6 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:24px;color:#1f2937}
h1{font-size:26px}h2{font-size:20px;margin-top:32px}table{border-collapse:collapse}td,th{border:1px solid #d6dbe1;padding:6px 12px;text-align:left}
details{border:1px solid #d6dbe1;border-radius:8px;margin:12px 0;padding:10px 16px}summary{cursor:pointer;font-weight:600}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.answer{white-space:pre-wrap;overflow-wrap:anywhere}
.mark{border-radius:6px;padding:1px 8px;margin-right:8px;font-size:14px;background:#e5e7eb}.correct{background:#c8ecd2}.partly{background:#fdeab8}.wrong{background:#f8cccc}
@media(max-width:760px){.pair{grid-template-columns:1fr}}"""


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def is_published(path: Path, repo: Path = REPO) -> bool:
    """Whether git would track a file at this path: inside the repo and not ignored."""
    path = path.resolve()
    if not path.is_relative_to(repo.resolve()):
        return False
    return subprocess.run(["git", "-C", str(repo), "check-ignore", "-q", str(path)]).returncode != 0


def join(questions: list[dict], run: list[dict], claude: list[dict], marks: list[dict]) -> list[dict]:
    """One row per question both sides answered; a question missing on one side is an error, not a silent gap."""
    replies = {row["id"]: row["replies"] for row in run if "replies" in row}
    answers = {row["id"]: row["answer"] for row in claude if "answer" in row}
    marked = {row["id"]: row for row in marks}
    ids = {q["id"] for q in questions}
    missing = sorted((ids - set(replies)) | (ids - set(answers)))
    if missing:
        raise SystemExit(f"compare_page: no answer from one side for {', '.join(missing)}")
    unknown = sorted({row["mark"] for row in marks} - set(MARKS)) + sorted(set(marked) - ids)
    if unknown:
        raise SystemExit(f"compare_page: unknown mark or question id in the marks: {', '.join(unknown)}")
    return [{**q, "replies": replies[q["id"]], "claude": answers[q["id"]], **marked.get(q["id"], {})} for q in questions]


def count_table(title: str, counts: Counter) -> str:
    rows = "".join(f"<tr><td>{escape(name)}</td><td>{n}</td></tr>" for name, n in counts.most_common())
    return f"<h2>{title}</h2><table>{rows}</table>" if counts else ""


def card(row: dict) -> str:
    mark = row.get("mark")
    badge = f'<span class="mark {mark}">{MARKS[mark]}</span>' if mark else ""
    tiers = "\n\n".join(f"[Tier {r['tier']}]\n{r['text']}" for r in row["replies"])
    cause = f"<p><b>Cause:</b> {escape(row['cause'])}</p>" if row.get("cause") else ""
    note = f"<p><b>Note:</b> {escape(row['note'])}</p>" if row.get("note") else ""
    return (f"<details><summary>{badge}{escape(row['id'])} ({escape(row['stage'])}): {escape(row['question'])}</summary>"
            f"<p><b>Student's idea:</b> {escape(row['idea'])}</p>{cause}{note}<div class=\"pair\">"
            f'<div><h3>AI TA</h3><div class="answer">{escape(tiers)}</div></div>'
            f'<div><h3>Claude</h3><div class="answer">{escape(row["claude"])}</div></div></div></details>')


def render(rows: list[dict]) -> str:
    marks = Counter(MARKS[r["mark"]] for r in rows if r.get("mark"))
    causes = Counter(r["cause"] for r in rows if r.get("cause"))
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>AI TA and Claude</title><style>{STYLE}</style></head><body>'
            f"<h1>AI TA and Claude: {len(rows)} questions</h1>"
            f"{count_table('Marks for the AI TA', marks)}{count_table('Why it fell short', causes)}"
            f"<h2>Questions</h2>{''.join(card(r) for r in rows)}</body></html>")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("set", "run", "claude", "out"):
        parser.add_argument(name)
    parser.add_argument("--marks")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if is_published(out):
        raise SystemExit(f"compare_page: git would track {out}; write it under dev/eval/private/aicup/ or outside the repo")
    rows = join(read_jsonl(args.set), read_jsonl(args.run), read_jsonl(args.claude), read_jsonl(args.marks) if args.marks else [])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(rows), encoding="utf-8")
    print(f"saved {out} ({len(rows)} questions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
