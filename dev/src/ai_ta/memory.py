"""Memory across questions: the last few finished questions, and a follow-up question that can be searched.

The thread (tutor.py) holds the turns of the question on screen and ends with New question. Memory holds what came
before it, so "那個每天有上限嗎？" still means something. It does two things, both only when the student turns it on:

- ``block`` puts the finished questions, each with the last hint shown for it, into the prompt.
- ``standalone`` rewrites a follow-up into a question that makes sense on its own, for the search only. The
  documents are searched by meaning, and "那個" has none.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol

QUESTIONS = 4             # finished questions kept, oldest dropped first
REWRITE_TOKENS = 80       # one short question
MIN_BOUND = 60            # a rewrite may be up to 3 x max(question length, this) characters

_LABEL = re.compile(r"^[\s*_#>`]*(?:改寫後的?(?:問題)?|搜尋問題|最新的?問題|問題|query|question)[\s*_`]*[:：][\s*_`]*", re.IGNORECASE)
_QUOTES = "\"'`“”‘’「」『』*_ "


class Turn(Protocol):
    question: str
    reply: str


def finished(thread: Sequence[Turn]) -> list[Turn]:
    """One turn per question of a thread, with the last hint shown for it, in the order they were asked."""
    last: dict[str, Turn] = {}
    for turn in thread:
        last.pop(turn.question, None)
        last[turn.question] = turn
    return list(last.values())


def block(turns: Sequence[Turn]) -> str:
    lines = [f"學生的問題：{t.question}\n助教的最後一則提示：{t.reply}" for t in turns]
    return ("學生之前問完的問題。只用來看懂這一題的「它」「那個」「每一個」指的是什麼，不要重新回答；還是看不懂就問學生：\n\n"
            + "\n\n".join(lines))


def rewrite_request(earlier: Sequence[str], question: str, template: str) -> str:
    listed = "\n".join(f"{n}. {q}" for n, q in enumerate(earlier, start=1))
    return template.format(earlier=listed, question=question)


def clean(text: str, question: str) -> str | None:
    """The rewritten question from the model's reply, or None when it is empty or too long to be one question."""
    for line in text.splitlines():
        line = _LABEL.sub("", line.strip()).strip(_QUOTES)
        if line:
            return line if len(line) <= 3 * max(len(question), MIN_BOUND) else None
    return None


def standalone(earlier: Sequence[str], question: str, template: str, ask: Callable[[str], str]) -> str:
    """The question to search with. Any failure falls back to the student's own words: a search that is a little
    worse is better than no answer."""
    if not earlier:
        return question
    try:
        return clean(ask(rewrite_request(earlier, question, template)), question) or question
    except Exception:   # noqa: BLE001 - Ollama errors of any kind; the answer itself will report them
        return question
