"""Show as a page: a hint as one HTML page (a diagram, table or labelled steps), checked and shown in a sandbox.

- ``extract`` takes the page out of the model's reply.
- ``readable_text`` is what a student can read on the page, in the form ``outputcheck.check`` counts, so a page
  cannot carry more code than a text reply may.
- ``frame`` wraps the page for the web page. The sandbox allows nothing and the content policy blocks every
  request, so the page works offline and cannot reach the page around it. Scripts stay off for a second reason:
  a script could write code on the page that the Output Check never saw.
"""

from __future__ import annotations

import re
from html import escape
from html.parser import HTMLParser

FRAME_HEIGHT = 520
FRAME_TITLE = "助教提示的網頁圖解"
# Goes before the page, so it applies to all of it. A link opens in a new window, which the sandbox does not allow.
HEAD = ('<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
        'style-src \'unsafe-inline\'; img-src data:"><base target="_blank">')

_OPEN = re.compile(r"^[ \t]*(```|~~~)[ \t]*html\b.*$", re.IGNORECASE | re.MULTILINE)
_WHOLE = re.compile(r"<(?:!doctype\s+html|html)\b.*</html\s*>", re.IGNORECASE | re.DOTALL)
_HIDDEN = {"style", "script", "title", "template"}
_LINES = {"p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table", "section", "article", "header", "footer",
          "figure", "figcaption", "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "summary", "text", "tspan"}


def extract(reply: str) -> str | None:
    """The page in the reply: a closed ```html block, or a whole <html> document. None if there is none, or if it
    was cut off before it ended."""
    opened = _OPEN.search(reply)
    if opened:
        body = reply[opened.end():]
        closed = re.search(rf"^[ \t]*{opened.group(1)}[ \t]*$", body, re.MULTILINE)
        if closed:
            return body[:closed.start()].strip() or None
    whole = _WHOLE.search(reply)
    return whole.group(0) if whole else None


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.hidden = 0
        self.code_depth = 0
        self.code: list[str] = []
        self.is_pre = False

    def _add(self, text: str) -> None:
        (self.code if self.code_depth else self.out).append(text)

    def handle_starttag(self, tag, attrs) -> None:
        if tag in _HIDDEN:
            self.hidden += 1
        elif tag in ("pre", "code"):
            self.code_depth += 1
            self.is_pre = self.is_pre or tag == "pre"
        elif tag in _LINES:
            self._add("\n")

    def handle_endtag(self, tag) -> None:
        if tag in _HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        elif tag in ("pre", "code") and self.code_depth:
            self.code_depth -= 1
            if not self.code_depth:
                self._end_code()
        elif tag in _LINES:
            self._add("\n")

    def handle_data(self, data) -> None:
        if not self.hidden:
            self._add(data)

    def _end_code(self) -> None:
        # A block of code becomes a fenced block. One term in <code>, such as a metric's name, stays in its sentence,
        # as `term` does in a text reply.
        text = "".join(self.code).strip("\n")
        if self.is_pre or "\n" in text.strip():
            text = re.sub(r"```|~~~", "'''", text)   # a fence inside the block would end it early
            self.out.append(f"\n```\n{text}\n```\n")
        else:
            self.out.append(text)
        self.code, self.is_pre = [], False

    def close(self) -> None:
        super().close()
        if self.code_depth:   # <pre> that never closes still shows its text
            self.code_depth = 0
            self._end_code()


def readable_text(page: str) -> str:
    """The text a student can read on the page, with its code blocks fenced."""
    reader = _Reader()
    reader.feed(page)
    reader.close()
    return "".join(reader.out).strip()


def frame(page: str, height: int = FRAME_HEIGHT) -> str:
    """The page in an <iframe> with no scripts, no requests, no forms, no pop-ups and no access to its parent."""
    return (f'<iframe sandbox="" title="{FRAME_TITLE}" srcdoc="{escape(HEAD + page, quote=True)}" '
            f'style="width:100%;height:{height}px;border:1px solid #d0d7de;border-radius:8px;background:#fff"></iframe>')
