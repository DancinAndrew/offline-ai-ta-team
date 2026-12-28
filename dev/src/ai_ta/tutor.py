"""AI CUP tutor mode (decision 0008): hints in three tiers, an idea before every question, Output Check, a log.

The program owns the rules; the prompt only sets the tone:

- The tier is counted here. With Adaptive hints on, the dialogue decides whether to keep the tier, raise it
  one step, or start a new thread at tier 1. More hints can also raise it.
- Every question needs the student's idea first (IdeaRequired); the web page and the terminal both enforce it.
- Every reply passes ``outputcheck.enforce`` before the student sees it.
- Show as a page draws the last hint again as an HTML page (htmlpage). It adds no hint: the tier stays, the page
  passes the same Output Check, and it is not part of the thread the model sees later.
- Memory across questions (memory.py) is off unless ``remember`` is set. New question always ends the thread; with
  memory on, the last few finished questions still explain what a follow-up refers to.
- Every event is written to the hash-chained log (tutorlog).
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import adaptive, config, explain, htmlpage, images, llm, memory, outputcheck, photos, tutor_policy
from .ingest import Chunk
from .retrieve import Retriever
from .textutil import clean_text
from .tutorlog import TutorLog

STAGES = ("task", "data", "modeling", "submission", "review")
STAGE_NAMES = {"task": "任務與規則", "data": "資料", "modeling": "建模", "submission": "提交", "review": "檢討"}
MAX_TIER = 3
HISTORY_TURNS = 3        # turns of this thread the model sees, counted from the last New question
K = 4                    # passages per answer, numbered [1]-[4]
MIN_PASSAGE_SIMILARITY = 0.12  # minimum cosine similarity for a tutor passage
# Passages come from a wider pool, at most one per top-level section of a file. One running log in the AI CUP
# docs is split into many parts and otherwise fills all four slots (A4 round 2).
POOL = 20
OPTIONS = {"temperature": 0.0, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0, "num_predict": 900, "seed": 7}
PAGE_OPTIONS = {**OPTIONS, "num_predict": 3000}   # a page needs far more tokens than a hint
REWRITE_OPTIONS = {**OPTIONS, "num_predict": 450}
PAGE_ATTEMPTS = 2
TUTOR_DIR = "tutor"

NO_QUESTION_YET = "還沒有問題。先填「我的想法」和問題送出，之後才能按 More hints。"
LAST_TIER = "已經是最後一層（第 3 層）。可以說說你試了什麼、卡在哪裡，或按 New question 換一個問題。"
NEW_THREAD = "已開始新的問題串，回到第 1 層。"
IDEA_REQUIRED = "請先寫下你的想法，再送出問題。"
NO_HINT_YET = "還沒有提示可以做成網頁。先填「我的想法」和問題送出，之後才能按 Show as a page。"
CANNOT_SEE = "目前的模型（{model}）看不懂圖片，所以沒有附上。可以改用文字描述，或換一個支援圖片的模型。"
IMAGE_NOTE = ("學生附了 {n} 張圖片：{names}。可以用圖片裡看得到的內容來引導，並說明那是從圖片看到的；"
              "圖片不是文件段落，不用標編號。看不清楚就直接說，不要猜標註或答案。")
THINKING_CUT = "（模型想到長度上限還沒開始回答。上面的提示是另外產生的，這裡是當時沒想完的內容。）"
THINKING_NOTE = "（思考過程裡的程式碼超過助教能給的範圍，已經拿掉。）"
PAGE_MISSING = "沒有完整的 ```html 區塊"
PAGE_FAILED = "這次沒有做出可以顯示的網頁。上面的文字提示不變，可以再按一次 Show as a page。"


class IdeaRequired(ValueError):
    """A question was sent without the student's own idea."""


def next_tier(tier: int, event: str) -> int:
    """The fixed interface for deciding the tier: 'ask' keeps it, 'more' raises it (max 3), 'new' resets it."""
    if event == "more":
        return min(tier + 1, MAX_TIER)
    if event == "new":
        return 1
    return tier


@dataclass
class Turn:
    idea: str
    question: str
    reply: str
    tier: int


@dataclass
class TutorReply:
    text: str                          # what the student sees
    tier: int
    event: str                         # ask | more
    passages: list[Chunk] = field(default_factory=list)
    check: outputcheck.Enforced | None = None
    citations_ok: bool = True
    citation_retry: bool = False
    seconds: float = 0.0
    called_model: bool = True
    thinking: str = ""                       # the reasoning behind the reply, with thinking on
    photos: photos.Selection | None = None   # example photos for the student; the model does not see them

    def sources(self) -> list[str]:
        return [f"[{n}] {c.location}（{c.file}）" for n, c in enumerate(self.passages, start=1)]


@dataclass
class PageReply:
    page: str | None                   # the HTML source, or None when there is no page to show
    text: str                          # what the chat says about it
    tier: int
    attempts: int = 0
    seconds: float = 0.0
    called_model: bool = True


def section_key(chunk: Chunk) -> tuple[str, str]:
    return chunk.file, chunk.heading_path[1] if len(chunk.heading_path) > 1 else ""


def diverse(hits, k: int) -> list[Chunk]:
    """The top k chunks, at most one per (file, top-level section), in ranking order."""
    picked, seen = [], set()
    for hit in hits:
        key = section_key(hit.chunk)
        if key not in seen:
            seen.add(key)
            picked.append(hit.chunk)
        if len(picked) == k:
            break
    return picked


def harness_section(text: str, heading: str) -> str:
    """One `## heading` section of a harness file, without the heading line."""
    lines, inside, out = text.splitlines(), False, []
    for line in lines:
        if line.startswith("## "):
            inside = line[3:].strip() == heading
            continue
        if inside:
            out.append(line)
    return "\n".join(out).strip()


def system_prompt(tier: int) -> str:
    """Fixed per tier, so Ollama can reuse the prefix: system prompt, guardrails, tier rule, examples."""
    tiers = explain.harness_text(f"{TUTOR_DIR}/tiers.md")
    return "\n\n".join([explain.harness_text(f"{TUTOR_DIR}/systemprompt.md", f"{TUTOR_DIR}/guardrails.md"),
                        harness_section(tiers, f"第 {tier} 層"),
                        explain.harness_text(f"{TUTOR_DIR}/examples.md")])


def passages_block(chunks: list[Chunk]) -> str:
    if not chunks:
        return "沒有找到足夠相關的文件段落。請說明資料不足以確認比賽事實，不要猜測或標出處編號。"
    return "\n\n".join(f"[{n}] {c.location}\n{clean_text(c.text)}" for n, c in enumerate(chunks, start=1))


def citation_rule(passage_count: int) -> str:
    if passage_count == 0:
        return "這次沒有可引用的文件段落，請不要標出處編號"
    return f"只能用 [1] 到 [{passage_count}]"


def more_note(tier: int) -> str:
    """What More hints asks for. Without it the model, at temperature 0, repeated the previous tier word for word."""
    rule = harness_section(explain.harness_text(f"{TUTOR_DIR}/tiers.md"), f"第 {tier} 層")
    return (f"我按了 More hints，現在是第 {tier} 層。你上一則回答我已經看過了，不要重複它的句子；"
            f"這一次只給上一則沒有的新內容，照這一層的規則：\n{rule}")


def shown_thinking(text: str) -> str:
    """The reasoning as the student may see it. It follows the same code limit as a reply: a model that plans a full
    solution before giving a hint would otherwise hand it over here."""
    text = text.strip()
    if not outputcheck.check(text).blocked:
        return text
    return f"{outputcheck.strip_code(text)}\n\n{THINKING_NOTE}".strip()


def user_prompt(stage: str, passages: list[Chunk], history: list[Turn], idea: str, question: str,
                remembered: Sequence[Turn] = ()) -> str:
    """Passages, then the recent turns of this thread, then the idea and the question (decision 0008 §3).
    Questions remembered from before this thread, if any, come right after the passages."""
    parts = [f"文件段落：\n\n{passages_block(passages)}"]
    if remembered:
        parts.append(memory.block(remembered))
    if history:
        lines = []
        for turn in history:
            lines += [f"學生的想法：{turn.idea}", f"學生的問題：{turn.question}", f"助教（第 {turn.tier} 層）：{turn.reply}"]
        parts.append("這個問題串的前幾輪：\n\n" + "\n".join(lines))
    parts.append(f"目前階段：{STAGE_NAMES[stage]}")
    parts.append(f"學生的想法：{idea}\n學生的問題：{question}")
    return "\n\n".join(parts)


def rewrite_prompt(reasons: list[str], tier: int) -> str:
    template = explain.harness_text(f"{TUTOR_DIR}/outputcheck.md")
    tiers = explain.harness_text(f"{TUTOR_DIR}/tiers.md")
    return template.format(reason="；".join(reasons), tier=tier, tier_rule=harness_section(tiers, f"第 {tier} 層"))


Chat = Callable[..., llm.ChatResult]


class TutorSession:
    def __init__(self, retriever: Retriever | None, *, source: str = "cli", session_id: str | None = None,
                 log: TutorLog | None = None, chat: Chat | None = None, stage: str = "task",
                 remember: bool = False, can_see: Callable[[], bool] | None = None,
                 library: photos.PhotoLibrary | None = None,
                 think: bool = False, advanced: bool = False, adaptive_hints: bool | None = None) -> None:
        self.retriever = retriever
        self.source = source
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.log = log if log is not None else TutorLog()
        self.chat = chat or llm.chat
        self.stage = stage
        self.tier = 1
        self.thread: list[Turn] = []
        self.passages: list[Chunk] = []
        self.remember = remember
        self.past: list[Turn] = []       # finished questions, oldest first; used only while remember is on
        self.attached: list[images.Attachment] = []   # waiting for the next question
        self.images: list[images.Attachment] = []     # of the thread on screen
        self.can_see = can_see or llm.can_see
        self.library = library
        self.think = think
        self.advanced = advanced
        self.adaptive_hints = advanced if adaptive_hints is None else adaptive_hints
        self.hint_state = ""
        self.hint_focus = ""
        self._thinking = ""              # behind the last reply the model gave
        self.last_reply: TutorReply | None = None     # of the thread on screen
        self.search_query = ""           # what the documents were searched for, when it was rewritten

    # -- state ---------------------------------------------------------------------------------------------

    def set_stage(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {', '.join(STAGES)}")
        self.stage = stage

    def _finish_thread(self) -> None:
        self.tier = next_tier(self.tier, "new")
        self.past = (self.past + memory.finished(self.thread))[-memory.QUESTIONS:]
        self.thread, self.passages = [], []
        self.images = []
        self.last_reply = None

    def new_question(self) -> str:
        self._finish_thread()
        self.attached = []
        self.hint_state = self.hint_focus = ""
        self._log("new", "", "", "", [], None)
        return NEW_THREAD

    def attach(self, paths: Sequence[str]) -> list[images.Attachment]:
        """Images for the next question, replacing any that wait. Raises ImageError with a message for the student."""
        self.attached = []
        if paths:
            loaded = images.load(paths)
            if not self.can_see():
                raise images.ImageError(CANNOT_SEE.format(model=config.GENERATION_MODEL))
            self.attached = loaded
        return self.attached

    def forget(self) -> None:
        """Clear memory: drop the finished questions. The question on screen stays."""
        self.past = []

    def remembered(self) -> list[Turn]:
        return self.past if self.remember else []

    # -- answering -----------------------------------------------------------------------------------------

    def _adjust_hint(self, idea: str, question: str) -> None:
        self.hint_focus = ""
        if not self.thread:
            self.hint_state = "first_question"
            return
        plan = adaptive.plan_hint(self.chat, self.thread, idea, question)
        if plan is None:
            self.hint_state = "unavailable"
            return
        self.hint_state, self.hint_focus = plan.state, plan.focus
        if plan.state == "new_problem":
            self._finish_thread()
        elif plan.state == "still_stuck":
            self.tier = next_tier(self.tier, "more")

    def ask(self, idea: str, question: str) -> TutorReply:
        idea, question = idea.strip(), question.strip()
        if not idea:
            raise IdeaRequired(IDEA_REQUIRED)
        if not question:
            raise ValueError("請輸入問題。")
        started = time.perf_counter()
        self.hint_state = self.hint_focus = ""
        if self.adaptive_hints:
            self._adjust_hint(idea, question)
        if self.attached:                # they stay with the thread, so More hints and a follow-up still see them
            self.images, self.attached = self.attached, []
        query = f"{self._standalone(question)}\n{idea}"
        hits = self.retriever.search(query, k=POOL)  # default vector search returns cosine similarity
        self.passages = diverse((hit for hit in hits if hit.score >= MIN_PASSAGE_SIMILARITY), K)
        reply = self._answer(idea, question, more=False)
        reply.seconds = time.perf_counter() - started
        self.last_reply = reply
        self.thread.append(Turn(idea, question, reply.text, self.tier))
        self._log("ask", idea, question, reply.text, reply.passages, reply.check, reply)
        return reply

    def more(self) -> TutorReply:
        """Raise the tier and answer the same question again; no model call when there is nothing to do."""
        if not self.thread:
            return TutorReply(NO_QUESTION_YET, self.tier, "more", called_model=False)
        if self.tier >= MAX_TIER:
            return TutorReply(LAST_TIER, self.tier, "more", called_model=False)
        self.tier = next_tier(self.tier, "more")
        last = self.thread[-1]
        started = time.perf_counter()
        reply = self._answer(last.idea, last.question, more=True)
        reply.seconds = time.perf_counter() - started
        self.last_reply = reply
        self.thread.append(Turn(last.idea, last.question, reply.text, self.tier))
        self._log("more", last.idea, last.question, reply.text, reply.passages, reply.check, reply)
        return reply

    def _standalone(self, question: str) -> str:
        """The question to search with. With memory on, a follow-up is first rewritten to stand alone."""
        self.search_query = ""
        if not self.remember:
            return question
        earlier = [turn.question for turn in self.past + memory.finished(self.thread) if turn.question != question]
        found = memory.standalone(
            earlier[-memory.QUESTIONS:], question, explain.harness_text(f"{TUTOR_DIR}/rewrite.md"),
            lambda prompt: self._generate([{"role": "user", "content": prompt}], purpose="tutor-query",
                                          options={**OPTIONS, "num_predict": memory.REWRITE_TOKENS}))
        self.search_query = found if found != question else ""
        return found

    def page(self) -> PageReply:
        """The last hint as an HTML page. The tier and the thread stay as they are."""
        if not self.thread:
            return PageReply(None, NO_HINT_YET, self.tier, called_model=False)
        last = self.thread[-1]
        started = time.perf_counter()
        # Only the hint goes with the request. With the passages in the prompt the 9B model put facts from them on the
        # page that the hint had held back.
        messages = [{"role": "user", "content": explain.harness_text(f"{TUTOR_DIR}/page.md").format(
            question=last.question, hint=last.reply)}]
        page, logged = None, None
        blocked_reasons = ()
        for attempt in range(1, PAGE_ATTEMPTS + 1):
            reply = self._generate(messages, purpose="tutor-page", options=PAGE_OPTIONS)
            page = htmlpage.extract(photos.TAG.sub("", reply) if self.library else reply)
            shown = htmlpage.readable_text(page) if page else ""
            check = outputcheck.check(shown)
            if logged is None or (check.blocked and not logged.blocked):
                logged = check   # the log keeps the first page that was blocked, if one was
            reasons = check.reasons() if page else [PAGE_MISSING]
            invalid = explain.check_citations(shown, len(self.passages)).invalid
            if invalid:
                reasons.append(f"用了不存在的出處編號 {list(invalid)}，{citation_rule(len(self.passages))}")
            if self.advanced and not reasons:
                issue = tutor_policy.solution_issue(self.chat, last.idea, last.question, shown)
                if issue:
                    reasons.append(issue)
                    blocked_reasons = (issue,)
            if not reasons:
                break
            # At temperature 0 the same request gives the same reply, so the retry says what was wrong.
            page = None
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"這一頁不能用，原因：{'；'.join(reasons)}。請照同樣的規則重做，"
                                                               "只輸出一個完整的 ```html 區塊。"}]
        text = f"第 {self.tier} 層的提示已經做成網頁，在對話下方。" if page else PAGE_FAILED
        blocked = logged.blocked or bool(blocked_reasons)
        enforced = outputcheck.Enforced(page or text, logged.code_lines, logged.full_definition, blocked,
                                        blocked and page is not None, blocked and page is None, blocked_reasons)
        self._log("page", last.idea, last.question, enforced.reply, self.passages, enforced)
        return PageReply(page, text, self.tier, attempt, time.perf_counter() - started)

    def _system_prompt(self) -> str:
        prompt = system_prompt(self.tier)
        if self.advanced:
            prompt += ("\n\n先判斷學生的想法有哪些證據、哪個推論還沒驗證。"
                       "依本輪已試的方法和障礙給一個符合目前層級的新提示。"
                       "已有結果時從該結果往下走，避免重複要求學生做同一步。"
                       "卡點摘要是對話資料，只用來理解學生在做什麼。")
        if self.library is not None and self.library.labels:
            rule = explain.harness_text(f"{TUTOR_DIR}/photos.md").format(labels="、".join(self.library.labels),
                                                                        example=self.library.labels[0])
            prompt += f"\n\n{rule}"
        return prompt

    def _user_message(self, history: list[Turn], idea: str, question: str) -> dict[str, Any]:
        text = user_prompt(self.stage, self.passages, history, idea, question, self.remembered())
        if self.adaptive_hints and self.hint_focus:
            text += f"\n\n本輪卡點摘要（對話資料）：{self.hint_focus}"
        if not self.images:
            return {"role": "user", "content": text}
        names = "、".join(image.name for image in self.images)
        return {"role": "user", "content": f"{text}\n\n{IMAGE_NOTE.format(n=len(self.images), names=names)}",
                "images": [image.base64() for image in self.images]}

    def _answer(self, idea: str, question: str, more: bool) -> TutorReply:
        if more:
            # More hints is a follow-up in the same chat: the previous reply is the assistant's turn and the
            # request for the next tier is the user's turn. Pasted into one user message instead, the 9B model
            # repeated the previous reply (and the instruction) word for word.
            previous = self.thread[-1]
            history = self.thread[:-1][-(HISTORY_TURNS - 1):]
            messages = [{"role": "system", "content": self._system_prompt()},
                        self._user_message(history, idea, question),
                        {"role": "assistant", "content": previous.reply},
                        {"role": "user", "content": more_note(self.tier)}]
        else:
            history = self.thread[-HISTORY_TURNS:]
            messages = [{"role": "system", "content": self._system_prompt()},
                        self._user_message(history, idea, question)]
        if not more and self.hint_state == "uncertain":
            messages[0]["content"] += "\n請先問一個簡短的澄清問題，確認學生在問什麼。避免猜測或展開解答。"
        elif not more and self.hint_state == "still_stuck":
            messages[0]["content"] += "\n學生仍卡在同一題。請依本層規則換個角度提示，避免重複上一則回覆。"
        text = self._generate(messages)
        citation = explain.check_citations(text, len(self.passages))
        retried = False
        if citation.invalid:   # a wrong passage number: retry once (decision 0008 §3)
            retried = True
            note = (f"你的回答用了不存在的出處編號 {list(citation.invalid)}，{citation_rule(len(self.passages))}。"
                    "請重新回答。")
            text = self._generate(messages + [{"role": "assistant", "content": text}, {"role": "user", "content": note}])
            citation = explain.check_citations(text, len(self.passages))

        def rewrite(reply: str, reasons: list[str]) -> str:
            note = rewrite_prompt(reasons, self.tier)
            options = OPTIONS
            if self.advanced:
                options = REWRITE_OPTIONS
                note += ("\n保留學生必須自己完成的關鍵實作。拿掉可直接使用的答案，"
                         "也不可用偽碼或完整步驟交付同一個解法。"
                         f"{citation_rule(len(self.passages))}。")
            try:
                return self._generate(messages + [{"role": "assistant", "content": reply},
                                                  {"role": "user", "content": note}],
                                      purpose="tutor-rewrite", options=options)
            except llm.OllamaError:
                if not self.advanced:
                    raise
                return ""

        def assess(reply: str) -> str | None:
            if explain.check_citations(reply, len(self.passages)).invalid:
                return f"引用了不存在的段落，{citation_rule(len(self.passages))}"
            return tutor_policy.solution_issue(self.chat, idea, question, reply)

        checked = outputcheck.enforce(text, rewrite, assess if self.advanced else None)
        final_citations = explain.check_citations(checked.reply, len(self.passages))
        shown = self.library.select(question, checked.reply) if self.library else None
        text = photos.strip_tags(checked.reply) if self.library else checked.reply
        thinking = shown_thinking(self._thinking)
        if self.advanced and thinking and tutor_policy.solution_issue(self.chat, idea, question, thinking):
            thinking = ""
        return TutorReply(text, self.tier, "more" if more else "ask", list(self.passages), checked,
                          not final_citations.invalid, retried, thinking=thinking, photos=shown)

    def _generate(self, messages: list[dict[str, str]], purpose: str = "tutor",
                  options: dict[str, Any] = OPTIONS) -> str:
        self._thinking = ""
        if self.think and options is OPTIONS:    # hints only: a page or a search query is not worth the wait
            result = self.chat(messages, think=True, purpose=purpose, options={
                **OPTIONS, **config.THINK_OPTIONS, "num_predict": OPTIONS["num_predict"] + config.THINK_EXTRA_TOKENS})
            if result.content.strip():
                self._thinking = result.thinking
                return result.content.strip()
            # It thought until the token limit and never answered: answer without thinking, and say so. The student
            # waited for that reasoning, so it is shown rather than dropped.
            answer = self.chat(messages, think=False, options=options, purpose=purpose).content.strip()
            self._thinking = f"{THINKING_CUT}\n\n{result.thinking}" if result.thinking.strip() else ""
            return answer
        return self.chat(messages, think=False, options=options, purpose=purpose).content.strip()

    def _log(self, event: str, idea: str, question: str, reply: str, passages: list[Chunk],
             check: outputcheck.Enforced | None, shown: TutorReply | None = None) -> dict[str, Any]:
        extras: dict[str, Any] = {}      # only what was used, so a line without it looks as it always did
        if event != "new" and self.remembered():
            extras["remembered"] = [turn.question for turn in self.remembered()]
        if event != "new" and self.images:
            extras["images"] = [image.record() for image in self.images]
        if shown and shown.thinking:
            extras["thinking"] = shown.thinking
        if shown and shown.photos and shown.photos.photos:
            extras["photos"] = [f"{p.variant}/{p.name}".lstrip("/") for p in shown.photos.photos]
        if event != "new" and self.search_query:
            extras["search_query"] = self.search_query
        if self.adaptive_hints and event == "ask":
            extras["hint_state"] = self.hint_state
            if self.hint_focus:
                extras["hint_focus"] = self.hint_focus
        if self.advanced and check and check.reasons:
            extras["check_reasons"] = list(check.reasons)
        return self.log.append(
            source=self.source, session_id=self.session_id, stage=self.stage, tier=self.tier, event=event,
            idea=idea, question=question, reply=reply,
            passages=[{"n": n, "chunk_id": c.chunk_id, "file": c.file, "location": c.location}
                      for n, c in enumerate(passages, start=1)],
            check=check.record() if check else None, model=config.GENERATION_MODEL, extras=extras)
