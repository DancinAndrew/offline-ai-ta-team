"""The review session on a local web page (Gradio), built to work offline (decision 0007, architecture §7).

Network features are off: analytics and the version check (GRADIO_ANALYTICS_ENABLED, set before Gradio
is imported), public share links, server-side rendering, run history, and the footer. The default theme's
fonts and KaTeX ship inside the package. The server listens on 127.0.0.1 only and serves files only from
the folders the notes' slide links point to.
"""

from __future__ import annotations

import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

from urllib.parse import quote  # noqa: E402

import gradio as gr  # noqa: E402

from . import config, htmlpage, images, index, llm, memory, photos, review, tutor  # noqa: E402
from .ingest import PageLink  # noqa: E402
from .retrieve import Retriever  # noqa: E402
from .textutil import clean_text  # noqa: E402
from .tutorlog import TutorLog  # noqa: E402

LATEX = [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]
QUICK = ("開始", "下一題", "提示", "放棄", "進度")
FONTS = ["Source Sans Pro", "PingFang TC", "Noto Sans TC", "system-ui", "sans-serif"]
CSS = ".status { font-size: 0.9em; }"
TUTOR_TAB = "AI CUP 引導"
NO_AICUP_INDEX = "還沒有 AI CUP 的索引。先執行 `python -m ai_ta index --kb aicup` 和 `python -m ai_ta embed --kb aicup`，再重新開啟網頁。"
SOURCE_PREVIEW_CHARS = 1500


def message_text(content) -> str:
    """The text of a chat message. Gradio 6 hands back [{'text': ..., 'type': 'text'}], not a plain string;
    turning that list into a string sent the wrapper to the session, so commands like 「放棄」 never matched."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        return "".join(message_text(part) for part in content if not isinstance(part, dict) or
                       part.get("type", "text") == "text")
    return ""


def page_url(link: PageLink) -> str:
    """Opens the slide PDF at the cited page in the browser's own viewer."""
    path = (config.VAULT_ROOT / link.pdf).resolve()
    return f"/gradio_api/file={quote(str(path))}#page={link.page}"


def slide_folders(retriever: Retriever) -> list[str]:
    return sorted({str((config.VAULT_ROOT / link.pdf).resolve().parent)
                   for chunk in retriever.chunks.values() for link in chunk.page_links})


def tier_status(tier: int) -> str:
    return f"**目前層級：第 {tier} 層**（{('方向', '具體提示', '短範例')[tier - 1]}）"


def sources_markdown(reply: tutor.TutorReply) -> str:
    """The cited passages in full, shown in the page. The AI CUP folder is not served (architecture §7), and
    the text sits in a code block so no link or image in it is rendered or fetched."""
    if not reply.passages:
        return "（沒有出處）"
    parts = []
    for n, chunk in enumerate(reply.passages, start=1):
        text = clean_text(chunk.text)[:SOURCE_PREVIEW_CHARS].replace("```", "ˋˋˋ")
        parts.append(f"**[{n}] {chunk.location}**  \n`{chunk.file}`\n\n```text\n{text}\n```")
    return "\n\n".join(parts)


def build(retriever: Retriever | None, events=None, *, tutor_retriever: Retriever | None = None,
          tutor_log: TutorLog | None = None, tutor_chat=None, tutor_can_see=None,
          tutor_can_think=None, library: photos.PhotoLibrary | None = None,
          tutor_advanced: bool = False) -> gr.Blocks:
    sessions: dict[str, review.ReviewSession] = {}
    tutors: dict[str, tutor.TutorSession] = {}

    def tutor_for(request: gr.Request) -> tutor.TutorSession:
        key = (request.session_hash if request else None) or "local"
        if key not in tutors:
            tutors[key] = tutor.TutorSession(tutor_retriever, source="web", session_id=key,
                                             log=tutor_log or TutorLog(), chat=tutor_chat, can_see=tutor_can_see,
                                             library=library, advanced=tutor_advanced, adaptive_hints=False)
        return tutors[key]

    def tutor_ask(stage: str, idea: str, question: str, history: list, request: gr.Request):
        session = tutor_for(request)
        session.set_stage(stage)
        history = list(history or [])
        if not (idea or "").strip():
            return (history + [{"role": "assistant", "content": tutor.IDEA_REQUIRED}], idea, question,
                    tier_status(session.tier), gr.update(), gr.update())
        if not (question or "").strip():
            return (history + [{"role": "assistant", "content": "請輸入問題。"}], idea, question,
                    tier_status(session.tier), gr.update(), gr.update())
        reply = session.ask(idea, question)
        if session.hint_state == "new_problem":
            history = []
        history += [{"role": "user", "content": f"**我的想法**：{idea.strip()}\n\n**問題**：{question.strip()}"},
                    {"role": "assistant", "content": f"（第 {reply.tier} 層）\n\n{reply.text}"}]
        return (history, "", "", tier_status(session.tier), sources_markdown(reply),
                gr.update(interactive=session.tier < tutor.MAX_TIER))

    def tutor_more(history: list, request: gr.Request):
        session = tutor_for(request)
        reply = session.more()
        history = list(history or []) + [{"role": "user", "content": "More hints"}]
        prefix = f"（第 {reply.tier} 層）\n\n" if reply.called_model else ""
        history.append({"role": "assistant", "content": prefix + reply.text})
        return (history, tier_status(session.tier), sources_markdown(reply) if reply.called_model else gr.update(),
                gr.update(interactive=session.tier < tutor.MAX_TIER))

    def tutor_page(history: list, request: gr.Request):
        reply = tutor_for(request).page()
        history = list(history or []) + [{"role": "user", "content": "Show as a page"},
                                         {"role": "assistant", "content": reply.text}]
        return history, gr.update(value=htmlpage.frame(reply.page) if reply.page else "", visible=bool(reply.page))

    def tutor_new(request: gr.Request):
        session = tutor_for(request)
        notice = session.new_question()
        return ([{"role": "assistant", "content": notice}], tier_status(session.tier), "",
                gr.update(interactive=True))

    def tutor_extras(request: gr.Request):
        """What belongs to the last hint but is not in its text: the example photos and the reasoning."""
        reply = tutor_for(request).last_reply
        chosen = reply.photos if reply else None
        shown = bool(chosen and (chosen.photos or chosen.notes))
        thinking = reply.thinking if reply else ""
        return (gr.update(value=photos.figures(chosen) if shown else "", visible=shown),
                gr.update(visible=bool(thinking)), thinking)

    def tutor_think(on: bool, request: gr.Request):
        try:
            if on and not (tutor_can_think or llm.can_think)():
                raise llm.OllamaError(f"目前的模型（{config.GENERATION_MODEL}）不支援思考模式。")
        except llm.OllamaError as exc:
            gr.Warning(str(exc))
            on = False
        tutor_for(request).think = bool(on)
        return bool(on)

    def tutor_attach(paths: list[str] | None, request: gr.Request):
        try:
            tutor_for(request).attach(paths or [])
        except (images.ImageError, llm.OllamaError) as exc:
            gr.Warning(str(exc))
            return None
        return gr.skip()

    def tutor_adaptive(on: bool, request: gr.Request):
        tutor_for(request).adaptive_hints = bool(on)

    def tutor_remember(on: bool, request: gr.Request):
        tutor_for(request).remember = bool(on)

    def tutor_forget(request: gr.Request):
        tutor_for(request).forget()
        gr.Info("已清除之前的問題。畫面上的問題還在。")

    def tutor_stage(stage: str, request: gr.Request):
        tutor_for(request).set_stage(stage)

    def session_for(request: gr.Request) -> review.ReviewSession:
        key = request.session_hash or "local"
        if key not in sessions:
            kwargs = {"events": events} if events else {}
            sessions[key] = review.ReviewSession(retriever, link=page_url, **kwargs)
        return sessions[key]

    def start(request: gr.Request):
        session = session_for(request)
        return [{"role": "assistant", "content": session.opening().markdown}], session.status()

    def add_message(text: str, history: list):
        if not text.strip():
            return "", history
        return "", history + [{"role": "user", "content": text.strip()}]

    def respond(history: list, request: gr.Request):
        session = session_for(request)
        last = history[-1] if history else None
        if not last or last["role"] != "user":
            return history, session.status()
        replies = session.handle(message_text(last["content"]))
        history = history + [{"role": "assistant", "content": reply.markdown} for reply in replies]
        return history, session.status()

    with gr.Blocks(title="AI TA 複習") as demo:
        with gr.Tab("複習", visible=retriever is not None):
            with gr.Row():
                with gr.Column(scale=4):
                    chat = gr.Chatbot(latex_delimiters=LATEX, height=620, label="複習", group_consecutive_messages=False)
                    with gr.Row():
                        box = gr.Textbox(placeholder="作答、提問，或說想練的主題（例如「我想練決策樹」）", show_label=False,
                                         scale=6, autofocus=True)
                        send = gr.Button("送出", variant="primary", scale=1)
                    with gr.Row():
                        quick = [gr.Button(name, size="sm") for name in QUICK]
                with gr.Column(scale=1):
                    status = gr.Markdown(elem_classes="status")

            if retriever is not None:
                demo.load(start, outputs=[chat, status])
            for trigger in (box.submit, send.click):
                trigger(add_message, [box, chat], [box, chat], queue=False).then(respond, chat, [chat, status])
            for button, name in zip(quick, QUICK):
                button.click(lambda history, name=name: history + [{"role": "user", "content": name}], chat, chat,
                             queue=False).then(respond, chat, [chat, status])

        with gr.Tab(TUTOR_TAB, id="tutor") as tutor_tab:
            if tutor_retriever is None:
                gr.Markdown(NO_AICUP_INDEX)
            else:
                with gr.Row():
                    stage = gr.Dropdown([(tutor.STAGE_NAMES[k], k) for k in tutor.STAGES], value="task", label="階段",
                                        scale=1)
                    tier = gr.Markdown(tier_status(1), elem_classes="status")
                tchat = gr.Chatbot(height=460, label=TUTOR_TAB, group_consecutive_messages=False, latex_delimiters=LATEX)
                photo_view = gr.HTML(visible=False)
                with gr.Accordion("模型的思考過程", open=False, visible=False) as thought_box:
                    thought = gr.Textbox(show_label=False, lines=8, max_lines=20, interactive=False)
                page_view = gr.HTML(visible=False)
                idea = gr.Textbox(label="我的想法（必填）", placeholder="先寫你自己的想法：你覺得是什麼、打算怎麼做、卡在哪裡", lines=2)
                question = gr.Textbox(label="問題", placeholder="你想問的問題", lines=2)
                with gr.Accordion(f"附圖片（選填，最多 {images.MAX_IMAGES} 張）", open=False):
                    files = gr.File(show_label=False, file_count="multiple", file_types=list(images.TYPES), height=130)
                with gr.Row():
                    ask = gr.Button("送出", variant="primary", interactive=False)
                    more = gr.Button("More hints")
                    page = gr.Button("Show as a page")
                    new = gr.Button("New question")
                with gr.Accordion("選項", open=False):
                    adaptive = gr.Checkbox(False, label="Adaptive hints（追問時自動調整提示層級）",
                                           info="卡關時提高一級，最高第 3 層。也可手動升級或按 New question。")
                    with gr.Row():
                        remember = gr.Checkbox(False, label=f"記得前 {memory.QUESTIONS} 題（可以接著追問）", scale=3)
                        think = gr.Checkbox(False, label="顯示思考過程（比較慢）", scale=2)
                        forget = gr.Button("清除記憶", size="sm", scale=1)
                with gr.Accordion("出處原文", open=False):
                    sources = gr.Markdown("（還沒有出處）")
                # The send button stays off until the idea is filled in; tutor_ask checks again on the server.
                idea.change(lambda text: gr.update(interactive=bool((text or "").strip())), idea, ask, queue=False)
                extras = {"fn": tutor_extras, "inputs": None, "outputs": [photo_view, thought_box, thought],
                          "queue": False}
                ask.click(tutor_ask, [stage, idea, question, tchat], [tchat, idea, question, tier, sources, more],
                          api_name="tutor_ask").then(**extras, api_name="tutor_extras")
                more.click(tutor_more, tchat, [tchat, tier, sources, more],
                           api_name="tutor_more").then(**extras, api_visibility="private")
                new.click(tutor_new, None, [tchat, tier, sources, more],
                          api_name="tutor_new").then(**extras, api_visibility="private")
                page.click(tutor_page, tchat, [tchat, page_view], api_name="tutor_page")
                # A page belongs to the hint it was made from, so it goes away when the next one is asked for.
                gr.on([ask.click, more.click, new.click], lambda: gr.update(value="", visible=False), None, page_view,
                      queue=False, api_visibility="private")
                stage.change(tutor_stage, stage, None, queue=False)
                # upload and clear, not change: emptying the box after a question must not count as removing the images
                files.upload(tutor_attach, files, files, api_name="tutor_attach")
                files.delete(tutor_attach, files, files, api_visibility="private")
                files.clear(tutor_attach, files, files, api_visibility="private")
                ask.click(lambda idea, question: None if (idea or "").strip() and (question or "").strip() else gr.skip(),
                          [idea, question], files, api_visibility="private")
                adaptive.change(tutor_adaptive, adaptive, None, queue=False, api_name="tutor_adaptive")
                remember.change(tutor_remember, remember, None, queue=False, api_name="tutor_remember")
                think.input(tutor_think, think, think, queue=False, api_name="tutor_think")
                forget.click(tutor_forget, None, None, queue=False, api_name="tutor_forget")
    if retriever is None:
        tutor_tab.parent.selected = "tutor"   # with the first tab hidden, Gradio would open none
    # One request at a time: the session and the index are shared, and a double click waits its turn.
    demo.queue(default_concurrency_limit=1)
    return demo


def launch(port: int = 7860, open_browser: bool = False) -> None:
    conn = index.connect(check_same_thread=False)
    retriever = Retriever(conn)
    try:
        retriever._vectors()   # load the vectors now, so requests never read the index file
    except LookupError:
        if not config.index_path(config.TUTOR_KB).exists():
            raise
        retriever = None       # no course notes on this machine: only the tutor tab is shown
    tutor_retriever = None
    if config.index_path(config.TUTOR_KB).exists():   # never create an empty AI CUP index just by opening the page
        tutor_retriever = Retriever(index.connect(config.index_path(config.TUTOR_KB), check_same_thread=False),
                                    model=config.TUTOR_EMBEDDING_MODEL, kb=config.TUTOR_KB)
        tutor_retriever._vectors()
    demo = build(retriever, tutor_retriever=tutor_retriever, library=photos.from_environment(),
                 tutor_advanced=config.TUTOR_ADVANCED)
    demo.launch(server_name="127.0.0.1", server_port=port, share=False, ssr_mode=False, inbrowser=open_browser,
                allowed_paths=slide_folders(retriever) if retriever else [], footer_links=[], run_history=False,
                theme=gr.themes.Default(font=FONTS), css=CSS)
