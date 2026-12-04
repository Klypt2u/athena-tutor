"""FastAPI server: chat UI, page reading, and a REST API.

The app runs the project's own from-scratch model. Two things make that workable:

* exact arithmetic is computed in Python and shown as a *verified* result, so a
  30M model is never asked to multiply;
* questions about a page are answered from passages selected out of that page, and
  the passages are returned to the client, so the user can always check the source.

Endpoints
---------
GET  /api/status                 engine state
POST /api/page                   read a URL into context
POST /api/tab                    take text from the browser extension
GET  /api/page/{id}              fetch an existing context
POST /api/chat                   streaming chat (SSE)
POST /api/ask                    one-shot JSON answer
GET  /v1/models                  OpenAI-style model list
POST /v1/chat/completions        OpenAI-compatible chat completions
GET  /health                     liveness

Run:
    python -m tutor.server --port 8000
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ocr
from .answer import (
    FALLBACK_NO_REFERENCE,
    FALLBACK_NO_SOURCE,
    FALLBACK_OFF_TOPIC,
    citation_heading,
    ground,
    is_greeting,
    page_question_note,
    page_site,
    strip_question_wrapper,
    PAGE_UNREADABLE,
    GREETING_REPLY,
)
from .arith import try_solve, undefined_reason
from .essay import essay_answer, is_essay_request, parse_request
from .knowledge import get_knowledge
from .mathx import formula_answer, solve_equation
from .memory import get_memory
from .chat_format import build_prompt
from .lesson import ASK_FOR_TOPIC, build as build_lesson, detect_teach
from .models import ModelManager
from .persona import PERSONAS, get as get_persona, is_identity_question
from .webread import Page, PageError, fetch_page, make_page_from_tab

ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = ROOT / "web"

MAX_PAGES = 32
MAX_NEW_TOKENS = 120
MODEL_ID = "athena-30m"
# Below this budget the reference text alone would fill the reply.
MIN_TOKENS_FOR_CITATION = 16

manager = ModelManager()
PAGES: dict[str, Page] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    manager.start()
    yield


app = FastAPI(title="Athena Tutor", version="1.0", lifespan=lifespan, docs_url=None, redoc_url=None)

# The extension posts from a chrome-extension:// origin; everything else is same-origin.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=(
        r"^(chrome-extension://[a-z0-9]+|moz-extension://[a-z0-9-]+|"
        r"http://(127\.0\.0\.1|localhost)(:\d+)?)$"
    ),
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# --------------------------------------------------------------- request models


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(default_factory=list)
    grade: str = ""
    subject: str = ""
    page_id: str | None = None
    max_tokens: int = MAX_NEW_TOKENS
    temperature: float = 0.7
    persona: str = "warm"
    teach: bool = False
    session: str = ""


class PageRequest(BaseModel):
    url: str


class TabRequest(BaseModel):
    url: str = ""
    title: str = ""
    text: str = ""


class AskRequest(BaseModel):
    question: str
    grade: str = ""
    subject: str = ""
    page_id: str | None = None
    max_tokens: int = MAX_NEW_TOKENS
    temperature: float = 0.7
    persona: str = "warm"
    teach: bool = False
    session: str = ""


class OpenAIRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[Message] = Field(default_factory=list)
    stream: bool = False
    temperature: float = 0.7
    max_tokens: int = MAX_NEW_TOKENS
    # Extensions, ignored by ordinary OpenAI clients.
    grade: str = ""
    subject: str = ""
    page_id: str | None = None
    persona: str = "warm"
    teach: bool = False
    session: str = ""


class FrameRequest(BaseModel):
    image: str
    title: str = ""
    url: str = ""


# --------------------------------------------------------------- prompt assembly


@dataclass
class Prepared:
    prompt: str
    sources: list[str] = field(default_factory=list)
    calculation: str | None = None
    page: Page | None = None
    reference_title: str | None = None
    question: str = ""
    persona: object = field(default_factory=get_persona)
    teach: bool = False
    note: str = ""
    topic: str = ""
    session: str = ""


def prepare(
    messages: list[Message],
    grade: str,
    subject: str,
    page_id: str | None,
    persona: str = "warm",
    teach: bool = False,
    session: str = "",
) -> Prepared:
    history = [
        {"role": m.role, "content": m.content[:6000]}
        for m in messages[-10:]
        if m.role in ("user", "assistant") and m.content.strip()
    ]
    question = next(
        (m["content"] for m in reversed(history) if m["role"] == "user"), ""
    )
    if not question.strip():
        raise HTTPException(status_code=400, detail="A question is required.")

    if page_id:
        page = PAGES.get(page_id)
        if page is None:
            raise HTTPException(status_code=404, detail="That page context has expired.")
    else:
        page = None

    # "teach me how to do 124 x 241" has to behave like teach mode plus 124 x 241.
    wants_teach, question = detect_teach(question)
    teach = teach or wants_teach

    memory = get_memory()
    memory_note = memory.remember_statement(session, question) if session else None
    if memory_note is None:
        # A recall question with no session still deserves a clear answer, not a
        # retrieval guess at an article called "Name".
        memory_note = memory.recall_statement(session, question)

    # An essay is composed from evidence, not generated by the model. The request is
    # detected before retrieval because "write an essay about X" should not be answered
    # with the first paragraph of an article called X.
    essay_note = None
    essay_topic = ""
    if not memory_note and is_essay_request(question):
        request = parse_request(question)
        essay_topic = request.topic if request is not None else ""
        essay_note = essay_answer(
            question,
            lookup=lambda query, limit: get_knowledge().search(query, limit),
            page_title=page.title if page is not None else "",
            page_text=page.text if page is not None else "",
        )

    note = memory_note or essay_note or undefined_reason(question)
    if note is None:
        # Equations and standard formulas are solved, never looked up: the index is an
        # encyclopedia and will answer "area formula for trapezoid" with "Formula E".
        note = solve_equation(question) or formula_answer(question)
    if teach and not question.strip():
        note = ASK_FOR_TOPIC
    calculation = None if note else try_solve(strip_question_wrapper(question))
    if not note:
        # "answer the question on ixl" with no question in the scraped text: ask for
        # it instead of quoting the site's menu back as an answer.
        page_note = page_question_note(question, page)
        if page_note:
            note = page_note
            calculation = None

    context = ""
    sources: list[str] = []
    reference_title: str | None = None
    topic = essay_topic or (page.title if page is not None else "")
    if not calculation and not note:
        # "why?" after a question about volcanoes only makes sense with the earlier
        # question attached. Memory supplies it; the current question still wins when
        # it names a different topic.
        query = memory.followup_query(session, question) if session else question
        grounded = ground(query if page is None else question, page)
        context, sources, reference_title = (
            grounded.context,
            grounded.sources,
            grounded.title or None,
        )
        topic = reference_title or topic
        if grounded.unreadable:
            # The scrape was the site's menu. Say so rather than quoting it.
            note = PAGE_UNREADABLE.format(site=page_site(page))
            context, sources, reference_title = "", [], None
            topic = page.title if page is not None else topic

    prompt = build_prompt(grade, subject, question, context=context, calculation=calculation)
    return Prepared(
        prompt=prompt,
        sources=sources,
        calculation=calculation,
        page=page,
        reference_title=reference_title,
        question=question,
        persona=get_persona(persona),
        teach=teach,
        note=note or "",
        topic=topic,
        session=session,
    )


def citation(prepared: Prepared) -> str:
    """The quote an answer opens with, when we have one."""
    if not prepared.sources:
        return ""
    title = prepared.page.title if prepared.page is not None else (prepared.reference_title or "")
    return citation_heading(prepared.sources, title)


def chunked(text: str, size: int = 28) -> Iterator[str]:
    for index in range(0, len(text), size):
        yield text[index : index + size]


def stream_answer(prepared: Prepared, max_tokens: int, temperature: float) -> Iterator[str]:
    """Yield answer text, with a correctness gate in front of the model's output."""
    persona = prepared.persona

    # The model must never answer questions about itself: at this size it invents a
    # biography. This answer is written by the app and is always true.
    if is_identity_question(prepared.question):
        yield persona.identity
        return

    if prepared.note:
        yield prepared.note
        return

    if is_greeting(prepared.question):
        yield GREETING_REPLY
        return

    if prepared.teach:
        # Concept lessons are built from the passage alone: a 30M model's own
        # explanation is wrong often enough that teaching it would mislead.
        title = (
            prepared.page.title
            if prepared.page is not None
            else (prepared.reference_title or "")
        )
        yield from chunked(
            build_lesson(
                prepared.question,
                prepared.sources,
                title,
                prepared.calculation,
                "",
                persona,
            )
        )
        return

    if prepared.calculation:
        yield f"{prepared.calculation}\n\nThat result is exact: it was computed, not estimated."
        return

    if prepared.sources:
        # A cited passage is the answer. The model's prose about it is wrong far more
        # often than right, and a tutor that states falsehoods is worse than one that
        # stops at what it can verify.
        if max_tokens >= MIN_TOKENS_FOR_CITATION:
            yield citation(prepared) + "\n" + FALLBACK_OFF_TOPIC
        else:
            yield FALLBACK_NO_SOURCE
        return

    if prepared.page is not None:
        # Never answer around an attached page: if it does not cover the question,
        # say so instead of inventing something unrelated.
        yield (
            f"I read **{prepared.page.title}**, but I could not find anything there "
            "that answers that. Try asking about a phrase that appears on the page."
        )
        return

    # No reference, no page, no calculation. Running the 30M model here is exactly how
    # the tutor used to produce confident nonsense ("Whats 2-2" -> a song article).
    # At this size its open prose is not trustworthy, so the honest answer wins.
    yield FALLBACK_NO_REFERENCE


def collect_answer(prepared: Prepared, max_tokens: int, temperature: float) -> str:
    return "".join(stream_answer(prepared, max_tokens, temperature)).strip()


# --------------------------------------------------------------- page endpoints


def _remember(page: Page) -> dict:
    PAGES[page.id] = page
    while len(PAGES) > MAX_PAGES:
        PAGES.pop(next(iter(PAGES)))
    return page.summary()


@app.post("/api/page")
def add_page(request: PageRequest) -> dict:
    try:
        page = fetch_page(request.url)
    except PageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _remember(page)


@app.post("/api/tab")
def add_tab(request: TabRequest) -> dict:
    try:
        page = make_page_from_tab(request.url, request.title, request.text)
    except PageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _remember(page)


@app.get("/api/page/{page_id}")
def get_page(page_id: str) -> dict:
    page = PAGES.get(page_id)
    if page is None:
        raise HTTPException(status_code=404, detail="That page context has expired.")
    return page.summary()


@app.delete("/api/page/{page_id}")
def drop_page(page_id: str) -> dict:
    PAGES.pop(page_id, None)
    return {"ok": True}


@app.delete("/api/memory/{session}")
def drop_memory(session: str) -> dict:
    """Clearing a chat must remove the server-side turns too, not just hide them."""
    get_memory().clear(session)
    return {"ok": True}


# --------------------------------------------------------------- chat endpoints


@app.get("/api/status")
def status() -> dict:
    payload = manager.status()
    payload["capabilities"] = {
        "ocr": ocr.available(),
        "screen": ocr.available(),
        "teach": True,
        "personas": list(PERSONAS),
    }
    return payload


@app.post("/api/frame")
def add_frame(request: FrameRequest) -> dict:
    """Take a frame captured from a shared window and read the text on it."""
    if not ocr.available():
        raise HTTPException(
            status_code=501,
            detail="Reading a shared screen needs Windows' built-in OCR engine.",
        )

    payload = request.image.strip()
    if payload.startswith("data:"):
        payload = payload.split(",", 1)[-1]
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="That frame was not valid image data.") from exc
    if not raw:
        raise HTTPException(status_code=400, detail="That frame was empty.")
    if len(raw) > ocr.MAX_IMAGE_BYTES:
        # Check before touching the disk: the body is already in memory either way.
        raise HTTPException(status_code=413, detail="That frame is too large.")

    path = ocr.text_to_tempfile(raw)
    try:
        text = ocr.image_to_text(path)
    except ocr.OcrError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        path.unlink(missing_ok=True)
        path.with_suffix(".png").unlink(missing_ok=True)

    first_line = next((line for line in text.splitlines() if line.strip()), "Shared screen")
    title = request.title.strip() or first_line[:80]
    try:
        page = make_page_from_tab(request.url, title, text, source="screen")
    except PageError as exc:
        # A screen with almost no words on it is a normal outcome, not a crash.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _remember(page)


@app.post("/api/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    prepared = prepare(
        request.messages,
        request.grade,
        request.subject,
        request.page_id,
        request.persona,
        request.teach,
        request.session,
    )

    def events() -> Iterator[str]:
        meta = {
            "meta": {
                "engine": manager.status(),
                "sources": prepared.sources,
                "calculation": prepared.calculation,
                "page": prepared.page.summary() if prepared.page else None,
            }
        }
        yield f"data: {json.dumps(meta)}\n\n"
        answer = ""
        try:
            for delta in stream_answer(prepared, request.max_tokens, request.temperature):
                answer += delta
                yield f"data: {json.dumps({'delta': delta})}\n\n"
        except Exception as exc:  # keep the stream well-formed on unexpected failures
            yield f"data: {json.dumps({'error': f'generation failed: {exc}'})}\n\n"
        finally:
            if request.session and answer:
                get_memory().remember_exchange(
                    request.session, prepared.question, answer, prepared.topic
                )
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/ask")
def ask(request: AskRequest) -> dict:
    prepared = prepare(
        [Message(role="user", content=request.question)],
        request.grade,
        request.subject,
        request.page_id,
        request.persona,
        request.teach,
        request.session,
    )
    started = time.time()
    answer = collect_answer(prepared, request.max_tokens, request.temperature)
    if request.session and answer:
        get_memory().remember_exchange(
            request.session, prepared.question, answer, prepared.topic
        )
    return {
        "answer": answer,
        "calculation": prepared.calculation,
        "sources": prepared.sources,
        "engine": manager.status(),
        "page": prepared.page.summary() if prepared.page else None,
        "seconds": round(time.time() - started, 2),
    }


# ------------------------------------------------------- OpenAI-compatible API


@app.get("/v1/models")
def list_models() -> dict:
    engine = manager.status()
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 1733000000,
                "owned_by": "from-scratch",
                "meta": engine,
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: OpenAIRequest):
    if request.model != MODEL_ID:
        raise HTTPException(
            status_code=400,
            detail=f"model must be {MODEL_ID!r}; this server runs the 30M checkpoint",
        )
    prepared = prepare(
        request.messages,
        request.grade,
        request.subject,
        request.page_id,
        request.persona,
        request.teach,
        request.session,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if not request.stream:
        answer = collect_answer(prepared, request.max_tokens, request.temperature)
        if request.session and answer:
            get_memory().remember_exchange(
                request.session, prepared.question, answer, prepared.topic
            )
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prepared.prompt.split()),
                    "completion_tokens": len(answer.split()),
                    "total_tokens": len(prepared.prompt.split()) + len(answer.split()),
                },
            }
        )

    def chunks() -> Iterator[str]:
        def frame(payload: dict) -> str:
            return f"data: {json.dumps(payload)}\n\n"

        def base(delta: dict, finish: str | None = None) -> dict:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        yield frame(base({"role": "assistant", "content": ""}))
        answer = ""
        try:
            for delta in stream_answer(prepared, request.max_tokens, request.temperature):
                answer += delta
                yield frame(base({"content": delta}))
        finally:
            if request.session and answer:
                get_memory().remember_exchange(
                    request.session, prepared.question, answer, prepared.topic
                )
        yield frame(base({}, "stop"))
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


# ----------------------------------------------------------------------- static


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True, "state": manager.state})


@app.get("/")
def index() -> FileResponse:
    # A cached document hides newly added controls with no way to tell why.
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="static")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
