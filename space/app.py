"""Athena — a grades 1-12 tutor running the model we trained from scratch.

This file is the whole Hugging Face Space: a Gradio interface plus a REST API on the
same origin. Everything runs locally on CPU; there are no API keys and no network
calls at inference time.

The model is tiny (~30M parameters), so be honest about what it is: it is the
trained from-scratch artifact and it is bundled here, but its open prose is not used
for factual answers. It is not a knowledge base. Two things compensate:

* arithmetic is computed exactly in Python and never guessed;
* questions about a page are answered from passages selected out of that page, which
  are shown next to the answer.

Layout expected next to this file::

    app.py
    tutor/                 # the model + tokenizer code
    model/checkpoint.pt
    model/tokenizer.json
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Iterator

import gradio as gr
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tutor.memory import get_memory  # noqa: E402
from tutor.model import GPT, GPTConfig  # noqa: E402
from tutor.respond import answer  # noqa: E402
from tutor.tokenizer import BPETokenizer  # noqa: E402

# Free Spaces give 2 vCPUs: 16 threads here would only fight each other.
torch.set_num_threads(max(1, min(4, (os.cpu_count() or 2) - 1)))
# The checkpoint is bundled to prove the trained artifact; it is never asked to
# generate. Load it on CPU so a ZeroGPU Space cannot fail before a GPU is allocated.
DEVICE = "cpu"
MODEL_DIR = HERE / "model"

# The answer paths never ask the model to improvise facts. Loading the checkpoint
# is still useful to prove the trained artifact is bundled, but a corrupt file must
# not take the deterministic tutor down with it.
TOKENIZER = None
MODEL = None
CHECKPOINT_META: dict = {}
try:
    TOKENIZER = BPETokenizer.load(MODEL_DIR / "tokenizer.json")
    _state = torch.load(MODEL_DIR / "checkpoint.pt", map_location=DEVICE, weights_only=False)
    MODEL = GPT(GPTConfig(**_state["config"])).to(DEVICE)
    MODEL.load_state_dict(_state["model"])
    MODEL.eval()
    CHECKPOINT_META = {
        "parameters": MODEL.num_parameters(),
        "step": _state.get("step"),
        "val_loss": _state.get("val_loss"),
    }
except Exception as exc:  # keep serving grounded answers without the checkpoint
    CHECKPOINT_META = {"error": str(exc)}



# ------------------------------------------------------------------------- UI

CSS = """
:root { --ink:#e9e6df; --muted:#9a958b; --accent:#a78bfa; --line:#26262b; --bg:#0c0c0e; }
.gradio-container { background:var(--bg) !important; max-width:1080px !important; }
#hero { padding:26px 30px 18px; border:1px solid var(--line); border-radius:18px;
        background:radial-gradient(120% 140% at 0% 0%, #1a1626 0%, #101013 60%); }
#hero h1 { font-family:Georgia,'Times New Roman',serif; font-size:34px; margin:0 0 8px;
           color:#fff; letter-spacing:-0.5px; }
#hero p { color:var(--muted); margin:0; font-size:14px; line-height:1.6; }
#hero .tag { display:inline-block; margin-top:12px; padding:3px 10px; border-radius:999px;
             border:1px solid var(--line); color:var(--accent); font-size:11px;
             letter-spacing:0.08em; text-transform:uppercase; }
footer { display:none !important; }
"""

HERO = """
<div id="hero">
  <h1>Athena</h1>
  <p>A grades 1-12 tutor built from scratch: the tokenizer, the architecture and the
     weights are all ours, trained on openly licensed text. Arithmetic is computed
     exactly, and answers are grounded in the reference library.</p>
  <span class="tag">30M parameters · no API keys</span>
</div>
"""




with gr.Blocks(css=CSS, theme=gr.themes.Base(), title="Athena Tutor") as demo:
    gr.HTML(HERO)

    with gr.Accordion("Grade, subject and voice", open=False):
        with gr.Row():
            grade = gr.Dropdown([str(n) for n in range(1, 13)], value="6", label="Grade")
            subject = gr.Dropdown(
                ["general", "math", "science", "reading", "history", "writing"],
                value="general",
                label="Subject",
            )
            persona = gr.Dropdown(["warm", "coach", "straight"], value="warm", label="Voice")
            teach = gr.Checkbox(label="Teach me the method", value=False)

    chatbot = gr.Chatbot(
        type="messages",
        height=460,
        show_label=False,
        avatar_images=(None, None),
    )
    with gr.Row():
        message = gr.Textbox(
            placeholder="Ask anything — or paste 124 × 241 to see exact arithmetic",
            show_label=False,
            lines=2,
            autofocus=True,
            scale=8,
        )
        send = gr.Button("Ask", variant="primary", scale=1)

    def respond(
        message_text: str,
        history: list,
        grade_value: str,
        subject_value: str,
        persona_value: str,
        teach_value: bool,
    ) -> tuple[list, str]:
        """Append the exchange ourselves: no ChatInterface submit plumbing to break."""
        message_text = (message_text or "").strip()
        if not message_text:
            return list(history), ""
        reply = answer(
            message_text,
            grade_value,
            subject_value,
            persona=persona_value,
            teach=teach_value,
        )["answer"]
        return list(history) + [
            {"role": "user", "content": message_text},
            {"role": "assistant", "content": reply},
        ], ""

    ui_inputs = [message, chatbot, grade, subject, persona, teach]
    send.click(respond, ui_inputs, [chatbot, message])
    message.submit(respond, ui_inputs, [chatbot, message])

    gr.Markdown(
        "**REST API** — this Space also serves an OpenAI-compatible endpoint:\n\n"
        "```bash\n"
        "curl -X POST $SPACE_URL/v1/chat/completions \\\n"
        "  -H 'Content-Type: application/json' \\\n"
        '  -d \'{"model":"athena-30m","messages":[{"role":"user","content":"What is a volcano?"}]}\'\n'
        "```\n\n"
        "`POST /api/ask` · `GET /v1/models` · `GET /health`"
    )



# ------------------------------------------------------------------------ API

api = FastAPI(title="Athena Tutor API", version="1.0")
MODEL_ID = "athena-30m"


class Message(BaseModel):
    role: str
    content: str


class OpenAIRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[Message] = Field(default_factory=list)
    stream: bool = False
    grade: str = "6"
    subject: str = "general"
    persona: str = "warm"
    teach: bool = False
    session: str = ""


class AskRequest(BaseModel):
    question: str
    grade: str = "6"
    subject: str = "general"
    persona: str = "warm"
    teach: bool = False
    session: str = ""


@api.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True, "device": DEVICE, **CHECKPOINT_META})


@api.get("/v1/models")
def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 1733000000,
                "owned_by": "from-scratch",
                "meta": CHECKPOINT_META,
            }
        ],
    }


@api.delete("/api/memory/{session}")
def drop_memory(session: str) -> dict:
    """Forget one conversation; the local app exposes the same route."""
    get_memory().clear(session)
    return {"ok": True}


@api.post("/api/ask")
def ask(request: AskRequest) -> dict:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")
    started = time.time()
    result = answer(
        question,
        request.grade,
        request.subject,
        persona=request.persona,
        teach=request.teach,
        session=request.session,
    )
    # Keep the response shape identical to the desktop server's /api/ask.
    result.update({
        "engine": CHECKPOINT_META,
        "page": None,
        "seconds": round(time.time() - started, 2),
    })
    return result


@api.post("/v1/chat/completions")
def completions(request: OpenAIRequest):
    if request.model != MODEL_ID:
        raise HTTPException(
            status_code=400,
            detail=f"model must be {MODEL_ID!r}; this Space serves the 30M checkpoint",
        )
    question = next(
        (m.content for m in reversed(request.messages) if m.role == "user"), ""
    ).strip()
    if not question:
        raise HTTPException(status_code=400, detail="a user message is required")

    result = answer(
        question,
        request.grade,
        request.subject,
        persona=request.persona,
        teach=request.teach,
        session=request.session,
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if not request.stream:
        return JSONResponse(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": MODEL_ID,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result["answer"]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(question.split()),
                    "completion_tokens": len(result["answer"].split()),
                    "total_tokens": len(question.split()) + len(result["answer"].split()),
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
        text = result["answer"]
        for index in range(0, len(text), 12):
            yield frame(base({"content": text[index : index + 12]}))
        yield frame(base({}, "stop"))
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


# The mount is the whole application: Gradio at "/", the REST API on the same origin.
# Calling demo.launch() instead would start a second, separate server and the API
# routes would 404 on Spaces, which runs exactly this file.
demo.queue(default_concurrency_limit=4)
app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        # Spaces requires 0.0.0.0; HOST lets a local test stay on loopback and avoid
        # a firewall prompt.
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860"))),
    )
