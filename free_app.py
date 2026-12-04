"""Athena's zero-cost build: the tutor without torch, for free hosts.

The tutor's factual, arithmetic and essay behaviour does not depend on the 30M
checkpoint at all — answers are computed and retrieved in plain Python. That makes a
slim deployment possible on a free 512 MB web service: no torch, no Gradio, only
FastAPI and the 31 MB reference index.

Run locally:

    .venv/Scripts/python.exe -m uvicorn free_app:app --port 8010 --host 127.0.0.1

Deploy on Render's free plan with ``render.yaml``. The free build is honest about what
it is: ``/health`` and ``/v1/models`` report that the checkpoint is not bundled.
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from tutor.respond import answer  # noqa: E402

# The free build has no checkpoint; saying otherwise would be a claim the code cannot
# back. Facts come from the bundled reference index and maths is computed.
ENGINE = {"build": "free-slim", "checkpoint_bundled": False, "parameters": 0}
MODEL_ID = "athena-free"

app = FastAPI(title="Athena Tutor — free build", version="1.0")


class AskRequest(BaseModel):
    question: str
    grade: str = "6"
    subject: str = "general"
    persona: str = "warm"
    teach: bool = False
    session: str = ""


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


@app.get("/health")
def health() -> JSONResponse:
    return JSONResponse({"ok": True, **ENGINE})


@app.delete("/api/memory/{session}")
def drop_memory(session: str) -> dict:
    from tutor.memory import get_memory

    get_memory().clear(session)
    return {"ok": True}


@app.post("/api/ask")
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
    result.update(
        {
            "engine": ENGINE,
            "page": None,
            "seconds": round(time.time() - started, 3),
        }
    )
    return result


@app.get("/v1/models")
def models() -> dict:
    return {
        "object": "list",
        "data": [
            {
                # Not `athena-30m`: this build does not bundle the checkpoint, and a
                # client that asks for that name should not be told it got it.
                "id": MODEL_ID,
                "object": "model",
                "created": 1733000000,
                "owned_by": "from-scratch",
                "meta": {
                    **ENGINE,
                    "note": "Retrieval and exact maths only; the 30M checkpoint ships "
                    "in the Hugging Face Space build, not here.",
                },
            }
        ],
    }


def _completion(question: str, text: str) -> dict:
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": len(question.split()),
            "completion_tokens": len(text.split()),
            "total_tokens": len(question.split()) + len(text.split()),
        },
    }


@app.post("/v1/chat/completions")
def completions(request: OpenAIRequest):
    if request.model != MODEL_ID:
        raise HTTPException(
            status_code=400,
            detail=f"model must be {MODEL_ID!r}; this build does not bundle the 30M checkpoint",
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
    text = result["answer"]
    if not request.stream:
        return JSONResponse(_completion(question, text))

    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def chunks() -> Iterator[str]:
        def base(delta: dict, finish: str | None = None) -> str:
            payload = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
            return f"data: {json.dumps(payload)}\n\n"

        yield base({"role": "assistant", "content": ""})
        for index in range(0, len(text), 12):
            yield base({"content": text[index : index + 12]})
        yield base({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Athena Tutor</title>
<style>
  :root { --ink:#ece9e2; --muted:#9a958b; --accent:#a78bfa; --line:#26262b;
          --bg:#0c0c0e; --panel:#141417; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:15px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }
  main { max-width:820px; margin:0 auto; padding:32px 20px 48px; }
  header { border:1px solid var(--line); border-radius:18px; padding:22px 24px;
           background:radial-gradient(120% 140% at 0% 0%, #1a1626 0%, #101013 60%); }
  h1 { font-family:Georgia,"Times New Roman",serif; font-size:32px; margin:0 0 6px;
       letter-spacing:-.5px; }
  header p { margin:0; color:var(--muted); font-size:14px; }
  .tag { display:inline-block; margin-top:12px; padding:3px 10px; border-radius:999px;
         border:1px solid var(--line); color:var(--accent); font-size:11px;
         letter-spacing:.08em; text-transform:uppercase; }
  #log { margin:22px 0; display:flex; flex-direction:column; gap:14px; }
  .msg { max-width:92%; padding:12px 15px; border-radius:14px; border:1px solid var(--line); }
  .user { align-self:flex-end; background:#1c1a24; }
  .bot { align-self:flex-start; background:var(--panel); }
  .bot p { margin:0 0 8px; } .bot p:last-child { margin-bottom:0; }
  .bot blockquote { margin:8px 0; padding:6px 12px; border-left:3px solid var(--accent);
                    color:var(--muted); }
  .sources { margin-top:10px; color:var(--muted); font-size:12.5px; }
  .sources summary { cursor:pointer; }
  .sources li { margin:6px 0; }
  #empty { color:var(--muted); text-align:center; padding:26px 0; font-size:14px; }
  form { position:sticky; bottom:16px; background:var(--bg); padding-top:12px; }
  .row { display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; min-height:52px; max-height:180px; padding:13px 14px;
             border-radius:12px; border:1px solid var(--line); background:var(--panel);
             color:var(--ink); font:inherit; }
  button { border:1px solid var(--line); background:var(--accent); color:#14111f;
           font-weight:650; padding:12px 18px; border-radius:12px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  .controls { display:flex; gap:8px; margin-top:8px; align-items:center; color:var(--muted);
              font-size:12.5px; }
  select { background:var(--panel); color:var(--ink); border:1px solid var(--line);
           border-radius:8px; padding:5px 8px; font-size:12.5px; }
  .ghost { background:transparent; color:var(--muted); border:1px solid var(--line);
           padding:6px 10px; font-weight:500; font-size:12.5px; }
  .hint { margin-left:auto; }
</style>
</head>
<body>
<main>
  <header>
    <h1>Athena</h1>
    <p>A grades 1-12 tutor: exact arithmetic, answers grounded in a reference library,
       and an honest refusal when it does not know.</p>
    <span class="tag">free build · no API keys</span>
  </header>

  <div id="log"><div id="empty">Ask a question, or try <em>124 × 241</em>.</div></div>

  <form id="form">
    <div class="row">
      <textarea id="q" rows="2" placeholder="Ask anything — or paste 124 × 241"
                autofocus></textarea>
      <button id="send" type="submit">Ask</button>
    </div>
    <div class="controls">
      <label>Grade
        <select id="grade">
          <option>1</option><option>2</option><option>3</option><option>4</option>
          <option>5</option><option selected>6</option><option>7</option>
          <option>8</option><option>9</option><option>10</option>
          <option>11</option><option>12</option>
        </select>
      </label>
      <label>Voice
        <select id="persona">
          <option value="warm" selected>Warm</option>
          <option value="coach">Coach</option>
          <option value="straight">Straight</option>
        </select>
      </label>
      <button class="ghost" type="button" id="newchat">New chat</button>
      <span class="hint">Enter to send · Shift+Enter for a new line</span>
    </div>
  </form>
</main>
<script>
(function () {
  var KEY = "athena.free.session";
  var session = localStorage.getItem(KEY);
  if (!session) {
    session = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random());
    localStorage.setItem(KEY, session);
  }
  var log = document.getElementById("log");
  var empty = document.getElementById("empty");
  var form = document.getElementById("form");
  var input = document.getElementById("q");
  var send = document.getElementById("send");
  var grade = document.getElementById("grade");
  var persona = document.getElementById("persona");

  function esc(s) {
    return s.replace(/[&<>]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c];
    });
  }

  function render(text) {
    var lines = esc(text).split("\\n");
    var html = "", quote = false;
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (line.indexOf("&gt; ") === 0) {
        if (!quote) { html += "<blockquote>"; quote = true; }
        html += line.slice(5) + "<br>";
        continue;
      }
      if (quote) { html += "</blockquote>"; quote = false; }
      if (!line.trim()) continue;
      html += "<p>" + line + "</p>";
    }
    if (quote) html += "</blockquote>";
    return html.replace(/\\*\\*(.+?)\\*\\*/g, "<strong>$1</strong>");
  }

  function bubble(kind, html) {
    if (empty) { empty.remove(); empty = null; }
    var el = document.createElement("div");
    el.className = "msg " + kind;
    el.innerHTML = html;
    log.appendChild(el);
    el.scrollIntoView({ behavior: "smooth", block: "end" });
    return el;
  }

  function sources(list) {
    if (!list || !list.length) return "";
    var items = list.map(function (s) { return "<li>" + esc(s) + "</li>"; }).join("");
    return '<details class="sources"><summary>Reference (' + list.length +
           ")</summary><ul>" + items + "</ul></details>";
  }

  async function ask(text) {
    bubble("user", render(text));
    var pending = bubble("bot", "<p>Thinking…</p>");
    send.disabled = true;
    try {
      var res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: text,
          grade: grade.value,
          persona: persona.value,
          session: session
        })
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.detail || "The server refused that request.");
      pending.innerHTML = render(data.answer || "No answer.") + sources(data.sources);
    } catch (err) {
      pending.innerHTML = render("I could not reach the tutor: " + err.message);
    } finally {
      send.disabled = false;
      input.focus();
    }
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    var text = input.value.trim();
    if (!text) return;
    input.value = "";
    input.style.height = "auto";
    ask(text);
  });

  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener("input", function () {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 180) + "px";
  });

  document.getElementById("newchat").addEventListener("click", async function () {
    var old = session;
    session = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random());
    localStorage.setItem(KEY, session);
    log.innerHTML = '<div id="empty">New conversation. What are we working on?</div>';
    empty = document.getElementById("empty");
    await fetch("/api/memory/" + encodeURIComponent(old), { method: "DELETE" })
      .catch(function () {});
  });
})();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(PAGE, headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8010")),
        log_level="info",
    )
