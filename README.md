# Athena — a grades 1–12 tutor, built from scratch

A complete language-model project on one 8 GB GPU: the corpus pipeline, the BPE
tokenizer, the transformer, the training loops, the instruction tuning, the chat app,
the browser extension and the Hugging Face Space. No pretrained weights anywhere.

```bash
python -m tutor.server --port 8000      # then open http://127.0.0.1:8000
```

A second, separate build serves the same page with **Groq's API** as the model. Put the
key in `.groq_key` (gitignored) or in `GROQ_API_KEY`, then:

```bash
python -m uvicorn groq_app:app --port 8020   # then open http://127.0.0.1:8020
```

---

## What this is

The model is **29,893,120 parameters**, trained from random weights on openly licensed
school text:

| | |
|---|---|
| Parameters | 29,893,120 (25.7M non-embedding) |
| Architecture | 8 layers, 8 heads, width 512, block size 512 |
| Tokenizer | byte-level BPE, 8,192 tokens, trained here |
| Pretraining | 3,000 steps × 32,768 tokens = **98.3M tokens** |
| Validation | loss **2.958**, perplexity **19.3** |
| Instruction tuning | **20,810** question/answer pairs, 3 epochs |
| Knowledge index | **96,585** article definitions retrieved at query time |

A 30M model cannot store an encyclopedia, and pretending otherwise is how these
projects fail. So the tutor is built around what can be checked: exact arithmetic,
retrieved reference passages, and an essay writer that composes only from evidence.
The 30M model is bundled as the from-scratch artifact and for the training pipeline,
but it is no longer asked to improvise facts. When it has no reference, the tutor says
so instead of inventing an answer.

### The four things that make it usable

**1. It never does arithmetic.** `tutor/arith.py` parses the expression, evaluates it
with exact `Fraction` maths, and returns the result. `124 × 241` is `29,884`, computed
in 0.0 seconds, not estimated by a language model. `Whats 2-2` is `0`, even when the
apostrophe is missing or the operator is typed as a word.

**2. It answers from text it was given.** For a question about a page, or about a
common school topic, `tutor/page_qa.py` and `tutor/knowledge.py` select the relevant
passages and return them with the answer, so every claim is checkable. The retrieval
guard rejects an article missing a question word: “president of Mars” no longer
matches the article “President”. It is a lexical and answer-shape guard, not a
guarantee that every passage answers every phrasing; when nothing passes, the tutor
refuses instead of guessing.

**3. It writes essays from evidence.** `tutor/essay.py` builds a thesis, body
paragraphs with numbered quotations, a counterargument and a conclusion from retrieved
references or the student's own notes. If there is no evidence, it returns an essay
plan rather than inventing facts.

**4. It remembers the conversation.** `tutor/memory.py` keeps recent turns and the facts
a student explicitly asks it to keep ("my name is Sam", "remember the test is on
Friday"), so "what is my name?" and follow-up questions work after a reload. Clear or
New chat removes that conversation's memory.

## The app

A dark, editorial single-page chat UI (`web/`) served by FastAPI:

- streaming replies over SSE
- grade 1–12 and subject selectors
- page context: paste a URL, send an open tab, or **share a window**
- **three voices** and a **Teach me** mode
- essay writing from references or notes
- conversation memory: names, facts and follow-up questions
- "Grounded in N passages" under each answer, expandable
- conversations persist in `localStorage` and on the local server

### Share a window or screen

Click **Share a window or screen**. The browser's own picker decides what is shared —
a tab, a window, or the whole display — and the app captures a frame every nine
seconds while you are sharing.

There is no vision model in this project, and pretending otherwise would be
unhelpful. Instead the frame goes through the OCR engine built into Windows
(`tutor/ocr.py`, no installs, no API keys), the recognised text becomes page context,
and questions are answered against it with the usual citation and grounding rules.
That means it works on a slide, a PDF viewer, a worksheet, or a web page in any
browser — anything with readable text on it.

Frames are processed on this machine and never uploaded. OCR is Windows-only; the
button is disabled and `/api/status` reports `capabilities.ocr: false` elsewhere.

### Voice and teaching

Three voices — **Warm**, **Coach**, **Straight** — differ in how they address a
student, and the choice shapes the greeting, the citation framing, the fallbacks and
the lesson text. Questions like *"who are you"* are answered by the app rather than
the model, because a 30M model asked about itself invents a biography.

**Teach me the method** changes the shape of a reply from an answer to a lesson:

- maths is worked step by step — place-value splits, partial products, columns,
  remainders — every figure computed exactly rather than narrated;
- a concept lesson quotes the reference and ends with a *Check yourself* question —
  the model's own prose is not used, because at this size it was wrong more often
  than it was right;
- maths lessons finish with a similar practice problem you can type back in to have
  checked exactly; concept lessons end with a *Check yourself* question instead.

## Personality

The character is deliberately carried by the parts of the app that can be consistent:
the written voice, the identity answer, the lesson structure and the fallbacks. A
language model this small cannot hold a persona through free prose, so the app does not
pretend it can.

### Reading the tab you have open

A web page cannot enumerate your other tabs — browsers forbid it — so this ships as a
Chrome extension rather than a fake feature:

1. `chrome://extensions` → enable **Developer mode**
2. **Load unpacked** → select the `extension/` folder
3. Click the Athena icon and pick any tab

The extension runs `chrome.scripting.executeScript` on the tab you click and POSTs the
text to `127.0.0.1:8000/api/tab`. It reads nothing else and talks to nothing else.

## The API

Two surfaces: a native JSON API and an OpenAI-compatible one. An OpenAI client works
by setting its base URL and its model to `athena-30m` (the free build uses
`athena-free`); this server rejects other model names instead of pretending to serve
them.

```bash
# OpenAI-compatible (streaming and non-streaming)
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"athena-30m","messages":[{"role":"user","content":"What is a volcano?"}]}'

# Native (add "session" to keep the conversation's memory)
curl -X POST http://127.0.0.1:8000/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is a volcano?","grade":"6","subject":"science","session":"student-42"}'
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat` | streaming chat (SSE: `meta`, `delta`, `done`) |
| POST | `/api/ask` | one-shot answer with sources and timing |
| DELETE | `/api/memory/{session}` | forget a conversation |
| POST | `/api/page` | fetch and extract a URL |
| POST | `/api/tab` | accept text from the extension |
| POST | `/api/frame` | OCR a captured screen frame into context |
| GET | `/api/page/{id}` | fetch stored page context |
| GET | `/api/status` | engine state, device, checkpoint |
| GET | `/v1/models` | OpenAI-style model list |
| POST | `/v1/chat/completions` | OpenAI-compatible completions |
| GET | `/health` | liveness |

Anything that fetches a URL is guarded against SSRF: private, loopback and link-local
addresses are refused before a request is made.

## Hugging Face Space

`space/` is a self-contained Gradio app with the same REST API mounted on the same
origin. It bundles the model and the knowledge index (about 150 MB) and runs on
ZeroGPU hardware, the only free hardware a free Hugging Face account can create since
2026 (CPU Basic now needs PRO; this app never calls `@spaces.GPU`, so no GPU quota is
used). The full step-by-step deployment guide, including the free alternatives, is in
[`docs/HUGGINGFACE.md`](docs/HUGGINGFACE.md).

```bash
.venv/Scripts/python.exe scripts/push_to_space.py --build-only   # package space/
.venv/Scripts/python.exe space/app.py                            # test locally (HOST=127.0.0.1 PORT=7999)
.venv/Scripts/python.exe scripts/push_to_space.py --space your-name/your-space --wait
```

`python` on this machine is not the project interpreter — use `.venv/Scripts/python.exe`
(or activate the venv first).

The token is read from `hf_token.txt` in the project root (gitignored), `HF_TOKEN`, or
`--token-file`; it never has to be typed into the repository. With no `--space`, the
script uses the single Space in your account (including organisations) whose name
contains "athena", and otherwise lists what it can see and stops — it will not create a
Space you did not ask for. Pass `--create` if the name really is new. `--wait` prints
the build stage and finishes when the app answers `/health`.

If the Space was created with a different SDK, the script stops and says so, rather
than uploading 145 MB into something that will never start.

Create the token at <https://huggingface.co/settings/tokens> with **write** scope, and
create the Space first (SDK: Gradio, hardware: **ZeroGPU** — see the free-options
section of the guide if you do not want to pay for PRO).
The bundle carries the tokenizer, the weights and the knowledge index, so nothing is
downloaded at boot. The Space runs with no secrets and no API keys — publishing is the
only step that needs your token, and it is used from this machine, not stored in the
project.

### The API it serves

Deploying gives you a public HTTPS API on the Space URL, with no extra work:

```bash
# OpenAI-compatible chat
curl -X POST https://your-name-athena-tutor.hf.space/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"athena-30m","messages":[{"role":"user","content":"What is a volcano?"}]}'

# The tutor's own endpoint, with persona and teaching mode
curl -X POST https://your-name-athena-tutor.hf.space/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"teach me 124 x 241","grade":"6","persona":"coach","teach":true}'
```

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | readiness and checkpoint metadata |
| `GET /v1/models` | the model list, OpenAI-shaped |
| `POST /v1/chat/completions` | OpenAI-compatible chat completion; accepts `persona`, `teach` and `session` |
| `POST /api/ask` | one question → `answer`, `calculation`, `sources`, `seconds`; accepts `session` |
| `DELETE /api/memory/{session}` | delete one conversation's stored turns and facts |

Send the same `session` string on each request to keep a conversation's memory. On a
free Space the filesystem is reset when the container restarts, so memory is durable
only while the Space is running; the guide explains what persistent storage would
need.

The local server (`127.0.0.1:8000`) exposes the same endpoints plus the screen and
tab-context routes (`/api/frame`, `/api/tab`, `/api/page`), because those need this
machine. The Space deliberately does not: it has no screen to read.

### Free build without the checkpoint

The answer paths — retrieval, exact maths, essays and memory — never need the 30M
checkpoint, so `free_app.py` serves the same policy as a torch-free FastAPI app with a
small chat page. The local build measured about 190 MB of RAM; the 512 MB free tier is
the target, not something that has been deployed and exercised from here:

```bash
.venv/Scripts/python.exe -m uvicorn free_app:app --port 8010 --host 127.0.0.1
```

`render.yaml` deploys exactly that on Render's free plan (no card). `/health` and
`/v1/models` report that the checkpoint is not bundled, rather than pretending it is.
The OpenAI-compatible endpoint advertises only `athena-free` and returns 400 for any
other model name; sampling controls such as `temperature` and `max_tokens` are not part
of this build.

For AWS, `scripts/build_lambda_zip.py` builds a direct-upload Lambda package and
[`docs/AWS.md`](docs/AWS.md) walks through the Function URL setup. AWS requires a card,
and a new account must pick a Free plan (the account closes after six months) or a Paid
plan (Lambda's 1M requests + 400,000 GB-seconds a month always-free allowance still
applies), so Render remains the no-card option.

## Training it yourself

```bash
python -m tutor.data.build_corpus        # Wikimedia dumps -> clean prose
python -m tutor.data.prepare             # 8k BPE + tokenize (200M tokens)
python -m tutor.train --arch base --steps 3000 --batch-size 32 --grad-accum 2
python -m tutor.data.build_sft           # 20,810 instructions from the corpus
python -m tutor.sft --data data/sft/train.jsonl --epochs 3
python -m tutor.data.build_knowledge     # retrieval index (96,585 articles)
```

That trains the 30M model. It does **not** turn it into Gemini, and no amount of extra
training on this hardware will: the knowledge the tutor actually uses comes from the
retrieval index. Add your own notes with
`python scripts/add_knowledge.py notes/climate.md`, then rebuild the Space bundle.

Generation uses a **KV cache**, so each new token is one step instead of a full
re-read of the prompt. `scripts/smoke_generate.py` asserts that cached generation
produces byte-identical output to the uncached reference.

## Data and licences

| source | licence | documents | characters |
|---|---|---|---|
| Simple English Wikipedia | CC BY-SA 4.0 | 107,160 | 215.8M |
| Wikibooks | CC BY-SA 4.0 | 60,069 | 412.1M |

Wikitext is stripped to prose by `tutor/data/wikidump.py`. Instruction data is
generated from those article leads plus synthetic arithmetic drills; the 24
hand-written examples in `data/sft/tutor_seed.jsonl` are included too.

## Limitations — read this

- **It is a 30M model.** Its open prose is not used for factual answers, because at
  this size it is vague or wrong about specifics. The model remains the trained
  artifact and the training target; the tutor's answers come from exact computation,
  retrieved references and source-grounded essays.
- If a question has no matching reference, the tutor says it does not know. That is a
  deliberate refusal, not a failure to search hard enough.
- The knowledge index covers common school topics that volunteers wrote about;
  coverage of a formal syllabus is uneven. Essays are only as good as their sources or
  the notes you give them.
- Page reading is text-only HTML. PDFs and JavaScript-rendered pages are refused with
  a clear message rather than silently returning nothing.
- Shared-window analysis reads *text*, not pictures. It cannot describe a diagram, a
  chart or a photo — only recognise words on the screen, and only on Windows.
- Personality is in the app's voice and structure. The model itself does not stay in
  character across long answers.
- The QLoRA path in `tutor/finetune/qlora.py` still exists for fine-tuning a larger
  open model, but it is not what the app runs.

## Repository layout

```
src/tutor/          model, tokenizer, training, SFT, retrieval, server
web/                the chat interface (vanilla JS, no build step)
extension/          Chrome MV3 tab reader
space/              Hugging Face Space bundle
scripts/            smoke test, Space packaging, adding your own knowledge
docs/               deployment guides for Hugging Face Spaces and AWS Lambda
data/               corpus (gitignored), tokenizer, SFT data, knowledge index, memory
runs/               checkpoints and training logs
```
