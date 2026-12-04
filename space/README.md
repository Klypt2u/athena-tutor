---
title: Athena Tutor
emoji: 🎓
colorFrom: indigo
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-sa-4.0
short_description: A grades 1-12 tutor on a 30M model built from scratch
---

# Athena Tutor

A grades 1-12 tutor that bundles **our own model**: a ~30M-parameter decoder-only
transformer whose architecture, tokenizer and weights were all built in this project.
No pretrained weights, no API keys, no network calls at inference time. The model is
the trained artifact; factual answers are grounded in retrieved references rather than
improvised by a 30M model.

## What it does

- **Exact arithmetic.** `124 × 241` is computed with Python rationals and returned as
  `29,884`, never guessed by the model. `Whats 2-2` is `0`, including missing
  apostrophes and word operators such as “plus” and “minus”.
- **Grounded reference answers.** Answers are built from passages selected out of the
  bundled reference library; the passages are shown alongside the answer.
- **Source-grounded essays.** Ask for an essay and it builds a thesis, quoted body
  paragraphs, a counterargument and a conclusion from references or your notes. With no
  evidence it returns an essay plan instead of inventing facts.
- **Conversation memory (API).** A session id keeps names, facts you ask it to
  remember, and follow-up context. API clients send the same `session` string on every
  request to keep it across reloads. The Space's browser chat form uses explicit Gradio
  Blocks and is stateless; the REST API is the verified path. The local desktop app
  keeps browser memory in `localStorage`.
- **Honest refusal.** If no reference matches, it says so rather than showing unrelated
  model prose.
- **Three voices and a teaching mode.** Warm, Coach and Straight change how the tutor
  addresses you; *Teach me the method* turns an answer into worked steps — exact for
  maths, with a practice problem at the end (concept lessons end with a check-yourself
  question instead).

Screen sharing is part of the desktop app, not this Space: it uses the OCR engine
built into Windows and never uploads a frame.

## What it is not

A 30M model is not a knowledge base, and at this size its open prose is wrong often
enough that the app does not use it for factual answers. It is a demonstration of a
complete from-scratch pipeline (corpus → BPE → pretrain → SFT → serving) that happens
to fit in a few hundred megabytes. Knowledge comes from the 96,585-article retrieval
index; a 30M model cannot be trained into Gemini-scale knowledge on this hardware.

## API

```bash
curl -X POST "$SPACE_URL/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"athena-30m","messages":[{"role":"user","content":"What is a volcano?"}],"session":"student-42"}'
```

Streaming works too (`"stream": true`). Other endpoints:

- `POST /api/ask` — `{"question": "...", "grade": "6", "subject": "science", "session": "student-42"}`
- `DELETE /api/memory/{session}` — forget one conversation
- `GET /v1/models`
- `GET /health` — device, parameter count, checkpoint step

Send the same `session` on each request to keep memory. On a free Space the filesystem
is reset when the container restarts, so memory is not permanent storage.

## Training

| Stage | Detail |
| --- | --- |
| Corpus | Simple English Wikipedia + Wikibooks, CC BY-SA 4.0, 167k documents |
| Tokenizer | byte-level BPE, 8,192 tokens, trained on 80M characters |
| Pretraining | 200M tokens, 30M parameters, single 8 GB GPU |
| Instruction tuning | 20,810 question/answer pairs, including exact-arithmetic drills |

That is the training budget this hardware supports. It is not a path to Gemini-scale
knowledge; the retrieval index is. Add notes with `scripts/add_knowledge.py` and rebuild
the bundle.
