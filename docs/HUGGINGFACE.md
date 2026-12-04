# Hosting Athena on Hugging Face Spaces

This is the exact path from this folder to a public tutor with a REST API. The Space is
a Gradio app with the model, tokenizer and 32 MB knowledge index bundled in. Since
2026 it runs on **ZeroGPU** hardware, the only free hardware a free Hugging Face
account can create; CPU Basic now needs PRO. No API keys are needed at runtime.

The commands below are for **Git Bash on Windows**, which is what this project uses.
`python` on this machine is not the project interpreter — always use
`.venv/Scripts/python.exe`.

---

## 0. If you have no money: the free options

Hosting changed in 2026: a free Hugging Face account can no longer create a Gradio
Space on CPU Basic, and Koyeb and Fly.io no longer have usable free tiers. These three
routes are still genuinely free (an AWS Lambda route is documented separately in
[`AWS.md`](AWS.md) for people who specifically need AWS):

| Option | Cost | What you get | The catch |
|---|---|---|---|
| **Hugging Face Space on ZeroGPU** | Free | The full Space: model, tokenizer, 32 MB index, public URL and REST API | The account needs a verified email and to be 30+ days old; a free account can host 2 ZeroGPU Spaces. This app never calls `@spaces.GPU`, so the 5-minute daily GPU quota is not used. |
| **Render free web service** | Free, no card | The torch-free build (`free_app.py`) with the same answers, at a public HTTPS URL | 512 MB RAM, sleeps after 15 idle minutes (about a minute to wake), temporary disk, and it needs a GitHub repository. |
| **This computer + a free Cloudflare tunnel** | Free, no account | The full local tutor, including page context and durable memory, at a temporary public URL | Your computer must stay on; the URL changes every time you restart the tunnel. |

### A. The free Hugging Face route: ZeroGPU

Create the Space with **Hardware: ZeroGPU**, not CPU Basic. When you pass `--create`,
the upload script creates new Spaces on `zero-a10g`; if Hugging Face answers `402`, it
explains the eligibility rules. Everything else in this guide is unchanged.

### B. The free Render route (no card, no PRO)

Facts and maths never needed the 30M checkpoint, so the free build leaves torch out.
Measured locally, it used about 190 MB of RAM; 512 MB should be enough, but the hosted
tier has not been exercised yet.

1. Put this folder in a GitHub repository. It is already a git repository with a
   commit on `main`, so do **not** run `git init`, `git add` or `git commit`
   again. Create an **empty** repository on GitHub (no README, `.gitignore` or licence),
   then from this folder:

   ```bash
   git remote add origin https://github.com/YOUR-NAME/athena-tutor.git
   git push -u origin main
   ```

   `.gitignore` already keeps the large regenerable data (`data/raw`, `data/tokenized`,
   `runs`, `.venv`) out, and `data/knowledge.jsonl` (32 MB) is committed because the app
   answers from it. The commit uses a placeholder author; set your GitHub email and run
   `git commit --amend --reset-author --no-edit` before pushing if you want GitHub to
   link it to your account.
2. Create a free account at <https://render.com> and choose **New → Blueprint**.
3. Connect the repository. Render reads `render.yaml`, shows one free web service, and
you click **Apply**.
4. Wait for the first build, then open the service URL. `GET /health` should return
   `"build": "free-slim"`.
5. Test the API exactly like the Space:

```bash
curl -X POST https://YOUR-SERVICE.onrender.com/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Whats 2-2"}'
```

A free service sleeps after 15 idle minutes, so the first request afterwards takes
about a minute. Memory written through `session` lives on temporary disk and is lost on
restart.

To run the same build locally:

```bash
.venv/Scripts/python.exe -m uvicorn free_app:app --port 8010 --host 127.0.0.1
```

### C. The zero-account route: a free tunnel from this computer

The local tutor already works. `cloudflared` quick tunnels need no account:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

It prints a `https://….trycloudflare.com` URL that anyone can open while the tunnel and
the local server are running. The URL changes each time; a stable name needs a domain
and a free Cloudflare account.

**Not free, so do not start there:** Hugging Face CPU Basic Gradio/Docker Spaces (PRO,
$9/month), Koyeb (card and hold required), Fly.io (no free tier), Oracle Cloud and
Google Cloud free VMs (card at sign-up). Vercel Hobby can run the slim build as a
serverless Python function, but it is non-commercial only and needs a Vercel project;
the Render blueprint is less work here.

---

## 1. What you need before starting

| Thing | Why | Where |
|---|---|---|
| A Hugging Face account | Owns the Space | <https://huggingface.co/join> |
| A **write** token | The upload script authenticates with it | <https://huggingface.co/settings/tokens> |
| A Space name | e.g. `your-name/athena-tutor` | Chosen by you |
| Public or private | Public is simplest; private needs a token on every API call | Your choice |

Put the token in a file named `hf_token.txt` in the project root. That filename is
already gitignored, so it will not be committed. Do not paste the token into chat and do
not put it in `app.py`.

```bash
# Git Bash, from the project root
printf '%s' 'hf_...' > hf_token.txt
```

Alternatively set `HF_TOKEN` in the environment, or pass `--token-file`. The upload
script reads all three.

The token needs **write** scope. A read token will fail with `401` or `403` and the
script prints that explicitly.

---

## 2. Create the Space

Do this in the browser, or let the script do it with `--create` later.

1. Open <https://huggingface.co/new-space>.
2. **Space name:** `athena-tutor` (the owner is filled in for you).
3. **SDK:** Gradio.
4. **Hardware:** **ZeroGPU** — free for eligible accounts in 2026, and enough for
   this CPU-only app because it never calls `@spaces.GPU`. CPU Basic now needs PRO.
5. **Visibility:** public or private.
6. Click **Create Space**.

If you create it yourself, note the full id: `YOUR-NAME/athena-tutor`.

If the Space already exists with a different SDK (for example Docker), the upload
script stops and tells you. Change the SDK in the Space settings rather than uploading
145 MB into something that will never start.

---

## 3. Build the bundle locally

```bash
.venv/Scripts/python.exe scripts/push_to_space.py --build-only
```

This copies the model, tokenizer, retrieval, maths, memory and essay modules into
`space/`. The trained checkpoint is bundled as the from-scratch artifact; the answer
paths are deterministic and do not ask it to improvise facts:

```
space/app.py                    Gradio UI + FastAPI
space/tutor/                    model, tokenizer, retrieval, maths, memory, essays
space/model/checkpoint.pt       ~120 MB
space/model/tokenizer.json
space/data/knowledge.jsonl      ~32 MB
```

Check the four files that matter:

```bash
ls -lh space/model/checkpoint.pt space/data/knowledge.jsonl
ls space/tutor/essay.py space/tutor/memory.py
```

If `checkpoint.pt` is missing, train first (`runs/sft/best.pt` is the default). If
`knowledge.jsonl` is missing, the Space still starts but cannot cite references.

---

## 4. Test it locally before uploading

Run the Space's own server on loopback:

```bash
cd space
CUDA_VISIBLE_DEVICES="" HOST=127.0.0.1 PORT=7999 \
  ../.venv/Scripts/python.exe app.py
```

In another terminal:

```bash
curl -s http://127.0.0.1:7999/health

curl -s -X POST http://127.0.0.1:7999/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Whats 2-2","session":"local-test"}'

curl -s -X POST http://127.0.0.1:7999/api/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What is a volcano?","session":"local-test"}'
```

Expected: `2-2 = 0`, and the volcano answer quotes the reference. A question with no
matching reference returns the honest “I don't have a reference for that” message, not
invented prose.

Stop the server with `Ctrl+C` when you are done.

---

## 5. Upload

```bash
.venv/Scripts/python.exe scripts/push_to_space.py \
  --space YOUR-NAME/athena-tutor --wait
```

Add `--create` if the Space does not exist yet:

```bash
.venv/Scripts/python.exe scripts/push_to_space.py \
  --space YOUR-NAME/athena-tutor --create --wait
```

`--wait` prints the build stage and finishes when `/health` answers. The first build
usually takes a few minutes because the 120 MB checkpoint and 32 MB index are uploaded.

If you omit `--space`, the script looks for a single Space in your account (or your
organisations) whose name contains “athena”. It will not invent a Space you did not ask
for.

---

## 6. Use the API

The deployed base URL replaces the slash in `owner/name` with a hyphen and ends in
`.hf.space`:

```
https://YOUR-NAME-ATHENA-TUTOR.hf.space
```

### Health and model list

```bash
curl -s https://YOUR-NAME-ATHENA-TUTOR.hf.space/health
curl -s https://YOUR-NAME-ATHENA-TUTOR.hf.space/v1/models
```

### Ask one question

```bash
curl -s -X POST https://YOUR-NAME-ATHENA-TUTOR.hf.space/api/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "question": "Write an essay about climate change",
    "grade": "8",
    "subject": "science",
    "persona": "warm",
    "session": "student-42"
  }'
```

Response shape:

```json
{
  "answer": "...",
  "calculation": null,
  "sources": [],
  "engine": {"parameters": 29893120, "step": 3903, "val_loss": null},
  "page": null,
  "seconds": 0.01
}
```

### OpenAI-compatible chat

```bash
curl -s -X POST https://YOUR-NAME-ATHENA-TUTOR.hf.space/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "athena-30m",
    "messages": [{"role": "user", "content": "What is a volcano?"}],
    "stream": false
  }'
```

Streaming works with `"stream": true`; the response is ordinary SSE with `data:`
frames and ends in `[DONE]`.

Any OpenAI client works by changing its base URL to
`https://YOUR-NAME-ATHENA-TUTOR.hf.space/v1` and its model name to `athena-30m`.
Some clients send an API key header; the Space ignores it.

### Memory across requests

Send the same `"session"` string on each request and the tutor remembers the
conversation: names, facts you ask it to remember, and the topic of the previous
question. Without a session, the request is stateless.

```bash
curl -s -X POST .../api/ask -H 'Content-Type: application/json' \
  -d '{"question":"my name is Sam","session":"student-42"}'

curl -s -X POST .../api/ask -H 'Content-Type: application/json' \
  -d '{"question":"what is my name?","session":"student-42"}'
```

To forget a conversation:

```bash
curl -s -X DELETE https://YOUR-NAME-ATHENA-TUTOR.hf.space/api/memory/student-42
```

**Important:** on a free Space, the container filesystem is reset when the Space
restarts or goes to sleep. Memory works while the Space is running, but it is not
permanent storage. For memory that survives restarts, the app needs a small database
(Supabase, Neon, Upstash or similar). Tell me and I will wire one up; it needs a
connection string or URL and key.

### Private Spaces

A private Space's API requires a Hugging Face token:

```bash
curl -H "Authorization: Bearer $HF_TOKEN" ...
```

There is no separate app-level API key. If you need per-user keys, quotas or billing,
put the Space behind an API gateway or proxy; that is a separate piece of work.

---

## 7. Verify the live deployment

Do not trust the upload receipt alone. Check:

1. `GET /health` returns `200` and `"ok": true`.
2. `POST /api/ask` with `"Whats 2-2"` returns `0`.
3. `POST /api/ask` with `"What is a volcano?"` returns a cited passage.
4. `POST /api/ask` with `"who is the president of mars?"` returns the honest refusal,
   not a random article.
5. `POST /api/ask` with `"Write an essay about climate change"` returns an essay with
   numbered sources.
6. The Gradio page at the Space URL loads. Its backend function returns answers — the
   same `respond` the API uses — but I could not drive its Ask button from this
   machine's automated browser, so click it yourself once the Space is live. Until
   then the API checks above are the verified path.
7. The Space logs show no traceback at
   `https://huggingface.co/spaces/YOUR-NAME/athena-tutor`.

Free Spaces, including ZeroGPU, sleep after a period of inactivity. The first request after sleep can
take a minute while the container starts; that is normal, not a broken API.

---

## 8. What I need from you to finish a deployment

I can run the upload script, but I cannot create the token or choose the Space name for
you. Send me:

1. **Your Hugging Face username.**
2. **The Space name** you want (or permission to use `YOUR-NAME/athena-tutor`).
3. **A write token saved in `hf_token.txt`** — do not paste it in chat.
4. **Public or private.**
5. If you want memory to survive Space restarts: **a database URL and key** (or tell me
   to pick one and I will set it up).

Then I run:

```bash
.venv/Scripts/python.exe scripts/push_to_space.py \
  --space YOUR-NAME/athena-tutor --wait
```

and verify the live endpoints above.

---

## 9. Growing what it knows (without pretending it is Gemini)

A 30M-parameter model cannot be trained into Gemini-scale knowledge. Gemini-scale
pretraining is trillions of tokens and a large cluster; this project is 98.3M tokens on
one 8 GB GPU. Adding more information to the **weights** at this size does not produce a
smart model — it produces a small model that has memorised more text and still cannot
reason reliably.

What actually improves the tutor is the reference library. It already holds **96,585
articles**. You can add your own notes:

```bash
.venv/Scripts/python.exe scripts/add_knowledge.py notes/climate.md
.venv/Scripts/python.exe scripts/add_knowledge.py notes/ --source "class notes"
```

Then rebuild and upload:

```bash
.venv/Scripts/python.exe scripts/push_to_space.py --build-only
.venv/Scripts/python.exe scripts/push_to_space.py --space YOUR-NAME/athena-tutor --wait
```

The tutor will cite those notes like any other reference. This is retrieval, not
training: it scales knowledge much more cheaply and honestly than pretending a 30M
model can hold the web.

If you want a genuinely larger model later, the project already has a QLoRA path in
`src/tutor/finetune/qlora.py` for fine-tuning a larger open model. That is a different
trade: bigger weights, more GPU memory, and a model that can write more fluently, but it
still needs retrieval to be trustworthy.

---

## 10. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `401` / `403` from the upload script | Token missing write scope, or no access to the org | Create a write token; check org permissions |
| `404` “Space was not found” | Typo in the Space id | Check the URL; pass `--create` if it is genuinely new |
| Script says SDK is `docker`, not `gradio` | Space created with the wrong SDK | Change it in Space settings, or create a Gradio Space |
| Build fails with a missing checkpoint | `runs/sft/best.pt` absent | Train first, or pass `--checkpoint` |
| Space is `PAUSED` / `STOPPED` | Free Spaces sleep when idle | Open the Space page to wake it |
| API returns `503` | Space is still starting | Wait for `/health` to return `200` |
| Memory is empty after a restart | Free Space filesystem is ephemeral | Add a database for durable memory |
| Answers are citations, not long prose | By design: the passage is the answer | That is the accuracy trade; the model is not asked to improvise facts |

---

## The short version

```bash
# 1. token file (never commit it)
printf '%s' 'hf_...' > hf_token.txt

# 2. package
.venv/Scripts/python.exe scripts/push_to_space.py --build-only

# 3. upload
.venv/Scripts/python.exe scripts/push_to_space.py \
  --space YOUR-NAME/athena-tutor --create --wait

# 4. test
curl -s https://YOUR-NAME-ATHENA-TUTOR.hf.space/health
```
