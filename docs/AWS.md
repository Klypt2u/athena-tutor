# Run Athena for free on AWS (Lambda + Function URL)

> **Read the cost note first.** AWS requires a payment method even for free-tier use,
> and since July 2025 a new account must also choose a plan at sign-up:
>
> - **Free plan** — cannot be charged, but the whole account closes after six months
>   (or when the $100 sign-up credit runs out), taking the function and its data with it.
> - **Paid plan** — the account stays, and Lambda's always-free allowance of **1 million
>   requests and 400,000 GB-seconds per month** still applies; anything beyond it is
>   billed. At 1 GB and roughly 0.2 s per warm request that is comfortably inside the
>   allowance for personal use. Cold starts and CloudWatch logs are the parts people
>   forget.
>
> For a site that should still exist next year, choose the Paid plan and set the `$1`
> budget alarm in step 3. If you have no card, or want a guarantee of no charges, use
> Render's free plan instead — that one is genuinely no-card.

This deploys the same torch-free app as `free_app.py`: the chat page plus `/health`,
`/api/ask`, `/v1/models` and `/v1/chat/completions`. The 30M checkpoint is **not**
included; answers come from the reference index and exact arithmetic. The OpenAI route
accepts only the model id `athena-free` and returns 400 for any other name; sampling
fields such as `temperature` and `max_tokens` are not part of this build.

## 1. Build the zip on this computer

```bash
.venv/Scripts/python.exe scripts/build_lambda_zip.py
```

That writes `dist/athena-lambda.zip` (about 13 MB compressed, 42 MB unpacked) with
Linux wheels, the app and `data/knowledge.jsonl`. Nothing in it is secret.

## 2. Create the function

1. Open the AWS Console → **Lambda** → **Create function**.
2. **Author from scratch**.
3. **Function name:** `athena-tutor`.
4. **Runtime:** **Python 3.13**. **Architecture:** **x86_64**.
5. Leave the default “Create a new role with basic Lambda permissions”, then **Create
   function**. (That role only lets Lambda write logs.)

## 3. Upload and configure

1. **Code** → **Upload from** → **.zip file** → choose `dist/athena-lambda.zip` →
   **Save**.
2. **Runtime settings** → **Edit**:
   - **Handler:** `lambda_handler.handler`
   - **Memory:** `1024` MB
   - **Timeout:** `30` seconds
3. **Configuration** → **Environment variables** → add
   `ATHENA_MEMORY_DIR` = `/tmp/athena-memory`.
   `/tmp` is the only writable path; memory survives while the container is warm and
   is lost on a cold start.
4. **Configuration** → **Function URL** → **Create function URL**:
   - **Auth type:** `NONE` (this is a public tutor; there is no secret to protect)
   - **Invoke mode:** `BUFFERED`
   - Copy the URL.
5. **Guard the cost before sharing it.** Create an AWS Budgets alarm for `$1`, and
   optionally set **Configuration → Concurrency → Reserve concurrency** to `2`. A
   public Function URL has no built-in spend cap; the budget alarm is the real guard.

## 4. Test it

```bash
curl https://YOUR-URL.lambda-url.REGION.on.aws/health
```

Expected: `{"ok":true,"build":"free-slim","checkpoint_bundled":false,"parameters":0}`.

```bash
curl -X POST https://YOUR-URL.lambda-url.REGION.on.aws/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Whats 2-2"}'
```

Expected: `2-2 = 0`. The page at `/` is the same chat UI as the local build.

## 5. What this is not

- **Not unlimited free.** The always-free allowance is monthly; beyond it AWS bills
  per request and GB-second. On the **Free plan** the account itself ends after six
  months. On the **Paid plan** a `$1` AWS Budgets alarm is the practical guard; reserved
  concurrency limits parallel work but is not a hard spend cap.
- **No custom domain.** Function URLs are `*.lambda-url.region.on.aws`. A domain needs
  CloudFront or API Gateway, which adds cost and work.
- **Cold starts.** The first request after idle reloads the 32 MB index; expect a few
  seconds. Warm requests are fast.
- **No durable memory.** `session` memory lives in `/tmp` on the warm container only.
- **No model checkpoint.** If you want the bundled 30M model and Gradio UI, use the
  Hugging Face Space route, not this one.

## Optional: deploy with the AWS CLI

If you have the AWS CLI configured with credentials, an execution role, and permission
to create functions and Function URLs, this is the short version (replace
`ACCOUNT_ID` and the role if you use your own):

```bash
aws lambda create-function \
  --function-name athena-tutor \
  --runtime python3.13 \
  --architectures x86_64 \
  --handler lambda_handler.handler \
  --memory-size 1024 \
  --timeout 30 \
  --environment "Variables={ATHENA_MEMORY_DIR=/tmp/athena-memory}" \
  --zip-file fileb://dist/athena-lambda.zip \
  --role arn:aws:iam::ACCOUNT_ID:role/athena-tutor-role

aws lambda create-function-url-config \
  --function-name athena-tutor \
  --auth-type NONE

aws lambda add-permission \
  --function-name athena-tutor \
  --statement-id FunctionURLAllowPublicAccess \
  --action lambda:InvokeFunctionUrl \
  --principal "*" \
  --function-url-auth-type NONE

# Optional throttle; pair it with a $1 AWS Budgets alarm, which is the real spend cap.
aws lambda put-function-concurrency \
  --function-name athena-tutor \
  --reserved-concurrent-executions 2
```
