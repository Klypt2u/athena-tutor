"""Package the trained model into the Space folder and (optionally) upload it.

    .venv/Scripts/python.exe scripts/push_to_space.py --build-only
    .venv/Scripts/python.exe scripts/push_to_space.py --space your-name/athena-tutor --wait

(`python` on this machine is not the project interpreter; the dependencies live in
`.venv`.)

The token is read from --token, --token-file, or HF_TOKEN / HUGGING_FACE_HUB_TOKEN, so
it never has to appear on the command line. `--space` may be just the Space name; the
username is taken from the token.

Nothing is created that does not already exist: the repo is only created when the name
is not there yet, and `--wait` prints the build stage until the app answers /health.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE = ROOT / "space"
TUTOR_SRC = ROOT / "src" / "tutor"

# Only what the Space needs at inference time.
MODULES = [
    "__init__.py",
    "model.py",
    "tokenizer.py",
    "chat_format.py",
    "arith.py",
    "mathx.py",
    "essay.py",
    "memory.py",
    "webread.py",
    "page_qa.py",
    "knowledge.py",
    "answer.py",
    "respond.py",
    "persona.py",
    "lesson.py",
]

LFS_ATTRIBUTES = (
    "*.pt filter=lfs diff=lfs merge=lfs -text\n"
    "*.jsonl filter=lfs diff=lfs merge=lfs -text\n"
)


def build(checkpoint: Path, tokenizer: Path) -> None:
    tutor_dst = SPACE / "tutor"
    if tutor_dst.exists():
        shutil.rmtree(tutor_dst)
    tutor_dst.mkdir(parents=True)
    for name in MODULES:
        src = TUTOR_SRC / name
        if not src.exists():
            raise SystemExit(f"missing module: {src}")
        shutil.copy2(src, tutor_dst / name)
    # Stale bytecode from this interpreter must never reach the Space.
    for cache in SPACE.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    print(f"packaged {len(MODULES)} modules -> space/tutor")

    model_dst = SPACE / "model"
    model_dst.mkdir(exist_ok=True)
    shutil.copy2(checkpoint, model_dst / "checkpoint.pt")
    shutil.copy2(tokenizer, model_dst / "tokenizer.json")
    size = (model_dst / "checkpoint.pt").stat().st_size / 1e6
    print(f"packaged checkpoint ({size:.0f} MB) and tokenizer -> space/model")

    knowledge = ROOT / "data" / "knowledge.jsonl"
    if knowledge.exists():
        data_dst = SPACE / "data"
        data_dst.mkdir(exist_ok=True)
        shutil.copy2(knowledge, data_dst / "knowledge.jsonl")
        print(f"packaged knowledge index ({knowledge.stat().st_size / 1e6:.0f} MB) -> space/data")
    else:
        print("warning: data/knowledge.jsonl missing; the Space will run without citations")

    # Large weights and the index must go through LFS or the hub rejects them.
    # newline="\n" keeps the patterns usable from git as well as the commit API.
    (SPACE / ".gitattributes").write_text(LFS_ATTRIBUTES, encoding="utf-8", newline="\n")


def _python() -> str:
    """The interpreter that actually has huggingface_hub installed."""
    exe = str(Path(sys.executable))
    return f'"{exe}"' if " " in exe else exe


def normalise_space(value: str) -> str:
    """Accept what the browser gives you, not just owner/name."""
    value = (value or "").strip().rstrip("/")
    marker = "huggingface.co/spaces/"
    if marker in value:
        value = value.split(marker, 1)[1]
    return value


def _read_token(args: argparse.Namespace) -> str:
    if args.token:
        return args.token.strip()
    if args.token_file:
        path = Path(args.token_file)
        if not path.exists():
            raise SystemExit(f"no token file at {path}")
        return path.read_text(encoding="utf-8").strip()
    # The documented local default: a gitignored file next to the project.
    default_file = ROOT / "hf_token.txt"
    if default_file.exists():
        saved = default_file.read_text(encoding="utf-8").strip()
        if saved:
            return saved
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value.strip()
    raise SystemExit(
        "No Hugging Face token found. Either\n"
        "  set HF_TOKEN in your environment, or\n"
        "  save the token in a file and pass --token-file hf_token.txt, or\n"
        "  pass --token hf_... (it will be in your shell history).\n"
        "Create a WRITE token at https://huggingface.co/settings/tokens"
    )


def _explain_http_error(exc: Exception, space_id: str) -> None:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        raise SystemExit(
            "Hugging Face rejected the token (401). Create a token with WRITE scope at "
            "https://huggingface.co/settings/tokens and try again."
        ) from exc
    if status == 403:
        raise SystemExit(
            f"That token cannot write to {space_id} (403). It needs WRITE scope and, "
            "for a Space in an organisation, access to that organisation."
        ) from exc
    if status == 402:
        raise SystemExit(
            "Hugging Face would not create this Space on that hardware without a paid "
            "plan (402). A free account can only create a Gradio Space on ZeroGPU, and "
            "ZeroGPU also requires a verified email and an account older than 30 days. "
            "Check those, create the Space in the browser with Hardware = ZeroGPU, or "
            "use the free Render route in docs/HUGGINGFACE.md. CPU Basic now needs PRO."
        ) from exc
    if status == 404:
        raise SystemExit(
            f"{space_id} was not found (404). Check the name; pass --create if you "
            "really do want a new Space with that name."
        ) from exc
    raise exc


def _visible_spaces(api, me: dict) -> list[str]:
    """Spaces this account can write to: its own and its organisations'."""
    owners = [me.get("name")] + [o.get("name") for o in me.get("orgs", [])]
    found: list[str] = []
    failures: list[str] = []
    for owner in owners:
        if not owner:
            continue
        try:
            found.extend(space.id for space in api.list_spaces(author=owner, limit=100))
        except Exception as exc:
            failures.append(f"{owner}: {type(exc).__name__} {exc}")
    if failures and len(failures) == len([o for o in owners if o]):
        # Every listing failed: that is an auth or network problem, not an empty account.
        raise SystemExit(
            "Could not list your Spaces — check the token and your connection.\n  "
            + "\n  ".join(failures)
        )
    return found


def resolve_target(api, me: dict, space: str | None) -> str:
    """Work out which Space to upload to, and never invent one.

    Creating a Space the user did not ask for is worse than stopping: they already
    made one, and a second empty one is confusing to clean up.
    """
    owner = me.get("name")
    if space:
        space = normalise_space(space)
        return space if "/" in space else f"{owner}/{space}"

    candidates = _visible_spaces(api, me)
    named = [c for c in candidates if "athena" in c.split("/")[-1].lower()]
    if len(named) == 1:
        print(f"using your Space: {named[0]}")
        return named[0]
    if named:
        print("Several Athena Spaces found — pass --space to choose one:")
        for match in named:
            print(f"  {match}")
        raise SystemExit(2)

    if candidates:
        print("No Space with 'athena' in the name. Your Spaces:")
        for match in candidates[:20]:
            print(f"  {match}")
    raise SystemExit(
        "Pass --space <owner/name> with the Space you created, e.g.\n"
        f"  {_python()} scripts/push_to_space.py --space {owner}/your-space-name --wait"
    )


def upload(
    token: str,
    space: str | None,
    private: bool,
    create: bool = False,
    hardware: str = "zero-a10g",
) -> str:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=token)
    try:
        me = api.whoami()
    except HfHubHTTPError as exc:
        _explain_http_error(exc, space or "the Space")

    space_id = resolve_target(api, me, space)
    print(f"uploading to {space_id}")

    # Look before writing: a typo must not quietly become a second public Space, and a
    # Space running a different SDK will never start this app.
    exists = True
    try:
        info = api.repo_info(repo_id=space_id, repo_type="space")
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 404:
            exists = False
        else:
            _explain_http_error(exc, space_id)

    if exists:
        if private and not getattr(info, "private", False):
            print(
                "note: --private only applies when the Space is created; this one exists "
                "and stays public. Change its visibility in the Space settings."
            )
        sdk = getattr(info, "sdk", None)
        if sdk and sdk != "gradio":
            raise SystemExit(
                f"{space_id} exists but its SDK is {sdk!r}, not 'gradio'. Change it under "
                "Settings on the Space page, or point --space at a Gradio Space."
            )
    elif not create:
        raise SystemExit(
            f"There is no Space named {space_id}. Check the spelling (a Space URL pasted "
            f"from the browser is fine), or re-run with --create to make it.\n"
            f"  {_python()} scripts/push_to_space.py --space {space_id} --create --wait"
        )
    else:
        print(f"{space_id} does not exist yet — creating it as a Gradio Space")
        try:
            api.create_repo(
                repo_id=space_id,
                repo_type="space",
                space_sdk="gradio",
                # ZeroGPU (`zero-a10g`) is the hardware a free account can create in
                # 2026. It is still free for this CPU-only app: GPU quota is only used
                # by functions decorated with @spaces.GPU, and this app has none.
                space_hardware=hardware,
                exist_ok=True,
                private=private,
            )
        except HfHubHTTPError as exc:
            _explain_http_error(exc, space_id)

    try:
        api.upload_folder(
            folder_path=str(SPACE),
            repo_id=space_id,
            repo_type="space",
            commit_message="Athena tutor: from-scratch model, REST API, grounded page reading",
        )
    except HfHubHTTPError as exc:
        _explain_http_error(exc, space_id)

    print(f"uploaded -> https://huggingface.co/spaces/{space_id}")
    return space_id


def space_url(space_id: str) -> str:
    if "/" not in space_id:
        raise ValueError(f"expected owner/name, got {space_id!r}")
    return f"https://{space_id.replace('/', '-').lower()}.hf.space"


def wait_for_space(space_id: str, token: str | None = None, timeout: int = 1200) -> bool:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    url = space_url(space_id)
    started = time.time()
    last = None
    while time.time() - started < timeout:
        try:
            # huggingface_hub 1.x takes no repo_type here; the runtime is Space-only.
            stage = api.get_space_runtime(space_id).stage
        except Exception as exc:  # runtime info is not essential to the wait
            stage = f"unknown ({type(exc).__name__})"
        if stage != last:
            print(f"  {stage}", flush=True)
            last = stage
        if stage in {"PAUSED", "STOPPED"}:
            print(
                f"  the Space is {stage.lower()} (free Spaces sleep when idle). "
                f"Open https://huggingface.co/spaces/{space_id} to wake it."
            )
            return False
        if stage == "RUNNING":
            try:
                headers = {"Authorization": f"Bearer {token}"} if token else {}
                request = urllib.request.Request(url + "/health", headers=headers)
                with urllib.request.urlopen(request, timeout=10) as response:
                    print(f"  /health -> {response.status}")
                    if response.status == 200:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
        if stage in {"BUILD_ERROR", "CONFIG_ERROR", "RUNTIME_ERROR"}:
            print(f"  the build failed — inspect the logs at https://huggingface.co/spaces/{space_id}")
            return False
        time.sleep(15)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "sft" / "best.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--token", default=None)
    parser.add_argument("--token-file", default=None, help="file containing an HF write token")
    parser.add_argument("--space", default=None, help="e.g. your-name/athena-tutor, or just athena-tutor")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--wait", action="store_true", help="poll until the Space answers /health")
    parser.add_argument("--create", action="store_true", help="create the Space if the name is new")
    parser.add_argument(
        "--hardware",
        default="zero-a10g",
        help="hardware for a newly created Space (default: zero-a10g, the free ZeroGPU route)",
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"no checkpoint at {checkpoint}; train first")

    # Fail on a missing token in milliseconds, before copying 145 MB around.
    token = None if args.build_only else _read_token(args)
    build(checkpoint, Path(args.tokenizer))

    if args.build_only:
        print("\nbuilt locally. Publish with:")
        print(f"  {_python()} scripts/push_to_space.py --space <your-name>/<your-space> --wait")
        print("\nA token is read from hf_token.txt, HF_TOKEN, or --token-file.")
        print("Create a WRITE token at https://huggingface.co/settings/tokens")
        return

    assert token is not None
    space_id = upload(token, args.space, args.private, args.create, args.hardware)
    url = space_url(space_id)
    print(f"\napp:      {url}")
    print(f"api base: {url}/v1")
    print(f"logs:     https://huggingface.co/spaces/{space_id}")

    if args.wait:
        print("\nwaiting for the first build (a few minutes):")
        if wait_for_space(space_id, token):
            print(f"live: {url}")
        else:
            print("not confirmed yet; open the Space page to watch the build")
    else:
        print("\nthe first build takes a few minutes. Re-run with --wait to poll it.")


if __name__ == "__main__":
    main()
