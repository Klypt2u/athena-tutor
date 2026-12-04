"""Build the AWS Lambda deployment zip for the free build.

    .venv/Scripts/python.exe scripts/build_lambda_zip.py

The zip contains the app, the 32 MB reference index and Linux (manylinux) wheels, so it
can be uploaded directly in the Lambda console. It deliberately does not contain torch,
Gradio, uvicorn, the model checkpoint, or any secret.

Lambda handler: ``lambda_handler.handler``
Runtime: Python 3.13, x86_64.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "dist" / "lambda"
ZIP_PATH = ROOT / "dist" / "athena-lambda.zip"
PLATFORM = "manylinux2014_x86_64"
PYTHON_VERSION = "3.13"


def copy_app() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "free_app.py", BUILD / "free_app.py")
    shutil.copy2(ROOT / "lambda_handler.py", BUILD / "lambda_handler.py")
    shutil.copytree(
        ROOT / "src" / "tutor",
        BUILD / "src" / "tutor",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "finetune"),
    )
    (BUILD / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "data" / "knowledge.jsonl", BUILD / "data" / "knowledge.jsonl")


def install_deps() -> None:
    # Building a Linux package on Windows needs an explicit platform, and only wheels
    # are allowed: a source build here would produce Windows binaries Lambda cannot
    # load. This venv is uv-managed and has no `pip` module, so fall back to `uv pip`.
    if importlib.util.find_spec("pip"):
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(BUILD),
            "--platform",
            PLATFORM,
            "--python-version",
            PYTHON_VERSION,
            "--implementation",
            "cp",
            "--only-binary=:all:",
            "--upgrade",
            "-r",
            str(ROOT / "requirements-aws.txt"),
        ]
    else:
        uv = shutil.which("uv")
        if not uv:
            raise SystemExit(
                "Need pip or uv to install the Lambda dependencies. Install one, then re-run."
            )
        command = [
            uv,
            "pip",
            "install",
            "--target",
            str(BUILD),
            "--python-platform",
            PLATFORM,
            "--python-version",
            PYTHON_VERSION,
            "--only-binary",
            ":all:",
            "--upgrade",
            "-r",
            str(ROOT / "requirements-aws.txt"),
        ]
    print(" ".join(command))
    subprocess.run(command, check=True)


def make_zip() -> None:
    ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    ZIP_PATH.unlink(missing_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(BUILD.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(BUILD)
            # pip/uv entry-point launchers are Windows .exe files here and are useless
            # on Lambda; the empty .lock marker is packaging residue.
            if relative.parts[0] in {"bin", ".lock"}:
                continue
            archive.write(path, relative)
    size_mb = ZIP_PATH.stat().st_size / 1e6
    raw_mb = sum(p.stat().st_size for p in BUILD.rglob("*") if p.is_file()) / 1e6
    print(f"\nzip:  {ZIP_PATH}  ({size_mb:.1f} MB compressed, {raw_mb:.1f} MB unpacked)")
    if size_mb > 50:
        raise SystemExit("zip exceeds the 50 MB direct-upload limit; use S3 instead")
    print("handler: lambda_handler.handler")
    print("runtime: python3.13 / x86_64")


def main() -> None:
    if not (ROOT / "data" / "knowledge.jsonl").exists():
        raise SystemExit("data/knowledge.jsonl is missing; the tutor would have no references")
    copy_app()
    install_deps()
    make_zip()


if __name__ == "__main__":
    main()
