"""Read text out of a shared screen or window.

There is no vision model here, and pretending otherwise would be dishonest. What the
machine does have is an OCR engine shipped with Windows: it turns a captured frame
into text, and then the ordinary grounding pipeline answers questions about that text.

Windows only, no extra dependencies. On other platforms `available()` is False and the
API reports the capability instead of failing in a confusing way.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("ocr.ps1")

# Screenshots are large; OCR does not need more than this and neither does the wire.
MAX_IMAGE_BYTES = 12_000_000


class OcrError(Exception):
    """The image could not be read as text."""


def available() -> bool:
    return sys.platform == "win32" and SCRIPT.exists()


def _prepare(image_path: Path) -> Path:
    """Downscale big frames and normalise to PNG, which OCR handles best."""
    try:
        from PIL import Image
    except ImportError:
        return image_path

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if image.width > 1800:
                ratio = 1800 / image.width
                image = image.resize((1800, max(1, int(image.height * ratio))))
            target = image_path.with_suffix(".png")
            image.save(target, "PNG", optimize=True)
            return target
    except Exception:
        return image_path


def image_to_text(image_path: str | Path, timeout: int = 60) -> str:
    if not available():
        raise OcrError("Screen reading needs Windows, where the built-in OCR engine lives.")

    path = Path(image_path)
    if not path.exists():
        raise OcrError("The captured frame was not saved.")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise OcrError("That frame is too large to read.")

    prepared = _prepare(path)

    try:
        completed = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(SCRIPT),
                "-Path",
                str(prepared),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise OcrError("Reading the screen took too long.") from exc
    except OSError as exc:
        raise OcrError(f"Could not start the OCR engine: {exc}") from exc

    output = (completed.stdout or "").strip()
    if completed.returncode != 0 or "OCR_OK" not in output:
        if "OCR_ENGINE_UNAVAILABLE" in output:
            raise OcrError("No OCR language pack is installed on this machine.")
        detail = (completed.stderr or output or "unknown error").strip().splitlines()
        raise OcrError(f"Could not read that frame: {detail[-1] if detail else 'unknown'}")

    lines = output.splitlines()
    body = "\n".join(line for line in lines[1:]).strip()
    if len(body) < 12:
        raise OcrError("That frame had almost no readable text — try a larger window or zoom in.")
    return body


def text_to_tempfile(image_bytes: bytes, suffix: str = ".png") -> Path:
    handle, name = tempfile.mkstemp(suffix=suffix, prefix="athena-frame-")
    with open(handle, "wb") as stream:
        stream.write(image_bytes)
    return Path(name)
