"""Model backends for the tutor app.

`hf`      - a real instruction-tuned model from the Hugging Face cache (default).
`scratch` - the from-scratch 30M model, kept as an honest fallback.

The backend loads in a background thread so the web UI can come up immediately and
show a loading state, instead of the page hanging on a 3 GB weight load.
"""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_HF_MODEL = os.environ.get("TUTOR_MODEL", "")
# The project's own model is the default: this app ships the model we trained.
BACKEND_CHOICE = os.environ.get("TUTOR_BACKEND", "scratch").lower()
QUANT = os.environ.get("TUTOR_QUANT", "none").lower()
MAX_CONTEXT = int(os.environ.get("TUTOR_MAX_CONTEXT", "8192"))

# Preferred first: a 4B model in 4-bit NF4 fits an 8 GB card and is far better at
# reading a page than the 1.7B. Everything here falls through on failure.
CANDIDATES: list[tuple[str, str]] = (
    [(DEFAULT_HF_MODEL, QUANT)]
    if DEFAULT_HF_MODEL
    else [
        ("Qwen/Qwen3-4B-Instruct-2507", "4bit"),
        ("Qwen/Qwen3-1.7B", "none"),
    ]
)


class BackendError(RuntimeError):
    pass


def cuda_device(torch_module) -> str | None:
    """"cuda" only when there is a device we can actually use.

    On some builds `cuda.is_available()` is true with `device_count() == 0` (a CPU-only
    container can look like this), and `map_location="cuda"` then fails at load time.
    """
    try:
        if torch_module.cuda.is_available() and torch_module.cuda.device_count() > 0:
            return "cuda"
    except (AttributeError, RuntimeError):
        return None
    return None


class HFBackend:
    label = "hf"

    def __init__(self, model_id: str, quant: str = "none"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.quant = quant
        self.device = cuda_device(torch) or "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        kwargs: dict = {"dtype": dtype}
        if quant == "4bit" and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            kwargs["device_map"] = {"": 0}
        else:
            kwargs["device_map"] = self.device

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if self.device == "cpu":
            self.model.to("cpu")
        self.model.eval()

    def describe(self) -> dict:
        return {
            "backend": "hf",
            "model": self.model_id,
            "device": self.device,
            "quant": self.quant if self.quant == "4bit" else "bf16",
        }

    def stream(self, system: str, messages: list[dict], max_new_tokens: int = 700) -> Iterator[str]:
        import torch
        from transformers import TextIteratorStreamer

        conversation = [{"role": "system", "content": system}] + messages
        prompt = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        budget = max(256, MAX_CONTEXT - max_new_tokens)
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=budget
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True, timeout=120
        )
        errors: list[Exception] = []

        def run() -> None:
            try:
                with torch.no_grad():
                    self.model.generate(
                        **inputs,
                        streamer=streamer,
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.9,
                        top_k=40,
                        repetition_penalty=1.05,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
            except Exception as exc:  # surfaced after the stream drains
                errors.append(exc)
                streamer.end()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece
        finally:
            thread.join(timeout=5)
        if errors:
            raise BackendError(str(errors[0]))


class ScratchBackend:
    """The 30M from-scratch model. Kept for honesty, and for offline use."""

    label = "scratch"

    def __init__(self, checkpoint: Path, tokenizer_path: Path):
        import torch

        from .model import GPT, GPTConfig
        from .tokenizer import BPETokenizer

        self.torch = torch
        self.device = cuda_device(torch) or "cpu"
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)
        self.model = GPT(GPTConfig(**state["config"])).to(self.device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.checkpoint_path = checkpoint

    def describe(self) -> dict:
        return {
            "backend": "scratch",
            "model": f"gradeschool-llm 30M ({self.checkpoint_path.name})",
            "device": self.device,
            "quant": "bf16",
        }

    def stream_prompt(self, prompt: str, max_new_tokens: int = 200, temperature: float = 0.7) -> Iterator[str]:
        """Generate from a pre-built prompt, streaming as it goes."""
        block_size = self.model.cfg.block_size
        ids = self.tokenizer.encode(prompt, add_bos=True)
        # Leave room for the reply inside the context window.
        budget = max(8, block_size - len(ids) - 1)
        max_new_tokens = max(1, min(max_new_tokens, budget))
        idx = self.torch.tensor([ids], dtype=self.torch.long, device=self.device)
        out = self.model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            eos_id=self.tokenizer.eos_id,
        )
        text = self.tokenizer.decode(out[0].tolist()[len(ids) :]).strip()
        text = text.split("\n\n")[0].strip()
        for i in range(0, len(text), 3):
            yield text[i : i + 3]

    def stream(self, system: str, messages: list[dict], max_new_tokens: int = 220) -> Iterator[str]:
        question = messages[-1]["content"] if messages else ""
        grade = "5"
        for line in system.splitlines():
            if line.startswith("The student is in grade "):
                grade = line.split()[-1].rstrip(".")
        prompt = f"Grade {grade}. Subject: general.\nQuestion: {question}\nAnswer:"
        return self.stream_prompt(prompt, max_new_tokens=max_new_tokens)


class ModelManager:
    """Loads one backend, in the background, and reports progress."""

    def __init__(self) -> None:
        self.backend = None
        self.state = "loading"
        self.message = "Starting up"
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._started = False

    def start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            choice = BACKEND_CHOICE
            scratch_ckpt = ROOT / "runs" / "sft" / "best.pt"
            if choice in ("auto", "hf"):
                failures: list[str] = []
                for model_id, quant in CANDIDATES:
                    try:
                        self.state = "loading"
                        self.message = f"Loading {model_id} ({quant}); first run downloads it"
                        self.backend = HFBackend(model_id, quant)
                        self.state = "ready"
                        self.message = "Ready"
                        return
                    except Exception as exc:
                        failures.append(f"{model_id}: {exc}")
                        self.backend = None
                if choice == "hf":
                    raise BackendError(" | ".join(failures))
                self.message = f"Falling back to the scratch model ({failures[-1]})"
            if not scratch_ckpt.exists() and (ROOT / "runs" / "pretrain" / "best.pt").exists():
                scratch_ckpt = ROOT / "runs" / "pretrain" / "best.pt"
            if not scratch_ckpt.exists():
                raise BackendError("No model available: nothing is cached and no checkpoint exists.")
            self.state = "loading"
            self.message = "Loading the from-scratch model"
            self.backend = ScratchBackend(scratch_ckpt, ROOT / "data" / "tokenizer.json")
            self.state = "ready"
            self.message = "Ready"
        except Exception as exc:
            self.state = "error"
            self.message = str(exc)
        finally:
            self._ready.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._ready.wait(timeout)

    def status(self) -> dict:
        payload = {"state": self.state, "message": self.message}
        if self.backend is not None:
            payload.update(self.backend.describe())
        return payload

    def stream(
        self,
        system: str,
        messages: list[dict],
        max_new_tokens: int = 700,
        prompt: str | None = None,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        if self.state != "ready" or self.backend is None:
            raise BackendError(self.message or "The model is still loading.")
        if self.backend.label == "scratch":
            return self.backend.stream_prompt(
                prompt or "", max_new_tokens=max_new_tokens, temperature=temperature
            )
        return self.backend.stream(system, messages, max_new_tokens=max_new_tokens)
