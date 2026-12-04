"""Interactive tutor CLI.

Two backends:
  scratch  - the from-scratch GPT trained by tutor.train / tutor.sft
  hf       - a base model plus a LoRA adapter from tutor.finetune.qlora
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .chat_format import build_prompt, extract_answer

ROOT = Path(__file__).resolve().parents[2]


class ScratchBackend:
    def __init__(self, checkpoint: str, tokenizer_path: str, device: str):
        from .generate import load_checkpoint
        from .tokenizer import BPETokenizer

        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.model, self.checkpoint = load_checkpoint(checkpoint, device)
        self.device = device

    def answer(self, grade: str, subject: str, question: str, **sampling) -> str:
        prompt = build_prompt(grade, subject, question)
        ids = self.tokenizer.encode(prompt, add_bos=True)
        idx = torch.tensor([ids], dtype=torch.long, device=self.device)
        out = self.model.generate(
            idx,
            max_new_tokens=sampling.get("max_new_tokens", 256),
            temperature=sampling.get("temperature", 0.8),
            top_k=sampling.get("top_k", 50),
            top_p=sampling.get("top_p", 0.95),
            eos_id=self.tokenizer.eos_id,
        )
        text = self.tokenizer.decode(out[0].tolist())
        return extract_answer(text)


class HFBackend:
    def __init__(self, base_model: str, adapter: str | None, device: str):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(adapter or base_model)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype)
        if adapter:
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.to(device).eval()
        self.device = device

    def answer(self, grade: str, subject: str, question: str, **sampling) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    f"You are a patient tutor for a grade {grade} student. "
                    f"Subject: {subject}. Answer at the right level, show your reasoning, "
                    "and keep it short."
                ),
            },
            {"role": "user", "content": question},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=sampling.get("max_new_tokens", 400),
                temperature=sampling.get("temperature", 0.7),
                top_p=sampling.get("top_p", 0.9),
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["scratch", "hf"], default="scratch")
    parser.add_argument("--checkpoint", default=str(ROOT / "runs" / "sft" / "best.pt"))
    parser.add_argument("--tokenizer", default=str(ROOT / "data" / "tokenizer.json"))
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", default=str(ROOT / "runs" / "qlora" / "adapter"))
    parser.add_argument("--grade", default="5")
    parser.add_argument("--subject", default="math")
    parser.add_argument("--question", default=None, help="Ask once and exit instead of a REPL.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.backend == "scratch":
        backend = ScratchBackend(args.checkpoint, args.tokenizer, args.device)
    else:
        adapter = args.adapter if Path(args.adapter).exists() else None
        if adapter is None:
            print(f"no adapter at {args.adapter}; using the base model unmodified")
        backend = HFBackend(args.base_model, adapter, args.device)

    grade, subject = args.grade, args.subject

    if args.question:
        print(backend.answer(grade, subject, args.question))
        return

    print("Tutor ready. Commands: :grade N   :subject NAME   :quit")
    print(f"Current: grade {grade}, {subject}\n")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.startswith(":"):
            command, _, value = question[1:].partition(" ")
            if command == "quit":
                break
            if command == "grade":
                grade = value.strip()
            elif command == "subject":
                subject = value.strip()
            else:
                print("unknown command")
            print(f"Current: grade {grade}, {subject}")
            continue
        print(f"\ntutor> {backend.answer(grade, subject, question)}\n")


if __name__ == "__main__":
    main()
