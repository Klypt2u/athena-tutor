"""QLoRA fine-tune of an open 3-4B model into a grades 1-12 tutor.

This is the path that produces a model worth actually using. A 4B model in 4-bit
NF4 occupies about 2.5 GB, leaving room for LoRA adapters, activations and
gradient checkpointing inside 8 GB of VRAM.

    python -m tutor.finetune.qlora --dry-run          # validate data and config
    python -m tutor.finetune.qlora                    # run the fine-tune
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


def load_records(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--data", default=str(ROOT / "data" / "sft" / "tutor_seed.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "runs" / "qlora"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--dry-run", action="store_true", help="Validate data and config, load no weights.")
    args = parser.parse_args()

    from ..chat_format import build_example, build_prompt

    records = load_records(Path(args.data))
    if not records:
        raise SystemExit(f"No records in {args.data}")
    grades = sorted({str(r.get("grade", "?")) for r in records})
    subjects = sorted({str(r.get("subject", "?")) for r in records})
    print(f"dataset: {len(records)} examples")
    print(f"  grade bands: {', '.join(grades)}")
    print(f"  subjects:    {', '.join(subjects)}")
    print(f"  model:       {args.model}")
    print(f"  LoRA r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout}")
    print(f"  effective batch = {args.batch_size * args.grad_accum} sequences")

    if args.dry_run:
        sample = records[0]
        text = build_example(sample["grade"], sample["subject"], sample["question"], sample["answer"])
        prompt = build_prompt(sample["grade"], sample["subject"], sample["question"])
        print("\nsample prompt:")
        print(prompt)
        print(f"\nsample full text ({len(text)} chars, {len(text.split())} words)")
        print("dry run: config and data OK, no weights loaded")
        return

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for QLoRA; no GPU was detected.")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize(record: dict) -> dict:
        prompt = build_prompt(record["grade"], record["subject"], record["question"])
        full = build_example(record["grade"], record["subject"], record["question"], record["answer"])
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ids = tokenizer(full, add_special_tokens=False, truncation=True,
                        max_length=args.max_seq_len)["input_ids"]
        labels = list(ids)
        for i in range(min(len(prompt_ids), len(labels))):
            labels[i] = -100  # only score the answer
        return {"input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)}

    dataset = Dataset.from_list(records).map(tokenize, remove_columns=list(records[0].keys()))
    print(f"tokenized {len(dataset)} examples")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULES,
        ),
    )
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    adapter_dir = Path(args.output) / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"saved adapter to {adapter_dir}")
    print(f"chat with: python -m tutor.chat --backend hf --adapter {adapter_dir}")


if __name__ == "__main__":
    main()
