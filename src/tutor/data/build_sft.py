"""Build a large instruction-tuning set from the corpus.

Two sources of examples:

1. **Corpus-derived Q&A.** For every article we turn the title and its opening
   sentences into "What is X?" / "Explain X for grade N." pairs. Wikibooks and
   Simple Wikipedia are written *to explain things*, so their leads are unusually
   good answers.
2. **Arithmetic drills**, generated with exact answers, so the model learns to carry
   digits instead of inventing them. Anything beyond its reach is still covered by
   the calculator in `tutor.arith`, which runs before the model ever speaks.

Output: data/sft/train.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "text"
OUT = ROOT / "data" / "sft" / "train.jsonl"
SEED = ROOT / "data" / "sft" / "tutor_seed.jsonl"

# Titles that make bad questions.
_BAD_TITLE = re.compile(
    r"^(list of|index of|timeline of|outline of|glossary of|category:)|"
    r"\(disambiguation\)$|^\d{4}$",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def lead_paragraph(text: str) -> str:
    """The first clean paragraph of prose, skipping image-caption residue.

    Wikitext leaves captions at the top of many articles, so the first sentences are
    often fragments ending in "]]". Without this, the real definition is skipped and
    the article is discarded as unusable.
    """
    flat = text.replace("\u00a0", " ").replace("\r", "")
    for block in re.split(r"\n\s*\n", flat):
        candidate = re.sub(r"\s+", " ", block).strip()
        if "]]" in candidate:
            candidate = candidate.rsplit("]]", 1)[1].strip()
        candidate = re.sub(r"^(thumb|right|left|frame|\d+px)\|?", "", candidate).strip()
        if len(candidate) < 80 or not candidate[0].isupper():
            continue
        if "]]" in candidate or "|" in candidate or "{{" in candidate:
            continue
        if not re.search(r"[.!?]", candidate):
            continue
        return candidate
    return ""


def first_sentences(text: str, max_chars: int) -> str:
    """The opening sentences of a document, trimmed to a budget.

    Always returns whole sentences. A hard character cap is not enough: some pages
    have no sentence breaks at all, and a 45,000-character "answer" teaches the
    model nothing but how to run on.
    """
    flat = re.sub(r"\s+", " ", text).strip()
    flat = re.sub(r"\(listen\)|\(help·info\)", "", flat)
    parts = _SENTENCE_END.split(flat)
    chosen: list[str] = []
    length = 0
    for sentence in parts[:8]:
        sentence = sentence.strip()
        if not sentence:
            continue
        if chosen and length + 1 + len(sentence) > max_chars:
            break
        chosen.append(sentence)
        length += len(sentence) + 1
        if length >= max_chars * 0.7:
            break
    lead = " ".join(chosen).strip()
    if lead and lead[-1] not in ".!?":
        cut = max(lead.rfind(". "), lead.rfind("! "), lead.rfind("? "))
        if cut > 40:
            lead = lead[: cut + 1]
    return lead


def acceptable_answer(answer: str) -> bool:
    """Reject the leads that make a bad teaching answer."""
    if not 90 <= len(answer) <= 340:
        return False
    if not answer[0].isupper():
        return False
    if answer[:1] in {",", ")", "]", "|", ";", ":"}:
        return False
    if "]]" in answer or "|" in answer or "{{" in answer:
        return False
    if not answer.endswith((".", "!", "?")):
        return False
    if len(answer.split()) < 15:
        return False
    # Wikibooks carries a lot of German and French; keep English-looking prose only.
    if len(_NON_ASCII.findall(answer)) > max(2, len(answer) // 60):
        return False
    return True


def acceptable_title(title: str) -> bool:
    if not title or len(title) > 70:
        return False
    if _BAD_TITLE.search(title) or "/" in title or "|" in title:
        return False
    if _NON_ASCII.search(title):
        return False
    return True


def corpus_examples(records: list[dict], per_doc: int, max_chars: int) -> list[dict]:
    examples: list[dict] = []
    for record in records:
        title = record["title"].strip()
        if not acceptable_title(title):
            continue
        answer = first_sentences(lead_paragraph(record["text"]), max_chars)
        if not acceptable_answer(answer):
            continue
        grade = record.get("grade", "7")
        subject = record.get("subject", "general").split("/")[0]
        low_grade = grade.split("-")[0]

        templates = [
            (f"What is {title}?", answer),
            (f"Explain {title} for a grade {low_grade} student.", answer),
            (f"Tell me about {title}.", answer),
        ]
        for question, body in templates[:per_doc]:
            examples.append(
                {"grade": low_grade, "subject": subject, "question": question, "answer": body}
            )
    return examples


def arithmetic_examples(count: int, rng: random.Random) -> list[dict]:
    examples: list[dict] = []
    for _ in range(count):
        kind = rng.random()
        if kind < 0.4:
            a, b = rng.randint(2, 12), rng.randint(2, 12)
            q, a_ans = f"{a} × {b}", a * b
            steps = f"{a} × {b} = {a_ans}."
        elif kind < 0.6:
            a, b = rng.randint(10, 99), rng.randint(2, 9)
            q, a_ans = f"{a} × {b}", a * b
            steps = f"{a} × {b} = {a_ans}."
        elif kind < 0.75:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            q, a_ans = f"{a} + {b}", a + b
            steps = f"{a} + {b} = {a_ans}."
        elif kind < 0.9:
            a, b = rng.randint(20, 99), rng.randint(2, 19)
            if a < b:
                a, b = b, a
            q, a_ans = f"{a} - {b}", a - b
            steps = f"{a} - {b} = {a_ans}."
        else:
            denominator = rng.choice([2, 3, 4, 5, 6, 8])
            numerator = rng.randint(1, denominator - 1)
            q = f"What is {numerator}/{denominator} of {denominator * rng.randint(2, 9)}?"
            whole = int(q.rsplit(" ", 1)[-1].rstrip("?"))
            a_ans = whole * numerator // denominator
            steps = f"{numerator}/{denominator} of {whole} is {whole} divided by {denominator}, times {numerator} = {a_ans}."
        examples.append(
            {"grade": "4", "subject": "math", "question": q, "answer": steps}
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-doc", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--max-answer-chars", type=int, default=300)
    parser.add_argument("--max-docs", type=int, default=14000)
    parser.add_argument("--arithmetic", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    paths = sorted(RAW.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"No corpus in {RAW}. Run -m tutor.data.build_corpus first.")

    records: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    rng.shuffle(records)
    records = records[: args.max_docs]
    print(f"corpus documents: {len(records):,}")

    examples = corpus_examples(records, args.per_doc, args.max_answer_chars)
    print(f"corpus examples:   {len(examples):,}")

    examples += arithmetic_examples(args.arithmetic, rng)
    print(f"arithmetic:        {args.arithmetic:,}")

    if SEED.exists():
        with open(SEED, encoding="utf-8") as handle:
            seed = [json.loads(line) for line in handle if line.strip()]
        examples += seed
        print(f"hand-written seed: {len(seed)}")

    rng.shuffle(examples)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    lengths = [len(e["answer"]) for e in examples]
    print(f"\nwrote {len(examples):,} examples -> {OUT}")
    print(f"answer length: mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")


if __name__ == "__main__":
    main()
