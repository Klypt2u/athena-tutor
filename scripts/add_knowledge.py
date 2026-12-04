"""Add your own notes to the retrieval library.

This does **not** train the model. It adds documents to the index the tutor searches,
which is how this project can know more without pretending a 30M model can memorise an
encyclopedia. After adding notes, rebuild the Space bundle so the new index is uploaded.

    .venv/Scripts/python.exe scripts/add_knowledge.py notes/climate.md
    .venv/Scripts/python.exe scripts/add_knowledge.py notes/ --source "class notes"
    .venv/Scripts/python.exe scripts/add_knowledge.py --text "A fact..." --title "My fact"

The index format is one JSON object per line: ``title``, ``lead``, ``source``, ``grade``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "data" / "knowledge.jsonl"
SUFFIXES = {".txt", ".md", ".markdown"}


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def lead_from(text: str, limit: int = 360) -> str:
    """The first clean sentences, kept short enough for the model's context window."""
    flat = clean(text)
    chosen: list[str] = []
    length = 0
    for sentence in re.split(r"(?<=[.!?])\s+", flat)[:6]:
        sentence = sentence.strip()
        if len(sentence) < 20:
            continue
        if chosen and length + 1 + len(sentence) > limit:
            break
        chosen.append(sentence)
        length += len(sentence) + 1
    lead = " ".join(chosen).strip()
    if lead and lead[-1] not in ".!?":
        cut = max(lead.rfind(". "), lead.rfind("! "), lead.rfind("? "))
        if cut > 40:
            lead = lead[: cut + 1]
    return lead


def title_from(path: Path, text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()[:70]
    return path.stem.replace("_", " ").replace("-", " ").strip().title()[:70]


def existing_titles(index: Path = INDEX) -> set[str]:
    titles: set[str] = set()
    if not index.exists():
        return titles
    with open(index, encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            title = str(record.get("title", "")).strip().lower()
            if title:
                titles.add(title)
    return titles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="text or Markdown files, or folders")
    parser.add_argument("--text", default="", help="a single note supplied on the command line")
    parser.add_argument("--title", default="", help="title for --text or a single file")
    parser.add_argument("--source", default="local-notes", help="provenance shown in citations")
    parser.add_argument(
        "--index",
        default=str(INDEX),
        help="index file to append to (default: data/knowledge.jsonl)",
    )
    args = parser.parse_args()

    inputs: list[tuple[Path | None, str]] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            inputs.extend(
                (child, child.read_text(encoding="utf-8", errors="ignore"))
                for child in sorted(path.rglob("*"))
                if child.is_file() and child.suffix.lower() in SUFFIXES
            )
        elif path.is_file():
            inputs.append((path, path.read_text(encoding="utf-8", errors="ignore")))
        else:
            raise SystemExit(f"no such file or folder: {path}")
    if args.text.strip():
        inputs.append((None, args.text))
    if not inputs:
        raise SystemExit("give me a file, a folder, or --text")
    if args.title and len(inputs) > 1:
        raise SystemExit("--title only works with one file or --text")

    index = Path(args.index)
    known = existing_titles(index)
    added: list[dict] = []
    for path, text in inputs:
        title = (args.title or (title_from(path, text) if path else "")).strip()[:70]
        lead = lead_from(text)
        if not title:
            print(f"skipped {path or 'text'}: no title")
            continue
        if len(lead) < 60:
            print(f"skipped {title}: less than 60 characters of usable text")
            continue
        key = title.lower()
        if key in known:
            print(f"skipped {title}: already in the index")
            continue
        known.add(key)
        added.append(
            {"title": title, "lead": lead, "source": args.source, "grade": ""}
        )

    if not added:
        raise SystemExit("nothing new to add")

    index.parent.mkdir(parents=True, exist_ok=True)
    with open(index, "a", encoding="utf-8", newline="\n") as handle:
        for record in added:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"added {len(added):,} document(s) to {index}")
    for record in added:
        print(f"  - {record['title']}")
    print("\nRebuild the Space bundle so the new index is included:")
    print("  .venv/Scripts/python.exe scripts/push_to_space.py --build-only")


if __name__ == "__main__":
    main()
