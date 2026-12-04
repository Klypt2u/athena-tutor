"""Turn the corpus into a compact lookup of article titles and their opening text.

The model is small, but the corpus it learned from is not. Keeping one clean
definition per article gives the tutor something real to stand on: when a student
asks "what is a volcano", we can hand the model the encyclopedia's own opening
sentences instead of hoping it remembers them.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "text"
OUT = ROOT / "data" / "knowledge.jsonl"

_BAD_TITLE = re.compile(
    r"^(list of|index of|timeline of|outline of|glossary of|category:)|"
    r"\(disambiguation\)$|^\d{4}$",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def lead_paragraph(text: str) -> str:
    """The first clean paragraph of prose.

    Wikitext leaves image captions at the top of many articles, so the first
    sentences are often fragments like "erupting on May 18, 1980]]". Taking those
    dropped whole articles (Volcano, Photosynthesis) from the index. Walk forward
    until a paragraph looks like a real lead.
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


def lead_of(text: str, max_chars: int) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    flat = re.sub(r"\(listen\)|\(help·info\)", "", flat)
    chosen: list[str] = []
    length = 0
    for sentence in _SENTENCE_END.split(flat)[:6]:
        sentence = sentence.strip()
        if not sentence:
            continue
        if chosen and length + 1 + len(sentence) > max_chars:
            break
        chosen.append(sentence)
        length += len(sentence) + 1
    lead = " ".join(chosen).strip()
    # A lead that trails into a colon or a fragment is cut back to its last full
    # sentence, rather than throwing the whole article away.
    if lead and lead[-1] not in ".!?":
        cut = max(lead.rfind(". "), lead.rfind("! "), lead.rfind("? "))
        if cut > 40:
            lead = lead[: cut + 1]
    return lead


def usable(title: str, lead: str) -> bool:
    if not title or len(title) > 70 or "/" in title or "|" in title:
        return False
    if _BAD_TITLE.search(title) or _NON_ASCII.search(title):
        return False
    if not 60 <= len(lead) <= 420:
        return False
    if not lead[0].isupper() or not lead.endswith((".", "!", "?")):
        return False
    if "]]" in lead or "|" in lead or "{{" in lead:
        return False
    if len(_NON_ASCII.findall(lead)) > max(2, len(lead) // 60):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-chars", type=int, default=360)
    parser.add_argument("--limit", type=int, default=150_000)
    args = parser.parse_args()

    paths = sorted(RAW.glob("*.jsonl"))
    if not paths:
        raise SystemExit(f"no corpus in {RAW}")

    seen: set[str] = set()
    written = 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as out:
        for path in paths:
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if written >= args.limit:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    title = record["title"].strip()
                    key = title.lower()
                    if key in seen:
                        continue
                    lead = lead_of(lead_paragraph(record["text"]), args.max_chars)
                    if not usable(title, lead):
                        continue
                    seen.add(key)
                    out.write(
                        json.dumps(
                            {
                                "title": title,
                                "lead": lead,
                                "source": record.get("source", ""),
                                "grade": record.get("grade", ""),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    written += 1

    size = OUT.stat().st_size / 1e6
    print(f"wrote {written:,} articles -> {OUT} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
