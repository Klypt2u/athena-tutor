"""Build a plain-text corpus from the openly licensed dumps.

Writes one JSONL file per source into data/raw/text/, each record carrying the
title, grade band, subject and licence so downstream steps can filter or weight.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .sources import SOURCES, get_source
from .wikidump import download, is_usable, iter_pages, strip_wikitext

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "raw"


def build(source_key: str, min_chars: int, max_docs: int | None) -> Path:
    source = get_source(source_key)
    print(f"[{source.key}] {source.description}")
    dump = download(source, RAW_DIR / "dumps")

    out_path = RAW_DIR / "text" / f"{source.key}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.part")

    kept = 0
    seen = 0
    skipped_ns = 0
    chars = 0
    with open(tmp_path, "w", encoding="utf-8") as out:
        for title, namespace, raw in iter_pages(dump):
            if namespace != "0":
                skipped_ns += 1
                continue
            seen += 1
            if seen % 20000 == 0:
                print(f"  scanned {seen:,} pages, kept {kept:,}")
            text = strip_wikitext(raw)
            if not is_usable(text, min_chars):
                continue
            record = {
                "title": title,
                "grade": source.grade_band,
                "subject": source.subject,
                "source": source.key,
                "licence": source.licence,
                "text": text,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
            chars += len(text)
            if max_docs is not None and kept >= max_docs:
                print(f"  hit --max-docs {max_docs:,}")
                break

    tmp_path.replace(out_path)
    print(
        f"  kept {kept:,} documents ({chars / 1e6:.1f}M chars), "
        f"skipped {skipped_ns:,} non-article pages"
    )
    print(f"  wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=[s.key for s in SOURCES], default=None,
                        help="Source key; repeatable. Defaults to all sources.")
    parser.add_argument("--min-chars", type=int, default=600, help="Minimum cleaned document length.")
    parser.add_argument("--max-docs", type=int, default=None, help="Cap documents per source (for smoke runs).")
    args = parser.parse_args()

    keys = args.source or [s.key for s in SOURCES]
    for key in keys:
        build(key, args.min_chars, args.max_docs)


if __name__ == "__main__":
    main()
