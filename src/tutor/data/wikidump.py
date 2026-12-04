"""Download and parse MediaWiki XML dumps into plain text.

Streaming only: the simplewiki dump is 362 MB compressed (about 1.5 GB of XML)
and the wikibooks dump is 204 MB, so nothing is ever loaded whole.
"""

from __future__ import annotations

import bz2
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterator

from .sources import DumpSource

USER_AGENT = "gradeschool-llm/0.1 (educational model training; contact: local)"


def download(source: DumpSource, dest_dir: Path, force: bool = False) -> Path:
    """Fetch a dump, resuming nothing but skipping when already present."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = source.url.rsplit("/", 1)[-1]
    dest = dest_dir / name
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / 1e6
        print(f"  cached: {dest.name} ({size_mb:.0f} MB)")
        return dest

    print(f"  downloading {source.url}")
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("Content-Length", 0))
            done = 0
            last_report = time.time()
            with open(tmp, "wb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if time.time() - last_report > 5:
                        pct = (done / total * 100) if total else 0
                        print(f"    {done / 1e6:7.1f} MB / {total / 1e6:.1f} MB ({pct:5.1f}%)")
                        last_report = time.time()
    except (urllib.error.URLError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"Download failed for {source.key}: {exc}") from exc

    tmp.replace(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)")
    return dest


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


def iter_pages(path: Path) -> Iterator[tuple[str, str, str]]:
    """Yield (title, namespace, wikitext) for every page in a dump."""
    with bz2.open(path, "rb") as handle:
        context = ET.iterparse(handle, events=("start", "end"))
        _, root = next(context)
        for event, elem in context:
            if event != "end" or _local(elem.tag) != "page":
                continue
            title = elem.findtext("{*}title") or ""
            namespace = elem.findtext("{*}ns") or "0"
            text = elem.findtext("{*}revision/{*}text") or ""
            yield title, namespace, text
            elem.clear()
            root.clear()


# --------------------------------------------------------------------- cleaning

_TAG_BLOCK = re.compile(
    r"<(gallery|timeline|score|imagemap|syntaxhighlight|source|math|chem|table)\b.*?</\1>",
    re.S | re.I,
)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REF_PAIRED = re.compile(r"<ref\b[^>]*>.*?</ref>", re.S | re.I)
_REF_SELF = re.compile(r"<ref\b[^>]*/\s*>", re.I)
_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
_FILE_LINK = re.compile(r"\[\[(?:File|Image|Category|Media)\s*:[^\]]*\]\]", re.I)
_LINK_PIPED = re.compile(r"\[\[([^\]|]+)\|([^\]]+)\]\]")
_LINK_PLAIN = re.compile(r"\[\[([^\]]+)\]\]")
_EXT_LINK = re.compile(r"\[(?:https?|ftp)://[^\s\]]*\s*([^\]]*)\]")
_BARE_URL = re.compile(r"https?://\S+")
_HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)
_QUOTES = re.compile(r"'{2,5}")
_LIST_MARK = re.compile(r"^[*#:;]+\s*", re.M)
_HTML = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")


def _drop_tables(text: str) -> str:
    if "{|" not in text:
        return text
    out: list[str] = []
    depth = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("{|"):
            depth += 1
            continue
        if depth and stripped.startswith("|}"):
            depth -= 1
            continue
        if depth:
            continue
        out.append(line)
    return "\n".join(out)


def strip_wikitext(text: str) -> str:
    """Reduce wikitext markup to running prose. Deliberately lossy."""
    if not text:
        return ""
    text = _COMMENT.sub(" ", text)
    text = _TAG_BLOCK.sub(" ", text)
    text = _REF_PAIRED.sub(" ", text)
    text = _REF_SELF.sub(" ", text)
    text = _drop_tables(text)

    # Templates nest; peel the innermost ones until the text stops changing.
    for _ in range(12):
        new = _TEMPLATE.sub(" ", text)
        if new == text:
            break
        text = new

    text = _FILE_LINK.sub(" ", text)
    text = _LINK_PIPED.sub(r"\2", text)
    text = _LINK_PLAIN.sub(r"\1", text)
    text = _EXT_LINK.sub(r"\1", text)
    text = _BARE_URL.sub(" ", text)
    text = _HEADING.sub(r"\2", text)
    text = _QUOTES.sub("", text)
    text = _LIST_MARK.sub("", text)
    text = _HTML.sub(" ", text)
    for entity, char in (
        ("&nbsp;", " "),
        ("&amp;", "&"),
        ("&quot;", '"'),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&ndash;", "-"),
        ("&mdash;", "-"),
    ):
        text = text.replace(entity, char)

    text = _SPACES.sub(" ", text)
    text = _BLANKS.sub("\n\n", text)

    # Drop residual markup lines that survived template peeling.
    kept = [
        line
        for line in text.split("\n")
        if not line.lstrip().startswith(("|", "!", "{{", "}}", "__", "[[Category:"))
    ]
    return "\n".join(kept).strip()


def is_usable(text: str, min_chars: int) -> bool:
    if len(text) < min_chars:
        return False
    lowered = text[:200].lower()
    if lowered.lstrip().startswith(("#redirect", "#redirect")):
        return False
    # Reject pages that are mostly leftovers rather than prose.
    letters = sum(ch.isalpha() for ch in text)
    return letters / max(len(text), 1) > 0.5
