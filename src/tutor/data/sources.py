"""Openly licensed corpus sources for grades 1-12.

Every source here is explicitly licensed for reuse. Project Gutenberg used to be
the obvious choice for the public-domain literature side, but as of this build it
serves "Temporarily Down for Maintenance" on every endpoint and mirror, so the
corpus is built from the Wikimedia dumps instead. They are stable, mirrorable,
and carry clear licences.

Attribution requirements (CC BY-SA) attach to redistribution of the *text*, not
to publishing a model trained on it, but include the credits in the README if you
ship anything derived from the corpus itself.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DumpSource:
    """A MediaWiki XML dump we stream and strip into plain text."""

    key: str
    url: str
    licence: str
    grade_band: str
    subject: str
    description: str


# Order matters only for download progress reporting.
SOURCES: tuple[DumpSource, ...] = (
    DumpSource(
        key="simplewiki",
        url="https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2",
        licence="CC BY-SA 4.0",
        grade_band="1-6",
        subject="reading/science/social-studies",
        description="Simple English Wikipedia: short, plain sentences aimed at early readers.",
    ),
    DumpSource(
        key="enwikibooks",
        url="https://dumps.wikimedia.org/enwikibooks/latest/enwikibooks-latest-pages-articles.xml.bz2",
        licence="CC BY-SA 4.0",
        grade_band="7-12",
        subject="math/science/humanities",
        description="Wikibooks: collaboratively written open textbooks, chapter structured.",
    ),
)

SOURCES_BY_KEY = {s.key: s for s in SOURCES}


def get_source(key: str) -> DumpSource:
    try:
        return SOURCES_BY_KEY[key]
    except KeyError:
        known = ", ".join(sorted(SOURCES_BY_KEY))
        raise SystemExit(f"Unknown source {key!r}. Known sources: {known}") from None
