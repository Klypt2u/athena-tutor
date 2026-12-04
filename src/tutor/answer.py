"""The answer policy, in one place.

Both the FastAPI server and the Hugging Face Space need to decide the same things:
which text (if any) grounds the answer, how the citation is formatted, and what to
say when the model produces nothing usable. Keeping that policy here means the two
entry points cannot drift apart.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .arith import try_solve
from .knowledge import get_knowledge, source_answers
from .page_qa import grounded_context, looks_like_chrome, rank_passages
from .webread import Page

# A retrieved article has to be a real match, not a passing mention.
MIN_REFERENCE_SCORE = 6.0

# The model has a 512-token window; keep the passage well inside it.
CONTEXT_CHARS = 520

FALLBACK_WITH_SOURCE = (
    "The model could not give a reliable explanation here. "
    "The quoted reference above is the trustworthy part."
)
FALLBACK_NO_SOURCE = (
    "I could not produce a reliable answer to that. Try rephrasing it, "
    "or attach the page you are reading."
)
FALLBACK_NO_REFERENCE = (
    "I don't have a reference for that, and I won't guess. I can answer from my "
    "reference library, compute maths exactly, or write an essay from sources or notes. "
    "Try a school topic, attach the page you are reading, or paste notes for an essay."
)


@dataclass
class Grounded:
    context: str = ""
    sources: list[str] = field(default_factory=list)
    title: str = ""
    unreadable: bool = False


_GREETING = re.compile(
    r"^(?:hi|hello|hey|yo|sup|thanks|thank you|good (?:morning|afternoon|evening)|"
    r"what(?:'s|s) up|how are you(?: doing)?)"
    r"(?:\s+there)?[\s!.,?]*$",
    re.IGNORECASE,
)


GREETING_REPLY = (
    "Hi — what are we working on? Ask a question, say **teach me** and I'll walk you "
    "through the method, or share a window and I'll read what's on it."
)


def is_greeting(text: str) -> bool:
    return bool(_GREETING.match((text or "").strip()))


def _library(question: str) -> Grounded:
    """The corpus fallback, shared by the page and no-page paths."""
    # Scan past the top hit: a correct answer to a shape question ("capital of
    # Australia") can rank below several articles that merely mention the words.
    hits = get_knowledge().search(question, limit=100)
    for hit in hits:
        if hit["score"] < MIN_REFERENCE_SCORE:
            continue
        if not source_answers(question, hit):
            continue
        return Grounded(
            context=hit["lead"][:CONTEXT_CHARS],
            sources=[hit["lead"]],
            title=hit["title"],
        )
    return Grounded()


def ground(question: str, page: Page | None) -> Grounded:
    """Attached page first, then the corpus the model was trained on."""
    # "hello there" must not pull in an article that happens to be called that.
    if page is None and _GREETING.match(question.strip()):
        return Grounded()

    if page is not None:
        if page.source != "screen" and looks_like_chrome(page.text):
            # The scrape is the site's menu. Do not quote it — but do not block a
            # library answer the student asked for either.
            found = _library(question)
            if found.sources:
                return found
            return Grounded(title=page.title, unreadable=True)
        context = grounded_context(page, question, limit=3, max_chars=CONTEXT_CHARS)
        sources = [p.text for p in rank_passages(page, question, limit=3)]
        if (
            not sources
            and page.source == "screen"
            and len(page.text) <= 1500
            and page.text.strip()
        ):
            # A screenshot is short by nature and its wording rarely matches the
            # question's, so fall back to the text itself rather than answering
            # from the open model. A tab or URL page is another matter: its first
            # 1500 characters are usually the site's menu, and quoting that as the
            # answer is worse than saying nothing was found.
            sources = [page.text.strip()[:CONTEXT_CHARS]]
            context = page.text.strip()[:CONTEXT_CHARS]
        return Grounded(context=context, sources=sources, title=page.title)

    return _library(question)


PAGE_UNREADABLE = (
    "I reached {site}, but the text I got was the site's menu, not the page itself. "
    "Paste the question or the passage you mean and I'll work from that."
)

PAGE_QUESTION_UNREADABLE = (
    "I can read {site}, but I can't see the question itself in the page text. "
    "Practice sites often draw problems on the page in a way I can't read. "
    "Paste the question here (or type it) and I'll solve it."
)

ASK_FOR_QUESTION = (
    "I don't see a question in your message — paste it here (or type it) and I'll solve it."
)

# "answer the question on ixl", "solve this question": an instruction to answer a
# question the student has in mind but has not typed.
_PAGE_QUESTION_ASK = re.compile(
    r"\b(?:answer|solve|do|work out)\s+(?:the|this|that|my)?\s*question\b",
    re.IGNORECASE,
)
# After "teach me" is stripped, the instruction is just "the question on the page".
_QUESTION_ON_PAGE = re.compile(
    r"^\s*(?:the|this|that)?\s*question\s+on\s+(?:the|this)\s+page\b",
    re.IGNORECASE,
)
# "what is the answer to 2+2": the wrapper adds nothing to the maths.
_ANSWER_TO = re.compile(
    r"^\s*(?:what(?:'s| is)\s+)?the\s+answer\s+to\s+(?P<rest>.+)$",
    re.IGNORECASE,
)


def asks_for_page_question(question: str) -> bool:
    text = question or ""
    return bool(
        _PAGE_QUESTION_ASK.search(text)
        or _QUESTION_ON_PAGE.match(text)
        or re.search(r"answer\s+(?:on|to)\s+the\s+page", text, re.IGNORECASE)
    )


def strip_question_wrapper(question: str) -> str:
    """Remove "answer the question", leaving anything the student did type.

    "do the question 5+5" must compute 10, and "what is the answer to 2+2" must
    compute 4; only an empty remainder is a request to paste the question.
    """
    text = (question or "").strip()
    match = _PAGE_QUESTION_ASK.search(text)
    if match:
        rest = text[match.end() :].strip(" :,-\t")
        return rest or text
    match = _ANSWER_TO.match(text)
    if match:
        return match.group("rest").strip(" ?\t")
    return text


_QUESTION_SENTENCE = re.compile(r"[^?\n]{8,240}\?")
_QUESTION_LABEL = re.compile(
    r"^\s*(?:(?:q(?:uestion)?|problem)\s*\d*\s*[:.)-]\s*|solve\s*:?\s*|"
    r"answer\s*:?\s*|(?:\d+)\s*[.)]\s*)",
    re.IGNORECASE,
)


def find_page_question(page: Page) -> str:
    """The first question sentence in a page, if it has one.

    Worksheet text often prefixes it with a label ("Solve:", "Q3."), which the
    arithmetic parser cannot read; drop the label before solving.
    """
    match = _QUESTION_SENTENCE.search(page.text or "")
    if not match:
        return ""
    return _QUESTION_LABEL.sub("", match.group(0)).strip()


def page_site(page: Page) -> str:
    """A short, reliable name for the page: its host, else its title."""
    host = urlparse(page.url or "").hostname or ""
    host = host.removeprefix("www.")
    return host or page.title or "that page"


def page_question_note(question: str, page: Page | None) -> str | None:
    """Ask for the question when the student means one we cannot see.

    A practice site draws its problems on the page; the text we can scrape is the
    surrounding menu. Quoting that menu back as the answer is the bug this guards
    against. If the scraped text does hold a question, solve it when the maths is
    exact; otherwise let the normal page path quote it.
    """
    if not asks_for_page_question(question):
        return None
    if page is None:
        rest = strip_question_wrapper(question)
        if rest != question and try_solve(rest):
            return None
        return ASK_FOR_QUESTION
    # A shared window is the one case where the question really is in the text: the
    # student put it on screen for us. A tab scrape is mostly the site's menu.
    if page.source == "screen" and "?" in page.text:
        return None
    found = find_page_question(page)
    if found:
        solved = try_solve(found)
        if solved:
            return (
                f"**{solved}**\n\nThe question on the page was: {found}\n"
                "Computed exactly, not estimated."
            )
    return PAGE_QUESTION_UNREADABLE.format(site=page_site(page))


# Shown when there is no text worth printing. It is a next step for the student rather
# than an apology for the software.
FALLBACK_OFF_TOPIC = (
    "**Check yourself:** Can you say that back in your own words? "
    "If any word in the quote is unclear, tell me which one."
)

_WORD = re.compile(r"[a-z0-9']{4,}")
_STOP = {
    "that", "this", "with", "from", "they", "their", "them", "there", "these",
    "which", "what", "when", "where", "have", "been", "were", "will", "would",
    "could", "should", "about", "into", "than", "then", "also", "some", "more",
    "most", "very", "much", "many", "such", "only", "other", "called", "known",
}


def citation_heading(sources: list[str], title: str) -> str:
    """Lead with what is actually known. The attempt label is added separately."""
    if not sources:
        return ""
    # The "explanation" label is added only when there is an explanation to show.
    return f"**{title or 'Reference'}**\n\n> {sources[0]}\n"
