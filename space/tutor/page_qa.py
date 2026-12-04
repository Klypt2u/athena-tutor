"""Grounded answers about a web page.

A 30M-parameter model cannot reason over a long document. It *can* attend to a few
hundred words and restate them. So we do the retrieval ourselves: score the page's
sentences against the question, and hand the model only the best passages.

The selected passages are also returned to the UI. That way the user always sees the
exact sentences the answer came from, even when the model's phrasing is poor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .webread import Page

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had",
    "her", "was", "one", "our", "out", "has", "have", "this", "that", "with",
    "from", "they", "what", "when", "where", "which", "who", "why", "how", "does",
    "did", "about", "into", "than", "then", "there", "their", "them", "these",
    "page", "article", "according", "does", "say", "tell", "explain",
}


# Menu text is not prose: it has few function words and a high share of title-case
# labels. Quoting it as an answer is the failure this test exists to stop.
_FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "that", "this", "it", "for", "with", "on", "at", "by", "as", "be", "you",
    "we", "they", "he", "she", "his", "her", "not", "but", "from", "have", "has",
    "had", "can", "will", "would", "there", "their", "what", "which", "who",
    "when", "where", "why", "how", "do", "does", "did", "if", "so", "than", "then",
    "because",
}


def looks_like_chrome(text: str) -> bool:
    """True when the scraped text is mostly the site's menu, not its content."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text or "")
    if len(words) < 15:
        return False
    function_ratio = sum(1 for w in words if w.lower() in _FUNCTION_WORDS) / len(words)
    capital_ratio = sum(1 for w in words if w[0].isupper()) / len(words)
    return function_ratio < 0.22 and capital_ratio > 0.35


def _terms(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9']{3,}", text.lower())
        if word not in _STOPWORDS
    ]


def sentences(text: str, min_chars: int = 24, max_sentences: int = 400) -> list[str]:
    flat = re.sub(r"\s+", " ", text).strip()
    out: list[str] = []
    for piece in _SENTENCE.split(flat):
        piece = piece.strip()
        if len(piece) >= min_chars:
            out.append(piece)
        if len(out) >= max_sentences:
            break
    return out


@dataclass
class Passage:
    text: str
    score: float

    def as_dict(self) -> dict:
        return {"text": self.text, "score": round(self.score, 3)}


def rank_passages(page: Page, question: str, limit: int = 4) -> list[Passage]:
    terms = _terms(question)
    if not terms:
        return []
    scored: list[Passage] = []
    for index, sentence in enumerate(sentences(page.text)):
        haystack = sentence.lower()
        hits = sum(haystack.count(term) for term in terms)
        if hits == 0:
            continue
        # Reward covering distinct question terms over repeating one word.
        distinct = sum(1 for term in set(terms) if term in haystack)
        score = distinct * 2 + hits * 0.25 - index * 0.002
        scored.append(Passage(text=sentence, score=score))
    scored.sort(key=lambda passage: -passage.score)
    return scored[:limit]


def grounded_context(page: Page, question: str, limit: int = 4, max_chars: int = 1400) -> str:
    """Passages to put in front of the model, in reading order."""
    passages = rank_passages(page, question, limit=limit)
    if not passages:
        return ""
    # Keep the page's own ordering so the passages read coherently. A passage that
    # is not found must not jump to the front with find()'s -1.
    located = [(page.text.find(p.text), p) for p in passages]
    located = [(position, p) for position, p in located if position >= 0] or [
        (0, p) for p in passages
    ]
    ordered = [p for _, p in sorted(located, key=lambda pair: pair[0])]
    budget = max_chars
    kept: list[str] = []
    for passage in ordered:
        if budget <= 0:
            break
        kept.append(passage.text)
        budget -= len(passage.text)
    return " ".join(kept)



