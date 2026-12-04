"""A small, dependency-free retrieval index over the training corpus.

Why this exists: a 30M-parameter model cannot store an encyclopedia. But the corpus
it was trained on *is* an encyclopedia. Retrieving the relevant article's opening
sentences and putting them in the prompt turns "invent something plausible" into
"read this and continue", which is the one thing a small model is actually good at.

The index is two inverted lists (title terms, lead terms). Everything is plain
Python: 150k short documents fit comfortably in memory and answer in microseconds.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "knowledge.jsonl"
# In the Hugging Face Space the package sits at the repo root, so the corpus index is
# one level up from the package rather than two.
if not DEFAULT_PATH.exists():
    _ALT = Path(__file__).resolve().parents[1] / "data" / "knowledge.jsonl"
    if _ALT.exists():
        DEFAULT_PATH = _ALT

_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can", "had",
    "her", "was", "one", "our", "out", "has", "have", "this", "that", "with",
    "from", "they", "what", "when", "where", "which", "who", "why", "how", "does",
    "did", "about", "into", "than", "then", "there", "their", "them", "these",
    "tell", "explain", "describe", "mean", "means", "please", "would",
    "could", "should", "know", "give", "some", "more", "much", "many", "very",
    # Conversational filler. "whats up" once retrieved the article "Whats Poppin"
    # because "whats" was treated as a content word.
    "whats", "what's", "hows", "how's", "whys", "why's", "wheres", "where's",
    "whos", "who's", "wat", "wut", "huh", "ok", "okay", "hey", "hello", "hi",
    "thanks", "thank",
    # School-question framing. These describe the task, not the subject.
    "write", "wrote", "written", "essay", "essays", "paragraph", "paragraphs",
    "report", "reports", "composition", "compositions", "importance", "benefit",
    "benefits", "effect", "effects", "impact", "impacts", "advantage", "advantages",
    "disadvantage", "disadvantages", "cause", "causes", "reason", "reasons", "role",
    "significance", "summary", "conclusion", "introduction", "example", "examples",
    "grade", "grades", "student", "students", "kid", "kids", "child", "children",
    "simple", "simply", "easy", "understand", "explanation", "work", "works",
    "working", "happen", "happens", "painted", "invented", "discovered", "created",
    "built", "made", "far", "away", "big", "large", "small", "tall",
}

# Very light plural folding. Retrieval is lexical, so "volcanoes" has to find the
# article called "Volcano" without pulling in a stemming library.
_IRREGULAR = {
    "children": "child", "people": "person", "men": "man", "women": "woman",
    "mice": "mouse", "geese": "goose", "feet": "foot", "teeth": "tooth",
}
_UNSTEMMED = {
    "species", "series", "means", "news", "physics", "mathematics", "politics",
    "economics", "analysis", "basis", "crisis", "thesis",
}

# Superlatives describe the same comparison in different words. Folding them lets
# "tallest mountain" find the article that says "highest mountain".
_SUPERLATIVE_CANON = {
    "tallest": "highest",
    "largest": "biggest",
    "larger": "big",
}


def _canonical(word: str) -> str:
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if word in _UNSTEMMED or len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("oes", "ches", "shes", "xes", "zes", "ses")) and len(word) > 4:
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        # "mars" is a planet, not the plural of "mar".
        return word[:-1]
    return _SUPERLATIVE_CANON.get(word, word)


MAX_POSTINGS = 4000


def terms(text: str) -> list[str]:
    return [
        _canonical(word)
        for word in re.findall(r"[a-z0-9']+", text.lower())
        if len(word) > 2 and word not in _STOPWORDS
    ]


class Knowledge:
    def __init__(self, path: str | Path = DEFAULT_PATH) -> None:
        self.docs: list[dict] = []
        self.title_index: dict[str, list[int]] = defaultdict(list)
        self.lead_index: dict[str, list[int]] = defaultdict(list)
        self.loaded = False
        self.path = Path(path)

    def load(self) -> bool:
        if self.loaded:
            return True
        if not self.path.exists():
            return False
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                index = len(self.docs)
                self.docs.append(record)
                for term in set(terms(record["title"])):
                    postings = self.title_index[term]
                    if len(postings) < MAX_POSTINGS:
                        postings.append(index)
                for term in set(terms(record["lead"])):
                    postings = self.lead_index[term]
                    if len(postings) < MAX_POSTINGS:
                        postings.append(index)
        self.loaded = True
        return True

    def search(self, question: str, limit: int = 1) -> list[dict]:
        if not self.loaded and not self.load():
            return []
        query = list(dict.fromkeys(terms(question)))
        if not query:
            return []

        title_hits: dict[int, int] = defaultdict(int)
        lead_hits: dict[int, int] = defaultdict(int)
        for term in query:
            for index in self.title_index.get(term, ()):
                title_hits[index] += 1
            for index in self.lead_index.get(term, ()):
                lead_hits[index] += 1

        scored: list[tuple[float, int]] = []
        wanted = set(query)
        for index in set(title_hits) | set(lead_hits):
            hits = title_hits.get(index, 0)
            title_terms = set(terms(self.docs[index]["title"]))
            lead_terms = set(terms(self.docs[index]["lead"]))
            # A title match means the article is *about* the question. But a partial
            # title match is not enough: "president of Mars" matched the article
            # "President" even though Mars is never mentioned. If the title does not
            # cover the whole question, every question word must appear in the text.
            if hits < len(wanted) and (wanted - (title_terms | lead_terms)):
                continue
            # A lead match only means the word appears somewhere in it.
            score = hits * 5.0 + lead_hits.get(index, 0) * 1.0
            score += 4.0 * (hits / max(1, len(query)))
            if len(wanted) >= 2 and lead_hits.get(index, 0) >= len(wanted):
                # All query terms in the lead is a strong signal even when the title
                # does not repeat them ("Canberra" for "capital of Australia").
                score += 5.0
            # Prefer the shortest title that covers the question: "Volcano" beats
            # "Volcano and Ryukyu Islands campaign" for "what is a volcano".
            score -= 0.5 * max(0, len(title_terms) - 1)
            if title_terms and title_terms == wanted:
                # The question names exactly this article.
                score += 3.0
            scored.append((score, index))

        scored.sort(key=lambda pair: -pair[0])
        results = []
        for score, index in scored[:limit]:
            doc = self.docs[index]
            results.append(
                {
                    "title": doc["title"],
                    "lead": doc["lead"],
                    "source": doc.get("source", ""),
                    "score": round(score, 2),
                }
            )
        return results


_CAPITAL_OF = re.compile(
    r"\bcapital(?:\s+city)?\s+of\s+([a-z][a-z .'-]{1,60})", re.IGNORECASE
)
_CAPITAL_POSSESSIVE = re.compile(
    r"\b([a-z][a-z .'-]{1,40})'s\s+capital\b", re.IGNORECASE
)
_SUPERLATIVE = re.compile(
    r"\b(tallest|highest|largest|biggest|longest|shortest|smallest|lowest|"
    r"deepest|fastest|slowest)\b",
    re.IGNORECASE,
)
_WORLD_SCOPE = re.compile(
    r"\b(?:in the world|on earth|of the world|world's|ever)\b", re.IGNORECASE
)
_QUALIFIED_SUPERLATIVE = re.compile(
    r"\b(?:among|one of|some of)\b[^.]{0,60}\b(?:tallest|highest|largest|"
    r"biggest|longest|shortest|smallest|lowest|deepest|fastest|slowest)\b"
    r"|\b(?:\d+(?:st|nd|rd|th)|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth)[-\s]+(?:tallest|highest|largest|biggest|longest|"
    r"shortest|smallest|lowest|deepest|fastest|slowest)\b",
    re.IGNORECASE,
)
_HEDGED_SUPERLATIVE = re.compile(
    r"\b(?:would be|could be|may be|might be|if measured)\b[^.]{0,80}"
    r"\b(?:tallest|highest|largest|biggest|longest|shortest|smallest|"
    r"lowest|deepest|fastest|slowest)\b",
    re.IGNORECASE,
)
_NEAR_WORLD = re.compile(
    r"\b(?:tallest|highest|largest|biggest|longest|shortest|smallest|"
    r"lowest|deepest|fastest|slowest)\b\s+(?:[a-z]+\s+){0,3}"
    r"(?:mountain|mount|ocean|sea|country|river|lake|desert|island|city|"
    r"building|person|animal)s?\b[^.]{0,90}"
    r"\b(?:on earth|in the world|of the world|world's)\b",
    re.IGNORECASE,
)
_IN_PLACE = re.compile(r"\bin\s+([a-z][a-z .'-]{1,50})", re.IGNORECASE)
_HOW = re.compile(
    r"^\s*(?:how|why)\s+(?:do|does|did|is|are|can|could|would|should)?\s*(.+)$",
    re.IGNORECASE,
)
_PROCESS = re.compile(
    r"\b(?:formed|forms|process|stage|stages|step|steps|cause|causes|because|"
    r"when|erupt|erupts|eruption|happen|happens|happened|cycle|works|working|"
    r"make|makes|made|produce|produces|grow|grows|develop|develops)\b",
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _entity(text: str) -> str:
    text = re.split(r"[?.!,]|\band\b|\bbut\b", text, maxsplit=1, flags=re.IGNORECASE)[0]
    return re.sub(r"^the\s+", "", text.strip().lower()).strip()


def source_answers(question: str, hit: dict) -> bool:
    """Does this hit answer the *shape* of the question, not just share words?

    Lexical matching alone once answered "capital of Australia" with the article
    "Western Australia" and "tallest mountain" with a mountain range. These gates
    are deliberately conservative: when no hit answers the question, the caller
    refuses instead of teaching a confident falsehood.
    """
    text = _plain(f"{hit.get('title', '')} {hit.get('lead', '')}")

    # "How do volcanoes erupt?" once returned the article "Dormant volcano" and
    # taught dormancy instead of eruptions. An explanation-shaped question needs
    # an article whose title is the subject itself and whose text describes a
    # process; otherwise the honest refusal is better than a different category.
    how = _HOW.search(question)
    if how:
        title_terms = set(terms(hit.get("title", "")))
        if not title_terms or not title_terms <= set(terms(how.group(1))):
            return False
        return bool(_PROCESS.search(text))

    capital = _CAPITAL_OF.search(question)
    possessive = _CAPITAL_POSSESSIVE.search(question)
    if capital or possessive:
        entity = _entity((capital or possessive).group(1))
        if entity:
            # Require the sentence to *predicate* the capital, not merely mention
            # it: "It is in Canberra, the capital of Australia" is not an answer to
            # "what is the capital of Australia?".
            pattern = (
                r"\bis\s+the\s+capital(?:\s+city)?\s+of\s+(?:the\s+)?(?:state\s+of\s+)?"
                + re.escape(entity)
                + r"\b"
            )
            if re.search(pattern, text):
                return True
            reverse = (
                r"\bthe\s+capital(?:\s+city)?\s+of\s+(?:the\s+)?(?:state\s+of\s+)?"
                + re.escape(entity)
                + r"\s+is\s+"
            )
            return bool(re.search(reverse, text))

    superlative = _SUPERLATIVE.search(question)
    if superlative:
        if _QUALIFIED_SUPERLATIVE.search(text):
            return False
        word = superlative.group(1).lower()
        variants = {
            "tallest": ("tallest", "highest"),
            "highest": ("highest", "tallest"),
            "largest": ("largest", "biggest"),
            "biggest": ("biggest", "largest"),
        }.get(word, (word,))
        if not any(variant in text for variant in variants):
            return False
        if _QUALIFIED_SUPERLATIVE.search(text) or _HEDGED_SUPERLATIVE.search(text):
            return False

        after = question[superlative.end():]
        noun_match = re.search(r"[A-Za-z]{3,}", after)
        if noun_match:
            noun = noun_match.group(0).lower()
            if noun not in text and _canonical(noun) not in terms(text):
                return False
            # The superlative must actually modify the noun: "largest group"
            # must not answer "largest country".
            phrase = (
                r"\b(?:"
                + "|".join(re.escape(variant) for variant in variants)
                + r")\s+(?:[a-z]+\s+){0,2}"
                + re.escape(noun)
                + r"\b"
            )
            if not re.search(phrase, text):
                return False
            # A range is not a single mountain. "Pamir Mountains" must not answer
            # "the tallest mountain".
            if noun.startswith("mountain") and re.search(
                r"\b(?:mountains|range)\b", hit.get("title", "").lower()
            ):
                return False
            # The article itself should be the thing the superlative describes,
            # not a person or event that merely mentions it.
            title = hit.get("title", "").lower()
            subject = (
                rf"\b{re.escape(title)}\b[^.]{{0,100}}\b(?:is|was|are|were)\b"
                rf"[^.]{{0,100}}\b(?:a|an|the)\b[^.]{{0,60}}\b{re.escape(noun)}\b"
            )
            if not re.search(subject, text):
                return False

        place_match = _IN_PLACE.search(question)
        if place_match:
            place = _entity(place_match.group(1))
            if place in {"the world", "world", "earth", "the earth"}:
                if not _NEAR_WORLD.search(text):
                    return False
            elif place and place not in text:
                return False
        elif not _NEAR_WORLD.search(text):
            return False
        return True

    return True


_CACHE: Knowledge | None = None


def get_knowledge() -> Knowledge:
    global _CACHE
    if _CACHE is None:
        _CACHE = Knowledge()
        _CACHE.load()
    return _CACHE
