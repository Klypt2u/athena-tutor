"""Write a school essay from evidence, not from the model's imagination.

A 30M model cannot write a reliable essay about a topic it does not know. It can,
however, be useful to assemble a real essay out of retrieved reference sentences and
the student's own notes: a clear thesis, body paragraphs that quote and explain the
evidence, a counterargument, and a conclusion. Every factual sentence in the result is
either a quotation with a numbered source or a statement about the argument itself.

When there is no evidence, the writer returns an essay *plan* rather than filling the
page with invented facts. That is the honest trade: a structured plan the student can
complete, or a full essay once notes are supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .knowledge import terms

Lookup = Callable[[str, int], list[dict]]

# Related-but-different articles ("Water vapor") can be useful background, but they
# are not evidence for the claim the essay is making. Keep the bar high; a short essay
# with one real source is better than a long one padded with a different topic.
EVIDENCE_MIN_SCORE = 9.0

SOURCE_NAMES = {
    "simplewiki": "Simple English Wikipedia",
    "enwikibooks": "Wikibooks",
    "enwiki": "Wikipedia",
    "notes": "Your notes",
}

_FORM = re.compile(r"\b(?:essay|composition|report|paper|paragraph)\b", re.IGNORECASE)
_WRITE = re.compile(
    r"\b(?:write|compose|draft|produce|create|need|want|help me write)\b", re.IGNORECASE
)
_TOPIC_FORM = re.compile(
    r"\b(?:essay|composition|report|paper|paragraph)\s+(?:about|on|regarding)\b",
    re.IGNORECASE,
)
_NOT_A_REQUEST = re.compile(
    r"^\s*(?:what(?:'s|s| is)|define|explain|describe|tell me about)\b", re.IGNORECASE
)
_WORDS = re.compile(r"\b(\d{2,4})\s*(?:-|\s)?\s*words?\b", re.IGNORECASE)
_GRADE = re.compile(r"\b(?:grade|year)\s*(\d{1,2})\b", re.IGNORECASE)
_PROPOSITION = re.compile(
    r"\b(?:is|are|was|were|should|must|cannot|can|will|would|harms?|helps?|causes?|"
    r"improves?|damages?|reduces?|increases?|creates?|destroys?|matters?|works?)\b",
    re.IGNORECASE,
)
_SMALL_WORDS = {
    "a", "an", "the", "of", "and", "or", "in", "on", "for", "to", "with", "at",
    "by", "from", "as", "but", "nor", "per", "via",
}


@dataclass
class EssayRequest:
    topic: str
    target_words: int = 450
    grade: str = ""
    stance: str = "neutral"  # for | against | neutral
    mode: str = "explanatory"  # explanatory | argumentative
    notes: list[str] = field(default_factory=list)
    original: str = ""


@dataclass
class Evidence:
    title: str
    text: str
    source: str = ""
    kind: str = "reference"  # reference | notes | page


def is_essay_request(question: str) -> bool:
    text = (question or "").strip()
    if not text or not _FORM.search(text):
        return False
    if _NOT_A_REQUEST.match(text):
        return False
    return bool(_WRITE.search(text) or _TOPIC_FORM.search(text))


def _strip_notes(text: str) -> tuple[str, list[str]]:
    """Separate an instruction from notes pasted underneath it."""
    notes_text = ""
    marker = re.search(
        r"\b(?:using|from|with|based on)\s+(?:these\s+|the\s+)?notes?\s*[:\-]\s*",
        text,
        re.IGNORECASE,
    )
    if marker:
        notes_text = text[marker.end() :].strip()
        text = text[: marker.start()].strip()
    else:
        marker = re.search(r"\bnotes?\s*:\s*", text, re.IGNORECASE)
        if marker:
            notes_text = text[marker.end() :].strip()
            text = text[: marker.start()].strip()
        elif "\n" in text:
            first, rest = text.split("\n", 1)
            if len(rest.split()) >= 8:
                notes_text = rest.strip()
                text = first.strip()

    chunks = [
        chunk.strip(" \t-•*")
        for chunk in re.split(r"(?<=[.!?])\s+|\n+", notes_text)
        if chunk.strip(" \t-•*")
    ]
    notes = [chunk for chunk in chunks if len(chunk.split()) >= 4]
    return text, notes[:8]


def _clean_topic(after: str) -> tuple[str, str]:
    """Return (topic, stance) from the text following the word 'essay'."""
    text = after.strip()
    text = re.sub(
        r"^(?:about|on|regarding|of|for|discussing|which|that)\s+", "", text,
        flags=re.IGNORECASE,
    )

    stance = "neutral"
    if re.match(r"^(?:argu(?:e|ing)\s+(?:that\s+)?|that\s+argues\s+(?:that\s+)?)", text, re.I):
        text = re.sub(
            r"^(?:argu(?:e|ing)\s+(?:that\s+)?|that\s+argues\s+(?:that\s+)?)", "", text,
            flags=re.IGNORECASE,
        )
        stance = "for"
    elif re.match(r"^against\s+", text, re.I):
        text = re.sub(r"^against\s+", "", text, flags=re.IGNORECASE)
        stance = "against"
    elif re.match(r"^for\s+", text, re.I):
        text = re.sub(r"^for\s+", "", text, flags=re.IGNORECASE)
        stance = "for"

    # Instructions about length, grade and sections belong to the request, not the
    # subject of the essay.
    text = re.sub(
        r"\s*(?:in|within|around|about|of)?\s*\d{2,4}\s*(?:-|\s)?\s*words?\b.*$",
        "", text, flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*for\s+(?:a\s+)?grade\s*\d+.*$", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\s*with\s+(?:an?\s+)?(?:introduction|conclusion|thesis|argument|"
        r"three|four|five)\b.*$",
        "", text, flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*(?:please|thanks|thank you)\s*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^whether\s+", "", text, flags=re.IGNORECASE)
    text = text.strip().strip(" \t\r\n.,!?;:\"'“”‘’")
    return text[:160], stance


def parse_request(question: str) -> EssayRequest | None:
    original = (question or "").strip()
    if not is_essay_request(original):
        return None

    text, notes = _strip_notes(original)
    lowered = text.lower()
    marker = _FORM.search(text)
    if marker is None:
        return EssayRequest(topic="", notes=notes, original=original)

    after = text[marker.end() :]
    topic, stance = _clean_topic(after)
    if not topic:
        # "Write an essay about climate change" is the normal shape; if the marker was
        # followed by only instructions, try the whole sentence without the lead verb.
        fallback = re.sub(
            r"^(?:can you|could you|please|i need you to|help me|write|compose|draft|"
            r"produce|create)\s+(?:me\s+)?(?:an?\s+)?\w+\s+",
            "", text, flags=re.IGNORECASE,
        ).strip()
        topic, stance = _clean_topic(fallback)

    words = _WORDS.search(original)
    target = 450
    if words:
        target = max(120, min(1500, int(words.group(1))))
    elif "short" in lowered:
        target = 250
    elif "long" in lowered:
        target = 700

    if topic.lower().strip() in {
        "essay", "composition", "report", "paper", "paragraph", "write an essay",
        "write a report",
    }:
        topic = ""

    grade = ""
    grade_match = _GRADE.search(original)
    if grade_match:
        grade = grade_match.group(1)

    return EssayRequest(
        topic=topic,
        target_words=target,
        grade=grade,
        stance=stance,
        mode="argumentative" if topic and _PROPOSITION.search(topic) else "explanatory",
        notes=notes,
        original=original,
    )


def _title_case(text: str) -> str:
    words = text.split()
    out = []
    for index, word in enumerate(words):
        if index and word.lower() in _SMALL_WORDS:
            out.append(word.lower())
        else:
            out.append(word[:1].upper() + word[1:])
    return " ".join(out)


def _subject_phrase(topic: str) -> str:
    """The noun phrase before the proposition's verb: "school uniforms"."""
    match = _PROPOSITION.search(topic)
    if not match:
        return topic
    subject = topic[: match.start()].strip(" ,;:")
    return subject or topic


def _heading(req: EssayRequest) -> str:
    """A neutral "whether" prompt must not be titled as if one side won."""
    if _PROPOSITION.search(req.topic):
        subject = _title_case(_subject_phrase(req.topic))
        if req.stance == "for":
            return f"{subject}: The Case For"
        if req.stance == "against":
            return f"{subject}: The Case Against"
        return f"{subject}: The Case For and Against"
    return _title_case(req.topic)


def _source_name(source: str) -> str:
    return SOURCE_NAMES.get((source or "").strip().lower(), source or "Reference")


def _clip(text: str, limit: int = 250) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + "…"


def _bad_lead(lead: str) -> bool:
    low = lead.lower().strip()
    if len(lead) < 70:
        return True
    if low.startswith(("book contents", "this article is about", "the following is",
                       "contents", "preface", "this page is")):
        return True
    return False


def _bad_evidence_title(title: str, topic: str) -> bool:
    low = title.lower()
    if "denial" in low and "denial" not in topic.lower():
        return True
    if any(
        phrase in low
        for phrase in (
            "conference", "timeline", "list of", "outline of", "index of",
            "framework convention", "disambiguation",
        )
    ):
        return True
    return False


def _search_queries(topic: str):
    """Progressively broader queries, used only when the exact topic finds nothing."""
    yield topic
    subject = re.split(
        r"\b(?:is|are|was|were|should|must|cannot|can|will|would|harms?|helps?|causes?|"
        r"improves?|damages?|reduces?|increases?|creates?|destroys?|matters?|works?)\b",
        topic,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,.;:")
    if subject and subject.lower() != topic.lower():
        yield subject
    words = terms(topic)
    if len(words) > 1:
        yield " ".join(words[:2])


def _best_sentence(lead: str, topic: str) -> str:
    wanted = set(terms(topic))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", lead) if s.strip()]
    best, best_score = "", -99
    for sentence in sentences:
        if "]]" in sentence or len(sentence) < 40:
            continue
        words = set(terms(sentence))
        score = 0
        if wanted & words:
            score += 3
        if 80 <= len(sentence) <= 240:
            score += 2
        if "(" in sentence:
            score -= 2
        if sentence.lower().startswith(("this article", "the following", "book contents")):
            score -= 5
        if score > best_score:
            best, best_score = sentence, score
    if not best:
        best = lead
    return _clip(best, 240)


def _claim_parts(topic: str) -> tuple[set[str], set[str]]:
    """Split a claim into its subject terms and its predicate terms.

    "Social media harms teenagers" has subject terms {social, media} and predicate
    terms {harm, teenager}. An article about social-media marketing is not evidence
    for the claim, because it never says anything about harm to teenagers.
    """
    match = _PROPOSITION.search(topic)
    if match is None:
        return set(terms(topic)), set()
    subject = set(terms(topic[: match.start()])) or set(terms(topic))
    predicate = set(terms(topic[match.end() :])) | set(terms(match.group(0)))
    return subject, predicate


def _evidence_matches(topic: str, title: str, lead: str) -> bool:
    subject, predicate = _claim_parts(topic)
    if not subject:
        return True
    text = set(terms(f"{title} {lead}"))
    if not subject & text:
        return False
    if predicate and not predicate & text:
        return False
    if not predicate:
        # An explanatory essay must not cite a homonym: "Reading Royals" is an
        # ice-hockey team, not evidence about the importance of reading.
        title_terms = set(terms(title))
        if title_terms and not title_terms <= subject:
            return False
    return True


def _notes_evidence(notes: list[str]) -> list[Evidence]:
    return [
        Evidence("Your notes", note, "notes", "notes")
        for note in notes
        if len(note.split()) >= 4
    ]


def gather_evidence(
    request: EssayRequest,
    lookup: Lookup | None,
    page_title: str = "",
    page_text: str = "",
) -> list[Evidence]:
    evidence: list[Evidence] = []
    seen: set[str] = set()

    if request.notes:
        evidence.extend(_notes_evidence(request.notes))
        seen.update(item.text.lower() for item in evidence)

    if page_text and page_title and len(evidence) < 4:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", page_text)
            if len(sentence.split()) >= 8
        ]
        # "Write an essay about climate change" with an unrelated volcano page open
        # must not silently use the page as evidence. Use page sentences only when they
        # mention the topic, or when the student explicitly asked for an essay about
        # the page itself (the caller has then set topic = page title).
        wanted = set(terms(request.topic))
        about_page = page_title.lower().strip() == request.topic.lower().strip()
        if wanted and not about_page:
            sentences = [
                sentence
                for sentence in sentences
                if wanted & set(terms(sentence))
            ]
        for sentence in sentences[:3]:
            clipped = _clip(sentence, 240)
            if clipped.lower() not in seen:
                evidence.append(Evidence(page_title, clipped, "page", "page"))
                seen.add(clipped.lower())
            if len(evidence) >= 4:
                break

    if lookup is not None and len(evidence) < 4:
        for query in _search_queries(request.topic):
            before = len(evidence)
            try:
                hits = lookup(query, 8)
            except Exception:
                hits = []
            for hit in hits:
                if len(evidence) >= 4:
                    break
                if hit.get("score", 0) < EVIDENCE_MIN_SCORE:
                    continue
                title = str(hit.get("title", "")).strip()
                lead = str(hit.get("lead", "")).strip()
                if not title or _bad_lead(lead):
                    continue
                if _bad_evidence_title(title, request.topic):
                    continue
                if not _evidence_matches(request.topic, title, lead):
                    continue
                quote = _best_sentence(lead, request.topic)
                if not quote or quote.lower() in seen:
                    continue
                evidence.append(
                    Evidence(title, quote, str(hit.get("source", "")), "reference")
                )
                seen.add(quote.lower())
            # The first query that produced evidence is the most relevant one. Falling
            # through to a broader query would answer a different question.
            if len(evidence) > before:
                break

    return evidence


# ------------------------------------------------------------------ composition

_HOOKS = (
    "Most people meet {topic} as a phrase before they meet it as an idea.",
    "Few school topics are as easy to name and as hard to explain as {topic}.",
    "The first problem with {topic} is that it sounds familiar enough to skip.",
)


def _claim(topic: str, index: int) -> str:
    proposition = bool(_PROPOSITION.search(topic))
    if proposition:
        first = "The first point to establish is what the claim actually says."
        third = f"The third point concerns consequences: what follows if the claim that {topic} is true?"
    else:
        first = f'The first point to establish is what "{topic}" actually means.'
        third = f"The third point concerns consequences: what follows if {topic} is taken seriously?"
    claims = (
        first,
        "A second part of the case concerns the evidence behind it.",
        third,
        "A final strand concerns the limits of the claim, and why those limits matter.",
    )
    return claims[index % len(claims)]


def _explain(index: int, proposition: bool = False) -> str:
    if proposition:
        lines = (
            "That sentence establishes the background, not the conclusion itself: it "
            "tells us what the subject is, while the claim still has to be proved.",
            "It shows that the subject has real reach, but reach is not the same as "
            "harm; the argument still needs a mechanism.",
            "The consequence has to be demonstrated, not assumed, and that is where the "
            "quality of the evidence matters most.",
            "The qualification matters: it keeps the argument from overreaching beyond "
            "what the source actually supports.",
        )
    else:
        lines = (
            "That sentence is compact, but it does real work: it tells the reader what "
            "the claim includes and what it leaves out.",
            "The point is not merely that the topic exists, but that it has parts which "
            "can be described, checked and taught.",
            "Once the consequence is stated plainly, the argument stops being a matter "
            "of taste and becomes a question of evidence.",
            "The qualification matters: it keeps the argument from overreaching beyond "
            "what the source actually supports.",
        )
    return lines[index % len(lines)]


def _significance(req: EssayRequest, index: int) -> str:
    topic = req.topic
    if req.mode == "explanatory":
        lines = (
            "For a student, the useful test is to explain the process in order, not to "
            "memorise the label.",
            f"For a citizen, the lesson is similar: a clear account of {topic} makes "
            "the practical choices easier to judge.",
            "This is why the explanation is worth getting right rather than settling "
            "for a slogan.",
        )
        return lines[index % len(lines)]
    claim = (
        f"the claim that {topic}"
        if _PROPOSITION.search(topic)
        else f"a claim about {topic}"
    )
    lines = (
        "For a student, the practical lesson is to ask for the mechanism before "
        "accepting the conclusion.",
        f"For a citizen, the lesson is similar: {claim} is only as strong "
        "as the evidence offered for it.",
        "This is why the issue is worth arguing about carefully rather than settling "
        "with a slogan.",
    )
    return lines[index % len(lines)]


def _link(req: EssayRequest, index: int) -> str:
    if req.mode == "explanatory":
        lines = (
            "With that definition in place, the next step is to trace what happens at "
            "each stage.",
            "That leads naturally to the next stage, where the sources become more "
            "specific.",
            "The final step is to show why the whole process matters, not just one part.",
        )
        return lines[index % len(lines)]
    lines = (
        "With that definition in place, the next question is how the process works.",
        "That leads naturally to the consequences, where the argument becomes more "
        "contested.",
        "The final step is to test the case against its strongest objection.",
    )
    return lines[index % len(lines)]


def _body(req: EssayRequest, evidence: Evidence, number: int, index: int, short: bool) -> str:
    topic = req.topic
    quote = evidence.text.strip()
    if quote.endswith("."):
        quote = quote[:-1]
    if evidence.kind == "notes":
        evidence_line = f"Your notes put it this way: “{quote}” [{number}]."
    elif evidence.kind == "page":
        evidence_line = (
            f"The attached page, **{evidence.title}**, says: “{quote}” [{number}]."
        )
    else:
        evidence_line = (
            f"The reference on **{evidence.title}** states: “{quote}” [{number}]."
        )

    parts = [
        _claim(topic, index),
        evidence_line,
        _explain(index, bool(_PROPOSITION.search(topic))),
    ]
    if not short:
        parts.append(_significance(req, index))
        parts.append(_link(req, index))
    return " ".join(parts)


def _intro(req: EssayRequest, short: bool) -> str:
    topic = req.topic
    is_proposition = bool(_PROPOSITION.search(topic))
    if req.mode == "explanatory":
        hook = _HOOKS[sum(ord(c) for c in topic) % len(_HOOKS)].format(topic=topic)
        context = (
            "The question is not whether the phrase sounds familiar, but what it "
            "actually means, how it works, and why it matters outside the classroom."
        )
        thesis = (
            f"This essay explains what {topic} is, how it works, and why it matters, "
            "using the sources below."
        )
        parts = [hook, context, thesis]
        if not short:
            parts.append(
                "It moves from a definition to the stages of the process, then to why "
                "those stages matter and what they cannot explain by themselves."
            )
        return " ".join(parts)
    if is_proposition:
        hook = f"The claim that {topic} sounds straightforward until it has to be proved."
    else:
        hook = _HOOKS[sum(ord(c) for c in topic) % len(_HOOKS)].format(topic=topic)
    if is_proposition:
        context = (
            "The question is not whether the claim sounds familiar, but what it "
            "actually says, what follows from it, and why it matters outside the "
            "classroom."
        )
    else:
        context = (
            "The question is not whether the phrase sounds familiar, but what it "
            "actually means, how it works, and why it matters outside the classroom."
        )
    if req.stance == "for":
        if is_proposition:
            thesis = (
                f"This essay defends the proposition that {topic}, provided the claim is "
                "stated carefully enough to be tested."
            )
        else:
            thesis = (
                f"This essay argues that the case for {topic} is strong, provided the "
                "claim is stated carefully enough to be tested."
            )
    elif req.stance == "against":
        if is_proposition:
            thesis = (
                f"This essay challenges the proposition that {topic}, arguing that the "
                "case is weaker than it first appears."
            )
        else:
            thesis = (
                f"This essay argues that the case for {topic} is weaker than it first "
                "appears, and that its costs deserve more attention than they usually receive."
            )
    else:
        if is_proposition:
            thesis = (
                f"This essay examines the question of whether {topic}, and argues that it "
                "cannot be settled by a slogan: it has to be judged by its mechanisms, its "
                "consequences, and the evidence behind it."
            )
        else:
            thesis = (
                f"This essay argues that {topic} cannot be settled by a slogan: it has to "
                "be judged by its mechanisms, its consequences, and the evidence behind it."
            )

    parts = [hook, context, thesis]
    if not short:
        parts.append(
            "It moves from definition to mechanism, then to consequences and the "
            "strongest objection, before returning to the central claim."
        )
    return " ".join(parts)


def _qualification(req: EssayRequest) -> str:
    topic = req.topic
    if req.mode == "explanatory":
        return " ".join(
            (
                f"That definition is a starting point, not the whole explanation: the "
                f"sources still have to be connected to show how {topic} works in order.",
                "Where a source describes one stage, it cannot by itself show what "
                "happens before or after it; that step needs another source or a "
                "clear comparison.",
                "The sources describe the general process, not every exception, so the "
                "explanation has to leave room for cases they do not cover.",
            )
        )
    if _PROPOSITION.search(topic):
        first = f"None of this proves the claim that {topic}; it sets a standard that the claim has to meet."
    else:
        first = (
            f"None of this proves that every claim made in the name of {topic} is true; "
            "it sets a standard that such claims have to meet."
        )
    return " ".join(
        (
            first,
            "In particular, evidence that something is widespread or influential is not "
            "the same as evidence that it causes the outcome being claimed; that step "
            "needs a mechanism and a comparison.",
            "The sources describe the general shape of the issue, not every exception, "
            "so the argument has to leave room for cases they do not cover.",
        )
    )


def _counter(req: EssayRequest, short: bool) -> str:
    topic = req.topic
    if req.mode == "explanatory":
        parts = [
            f"A common misunderstanding is to treat {topic} as a single event rather "
            "than a process with stages.",
            "A clearer account separates the stages, says what causes what, and marks "
            "the point where the sources stop being able to tell the whole story.",
        ]
        if not short:
            parts.append(
                "That correction is not a quibble: it changes what a reader should "
                "expect to happen next, and which part of the process a diagram should "
                "show."
            )
        return " ".join(parts)
    if req.stance == "against":
        first = (
            f"The strongest reply comes from those who defend {topic}. They are right "
            "that criticism can become reflex, and that a case built only on costs can "
            "miss what the idea makes possible."
        )
        second = (
            "But a fair defence still has to answer the specific objections: which "
            "mechanism makes the benefit real, who receives it, and at what cost?"
        )
    elif req.stance == "for":
        first = (
            "The strongest objection begins with a fair point: a definition is not an "
            "argument, and a familiar example is not proof."
        )
        second = (
            f"A sceptic might add that the case for {topic} is often made too broadly, "
            "as if one true sentence settled everything."
        )
    elif _PROPOSITION.search(topic):
        first = (
            "A common mistake is to treat the claim as settled before the evidence is in."
        )
        second = (
            "The claim is a starting point, not the whole argument: it still has to be "
            "shown what follows if it is true, and for whom."
        )
    else:
        first = (
            f"A common mistake is to treat {topic} as a single fact to memorise, rather "
            "than a process with parts and conditions."
        )
        second = (
            "The definition is a starting point, not the whole argument: it still has to "
            "be shown how the parts fit together, and what follows when they do."
        )
    parts = [first, second]
    if not short:
        parts.append(
            "That objection should be taken seriously. It does not destroy the argument, "
            "but it raises the price of making it: each claim needs a source, and each "
            "source needs to be read for what it actually says."
        )
        parts.append(
            "The response is not to repeat the thesis more loudly. It is to narrow the "
            "claim until the evidence can carry it."
        )
    return " ".join(parts)


def _conclusion(req: EssayRequest, short: bool) -> str:
    topic = req.topic
    proposition = bool(_PROPOSITION.search(topic))
    subject = f"whether {topic}" if proposition else topic
    if req.mode == "explanatory":
        middle = (
            f"A clear explanation is strongest when it is specific. The subject of "
            f"this essay, {topic}, matters not as a label to be memorised, but as a "
            "process whose stages can be described, checked and taught."
        )
        parts = [
            f"Read together, the sources do not answer every question about "
            f"{topic}. They do something more useful for an explanation: they "
            "establish the ground on which the account has to stand.",
            middle,
        ]
        if not short:
            parts.append(
                "That is the difference between a definition and an explanation, and "
                "it is the standard this essay has tried to meet."
            )
        parts.append(
            "The next step belongs to the reader: take one stage here, find its "
            "source, and ask whether the source shows what causes what."
        )
        return " ".join(parts)
    if req.stance == "against":
        middle = (
            "The sceptical case is strongest when it is specific. The claim should be "
            "judged by what it actually delivers, not by what its defenders promise."
        )
    elif proposition:
        middle = (
            f"The case is strongest when it is specific. The question of whether {topic} "
            "matters not as a label to be praised or dismissed, but as a set of claims "
            "that can be examined, taught and tested."
        )
    else:
        middle = (
            f"The case is strongest when it is specific. The subject of this essay, "
            f"{topic}, matters not as a label to be praised or dismissed, but as a set of "
            "claims that can be examined, taught and tested."
        )
    parts = [
        f"Read together, the sources do not answer every question about {subject}. They do "
        "something more useful for an essay: they establish the ground on which the "
        "argument has to stand.",
        middle,
    ]
    if not short:
        parts.append(
            "That is the difference between an opinion and an argument, and it is the "
            "standard this essay has tried to meet."
        )
    parts.append(
        "The next step belongs to the reader: take one claim here, find its source, and "
        "ask whether the source actually supports it."
    )
    return " ".join(parts)


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9’'\-]+", text))


def _sources(evidence: list[Evidence]) -> str:
    lines = ["### Sources", ""]
    for index, item in enumerate(evidence, start=1):
        name = _source_name(item.source)
        if item.kind == "notes":
            lines.append(f"{index}. **Your notes**")
        elif item.kind == "page":
            lines.append(f"{index}. **{item.title}** — the attached page")
        else:
            lines.append(f"{index}. **{item.title}** — {name}")
    return "\n".join(lines)


def compose(req: EssayRequest, evidence: list[Evidence]) -> str:
    topic = req.topic.strip()
    if not topic:
        return (
            "What should the essay be about? Give me a topic — **write an essay about "
            "climate change** — and, if you have them, paste your notes underneath."
        )

    if not evidence:
        return _plan(req)

    short = req.target_words < 350
    wanted_bodies = 2 if short else 3
    if req.target_words >= 650:
        wanted_bodies = 4
    body_count = max(1, min(wanted_bodies, len(evidence)))

    paragraphs = [_intro(req, short)]
    for index in range(body_count):
        paragraphs.append(
            _body(req, evidence[index], index + 1, index, short)
        )
    if len(evidence) < wanted_bodies and (not short or req.target_words >= 280):
        paragraphs.append(_qualification(req))
    paragraphs.append(_counter(req, short))
    paragraphs.append(_conclusion(req, short))

    heading = _heading(req)
    body = "\n\n".join(paragraphs)
    text = f"### {heading}\n\n{body}"
    text += f"\n\n**Word count:** {_word_count(body):,}"
    text += f"\n\n{_sources(evidence[:body_count])}"
    return text


def _is_personal(topic: str) -> bool:
    return bool(
        re.match(
            r"^(?:my|our)\b|\b(?:summer holiday|summer vacation|family trip|school trip|"
            r"first day|birthday|childhood memory)\b",
            topic,
            re.IGNORECASE,
        )
    )


def _plan(req: EssayRequest) -> str:
    topic = req.topic.strip()
    if not topic:
        return (
            "What should the essay be about? Give me a topic — **write an essay about "
            "climate change** — and, if you have them, paste your notes underneath."
        )
    title = _heading(req)
    if _is_personal(topic):
        return "\n".join(
            (
                f"### Essay plan: {title}",
                "",
                "A personal essay is built from scenes and reflection, not references. "
                "Here is a narrative shape; paste three moments underneath and I'll turn "
                "them into a full draft.",
                "",
                "**Working thesis:** This experience changed how I saw something — name "
                "the change, not just the event.",
                "",
                "1. **Opening — a concrete moment.** Start in the middle of a scene: a "
                "sound, a place, one line of dialogue. No general introduction yet.",
                "2. **Context.** What led to the moment? Give only the background the "
                "reader needs.",
                "3. **Turning point.** The thing that went wrong, changed, or became "
                "clear. This is the heart of the essay.",
                "4. **Reflection.** What did you understand afterwards that you did not "
                "understand at the time?",
                "5. **Conclusion.** Return to the opening image, now changed by what "
                "happened. End on a concrete detail, not a moral.",
                "",
                "**What to paste back:** three moments — the opening scene, the turning "
                "point, and one detail you remember vividly.",
            )
        )

    return "\n".join(
        (
            f"### Essay plan: {title}",
            "",
            "I don't have a reference article for this topic, and I won't invent evidence "
            "to fill the page. Here is a structure you can write from; paste three facts, "
            "examples or quotations underneath and I'll turn it into a full essay.",
            "",
            "**Working thesis:** "
            + (
                f"The claim that {topic} needs three things: a clear definition, a "
                "mechanism, and evidence that the effect is real."
                if _PROPOSITION.search(topic)
                else f"The essay should show what {topic} is, how it works, and why it "
                "matters — not just assert that it does."
            ),
            "",
            "1. **Introduction** — define the issue in one sentence, explain why it is "
            "contested, and state the thesis.",
            "2. **Body 1 — definition.** What exactly is being claimed? Give the reader "
            "one concrete example.",
            "3. **Body 2 — mechanism.** How does it work? Explain the steps or causes.",
            "4. **Body 3 — consequences.** Who is affected, and what changes if the claim "
            "is true?",
            "5. **Counterargument.** State the strongest objection fairly, then answer "
            "the part of it that can be answered.",
            "6. **Conclusion** — narrow the thesis to what the evidence can carry, and "
            "end with the next question.",
            "",
            "**What to paste back:** three short notes, each one or two sentences, with "
            "where it came from. Or attach a page and say **write an essay about this "
            "page**.",
        )
    )


def essay_answer(
    question: str,
    lookup: Lookup | None = None,
    page_title: str = "",
    page_text: str = "",
) -> str | None:
    """Return an essay when the question asks for one, otherwise None."""
    request = parse_request(question)
    if request is None:
        return None

    if request.topic.lower() in {"this page", "the page", "this article", "the article"}:
        if page_title:
            request.topic = page_title

    evidence = gather_evidence(request, lookup, page_title, page_text)
    return compose(request, evidence)
