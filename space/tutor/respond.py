"""The answer policy, shared by every entry point.

The Hugging Face Space and the free build must give the same answer to the same
question: explicit memory first, then exact arithmetic, then a source-grounded essay,
then retrieval, and an honest refusal when nothing matches. Keeping that order in one
function is what stops the "random stuff" behaviour from coming back on one surface
only. (The desktop server still has its own streaming pipeline in ``server.py``; this
module is the policy the two hosted builds share.)

Nothing here needs the 30M checkpoint: facts come from the reference library and
maths is computed. That is why the same policy also runs on a torch-free free host.
"""

from __future__ import annotations

from .answer import (
    FALLBACK_NO_REFERENCE,
    FALLBACK_OFF_TOPIC,
    GREETING_REPLY,
    citation_heading,
    ground,
    is_greeting,
    page_question_note,
    page_site,
    PAGE_UNREADABLE,
    strip_question_wrapper,
)
from .arith import try_solve, undefined_reason
from .essay import essay_answer, is_essay_request, parse_request
from .knowledge import get_knowledge
from .lesson import ASK_FOR_TOPIC, build as build_lesson, detect_teach
from .mathx import formula_answer, solve_equation
from .memory import get_memory
from .persona import get as get_persona, is_identity_question
from .webread import Page

MAX_NEW_TOKENS = 120


def answer(
    question: str,
    grade: str = "6",
    subject: str = "general",
    page: Page | None = None,
    persona: str = "warm",
    teach: bool = False,
    session: str = "",
) -> dict:
    """One authoritative answer path, shared by the UI and the API."""
    voice = get_persona(persona)
    memory = get_memory()

    def finish(
        text: str,
        calculation: str | None = None,
        sources: list[str] | None = None,
        topic: str = "",
    ) -> dict:
        cleaned = (text or "").strip()
        if session and cleaned:
            memory.remember_exchange(session, question, cleaned, topic)
        return {"answer": cleaned, "calculation": calculation, "sources": sources or []}

    # The model must never describe itself: at this size it invents a biography.
    if is_identity_question(question):
        return finish(voice.identity)
    if is_greeting(question):
        return finish(GREETING_REPLY)

    wants_teach, question = detect_teach(question)
    teach = teach or wants_teach

    memory_note = memory.remember_statement(session, question) if session else None
    if memory_note is None:
        memory_note = memory.recall_statement(session, question)

    essay_note = None
    essay_topic = ""
    if not memory_note and is_essay_request(question):
        request = parse_request(question)
        essay_topic = request.topic if request is not None else ""
        essay_note = essay_answer(
            question,
            lookup=lambda query, limit: get_knowledge().search(query, limit),
            page_title=page.title if page is not None else "",
            page_text=page.text if page is not None else "",
        )

    note = (
        memory_note
        or essay_note
        or undefined_reason(question)
        or solve_equation(question)
        or formula_answer(question)
    )
    if note:
        return finish(note, topic=essay_topic)
    if teach and not question.strip():
        return finish(ASK_FOR_TOPIC)

    calculation = try_solve(strip_question_wrapper(question))
    if calculation and not teach:
        return finish(
            f"**{calculation}**\n\nComputed exactly, not estimated.",
            calculation=calculation,
        )
    if calculation:
        # Teach mode with maths: every step is computed, so nothing is retrieved and
        # the model is not asked.
        return finish(
            build_lesson(question, [], "", calculation, "", voice),
            calculation=calculation,
        )

    # "answer the question on ixl" with no question in the scraped text: ask for it
    # instead of quoting the site's menu back as an answer.
    page_note = page_question_note(question, page)
    if page_note:
        return finish(page_note, topic=page.title if page is not None else "")

    query = memory.followup_query(session, question) if session and page is None else question
    grounded = ground(query, page)
    if grounded.unreadable:
        return finish(
            PAGE_UNREADABLE.format(site=page_site(page)),
            topic=page.title if page is not None else "",
        )
    sources, title = grounded.sources, grounded.title

    if teach:
        # A concept lesson quotes the reference and ends with a check-yourself question.
        return finish(
            build_lesson(question, sources, title, None, "", voice),
            sources=sources,
            topic=title,
        )

    if sources:
        # Same rule as the desktop app: the passage is the answer, not the model's
        # prose about it.
        return finish(
            citation_heading(sources, title) + FALLBACK_OFF_TOPIC,
            sources=sources,
            topic=title,
        )

    if page is not None:
        return finish(
            f"I read **{page.title}**, but I could not find anything there that "
            "answers that. Try asking about a phrase that appears on the page.",
            topic=page.title,
        )

    # No reference, no page, no calculation. The 30M model's open prose is exactly the
    # "random stuff" this app must not show; say the honest thing instead.
    return finish(FALLBACK_NO_REFERENCE)
