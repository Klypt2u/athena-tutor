"""Teach mode: the method, not just the answer.

Two kinds of lesson, and they are built differently on purpose.

*Maths* is generated entirely from exact arithmetic: every partial product, every
column, every remainder shown to the student is computed and therefore correct. A
30M model narrating long multiplication would get it wrong; Python does not.

*Concepts* lead with the cited reference, add the model's explanation only when it
actually relates to that reference, and finish with something the student has to do.

Maths ends with a similar practice problem and a concept ends with something the student
has to answer, because reading an explanation is not learning.
"""

from __future__ import annotations

import ast
import random
import re

from .arith import explain, extract_expression
from .persona import Persona

MAX_EXPLANATION_CHARS = 700

# The greetings tell the student to say "teach me", so the app has to notice it.
_STRONG_TRIGGERS = ("teach me ", "show me how ", "walk me through ")
# "how do you ..." is only a teaching request when there is arithmetic to work.
_WEAK_TRIGGERS = ("how do you ", "how do i ", "how can i ")
_BARE_TRIGGERS = ("teach me", "teach", "show me how", "walk me through")

ASK_FOR_TOPIC = (
    "What would you like me to teach you? Name a topic (\"teach me about volcanoes\") "
    "or give me an expression (\"teach me 124 x 241\")."
)
_LEAD_VERB = re.compile(
    r"^(?:(?:how\s+)?to\s+)?"
    r"(?:do|solve|work out|calculate|compute|multiply|add|subtract|divide)\s+",
    re.IGNORECASE,
)


def _strip_lead_verb(text: str) -> str:
    return _LEAD_VERB.sub("", text).strip() or text


def detect_teach(question: str) -> tuple[bool, str]:
    """Notice an explicit request to be taught, and remove the lead-in.

    Returns (wanted, cleaned question). The cleaned question is what gets parsed
    for arithmetic, so "teach me how to do 124 x 241" still becomes 124 x 241.
    """
    text = (question or "").strip()
    low = text.lower()

    # Exactly the words the greeting suggests, with nothing after them.
    if low.strip(" ?.!") in _BARE_TRIGGERS:
        return True, ""

    for trigger in _STRONG_TRIGGERS:
        if low.startswith(trigger):
            rest = text[len(trigger) :].strip()
            return True, _strip_lead_verb(rest) if rest else text

    for trigger in _WEAK_TRIGGERS:
        if low.startswith(trigger):
            rest = _strip_lead_verb(text[len(trigger) :].strip())
            # A year or a score in an ordinary question is not a request to teach.
            if extract_expression(rest) is not None:
                return True, rest
    return False, text


def _practice(message: str) -> str | None:
    """A similar problem, sized so a student can actually do it."""
    expression = extract_expression(message)
    if expression is None:
        return None
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(tree, ast.BinOp):
        return None

    operation = type(tree.op)
    if operation is ast.Mult:
        a, b = random.randint(12, 49), random.randint(3, 12)
        return f"{a} × {b}"
    if operation is ast.Add:
        a, b = random.randint(140, 890), random.randint(140, 890)
        return f"{a} + {b}"
    if operation is ast.Sub:
        a = random.randint(420, 980)
        return f"{a} − {random.randint(120, a - 50)}"
    if operation in (ast.Div, ast.FloorDiv):
        b = random.randint(3, 12)
        return f"{b * random.randint(12, 60)} ÷ {b}"
    return None


def math_lesson(question: str, calculation: str, persona: Persona) -> str:
    steps = explain(question)
    parts = ["### " + persona.teach_intro, ""]

    if steps:
        parts.append("\n".join(steps))
    else:
        # explain() returns nothing for shapes it does not lay out (decimals, mixed
        # operations), so this must not claim to know why.
        parts.append(f"**{calculation}** — computed exactly.")
        parts.append(
            "There is no single written method for this shape of problem. Estimate "
            "first, then check the answer against that estimate."
        )

    practice = _practice(question)
    if practice:
        parts += [
            "",
            "### Now you try",
            "",
            f"**{practice}**",
            "",
            "Work it out on paper first — then type it above and I'll check it exactly.",
        ]

    parts += ["", f"_{persona.encourage}_"]
    return "\n".join(parts)


def concept_lesson(
    question: str,
    sources: list[str],
    title: str,
    explanation: str,
    persona: Persona,
) -> str:
    parts: list[str] = []

    if sources:
        parts += [f"### {title or 'The reference'}", "", f"> {sources[0]}", ""]

    explanation = (explanation or "").strip()[:MAX_EXPLANATION_CHARS]
    if explanation:
        parts += ["### In plain words", "", explanation, ""]

    if not sources and not explanation:
        parts += [
            "### I don't have enough to teach this one",
            "",
            "I could not find a reference and the model had nothing usable to say. "
            "Attach the page you are reading, share the window, or rephrase the question.",
            "",
        ]

    topic = (title or question).strip().rstrip("?.!")
    parts += [
        "### Check yourself",
        "",
        f"Close this and explain **{topic}** out loud in one sentence. "
        "If you can't, that's the part to ask me about again.",
        "",
        f"_{persona.encourage}_",
    ]
    return "\n".join(parts)


def build(
    question: str,
    sources: list[str],
    title: str,
    calculation: str | None,
    explanation: str,
    persona: Persona,
) -> str:
    if calculation:
        return math_lesson(question, calculation, persona)
    return concept_lesson(question, sources, title, explanation, persona)
