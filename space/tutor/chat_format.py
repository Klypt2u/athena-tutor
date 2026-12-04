"""Chat formatting shared by SFT training and inference.

Deliberately uses plain words rather than `<|marker|>` tokens. The corpus cleaner
strips HTML, so `<`, `|` and `>` are almost absent from pretraining data; their
embeddings stay untrained, and a prompt built from them drives the model into a
degenerate state (it emits `>` with ~99.6% confidence). Delimiters made of ordinary
words avoid that entirely.

The training format is exactly three lines::

    Grade 6. Subject: science.
    Question: What is photosynthesis?
    Answer: Photosynthesis is ...

Anything extra is written *after* the question and *before* `Answer:`, so the model
still continues from the same shape it was trained on.
"""

from __future__ import annotations

ANSWER_MARKER = "Answer:"
QUESTION_MARKER = "Question:"

# A small model will happily run on for the whole context window; keep replies tight.
MAX_CONTEXT_CHARS = 900


def build_prompt(
    grade: str,
    subject: str,
    question: str,
    context: str | None = None,
    calculation: str | None = None,
) -> str:
    """Everything the model sees before it starts answering."""
    lines = [f"Grade {grade or '6'}. Subject: {subject or 'general'}."]
    lines.append(f"{QUESTION_MARKER} {question.strip()}")
    if context:
        clipped = context.strip()[:MAX_CONTEXT_CHARS]
        lines.append(f"Page says: {clipped}")
    if calculation:
        lines.append(f"Calculator: {calculation}")
    lines.append(ANSWER_MARKER)
    return "\n".join(lines)


def build_example(grade: str, subject: str, question: str, answer: str) -> str:
    return f"{build_prompt(grade, subject, question)} {answer.strip()}\n\n"


def extract_answer(text: str) -> str:
    """Trim a generation down to the assistant's reply."""
    body = text.split(ANSWER_MARKER, 1)[-1]
    for stop in ("\n\n", f"\n{QUESTION_MARKER}", "\nGrade "):
        if stop in body:
            body = body.split(stop, 1)[0]
    return body.strip()


def looks_degenerate(text: str) -> bool:
    """True when a small model has fallen into a repetition loop.

    This is the failure mode that makes a from-scratch model embarrassing: it finds a
    phrase it likes and emits it until the window ends. Better to detect it and fall
    back to something grounded than to show the user forty identical words.
    """
    body = text.strip()
    dense = body.replace(" ", "")
    if len(dense) < 12:
        return True
    # ".........." or "aaaaaaa": almost no distinct characters.
    if len(set(dense)) <= 3:
        return True

    words = body.split()
    if len(words) >= 12:
        unique_ratio = len(set(word.lower() for word in words)) / len(words)
        if unique_ratio < 0.33:
            return True

    # Any trigram repeated four or more times is a loop.
    trigrams = [" ".join(words[i : i + 3]).lower() for i in range(max(0, len(words) - 2))]
    if trigrams:
        counts: dict[str, int] = {}
        for trigram in trigrams:
            counts[trigram] = counts.get(trigram, 0) + 1
            if counts[trigram] >= 4:
                return True

    return False
