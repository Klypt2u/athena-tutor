"""Exactly evaluate the arithmetic a user types, instead of letting a model guess.

A 30M model cannot multiply. Neither can a 1.7B model, reliably. When the user's
message is (or ends with) a pure arithmetic expression, we compute it with exact
rationals and hand the model the answer, so the reply is right even when the model
is small.
"""

from __future__ import annotations

import ast
import re
from fractions import Fraction

# A factor can end in a digit or a bracket, and the next one can carry a sign.
_MULT_SYMBOLS = re.compile(r"(?<=[\d)])\s*[xX\u00d7\u00b7]\s*(?=(?:[+\-]\s*)?[\d(])")
_LEADIN = re.compile(
    r"^(?:what(?:'s|s| is)|calculate|compute|evaluate|work out|solve|how much is|"
    r"please(?: calculate| compute)?)\s*:?\s*",
    re.IGNORECASE,
)
_EXPRESSION_ONLY = re.compile(r"^[\d\s+\-*/().^%]+$")
_WORD_OPERATORS = (
    (re.compile(r"\bplus\b", re.IGNORECASE), "+"),
    (re.compile(r"\bminus\b", re.IGNORECASE), "-"),
    (re.compile(r"\b(?:times|multiplied by)\b", re.IGNORECASE), "*"),
    (re.compile(r"\bdivided by\b", re.IGNORECASE), "/"),
)

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_PERCENT_OF = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _words_to_numbers(text: str) -> str:
    """Turn small English number words into digits before parsing.

    This is not a general number parser; it covers the numbers a student types in
    an arithmetic question, including compound tens ("twenty-five") and hundreds.
    """
    units = "|".join(_ONES)
    tens = "|".join(_TENS)
    text = re.sub(
        rf"\b({units})\s+hundred\b",
        lambda match: str(_ONES[match.group(1).lower()] * 100),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\ba\s+hundred\b", "100", text, flags=re.IGNORECASE)

    def compound(match: re.Match[str]) -> str:
        words = re.split(r"[\s-]+", match.group(0).lower())
        return str(sum(_TENS.get(word, 0) + _ONES.get(word, 0) for word in words))

    text = re.sub(
        rf"\b(?:{tens})(?:[\s-]+(?:{units}))?\b", compound, text, flags=re.IGNORECASE
    )
    return re.sub(
        rf"\b(?:{units}|{tens})\b",
        lambda match: str(_ONES.get(match.group(0).lower(), _TENS.get(match.group(0).lower(), 0))),
        text,
        flags=re.IGNORECASE,
    )

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: Fraction(a.numerator // b.numerator),
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**int(b),
}
_UNARY_OPS = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def extract_expression(message: str) -> str | None:
    """Return the arithmetic expression in a message, if the message is only that."""
    text = message.strip().rstrip("?= ").strip()
    # Students type the minus sign and multiplication sign their keyboard produces.
    text = text.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    text = _LEADIN.sub("", text).strip()
    text = _words_to_numbers(text)
    for pattern, symbol in _WORD_OPERATORS:
        text = pattern.sub(symbol, text)
    # "10% of 50" is the same calculation as "(10/100) * 50".
    text = _PERCENT_OF.sub(
        lambda match: f"({match.group(1)}/100*{match.group(2)})", text
    )
    # "1,000 + 2" is the same sum as "1000 + 2".
    text = text.replace(",", "")
    text = text.replace("^", "**")
    text = _MULT_SYMBOLS.sub("*", text)
    text = text.replace("\u00f7", "/")
    if not text or not _EXPRESSION_ONLY.match(text):
        return None
    if not re.search(r"\d", text):
        return None
    # Require an operator, so a bare number is not treated as a calculation.
    if not re.search(r"[+\-*/%]", text.replace("**", "*")):
        return None
    return text


def _eval(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node.value, float):
            return Fraction(node.value).limit_denominator(10**9)
        raise ValueError("unsupported constant")
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError("unsupported operator")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("division by zero")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("unsupported unary operator")
        return op(_eval(node.operand))
    raise ValueError("unsupported expression")


def format_value(value: Fraction) -> str:
    if value.denominator == 1:
        return f"{value.numerator:,}"
    decimal = float(value)
    return f"{value.numerator}/{value.denominator} (= {decimal:.6g})"


def _join(values: list[int]) -> str:
    return " + ".join(f"{value:,}" for value in values)


def _pretty(expression: str) -> str:
    """Python operators are not what a student should read.

    The order matters: replacing ``*`` before ``//`` would turn ``//`` into ``÷÷``.
    """
    return (
        expression.replace("**", "^")
        .replace("//", "\u00f7")
        .replace("*", "\u00d7")
        .replace("/", "\u00f7")
    )


def _explain_multiply(left: Fraction, right: Fraction, total: Fraction) -> list[str] | None:
    if left.denominator != 1 or right.denominator != 1:
        return None
    a, b = left.numerator, right.numerator
    big, small = (a, b) if abs(a) >= abs(b) else (b, a)
    if small == 0:
        return [f"Anything times zero is zero.", f"{a:,} × {b:,} = 0"]

    digits = [int(d) for d in str(abs(small))][::-1]
    # Build the partial products from the magnitudes, then re-apply the sign once:
    # a signed 4 here would print "4 x 3 = -12".
    chunks = [(digit * 10**place, abs(big) * digit * 10**place)
              for place, digit in enumerate(digits) if digit]

    sign_note = " (ignoring the signs for now)" if (a < 0) != (b < 0) else ""
    lines = [
        f"Split **{abs(small):,}** into place values: {_join([c for c, _ in chunks])}.{sign_note}",
        "Multiply the other number by each part:",
    ]
    lines += [f"- {abs(big):,} × {chunk:,} = **{product:,}**" for chunk, product in chunks]
    lines.append(f"Add the parts: {_join([p for _, p in chunks])} = **{sum(p for _, p in chunks):,}**.")
    if (a < 0) != (b < 0):
        lines.append("One factor is negative, so the result is negative.")
    lines.append(f"{a:,} × {b:,} = **{total.numerator:,}**")
    return lines


def _explain_add_sub(left: Fraction, right: Fraction, total: Fraction, subtract: bool) -> list[str] | None:
    if left.denominator != 1 or right.denominator != 1:
        return None
    a, b = left.numerator, right.numerator
    if b < 0:
        # A negative second operand turns the column method into the opposite operation.
        flip = "adding" if subtract else "subtracting"
        lines = [
            f"A negative number flips the sign: {'subtracting' if subtract else 'adding'} "
            f"{b:,} is the same as {flip} {abs(b):,}.",
            f"{a:,} {'+' if subtract else '\u2212'} {abs(b):,} = **{total.numerator:,}**",
        ]
        return lines

    sign = "\u2212" if subtract else "+"
    width = max(len(f"{abs(a):,}"), len(f"{abs(b):,}"), len(f"{abs(total.numerator):,}"))
    lines = [
        f"Line the numbers up by place value — units under units, tens under tens.",
        "```",
        f"{a:>{width},}",
        f"{sign} {abs(b):>{width - 2},}",
        "-" * (width + 2),
        f"{total.numerator:>{width},}",
        "```",
    ]
    if subtract:
        lines.append("Work right to left. If the top digit is smaller, borrow ten from the next column.")
    else:
        lines.append("Work right to left. If a column passes nine, carry one into the next column.")
    lines.append(f"{a:,} {sign} {b:,} = **{total.numerator:,}**")
    return lines


def _explain_divide(left: Fraction, right: Fraction, total: Fraction) -> list[str] | None:
    if right == 0:
        return None
    if left.denominator != 1 or right.denominator != 1:
        return [f"{format_value(left)} \u00f7 {format_value(right)} = **{format_value(total)}**"]

    a, b = left.numerator, right.numerator
    if a < 0 or b < 0:
        # Never state a remainder with an unsigned quotient: it is simply false.
        quotient, remainder = divmod(abs(a), abs(b))
        lines = [f"Ignore the signs first: {abs(b):,} fits into {abs(a):,} {quotient:,} times."]
        if remainder:
            lines.append(f"{abs(a):,} \u00f7 {abs(b):,} = {quotient:,} remainder {remainder:,}.")
        else:
            lines.append(f"{abs(a):,} \u00f7 {abs(b):,} = {quotient:,} exactly.")
        lines.append(f"One number is negative, so the answer is negative: **{format_value(total)}**")
        return lines

    quotient, remainder = divmod(a, b)
    lines = [f"How many times does **{b:,}** fit into **{a:,}**? {quotient:,} times."]
    if remainder:
        lines.append(f"That leaves {remainder:,} over, because {quotient:,} \u00d7 {b:,} = {quotient * b:,}.")
        lines.append(f"So {a:,} \u00f7 {b:,} = **{quotient:,} remainder {remainder:,}**, which is {float(total):.6g}.")
    else:
        lines.append(f"Nothing is left over, so {a:,} \u00f7 {b:,} = **{quotient:,}** exactly.")
    return lines


def explain(message: str) -> list[str] | None:
    """Worked steps for a simple expression, or None if it is not one.

    These are computed, not narrated: every partial product and every carry shown to
    the student is checked against exact rational arithmetic.
    """
    expression = extract_expression(message)
    if expression is None:
        return None
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(tree, ast.BinOp):
        return None
    try:
        left = _eval(tree.left)
        right = _eval(tree.right)
        total = _eval(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None

    # A nested expression has intermediate steps we have not shown, so a column
    # layout of the outer two operands would teach a different problem.
    if isinstance(tree.left, ast.BinOp) or isinstance(tree.right, ast.BinOp):
        return [
            "Work in this order: brackets first, then powers, then \u00d7 and \u00f7, then + and \u2212.",
            f"{_pretty(expression)} = **{format_value(total)}**",
        ]

    operation = type(tree.op)
    if operation is ast.Mult:
        return _explain_multiply(left, right, total)
    if operation is ast.Add:
        return _explain_add_sub(left, right, total, subtract=False)
    if operation is ast.Sub:
        return _explain_add_sub(left, right, total, subtract=True)
    if operation in (ast.Div, ast.FloorDiv):
        return _explain_divide(left, right, total)
    return [f"{_pretty(expression)} = **{format_value(total)}**"]


def undefined_reason(message: str) -> str | None:
    """Say plainly when a division by zero makes an expression meaningless.

    Handing this to the model is how a tutor ends up inventing an answer to
    ``5/0``, so it is answered here instead.
    """
    expression = extract_expression(message)
    if expression is None:
        return None
    try:
        _eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        top = expression.split("/")[0].strip()
        return (
            f"**{_pretty(expression)} is undefined.** Dividing by zero has no answer: "
            f"no number multiplied by 0 gives {top}."
        )
    except (SyntaxError, ValueError, OverflowError):
        return None
    return None


def try_solve(message: str) -> str | None:
    """Compute an exact answer for a pure arithmetic message, or return None."""
    expression = extract_expression(message)
    if expression is None:
        return None
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None
    return f"{_pretty(expression)} = {format_value(value)}"
