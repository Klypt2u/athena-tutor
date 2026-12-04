"""Maths that must never be looked up or guessed.

Two shapes of school question are answered here instead of by retrieval:

* a linear equation in one variable, solved step by step and checked by substitution;
* a standard formula ("area of a trapezoid"), with its variable meanings and either the
  user's own numbers worked out or a clearly-labelled generic example.

Both exist because the retrieval index is an encyclopedia. Asked for "the area formula
for trapezoid" it returns the article **Formula E**; asked to "show each step" of
3x + 5 = 20 it returns a television programme called **The Roly Mo Show**. A maths
question should never be answered by a search engine accident.

Every worked example in the table is produced by the same function that handles the
user's own numbers, so no example can drift from the formula it demonstrates.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable

# --------------------------------------------------------------- equations

_PAREN = re.compile(
    r"(?<![a-z0-9])([+-]?\d*)\s*\(\s*([a-z])\s*(?:([+-])\s*(\d+))?\s*\)\s*=\s*([+-]?\d+)(?![a-z0-9])",
    re.IGNORECASE,
)
_FRACTION = re.compile(
    r"(?<![a-z0-9])([a-z])\s*/\s*(\d+)\s*(?:([+-])\s*(\d+))?\s*=\s*([+-]?\d+)(?![a-z0-9])",
    re.IGNORECASE,
)
# Coefficient and variable must touch (or be joined by *): "3x" is algebra, "2 x 3" is
# a multiplication a child typed with the letter x.
_REVERSED = re.compile(
    r"(?<![a-z0-9])([+-]?\d+)\s*=\s*([+-]?\d*)\*?([a-z])\s*(?:([+-])\s*(\d+))?(?![a-z0-9])",
    re.IGNORECASE,
)
_EQUATION = re.compile(
    r"(?<![a-z0-9])([+-]?\d*)\*?([a-z])\s*(?:([+-])\s*(\d+))?\s*=\s*([+-]?\d+)(?![a-z0-9])",
    re.IGNORECASE,
)
_LOOKS_LIKE = re.compile(r"\d\*?[a-z]\s*(?:[+-]\s*\d+\s*)?=", re.IGNORECASE)
_ASSIGNED = re.compile(r"(?<![a-z0-9])([a-z])\s*=\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)

UNSUPPORTED_EQUATION = (
    "I can solve **linear equations in one variable** and show every step — something "
    "like `3x + 5 = 20`, `x/2 + 3 = 7` or `2(x + 3) = 10`. This one is outside what I "
    "can do reliably, so I would rather say so than invent an answer."
)


def _normalise(text: str) -> str:
    text = text.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    # "3 x + 5" is a child typing 3x + 5; "2 x 3" is multiplication and must stay one.
    return re.sub(r"(\d)\s+([a-z])(?=\s*[+\-=])", r"\1\2", text, flags=re.IGNORECASE)


def _coefficient(raw: str) -> int:
    if raw in ("", "+"):
        return 1
    if raw == "-":
        return -1
    return int(raw)


def _parse(question: str) -> tuple[Fraction, int, int, str] | None:
    """Return (a, b, c, variable) for a·x + b = c, found anywhere in the text."""
    text = _normalise((question or "").strip().rstrip("?.! "))
    if not text or "=" not in text:
        return None

    match = _PAREN.search(text)
    if match:
        coef, var, sign, number, rhs = match.groups()
        a = _coefficient(coef)
        b = a * int(f"{sign}{number}") if sign else 0
        return Fraction(a), b, int(rhs), var.lower()

    match = _FRACTION.search(text)
    if match:
        var, denominator, sign, number, rhs = match.groups()
        b = int(f"{sign}{number}") if sign else 0
        return Fraction(1, int(denominator)), b, int(rhs), var.lower()

    match = _REVERSED.search(text)
    if match:
        rhs, coef, var, sign, number = match.groups()
        a = _coefficient(coef)
        b = int(f"{sign}{number}") if sign else 0
        return Fraction(a), b, int(rhs), var.lower()

    match = _EQUATION.search(text)
    if match:
        coef, var, sign, number, rhs = match.groups()
        a = _coefficient(coef)
        b = int(f"{sign}{number}") if sign else 0
        return Fraction(a), b, int(rhs), var.lower()
    return None


def _num(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _linear(a: Fraction, b: int, var: str) -> str:
    if a == 1:
        head = var
    elif a == -1:
        head = f"-{var}"
    elif a.denominator == 1:
        head = f"{a.numerator}{var}"
    else:
        head = f"{'-' if a < 0 else ''}{var}/{a.denominator}"
    if b > 0:
        return f"{head} + {b}"
    if b < 0:
        return f"{head} \u2212 {abs(b)}"
    return head


def _evaluate_given(question: str) -> str | None:
    """Answer "if x = 5, what is 2x + 3?" by substituting, not by solving x = 5."""
    text = _normalise(question or "")

    found: list[tuple[int, int, re.Match[str], str]] = []
    for pattern, kind in ((_ASSIGNED, "assign"), (_EQUATION, "equation")):
        match = pattern.search(text)
        if match:
            priority = 0 if kind == "assign" else 1
            found.append((match.start(), priority, match, kind))
    if not found:
        return None
    start, _, match, kind = min(found, key=lambda item: (item[0], item[1]))

    if kind == "assign":
        var, raw = match.group(1).lower(), match.group(2)
        value = Fraction(raw)
    else:
        # "If 2x = 10, what is x + 1?": the given equation supplies the value.
        coef, var, sign, number, rhs = match.groups()
        var = var.lower()
        a = _coefficient(coef)
        b = int(f"{sign}{number}") if sign else 0
        if a == 0:
            return None
        value = Fraction(int(rhs) - b) / a

    rest = text[:start] + " " + text[match.end() :]
    # "x = 5" on its own is an equation to solve; the same variable used again means
    # the assignment is a value to substitute. The expression search below is strict,
    # so a stray letter inside a word cannot turn into a substitution.
    if var not in rest.lower():
        return None
    if _ASSIGNED.search(rest):
        return (
            "That question uses more than one variable. I can solve a one-variable "
            "equation, or evaluate an expression like `2x + 3` when you give me `x = 5`."
        )

    expr = re.search(
        rf"(?<![a-z0-9])([+-]?\d*)\*?{var}\s*(?:([+-])\s*(\d+))?(?![a-z0-9])",
        rest,
        re.IGNORECASE,
    )
    if not expr:
        return None
    coef, sign, number = expr.groups()
    if coef in ("", "+", "-") and not sign:
        return None  # a bare variable is not an expression worth substituting into
    a = _coefficient(coef)
    b = int(f"{sign}{number}") if sign else 0
    total = a * value + b

    if a == 1:
        left = _num(value)
    elif a == -1:
        left = f"-{_num(value)}"
    else:
        left = f"{a} \u00d7 {_num(value)}"
    if b > 0:
        left += f" + {b}"
    elif b < 0:
        left += f" \u2212 {abs(b)}"

    return (
        f"### Evaluate {_linear(Fraction(a), b, var)} when {var} = {_num(value)}\n\n"
        f"Substitute {var} = {_num(value)}:\n\n"
        f"`{left} = {_num(total)}`"
    )


def solve_equation(question: str) -> str | None:
    """Solve a one-variable linear equation, showing every step and checking it."""
    given = _evaluate_given(question)
    if given:
        return given

    parsed = _parse(question)
    if parsed is None:
        # A recognisable equation we cannot handle is answered honestly instead of
        # being handed to the encyclopedia ("3x + 5 = 20" once retrieved Rubik's Cube).
        return UNSUPPORTED_EQUATION if _LOOKS_LIKE.search(question or "") else None

    a, b, c, var = parsed
    if a == 0:
        return None

    answer = Fraction(c - b) / a
    if a * answer + b != c:  # arithmetic guard: never print an unchecked result
        return None

    left = _linear(a, b, var)
    lines = [f"### Solve {left} = {c}", ""]
    step = 0

    if b:
        step += 1
        verb, prep = ("Subtract", "from") if b > 0 else ("Add", "to")
        lines += [
            f"**Step {step} \u2014 undo the {b:+d}.** {verb} {abs(b)} {prep} both sides:",
            f"`{_linear(a, 0, var)} = {c - b}`",
            "",
        ]

    if a != 1:
        step += 1
        if a.denominator != 1:
            lines += [
                f"**Step {step} \u2014 clear the fraction.** Multiply both sides by {a.denominator}:",
                f"`{var} = {_num(answer)}`",
                "",
            ]
        else:
            lines += [
                f"**Step {step} \u2014 divide by {_num(a)}.** Divide both sides by {_num(a)}:",
                f"`{var} = {_num(answer)}`",
                "",
            ]

    shown = _num(answer)
    if answer.denominator != 1:
        shown = f"{shown} (about {float(answer):.4g})"

    if a == 1:
        tail = "" if b == 0 else f" + {b}" if b > 0 else f" \u2212 {abs(b)}"
        checked = f"{_num(answer)}{tail} = {c}"
    elif b:
        sign_text = "+" if b > 0 else "\u2212"
        checked = f"{_num(a)} \u00d7 {_num(answer)} {sign_text} {abs(b)} = {c}"
    else:
        checked = f"{_num(a)} \u00d7 {_num(answer)} = {c}"

    lines += [
        f"**Answer: {var} = {shown}**",
        "",
        f"**Check:** {checked} \u2713",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- formulas


def _f(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.2f}"


def _ask(values: dict[str, float], *names: str) -> list[float] | None:
    if all(name in values for name in names):
        return [values[name] for name in names]
    return None


def _trapezoid(v: dict[str, float]) -> str | None:
    got = _ask(v, "a", "b", "h")
    if not got:
        return None
    a, b, h = got
    return f"a = {_f(a)}, b = {_f(b)}, h = {_f(h)} \u2192 A = ({_f(a)} + {_f(b)}) / 2 \u00d7 {_f(h)} = {_f((a + b) / 2 * h)}"


def _triangle(v: dict[str, float]) -> str | None:
    got = _ask(v, "b", "h")
    if not got:
        return None
    b, h = got
    return f"b = {_f(b)}, h = {_f(h)} \u2192 A = 1/2 \u00d7 {_f(b)} \u00d7 {_f(h)} = {_f(b * h / 2)}"


def _rectangle(v: dict[str, float]) -> str | None:
    w = v.get("w")
    h = v.get("h", v.get("l"))
    if w is None or h is None:
        return None
    return f"w = {_f(w)}, h = {_f(h)} \u2192 A = {_f(w)} \u00d7 {_f(h)} = {_f(w * h)}"


def _square(v: dict[str, float]) -> str | None:
    got = _ask(v, "s")
    if not got:
        return None
    s = got[0]
    return f"s = {_f(s)} \u2192 A = {_f(s)}\u00b2 = {_f(s * s)}"


def _parallelogram(v: dict[str, float]) -> str | None:
    got = _ask(v, "b", "h")
    if not got:
        return None
    b, h = got
    return f"b = {_f(b)}, h = {_f(h)} \u2192 A = {_f(b)} \u00d7 {_f(h)} = {_f(b * h)}"


def _circle_area(v: dict[str, float]) -> str | None:
    got = _ask(v, "r")
    if not got:
        return None
    r = got[0]
    return f"r = {_f(r)} \u2192 A = \u03c0 \u00d7 {_f(r)}\u00b2 = {_f(math.pi * r * r)}"


def _circumference(v: dict[str, float]) -> str | None:
    got = _ask(v, "r")
    if not got:
        return None
    r = got[0]
    return f"r = {_f(r)} \u2192 C = 2 \u00d7 \u03c0 \u00d7 {_f(r)} = {_f(2 * math.pi * r)}"


def _rectangle_perimeter(v: dict[str, float]) -> str | None:
    w = v.get("w")
    h = v.get("h", v.get("l"))
    if w is None or h is None:
        return None
    return f"w = {_f(w)}, h = {_f(h)} \u2192 P = 2({_f(w)} + {_f(h)}) = {_f(2 * (w + h))}"


def _square_perimeter(v: dict[str, float]) -> str | None:
    got = _ask(v, "s")
    if not got:
        return None
    s = got[0]
    return f"s = {_f(s)} \u2192 P = 4 \u00d7 {_f(s)} = {_f(4 * s)}"


def _pythagoras(v: dict[str, float]) -> str | None:
    got = _ask(v, "a", "b")
    if not got:
        return None
    a, b = got
    return f"a = {_f(a)}, b = {_f(b)} \u2192 c = \u221a({_f(a)}\u00b2 + {_f(b)}\u00b2) = {_f(math.hypot(a, b))}"


def _cube_volume(v: dict[str, float]) -> str | None:
    got = _ask(v, "s")
    if not got:
        return None
    s = got[0]
    return f"s = {_f(s)} \u2192 V = {_f(s)}\u00b3 = {_f(s ** 3)}"


def _box_volume(v: dict[str, float]) -> str | None:
    got = _ask(v, "l", "w", "h")
    if not got:
        return None
    l, w, h = got
    return f"l = {_f(l)}, w = {_f(w)}, h = {_f(h)} \u2192 V = {_f(l)} \u00d7 {_f(w)} \u00d7 {_f(h)} = {_f(l * w * h)}"


def _cylinder_volume(v: dict[str, float]) -> str | None:
    got = _ask(v, "r", "h")
    if not got:
        return None
    r, h = got
    return f"r = {_f(r)}, h = {_f(h)} \u2192 V = \u03c0 \u00d7 {_f(r)}\u00b2 \u00d7 {_f(h)} = {_f(math.pi * r * r * h)}"


def _sphere_volume(v: dict[str, float]) -> str | None:
    got = _ask(v, "r")
    if not got:
        return None
    r = got[0]
    return f"r = {_f(r)} \u2192 V = 4/3 \u00d7 \u03c0 \u00d7 {_f(r)}\u00b3 = {_f(4 / 3 * math.pi * r ** 3)}"


def _cone_volume(v: dict[str, float]) -> str | None:
    got = _ask(v, "r", "h")
    if not got:
        return None
    r, h = got
    return f"r = {_f(r)}, h = {_f(h)} \u2192 V = 1/3 \u00d7 \u03c0 \u00d7 {_f(r)}\u00b2 \u00d7 {_f(h)} = {_f(math.pi * r * r * h / 3)}"


def _cube_surface(v: dict[str, float]) -> str | None:
    got = _ask(v, "s")
    if not got:
        return None
    s = got[0]
    return f"s = {_f(s)} \u2192 SA = 6 \u00d7 {_f(s)}\u00b2 = {_f(6 * s * s)}"


def _box_surface(v: dict[str, float]) -> str | None:
    got = _ask(v, "l", "w", "h")
    if not got:
        return None
    l, w, h = got
    total = 2 * (l * w + l * h + w * h)
    return f"l = {_f(l)}, w = {_f(w)}, h = {_f(h)} \u2192 SA = 2({_f(l * w)} + {_f(l * h)} + {_f(w * h)}) = {_f(total)}"


def _cylinder_surface(v: dict[str, float]) -> str | None:
    got = _ask(v, "r", "h")
    if not got:
        return None
    r, h = got
    total = 2 * math.pi * r * r + 2 * math.pi * r * h
    return f"r = {_f(r)}, h = {_f(h)} \u2192 SA = 2\u03c0 \u00d7 {_f(r)}\u00b2 + 2\u03c0 \u00d7 {_f(r)} \u00d7 {_f(h)} = {_f(total)}"


def _sphere_surface(v: dict[str, float]) -> str | None:
    got = _ask(v, "r")
    if not got:
        return None
    r = got[0]
    return f"r = {_f(r)} \u2192 SA = 4 \u00d7 \u03c0 \u00d7 {_f(r)}\u00b2 = {_f(4 * math.pi * r * r)}"


@dataclass(frozen=True)
class Formula:
    title: str
    formula: str
    variables: tuple[str, ...]
    aliases: tuple[str, ...]
    kind: str = "area"
    compute: Callable[[dict[str, float]], str | None] | None = None
    sample: tuple[tuple[str, float], ...] = ()
    example: str = ""  # only for formulas with no compute() to generate one


FORMULAS: tuple[Formula, ...] = (
    Formula(
        "Area of a trapezoid",
        "A = (a + b) / 2 \u00d7 h",
        ("a and b are the two parallel sides", "h is the perpendicular height between them"),
        ("trapezoid", "trapezium"),
        compute=_trapezoid,
        sample=(("a", 6), ("b", 10), ("h", 4)),
    ),
    Formula(
        "Area of a triangle",
        "A = 1/2 \u00d7 b \u00d7 h",
        ("b is the base", "h is the perpendicular height"),
        ("triangle",),
        compute=_triangle,
        sample=(("b", 8), ("h", 5)),
    ),
    Formula(
        "Area of a rectangle",
        "A = w \u00d7 h",
        ("w is the width", "h is the height"),
        ("rectangle",),
        compute=_rectangle,
        sample=(("w", 7), ("h", 3)),
    ),
    Formula(
        "Area of a square",
        "A = s\u00b2",
        ("s is the side length",),
        ("square",),
        compute=_square,
        sample=(("s", 6),),
    ),
    Formula(
        "Area of a parallelogram",
        "A = b \u00d7 h",
        ("b is the base", "h is the perpendicular height"),
        ("parallelogram",),
        compute=_parallelogram,
        sample=(("b", 9), ("h", 4)),
    ),
    Formula(
        "Area of a circle",
        "A = \u03c0r\u00b2",
        ("r is the radius", "\u03c0 is about 3.14159"),
        ("circle",),
        compute=_circle_area,
        sample=(("r", 5),),
    ),
    Formula(
        "Circumference of a circle",
        "C = 2\u03c0r",
        ("r is the radius", "or use C = \u03c0d with the diameter d"),
        ("circle",),
        kind="circumference",
        compute=_circumference,
        sample=(("r", 5),),
    ),
    Formula(
        "Perimeter of a rectangle",
        "P = 2(w + h)",
        ("w is the width", "h is the height"),
        ("rectangle",),
        kind="perimeter",
        compute=_rectangle_perimeter,
        sample=(("w", 7), ("h", 3)),
    ),
    Formula(
        "Perimeter of a square",
        "P = 4s",
        ("s is the side length",),
        ("square",),
        kind="perimeter",
        compute=_square_perimeter,
        sample=(("s", 6),),
    ),
    Formula(
        "Perimeter of a triangle",
        "P = a + b + c",
        ("a, b and c are the three side lengths",),
        ("triangle",),
        kind="perimeter",
        example="a = 3, b = 4, c = 5 \u2192 P = 3 + 4 + 5 = 12",
    ),
    Formula(
        "Pythagoras' theorem",
        "a\u00b2 + b\u00b2 = c\u00b2",
        ("a and b are the legs of a right triangle", "c is the hypotenuse"),
        ("pythagoras", "hypotenuse", "pythagorean"),
        kind="other",
        compute=_pythagoras,
        sample=(("a", 3), ("b", 4)),
    ),
    Formula(
        "Volume of a cube",
        "V = s\u00b3",
        ("s is the side length",),
        ("cube",),
        kind="volume",
        compute=_cube_volume,
        sample=(("s", 4),),
    ),
    Formula(
        "Volume of a box",
        "V = l \u00d7 w \u00d7 h",
        ("l, w and h are length, width and height",),
        ("box", "cuboid", "rectangular prism"),
        kind="volume",
        compute=_box_volume,
        sample=(("l", 5), ("w", 3), ("h", 2)),
    ),
    Formula(
        "Volume of a cylinder",
        "V = \u03c0r\u00b2h",
        ("r is the radius of the base", "h is the height"),
        ("cylinder",),
        kind="volume",
        compute=_cylinder_volume,
        sample=(("r", 3), ("h", 10)),
    ),
    Formula(
        "Volume of a sphere",
        "V = 4/3 \u03c0r\u00b3",
        ("r is the radius",),
        ("sphere",),
        kind="volume",
        compute=_sphere_volume,
        sample=(("r", 3),),
    ),
    Formula(
        "Volume of a cone",
        "V = 1/3 \u03c0r\u00b2h",
        ("r is the radius of the base", "h is the height"),
        ("cone",),
        kind="volume",
        compute=_cone_volume,
        sample=(("r", 3), ("h", 6)),
    ),
    Formula(
        "Surface area of a cube",
        "SA = 6s\u00b2",
        ("s is the side length",),
        ("cube",),
        kind="surface",
        compute=_cube_surface,
        sample=(("s", 4),),
    ),
    Formula(
        "Surface area of a box",
        "SA = 2(lw + lh + wh)",
        ("l, w and h are length, width and height",),
        ("box", "cuboid", "rectangular prism"),
        kind="surface",
        compute=_box_surface,
        sample=(("l", 5), ("w", 3), ("h", 2)),
    ),
    Formula(
        "Surface area of a cylinder",
        "SA = 2\u03c0r\u00b2 + 2\u03c0rh",
        ("r is the radius of the base", "h is the height"),
        ("cylinder",),
        kind="surface",
        compute=_cylinder_surface,
        sample=(("r", 3), ("h", 10)),
    ),
    Formula(
        "Surface area of a sphere",
        "SA = 4\u03c0r\u00b2",
        ("r is the radius",),
        ("sphere",),
        kind="surface",
        compute=_sphere_surface,
        sample=(("r", 3),),
    ),
    Formula(
        "Slope of a line",
        "m = (y\u2082 - y\u2081) / (x\u2082 - x\u2081)",
        ("(x\u2081, y\u2081) and (x\u2082, y\u2082) are two points on the line",),
        ("slope", "gradient"),
        kind="other",
        example="through (2, 1) and (6, 9) \u2192 m = (9 - 1) / (6 - 2) = 2",
    ),
    Formula(
        "Quadratic formula",
        "x = (-b \u00b1 \u221a(b\u00b2 - 4ac)) / 2a",
        ("solves ax\u00b2 + bx + c = 0", "the part under the root is the discriminant"),
        ("quadratic",),
        kind="other",
        example="x\u00b2 + 5x + 6 = 0 \u2192 x = (-5 \u00b1 1) / 2, so x = -2 or x = -3",
    ),
    Formula(
        "Mean (average)",
        "mean = sum of the values / how many values",
        ("add the numbers, then divide by how many there are",),
        ("mean", "average"),
        kind="other",
        example="4, 8 and 6 \u2192 (4 + 8 + 6) / 3 = 6",
    ),
    Formula(
        "Percentage",
        "part / whole \u00d7 100",
        ("part is the piece you have", "whole is the total"),
        ("percentage", "percent"),
        kind="other",
        example="15 out of 60 \u2192 15 / 60 \u00d7 100 = 25%",
    ),
)

_KIND_WORDS = (
    ("circumference", "circumference"),
    ("surface area", "surface"),
    ("volume", "volume"),
    ("perimeter", "perimeter"),
    ("area", "area"),
)
_WORD_LABELS = {
    "radius": "r",
    "diameter": "d",
    "base": "b",
    "height": "h",
    "width": "w",
    "length": "l",
    "side": "s",
}


def _labelled_numbers(text: str) -> dict[str, float]:
    """Pull numbers the user actually supplied, when they are labelled."""
    values: dict[str, float] = {}
    for word, key in _WORD_LABELS.items():
        match = re.search(rf"\b{word}\b\s*(?:=|is|of|:)?\s*(-?\d+(?:\.\d+)?)", text, re.I)
        if match:
            values.setdefault(key, float(match.group(1)))
    for key in "abrdslwh":
        match = re.search(rf"\b{key}\s*=\s*(-?\d+(?:\.\d+)?)", text, re.I)
        if match:
            values.setdefault(key, float(match.group(1)))
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:by|x)\s*(\d+(?:\.\d+)?)(?:\s*(?:by|x)\s*(\d+(?:\.\d+)?))?",
        text,
        re.I,
    )
    if match:
        numbers = [float(group) for group in match.groups() if group]
        if len(numbers) == 3:
            values.setdefault("l", numbers[0])
            values.setdefault("w", numbers[1])
            values.setdefault("h", numbers[2])
        elif len(numbers) == 2:
            values.setdefault("w", numbers[0])
            values.setdefault("h", numbers[1])
    if "d" in values and "r" not in values:
        values["r"] = values["d"] / 2
    return values


def _render(entry: Formula, question: str) -> str:
    lines = [f"### {entry.title}", "", f"**{entry.formula}**", ""]
    lines += [f"- {item}" for item in entry.variables]

    supplied = _labelled_numbers(question)
    numbers = re.findall(r"\d+(?:\.\d+)?", question)
    if entry.compute and supplied:
        computed = entry.compute(supplied)
        if computed:
            lines += ["", "**With your numbers.**", f"`{computed}`"]
        else:
            # Numbers the user gave do not map onto this formula; a generic example
            # here would look like an answer with the wrong values.
            lines += ["", "Plug your numbers into the formula above and it is one calculation."]
    elif len(numbers) >= 2:
        # Several numbers but none labelled ("sides 3, 4, 5"): guessing which is which
        # would produce a confident wrong answer, so show the formula only.
        lines += ["", "Plug your numbers into the formula above and it is one calculation."]
    elif entry.compute and entry.sample:
        computed = entry.compute(dict(entry.sample))
        if computed:
            lines += ["", "**Worked example.**", f"`{computed}`"]
    elif entry.example:
        lines += ["", "**Worked example.**", f"`{entry.example}`"]
    return "\n".join(lines)


def formula_answer(question: str) -> str | None:
    """Return a standard formula answer, when the question is asking for one."""
    text = (question or "").lower()
    if not text.strip():
        return None

    kind = next((name for word, name in _KIND_WORDS if word in text), None)
    asks_for_formula = "formula" in text or "equation for" in text
    # Without a quantity word or the word "formula", "what is a cylinder" is a
    # definition question, not a request for the volume formula.
    if kind is None and not asks_for_formula:
        return None

    matches = [entry for entry in FORMULAS if any(alias in text for alias in entry.aliases)]
    if kind is not None:
        matches = [entry for entry in matches if entry.kind == kind]
        if not matches and kind == "area":
            # "area of a cylinder" means its surface area.
            matches = [
                entry
                for entry in FORMULAS
                if entry.kind == "surface" and any(alias in text for alias in entry.aliases)
            ]
        if not matches:
            return None
    if not matches:
        return None
    return _render(matches[0], question)
