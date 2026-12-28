"""How close is a polynomial to ``exp``, ``cos`` or ``sin`` on an interval: decide it.

A claim such as ``abs(exp(x) - p(x)) <= 0.0004`` for ``0 <= x <= 1/8`` says that one or
two margins, each a polynomial plus multiples of ``exp(x)``, ``cos(x)`` or ``sin(x)``, are
never negative. :func:`read` finds the margins in a statement, :func:`hard_points` the
points where they are smallest, and :func:`search` a reason they are never negative: each
function is replaced by its series with a bound on the rest, and the interval is cut into
pieces on which the polynomial left over is a sum of nonnegative terms.

:func:`script` writes that reason out for Lean, which checks each number again and takes
nothing from the search on trust. :func:`accepts` checks the same numbers without Lean, on
whole numbers. It trusts Python's integers, its own few lines, and one theorem, Mathlib's
``Complex.exp_bound'``: where ``2 * abs(z) <= n + 1``, the terms of the series of ``exp(z)``
from ``z**n`` on add up to at most ``2 * abs(z)**n / n!``. With ``z = 1j * x`` that is the
bound for ``cos`` and ``sin``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky.outline import Script
from lanky.terms import (
    Abs,
    Add,
    Comparison,
    Elementary,
    Forall,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Var,
    conjuncts,
)

__all__ = [
    "Problem",
    "accepts",
    "decided",
    "hard_points",
    "interval",
    "read",
    "script",
    "script_for",
    "search",
]

#: The finest cut of the interval the search looks at, and the most pieces it will use.
CELLS = 4096
MOST_PIECES = 400

#: The highest degree of a polynomial, the most terms of a series, and how many lengths of
#: the series the search tries.
_DEGREE = 32
_TERMS = 80
_TRIES = 6

#: The functions read here, and what the power ``k`` of the argument is times in the series
#: times ``k!``, for ``k`` = 0, 1, 2, 3, and so on around.
_SIGNS = {"exp": (1, 1, 1, 1), "cos": (1, 0, -1, 0), "sin": (0, 1, 0, -1)}

Poly = tuple[Fraction, ...]

#: How often each function of ``scale * x`` is counted: ``{(function, scale): factor}``.
Calls = dict[tuple[str, Fraction], Fraction]


@dataclass(frozen=True)
class Problem:
    """``poly(x) + factor * f(scale * x) + ...`` is at least 0 on ``[low, high]``, each margin.

    A margin named in ``strict`` has to be above 0.
    """

    variable: str
    low: Fraction
    high: Fraction
    margins: tuple[tuple[Poly, Calls], ...]
    strict: tuple[bool, ...]

    def reach(self, scale: Fraction = Fraction(1)) -> Fraction:
        """The largest size of ``scale * x`` on the interval."""
        return abs(scale) * max(abs(self.low), abs(self.high))

    @property
    def calls(self) -> list[tuple[str, Fraction]]:
        """The functions the margins use, each once."""
        return sorted({call for _, calls in self.margins for call in calls})

    def fewest_terms(self) -> int:
        """The fewest terms of a series whose rest the theorem bounds on the interval."""
        most = max(self.reach(scale) for _, scale in self.calls)
        return max(2, math.ceil(2 * most) - 1)


# {{{ reading a statement


class _Outside(Exception):
    """The term is not a polynomial plus multiples of ``exp``, ``cos`` and ``sin``."""


def _number(value: Any) -> Fraction | None:
    if isinstance(value, bool) or not isinstance(value, int | float | Fraction):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        raise _Outside
    return Fraction(value)


def _add(left: Poly, right: Poly, scale: Fraction = Fraction(1)) -> Poly:
    size = max(len(left), len(right))
    zero = Fraction(0)
    return tuple(
        (left[k] if k < len(left) else zero) + scale * (right[k] if k < len(right) else zero)
        for k in range(size)
    )


def _multiply(left: Poly, right: Poly) -> Poly:
    out = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i + j] += a * b
    if len(out) > _DEGREE + 1:
        raise _Outside
    return tuple(out)


def _plus(left: Calls, right: Calls, scale: Fraction = Fraction(1)) -> Calls:
    total = dict(left)
    for call, factor in right.items():
        total[call] = total.get(call, Fraction(0)) + scale * factor
    return {call: factor for call, factor in total.items() if factor}


def _call(term: Any) -> tuple[str, Any] | None:
    """The function ``term`` calls, and its argument, where it is one of :data:`_SIGNS`."""
    if isinstance(term, Elementary) and term.function == "exp":
        return "exp", term.argument
    if isinstance(term, OpaqueCall):
        from lanky.definitions import library

        for name in ("cos", "sin"):
            if term.symbol == library()[name]:
                return name, term.arguments[0]
    return None


def _split(term: Any, name: str) -> tuple[Poly, Calls]:
    """``term`` as a polynomial in ``name`` and the calls of functions beside it."""
    number = _number(term)
    if number is not None:
        return (number,), {}
    if isinstance(term, Var):
        if term.name != name:
            raise _Outside
        return (Fraction(0), Fraction(1)), {}
    called = _call(term)
    if called is not None:
        function, argument = called
        line, inner = _split(argument, name)
        if inner or len(line) != 2 or line[0] or not line[1]:
            raise _Outside
        return (Fraction(0),), {(function, line[1]): Fraction(1)}
    if isinstance(term, Add):
        poly, calls = (Fraction(0),), {}
        for child in term.children:
            more, extra = _split(child, name)
            poly, calls = _add(poly, more), _plus(calls, extra)
        return poly, calls
    if isinstance(term, Product):
        poly, calls = (Fraction(1),), {}
        for child in term.children:
            more, extra = _split(child, name)
            if (calls and len(more) > 1) or (extra and len(poly) > 1) or (calls and extra):
                raise _Outside
            poly, calls = (
                _multiply(poly, more), _plus(_plus({}, calls, more[0]), extra, poly[0])
            )
        return poly, calls
    if isinstance(term, Quotient):
        poly, calls = _split(term.numerator, name)
        below, extra = _split(term.denominator, name)
        if extra or len(below) > 1 or not below[0]:
            raise _Outside
        return tuple(c / below[0] for c in poly), _plus({}, calls, 1 / below[0])
    if isinstance(term, Power):
        base, extra = _split(term.base, name)
        power = _number(term.exponent)
        if extra or power is None or power.denominator != 1 or not 0 <= power <= _DEGREE:
            raise _Outside
        poly: Poly = (Fraction(1),)
        for _ in range(int(power)):
            poly = _multiply(poly, base)
        return poly, {}
    raise _Outside


def _differences(term: Any) -> list[tuple[Any, Any]]:
    """The pairs ``(small, large)`` a comparison states, an absolute value taken apart."""
    if not isinstance(term, Comparison) or term.operator not in ("<=", "<", ">=", ">"):
        raise _Outside
    small, large = term.left, term.right
    if term.operator in (">=", ">"):
        small, large = large, small
    if isinstance(small, Abs):
        return [(small.operand, large), (Product((-1, small.operand)), large)]
    return [(small, large)]


def interval(name: str, hypotheses: Any) -> tuple[Fraction, Fraction] | None:
    """The interval the hypotheses keep ``name`` in, when they name both its ends."""
    low: list[Fraction] = []
    high: list[Fraction] = []
    for hypothesis in hypotheses:
        for part in conjuncts(hypothesis):
            try:
                pairs = _differences(part)
                forms = [(_split(small, name), _split(large, name)) for small, large in pairs]
            except _Outside:
                continue
            for (small, less), (large, more) in forms:
                line = _add(large, small, Fraction(-1))
                if less or more or len(line) != 2 or not line[1]:
                    continue
                (low if line[1] > 0 else high).append(-line[0] / line[1])
    if not low or not high or max(low) >= min(high):
        return None
    return max(low), min(high)


def read(name: str, hypotheses: Any, goal: Any) -> Problem | None:
    """The margins of a statement about ``exp``, ``cos`` and ``sin`` of one real variable."""
    if isinstance(goal, Forall):
        return None
    try:
        margins, strict = [], []
        for part in conjuncts(goal):
            for small, large in _differences(part):
                (less, minus), (more, plus) = _split(small, name), _split(large, name)
                margins.append((_add(more, less, Fraction(-1)), _plus(plus, minus, Fraction(-1))))
                strict.append(part.operator in ("<", ">"))
    except _Outside:
        return None
    if not any(calls for _, calls in margins):
        return None
    ends = interval(name, hypotheses)
    if ends is None:
        return None
    problem = Problem(name, *ends, tuple(margins), tuple(strict))
    return problem if problem.fewest_terms() <= _TERMS else None


# }}}


# {{{ where a margin is smallest


def _smallest(problem: Problem) -> list[tuple[Fraction, Fraction]]:
    """The smallest value of each margin on a grid, nearly, and the point where it is."""
    width = problem.high - problem.low
    cells = 512
    points = [problem.low + width * k / cells for k in range(cells + 1)]
    # The series past any float: the points only have to be well chosen, not proved.
    terms = problem.fewest_terms() + 24
    wholes = [_with_series(margin, terms) for margin in problem.margins]
    return [min((_value(whole, x), x) for x in points) for whole in wholes]


def hard_points(problem: Problem, most: int = 4) -> list[Fraction]:
    """The points of the interval where the claim is closest to breaking, worst first."""
    return [x for _, x in sorted(_smallest(problem))][:most]


def _value(poly: Poly, x: Fraction) -> Fraction:
    total = Fraction(0)
    for c in reversed(poly):
        total = total * x + c
    return total


def _series(function: str, scale: Fraction, terms: int) -> Poly:
    """The first ``terms`` terms of the series of ``function(scale * x)``."""
    signs = _SIGNS[function]
    return tuple(signs[k % 4] * scale**k / math.factorial(k) for k in range(terms))


def _with_series(margin: tuple[Poly, Calls], terms: int) -> Poly:
    poly, calls = margin
    for (function, scale), factor in calls.items():
        poly = _add(poly, _series(function, scale, terms), factor)
    return poly


def _rest(problem: Problem, scale: Fraction, terms: int) -> Fraction:
    """A short number above the rest of a series after ``terms`` terms, and never equal to it."""
    rest = 2 * problem.reach(scale) ** terms / math.factorial(terms)
    # three digits in base two, rounded up, so that the proof stays short
    shift = 0
    while rest * 2**shift < 8:
        shift += 1
    return Fraction(math.floor(rest * 2**shift) + 1, 2**shift)


def _rests(problem: Problem, margin: tuple[Poly, Calls], terms: int) -> Fraction:
    """What the rests of the series can take away from a margin."""
    return sum(
        (abs(factor) * _rest(problem, scale, terms) for (_, scale), factor in margin[1].items()),
        Fraction(0),
    )


# }}}


# {{{ the search


def _on_cells(problem: Problem, margin: tuple[Poly, Calls], terms: int) -> list[int]:
    """The polynomial below a margin, in ``t`` from 0 to :data:`CELLS`, on whole numbers."""
    below = _with_series(margin, terms)
    below = _add(below, (_rests(problem, margin, terms),), Fraction(-1))
    step = (problem.high - problem.low) / CELLS
    moved: Poly = (Fraction(0),)
    for c in reversed(below):
        # moved * (low + step * t) + c
        moved = _add(
            _add(tuple(m * problem.low for m in moved), (c,)),
            (Fraction(0), *(m * step for m in moved)),
        )
    while len(moved) > 1 and not moved[-1]:
        moved = moved[:-1]
    scale = math.lcm(*(c.denominator for c in moved))
    whole = [int(c * scale) for c in moved]
    common = math.gcd(*whole) or 1
    return [c // common for c in whole]


def _pieces_terms(whole: list[int], start: int, end: int) -> list[int]:
    """``width**d * q(t)`` as ``sum(c[i] * (t - start)**i * (end - t)**(d - i))``."""
    degree = len(whole) - 1
    width = end - start
    # q(start + u), then u = width * s, then s**k = s**k * (s + (1 - s))**(d - k)
    shifted = list(whole)
    for low in range(degree):
        for k in range(degree - 1, low - 1, -1):
            shifted[k] += start * shifted[k + 1]
    return [
        sum(
            shifted[k] * width**k * math.comb(degree - k, i - k)
            for k in range(i + 1)
        )
        for i in range(degree + 1)
    ]


def _cut(whole: list[int]) -> list[int] | None:
    """The fewest cuts on the grid with nonnegative terms on every piece, or ``None``.

    A piece inside a good piece is good, so the longest good piece from each start,
    found by halving, gives the fewest.
    """
    cuts = [0]
    while cuts[-1] < CELLS:
        start = cuts[-1]
        good, bad = start, CELLS + 1
        length = CELLS - start
        while bad - good > 1:
            end = min(start + length, bad - 1) if length else (good + bad) // 2
            if min(_pieces_terms(whole, start, end)) >= 0:
                good = end
            else:
                bad = end
            length = 0
        if good == start or len(cuts) > MOST_PIECES:
            return None
        cuts.append(good)
    return cuts


def _reason(problem: Problem, terms: int, cuts: list[list[int]]) -> dict[str, Any]:
    """The exact numbers of a reason, from the terms of the series and the cuts alone."""
    margins = []
    for margin, places in zip(problem.margins, cuts, strict=True):
        whole = _on_cells(problem, margin, terms)
        pieces = [
            [start, end, _pieces_terms(whole, start, end)]
            for start, end in zip(places, places[1:], strict=False)
        ]
        margins.append({"polynomial": whole, "pieces": pieces})
    return {"terms": terms, "cells": CELLS, "margins": margins}


def _strict_enough(problem: Problem) -> bool:
    """Whether a margin that must be above 0 has a function in it.

    The number taken for the rest of a series is above the rest, so what is shown to be at
    least 0 with that number is above 0. A polynomial alone gets no such room.
    """
    return all(
        _rests(problem, margin, problem.fewest_terms()) > 0
        for margin, strict in zip(problem.margins, problem.strict, strict=True)
        if strict
    )


def search(problem: Problem) -> dict[str, Any] | None:
    """A reason the margins are never negative, the cheapest found, or ``None``."""
    if not _strict_enough(problem):
        return None
    slack = [value for value, _ in _smallest(problem)]
    if min(slack) < 0:
        return None
    degree = max(len(poly) for poly, _ in problem.margins)
    best: tuple[int, dict[str, Any]] | None = None
    tried = 0
    for terms in range(max(problem.fewest_terms(), degree - 1), _TERMS + 1):
        lost = [_rests(problem, margin, terms) for margin in problem.margins]
        if any(rest and rest >= room for rest, room in zip(lost, slack, strict=True)):
            # a margin that touches zero has no room for the rest, however long the series
            if min(slack) == 0:
                return None
            continue
        tried += 1
        cuts = []
        for margin in problem.margins:
            found = _cut(_on_cells(problem, margin, terms))
            if found is None:
                break
            cuts.append(found)
        else:
            cost = sum(len(places) - 1 for places in cuts) * terms**2
            if best is not None and cost >= best[0]:
                break
            best = cost, _reason(problem, terms, cuts)
        if tried == _TRIES:
            break
    return None if best is None else best[1]


# }}}


# {{{ checking it without Lean


def accepts(problem: Problem, reason: dict[str, Any]) -> bool:
    """Whether the numbers of ``reason`` do show that no margin is negative.

    Nothing of the search is trusted: the polynomial below each margin is made again, the
    pieces have to cover the interval, the numbers on each have to be nonnegative, and the
    sum they stand for has to be that polynomial.
    """
    terms = reason["terms"]
    if not _strict_enough(problem):
        return False
    if terms < problem.fewest_terms() or reason["cells"] != CELLS:
        return False
    if len(reason["margins"]) != len(problem.margins):
        return False
    for margin, given in zip(problem.margins, reason["margins"], strict=True):
        whole, at = _on_cells(problem, margin, terms), 0
        degree = len(whole) - 1
        if given["polynomial"] != whole:
            return False
        for start, end, numbers in given["pieces"]:
            if start != at or end <= start or len(numbers) != degree + 1 or min(numbers) < 0:
                return False
            # two polynomials of this degree that agree at degree + 1 points are the same
            for t in range(degree + 1):
                there = sum(
                    c * (t - start) ** i * (end - t) ** (degree - i)
                    for i, c in enumerate(numbers)
                )
                if there != (end - start) ** degree * sum(c * t**k for k, c in enumerate(whole)):
                    return False
            at = end
        if at != CELLS:
            return False
    return True


def decided(problem: Problem) -> dict[str, Any] | None:
    """A reason the margins are never negative, found and then checked, or ``None``."""
    reason = search(problem)
    return reason if reason is not None and accepts(problem, reason) else None


# }}}


# {{{ writing it for Lean


def _lean_number(value: Fraction) -> str:
    text = str(abs(value.numerator))
    if value.denominator != 1:
        text = f"{text} / {value.denominator}"
    return f"(-({text}) : ℝ)" if value < 0 else f"({text} : ℝ)"


def _lean_polynomial(coefficients: Any, variable: str) -> str:
    return " + ".join(
        f"({c}) * {variable} ^ {k}" for k, c in enumerate(coefficients) if c or k == 0
    )


def _margin_lines(name: str, margin: dict[str, Any], cells: int) -> list[str]:
    """Lean: the polynomial below one margin is not negative, piece by piece."""
    whole, pieces = margin["polynomial"], margin["pieces"]
    degree = len(whole) - 1
    letters = [f"c{i}" for i in range(degree + 1)]
    general = " + ".join(f"{c} * u ^ {i} * v ^ {degree - i}" for i, c in enumerate(letters))
    lines = [
        f"have {name} : ∀ t : ℝ, 0 ≤ t → t ≤ {cells} → 0 ≤ {_lean_polynomial(whole, 't')} := by",
        # nonnegative terms have a nonnegative sum: said once, for whole numbers c0, c1, ...
        f"  have lk_sum : ∀ ({' '.join(letters)} : ℕ) (u v : ℝ), 0 ≤ u → 0 ≤ v → "
        f"0 ≤ {general} := by",
        "    intros",
        "    positivity",
        "  intro t lk_from lk_to",
    ]
    for number, (start, end, numbers) in enumerate(pieces):
        last = number == len(pieces) - 1
        indent, more = ("  ", "  ") if last else ("  · ", "    ")
        if not last:
            lines.append(f"  rcases le_total t {end} with lk_to | lk_from")
        given = " ".join(str(c) if c >= 0 else f"({c})" for c in numbers)
        lines += [
            f"{indent}have lk_piece := lk_sum {given} (t - {start}) ({end} - t) "
            "(sub_nonneg.mpr lk_from) (sub_nonneg.mpr lk_to)",
            f"{more}push_cast at lk_piece",
            f"{more}linear_combination (1 / {(end - start) ** degree}) * lk_piece",
        ]
    return lines


def _powers_of_i(terms: int) -> list[str]:
    """Lean: ``I**m`` for each power of a series, as ``lk_i0``, ``lk_i1`` and so on."""
    turns = ("1", "Complex.I", "-1", "-Complex.I")
    lines = []
    for m in range(terms):
        around = (
            f"rw [show {m} = 4 * {m // 4} + {m % 4} from rfl, pow_add, pow_mul, "
            "Complex.I_pow_four]; "
            if m >= 4
            else ""
        )
        lines.append(
            f"have lk_i{m} : Complex.I ^ {m} = {turns[m % 4]} := by {around}simp [pow_succ]"
        )
    return lines


def _call_lines(
    problem: Problem, call: tuple[str, Fraction], index: int, terms: int, argument: str
) -> list[str]:
    """Lean: ``lk_call_index`` says how far a function is from the start of its series."""
    function, scale = call
    x = problem.variable
    reach = _lean_number(problem.reach(scale))
    line = x if scale == 1 else f"{_lean_number(scale)} * {x}"
    y = f"lk_y{index}"
    cosine, sine, whole = (
        " + ".join(
            f"({signs[k % 4]} / {math.factorial(k)}) * {y} ^ {k}"
            for k in range(terms)
            if signs[k % 4]
        )
        or "0"
        for signs in (_SIGNS["cos"], _SIGNS["sin"], _SIGNS["exp"])
    )
    series = {"cos": cosine, "sin": sine, "exp": whole}[function]
    angle = f"({y} : ℂ)" if function == "exp" else f"(({y} : ℂ) * Complex.I)"
    sums = "Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial"
    lines = [
        f"obtain ⟨{y}, lk_is{index}⟩ : ∃ y : ℝ, y = {line} := ⟨_, rfl⟩",
        f"have lk_reach{index} : |{y}| ≤ {reach} := abs_le.mpr "
        f"⟨by linarith only [lk_low, lk_high, lk_is{index}], "
        f"by linarith only [lk_low, lk_high, lk_is{index}]⟩",
        f"have lk_call_{index} : |Real.{function} ({argument}) - ({series})| "
        f"< {_lean_number(_rest(problem, scale, terms))} := by",
        f"  rw [show ({argument} : ℝ) = {y} by rw [lk_is{index}]; try ring]",
        f"  have lk_size : ‖{angle}‖ ≤ {reach} := by simpa using lk_reach{index}",
        f"  have lk_rest := Complex.exp_bound' (x := {angle}) (n := {terms}) (by",
        "    rw [div_le_iff₀ (by positivity)]",
        "    push_cast",
        "    linarith only [lk_size])",
        f"  have lk_number : ‖{angle}‖ ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 "
        f"< {_lean_number(_rest(problem, scale, terms))} := by",
        f"    calc _ ≤ {reach} ^ {terms} / (({terms} : ℕ).factorial : ℝ) * 2 := by gcongr",
        "      _ < _ := by norm_num [Nat.factorial]",
        "  refine lt_of_le_of_lt ?_ (lk_rest.trans_lt lk_number)",
    ]
    if function == "exp":
        return [
            *lines,
            f"  rw [show Complex.exp {angle} - ∑ m ∈ Finset.range {terms}, "
            f"{angle} ^ m / (m.factorial : ℂ) = ((Real.exp {y} - ({whole}) : ℝ) : ℂ) by",
            f"    simp only [{sums}]",
            "    push_cast",
            "    ring]",
            "  rw [Complex.norm_real, Real.norm_eq_abs]",
        ]
    part = "re" if function == "cos" else "im"
    return [
        *lines,
        *("  " + line for line in _powers_of_i(terms)),
        f"  have lk_two : Complex.exp {angle} - ∑ m ∈ Finset.range {terms}, "
        f"{angle} ^ m / (m.factorial : ℂ) = ((Real.cos {y} - ({cosine}) : ℝ) : ℂ) + "
        f"((Real.sin {y} - ({sine}) : ℝ) : ℂ) * Complex.I := by",
        "    rw [Complex.exp_mul_I, ← Complex.ofReal_cos, ← Complex.ofReal_sin]",
        f"    simp only [{sums}, mul_pow, "
        + ", ".join(f"lk_i{m}" for m in range(terms))
        + "]",
        "    push_cast",
        "    ring",
        f"  have lk_part : ∀ a b : ℝ, ((a : ℂ) + (b : ℂ) * Complex.I).{part} = "
        f"{'a' if function == 'cos' else 'b'} := by intro a b; simp",
        "  rw [lk_two]",
        f"  refine le_trans (le_of_eq ?_) (Complex.abs_{part}_le_norm _)",
        "  rw [lk_part]",
    ]


def script(
    problem: Problem, reason: dict[str, Any], arguments: dict[tuple[str, Fraction], str]
) -> str:
    """The Lean tactic script that checks every number of ``reason``.

    ``arguments`` says how Lean's statement writes the argument of each function.
    """
    terms = int(reason["terms"])
    cells = int(reason["cells"])
    low, high = _lean_number(problem.low), _lean_number(problem.high)
    x = problem.variable
    lines: list[str] = []
    for index, margin in enumerate(reason["margins"]):
        lines += _margin_lines(f"lk_margin_{index}", margin, cells)
    lines += [
        "try simp only [abs_le, abs_lt] at *",
        "try casesm* _ ∧ _",
        f"have lk_low : {low} ≤ {x} := by linarith",
        f"have lk_high : {x} ≤ {high} := by linarith",
    ]
    near = []
    for index, call in enumerate(problem.calls):
        lines += _call_lines(problem, call, index, terms, arguments[call])
        lines += [
            f"obtain ⟨lk_from{index}, lk_to{index}⟩ := abs_lt.mp lk_call_{index}",
            f"rw [lk_is{index}] at lk_from{index} lk_to{index}",
        ]
        near += [f"lk_from{index}", f"lk_to{index}"]
    step = _lean_number(cells / (problem.high - problem.low))
    place = f"(({x} - {low}) * {step})"
    here = []
    for index in range(len(reason["margins"])):
        here.append(f"lk_here_{index}")
        lines.append(
            f"have lk_here_{index} := lk_margin_{index} {place} "
            "(by linarith only [lk_low]) (by linarith only [lk_high])"
        )
    lines += [
        "(repeat' apply And.intro) <;> "
        f"linarith only [{', '.join([*near, *here])}]"
    ]
    return "\n".join(lines)


def _arguments(statement: Any, name: str) -> dict[tuple[str, Fraction], str]:
    """How Lean writes the argument of each function in the goal of ``statement``."""
    from lanky.lean import render_term
    from lanky.semantics import _children

    found, left = {}, [statement.goal_term]
    while left:
        node = left.pop()
        called = _call(node)
        if called is None:
            left += _children(node)
            continue
        ((call, _),) = _split(node, name)[1].items()
        found[call] = render_term(called[1], statement.types, True, statement.shadowed)
    return found


def script_for(statement: Any) -> Script | None:
    """The Lean script for a statement of this form, or ``None`` when none was found."""
    if statement.shadowed or len(statement.binders) != 1:
        return None
    ((name, sort),) = statement.binders
    if sort != "ℝ":
        return None
    problem = read(name, statement.hypothesis_terms, statement.goal_term)
    if problem is None:
        return None
    reason = search(problem)
    if reason is None:
        return None
    pieces = sum(len(margin["pieces"]) for margin in reason["margins"])
    names = " and ".join(sorted({function for function, _ in problem.calls}))
    how = f"by the series of {names} and a bound on its rest"
    if pieces > len(problem.margins):
        how += f", on {pieces} pieces of the interval"
    return Script(script(problem, reason, _arguments(statement, name)), how)


# }}}
