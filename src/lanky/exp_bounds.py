"""How close is a polynomial to ``exp`` on an interval: find where it is worst, and prove it.

A claim such as ``abs(exp(x) - p(x)) <= 0.0004`` for ``0 <= x <= 1/8`` says that one or
two margins, each a polynomial plus a multiple of ``exp(x)``, are never negative.
:func:`read` finds the margins in a statement, :func:`hard_points` the points where they
are smallest, and :func:`search` a reason they are never negative: ``exp`` is replaced by
its series with a bound on the rest, and the interval is cut into pieces on which the
polynomial left over is a sum of nonnegative terms. :func:`script` writes that reason out
for Lean, which checks each number again and takes nothing from the search on trust.

What :func:`search` returns is plain data, so another program can do the search and hand
over a file (see :func:`complete`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky.outline import Script
from lanky.terms import Abs, Elementary, Forall, conjuncts

__all__ = [
    "Problem",
    "complete",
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

#: The highest degree of a polynomial, and the most terms of the series past it.
_DEGREE = 24
_TERMS_PAST = 6

Poly = tuple[Fraction, ...]


@dataclass(frozen=True)
class Problem:
    """``poly(x) + factor * exp(x)`` is at least zero on ``[low, high]``, for each margin."""

    variable: str
    low: Fraction
    high: Fraction
    margins: tuple[tuple[Poly, Fraction], ...]


# {{{ reading a statement


class _Outside(Exception):
    """The term is not a polynomial plus a multiple of ``exp(x)``."""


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


def _split(term: Any, name: str) -> tuple[Poly, Fraction]:
    """``term`` as a polynomial in ``name`` and the factor of ``exp(name)`` beside it."""
    number = _number(term)
    if number is not None:
        return (number,), Fraction(0)
    if isinstance(term, prim.Variable):
        if term.name != name:
            raise _Outside
        return (Fraction(0), Fraction(1)), Fraction(0)
    if isinstance(term, Elementary):
        if term.function != "exp" or not (
            isinstance(term.argument, prim.Variable) and term.argument.name == name
        ):
            raise _Outside
        return (Fraction(0),), Fraction(1)
    if isinstance(term, prim.Sum):
        poly, factor = (Fraction(0),), Fraction(0)
        for child in term.children:
            more, extra = _split(child, name)
            poly, factor = _add(poly, more), factor + extra
        return poly, factor
    if isinstance(term, prim.Product):
        poly, factor = (Fraction(1),), Fraction(0)
        for child in term.children:
            more, extra = _split(child, name)
            if (factor and len(more) > 1) or (extra and len(poly) > 1) or (factor and extra):
                raise _Outside
            poly, factor = _multiply(poly, more), factor * more[0] + extra * poly[0]
        return poly, factor
    if isinstance(term, prim.Quotient):
        poly, factor = _split(term.numerator, name)
        below, extra = _split(term.denominator, name)
        if extra or len(below) > 1 or not below[0]:
            raise _Outside
        return tuple(c / below[0] for c in poly), factor / below[0]
    if isinstance(term, prim.Power):
        base, extra = _split(term.base, name)
        power = _number(term.exponent)
        if extra or power is None or power.denominator != 1 or not 0 <= power <= _DEGREE:
            raise _Outside
        poly: Poly = (Fraction(1),)
        for _ in range(int(power)):
            poly = _multiply(poly, base)
        return poly, Fraction(0)
    raise _Outside


def _differences(term: Any) -> list[tuple[Any, Any]]:
    """The pairs ``(small, large)`` a comparison states, an absolute value taken apart."""
    if not isinstance(term, prim.Comparison) or term.operator not in ("<=", "<", ">=", ">"):
        raise _Outside
    small, large = term.left, term.right
    if term.operator in (">=", ">"):
        small, large = large, small
    if isinstance(small, Abs):
        return [(small.operand, large), (prim.Product((-1, small.operand)), large)]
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
            for (small, exp_small), (large, exp_large) in forms:
                line = _add(large, small, Fraction(-1))
                if exp_small or exp_large or len(line) != 2 or not line[1]:
                    continue
                (low if line[1] > 0 else high).append(-line[0] / line[1])
    if not low or not high or max(low) >= min(high):
        return None
    return max(low), min(high)


def read(name: str, hypotheses: Any, goal: Any) -> Problem | None:
    """The margins of a statement about ``exp`` of one real variable, or ``None``.

    The interval has to lie in ``[-1, 1]``, where the bound on the series holds.
    """
    if isinstance(goal, Forall):
        return None
    try:
        margins = []
        for part in conjuncts(goal):
            for small, large in _differences(part):
                (less, minus), (more, plus) = _split(small, name), _split(large, name)
                margins.append((_add(more, less, Fraction(-1)), plus - minus))
    except _Outside:
        return None
    if not any(factor for _, factor in margins):
        return None
    ends = interval(name, hypotheses)
    if ends is None or ends[0] < -1 or ends[1] > 1:
        return None
    return Problem(name, *ends, tuple(margins))


# }}}


# {{{ where a margin is smallest


def hard_points(problem: Problem, most: int = 4) -> list[Fraction]:
    """The points of the interval where the claim is closest to breaking, worst first."""
    width = problem.high - problem.low
    cells = 512
    points = [problem.low + width * k / cells for k in range(cells + 1)]
    found: list[tuple[Fraction, Fraction]] = []
    for poly, factor in problem.margins:
        # The series past any float: the points only have to be well chosen, not proved.
        whole = _add(poly, _series(len(poly) + 14), factor)
        found.append(min((_value(whole, x), x) for x in points))
    return [x for _, x in sorted(found)][:most]


def _value(poly: Poly, x: Fraction) -> Fraction:
    total = Fraction(0)
    for c in reversed(poly):
        total = total * x + c
    return total


def _series(terms: int) -> Poly:
    return tuple(Fraction(1, math.factorial(k)) for k in range(terms))


def _rest(problem: Problem, terms: int) -> Fraction:
    """A short number above the rest of the series of ``exp`` after ``terms`` terms."""
    reach = max(abs(problem.low), abs(problem.high))
    rest = reach**terms * Fraction(terms + 1, math.factorial(terms) * terms)
    # three digits in base two, rounded up, so that the proof stays short
    shift = 0
    while rest * 2**shift < 8:
        shift += 1
    return Fraction(math.floor(rest * 2**shift) + 1, 2**shift)


# }}}


# {{{ the search


def _on_cells(problem: Problem, margin: tuple[Poly, Fraction], terms: int) -> list[int]:
    """The polynomial below a margin, in ``t`` from 0 to :data:`CELLS`, on whole numbers."""
    poly, factor = margin
    below = _add(poly, _series(terms), factor)
    below = _add(below, (abs(factor) * _rest(problem, terms),), Fraction(-1))
    step = (problem.high - problem.low) / CELLS
    moved: Poly = (Fraction(0),)
    for c in reversed(below):
        moved = _add(_multiply(moved, (problem.low, step)), (c,))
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


def complete(problem: Problem, terms: int, cuts: list[list[int]]) -> dict[str, Any]:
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


def search(problem: Problem) -> dict[str, Any] | None:
    """A reason the margins are never negative, the cheapest found, or ``None``."""
    degree = max(len(poly) for poly, _ in problem.margins)
    best: tuple[int, dict[str, Any]] | None = None
    for terms in range(max(2, degree - 1), degree + _TERMS_PAST):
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
            best = cost, complete(problem, terms, cuts)
    return None if best is None else best[1]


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


def script(problem: Problem, reason: dict[str, Any], variable: str) -> str:
    """The Lean tactic script that checks every number of ``reason``."""
    terms = int(reason["terms"])
    cells = int(reason["cells"])
    low, high = _lean_number(problem.low), _lean_number(problem.high)
    reach = _lean_number(max(abs(problem.low), abs(problem.high)))
    rest = _lean_number(_rest(problem, terms))
    x = variable
    series = " + ".join(f"{x} ^ {k} / {math.factorial(k)}" for k in range(terms))
    factor = f"((({terms} : ℕ).succ : ℝ) / ((({terms} : ℕ).factorial : ℝ) * (({terms} : ℕ) : ℝ)))"
    lines: list[str] = []
    for index, margin in enumerate(reason["margins"]):
        lines += _margin_lines(f"lk_margin_{index}", margin, cells)
    lines += [
        "try simp only [abs_le, abs_lt] at *",
        "try casesm* _ ∧ _",
        f"have lk_low : {low} ≤ {x} := by linarith",
        f"have lk_high : {x} ≤ {high} := by linarith",
        f"have lk_reach : |{x}| ≤ {reach} := "
        "abs_le.mpr ⟨by linarith only [lk_low], by linarith only [lk_high]⟩",
        f"have lk_exp : |Real.exp {x} - ({series})| < {rest} := by",
        f"  have lk_bound := Real.exp_bound (lk_reach.trans (by norm_num)) (n := {terms}) "
        "(by norm_num)",
        f"  have lk_series : ∑ m ∈ Finset.range {terms}, {x} ^ m / (m.factorial : ℝ) = {series} "
        ":= by",
        "    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial]",
        "    push_cast",
        "    ring",
        "  rw [lk_series] at lk_bound",
        f"  have lk_power : |{x}| ^ {terms} ≤ {reach} ^ {terms} := "
        f"pow_le_pow_left₀ (abs_nonneg _) lk_reach {terms}",
        "  refine (lk_bound.trans (mul_le_mul_of_nonneg_right lk_power "
        f"(by positivity : (0 : ℝ) ≤ {factor}))).trans_lt ?_",
        "  norm_num [Nat.factorial]",
        "obtain ⟨lk_exp_low, lk_exp_high⟩ := abs_lt.mp lk_exp",
    ]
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
        f"linarith only [lk_exp_low, lk_exp_high, {', '.join(here)}]"
    ]
    return "\n".join(lines)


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
    how = "by the series of exp and a bound on its rest"
    if pieces > len(problem.margins):
        how += f", on {pieces} pieces of the interval"
    return Script(script(problem, reason, name), how)


# }}}
