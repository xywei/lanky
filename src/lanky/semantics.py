"""Detect semantic gaps where Lean's total operations differ from Python's partial ones."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import is_positive_literal as _is_positive_literal
from lanky.mathlib import project_directory
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import Exists, Forall, OpaqueCall, Sum, init_args

__all__ = [
    "DIVISION_BY_ZERO",
    "OUTSIDE_THE_DOMAIN",
    "TRUE_DIVISION_BY_ZERO",
    "divides_by_possible_zero",
    "leaves_the_domain",
    "notes",
    "sorts_of",
    "truly_divides_by_possible_zero",
]

#: The note recorded for a division whose divisor cannot be seen to be nonzero.
DIVISION_BY_ZERO = (
    "division or remainder by a divisor that is not a nonzero literal: Lean's "
    "integer division is total (Int.fdiv x 0 is 0 and Int.fmod x 0 is x) while "
    "Python raises ZeroDivisionError, so the sampled reading cannot answer where "
    "Lean can"
)


#: The note recorded for a true division whose divisor cannot be seen to be nonzero.
TRUE_DIVISION_BY_ZERO = (
    "true division by a divisor that is not a nonzero literal: division in a "
    "Mathlib field is total (x / 0 is 0) while Python raises ZeroDivisionError, "
    "so the sampled reading cannot answer where Lean can"
)

#: The note recorded for a logarithm or square root of an argument that may be
#: outside the domain Python gives it.
OUTSIDE_THE_DOMAIN = (
    "a logarithm or square root of an argument that is not a positive literal: "
    "Mathlib's Real.log and Real.sqrt are total (Real.log 0 is 0, Real.log (-x) "
    "is Real.log x, and the square root of a negative number is 0) while "
    "Python's math.log and math.sqrt raise, so the sampled reading cannot "
    "answer where Lean can"
)


def _children(expr: Any) -> tuple[Any, ...]:
    if isinstance(expr, Forall | Exists | Sum):
        parts: list[Any] = [expr.body]
        if expr.guard is not None:
            parts.append(expr.guard)
        for _var, domain in expr.binders:
            parts.append(domain)
        return tuple(parts)
    if isinstance(expr, Refined):
        return (expr.base, *expr.props)
    if isinstance(expr, FnType):
        return (expr.domain, expr.codomain)
    if isinstance(expr, FinType):
        return (expr.bound,)
    if isinstance(expr, prim.ExpressionNode):
        return init_args(expr)
    if isinstance(expr, tuple):
        return expr
    return ()


def _walk(expr: Any) -> Any:
    yield expr
    if isinstance(expr, OpaqueCall) and expr.symbol.lean_name is not None:
        # a function of the library is undefined where its body is
        yield from _walk(expr.symbol.unfold(*expr.arguments))
    for child in _children(expr):
        yield from _walk(child)


def sorts_of(term: Any) -> set[str]:
    """Return sort names quantified over by ``term`` (counting ``Fin`` as ``Nat``)."""
    found: set[str] = set()
    for node in _walk(term):
        for sort in _domain_sorts(node):
            found.add(sort)
    return found


def _domain_sorts(node: Any) -> tuple[str, ...]:
    if isinstance(node, Refined):
        return _domain_sorts(node.base)
    if isinstance(node, FinType):
        return ("Nat",)
    if isinstance(node, FnType):
        return _domain_sorts(node.domain) + _domain_sorts(node.codomain)
    if isinstance(node, Sort):
        return (node.name,)
    return ()


def _is_nonzero_literal(expr: Any) -> bool:
    if isinstance(expr, Fraction) and expr.denominator == 1:
        expr = int(expr)
    return isinstance(expr, int) and not isinstance(expr, bool) and expr != 0


def divides_by_possible_zero(term: Any) -> bool:
    """Whether ``term`` has ``//`` or ``%`` with a divisor not known to be a nonzero literal."""
    return any(
        isinstance(node, prim.FloorDiv | prim.Remainder)
        and not _is_nonzero_literal(node.denominator)
        for node in _walk(term)
    )


def truly_divides_by_possible_zero(term: Any) -> bool:
    """Whether ``term`` has ``/`` with a divisor not known to be a nonzero literal."""
    return any(
        isinstance(node, prim.Quotient)
        and not isinstance(node, prim.FloorDiv | prim.Remainder)
        and not _is_nonzero_literal(node.denominator)
        for node in _walk(term)
    )


def leaves_the_domain(term: Any) -> bool:
    """Whether ``term`` takes a real ``log`` or ``sqrt`` of an argument not seen positive."""
    from lanky.lean import elementary_arguments

    return any(
        node.function in ("log", "sqrt")
        and kind != "Complex"
        and not _is_positive_literal(node.argument)
        for node, kind in elementary_arguments(term)
    )


def notes(term: Any, mathlib: bool | None = None) -> tuple[str, ...]:
    """Return provenance notes for any Python/Lean totalization gaps in ``term``."""
    if term is None:
        return ()
    if mathlib is None:
        mathlib = project_directory() is not None
    try:
        sorts = sorts_of(term)
        found: list[str] = []
        if ("Nat" in sorts or "Int" in sorts) and divides_by_possible_zero(term):
            found.append(DIVISION_BY_ZERO)
        if mathlib and truly_divides_by_possible_zero(term):
            found.append(TRUE_DIVISION_BY_ZERO)
        if mathlib and leaves_the_domain(term):
            found.append(OUTSIDE_THE_DOMAIN)
    except Exception:  # noqa: BLE001 - a note is never worth failing a check over
        return ()
    return tuple(found)
