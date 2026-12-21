"""Exchanging finite sums: Python distributes sums and finds the permutation, Lean checks it.

:func:`spread` models ``simp only [Finset.mul_sum, Finset.sum_mul, Finset.sum_div]`` into a
:class:`Spread` of outermost-first binders and a sum-free body. :func:`orders` searches for a
permutation matching the right side (via factors or SymPy) for
:func:`lanky.oracles.lean.sum_scripts`.
"""

from __future__ import annotations

import itertools
import numbers
import time
from dataclasses import dataclass
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine_or_empty as _application
from lanky._term_ops import fresh_name
from lanky.induction import substitute, substitute_domain
from lanky.prelude import FinType
from lanky.terms import (
    Abs,
    Elementary,
    Exists,
    Extremum,
    Forall,
    Product,
    Quotient,
    Sum,
    Var,
    init_args,
)

__all__ = ["DISTRIBUTE", "MAX_SUMS", "Spread", "mentioned", "orders", "spread"]

#: The lemmas Lean's ``simp only`` distributes with, which :func:`spread` models.
DISTRIBUTE = ("Finset.mul_sum", "Finset.sum_mul", "Finset.sum_div")

#: The most sums one side may have: every order of them is a candidate, so
#: this bounds the search at ``MAX_SUMS!`` orders.
MAX_SUMS = 6

#: How many orders :func:`orders` proposes when it cannot tell which is right.
_UNVERIFIED = 2


@dataclass(frozen=True, eq=False)
class Spread:
    """One side of an equation with products distributed into outermost-first ``Fin`` sums."""

    binders: tuple[tuple[Var, Any], ...]
    body: Any


def spread(expr: Any, taken: set[str]) -> Spread | None:
    """Distribute products into ``Fin`` sums with fresh binder names, or ``None`` if unsupported."""
    found = _spread(expr, taken)
    if found is None:
        return None
    names = {var.name for var, _ in found.binders}
    for _, domain in found.binders:
        if _mentions(domain.bound, names):
            # a triangle: the inner sum's extent depends on the outer binder
            return None
    return found


def _spread(expr: Any, taken: set[str]) -> Spread | None:
    if isinstance(expr, Sum):
        if expr.guard is not None:
            return None
        binders: list[tuple[Var, Any]] = []
        renaming: dict[str, Any] = {}
        for var, domain in expr.binders:
            if not isinstance(domain, FinType):
                return None
            fresh = Var(_fresh(var.name, taken))
            binders.append((fresh, substitute_domain(domain, renaming)))
            renaming[var.name] = fresh
        inner = _spread(substitute(expr.body, renaming), taken)
        if inner is None:
            return None
        return Spread((*binders, *inner.binders), inner.body)
    if isinstance(expr, prim.Product):
        parts = [_spread(child, taken) for child in expr.children]
        if any(part is None for part in parts):
            return None
        total = parts[0]
        assert total is not None
        for part in parts[1:]:
            assert part is not None
            # Finset.mul_sum takes the right factor's sums out first
            total = Spread((*part.binders, *total.binders), Product((total.body, part.body)))
        return total
    if isinstance(expr, prim.Quotient):
        if _has_sum(expr.denominator):
            return None
        numerator = _spread(expr.numerator, taken)
        if numerator is None:
            return None
        return Spread(numerator.binders, Quotient(numerator.body, expr.denominator))
    if _has_sum(expr):
        return None
    return Spread((), expr)


def _fresh(stem: str, taken: set[str]) -> str:
    """``stem_1``, ``stem_2``, ...: the first such name not in ``taken``, which gets it."""
    return fresh_name(stem, taken, always_suffix=True)


def _has_sum(expr: Any) -> bool:
    """Whether a sum appears anywhere in ``expr``."""
    if isinstance(expr, Sum):
        return True
    if isinstance(expr, Forall | Exists):
        return any(_has_sum(part) for part in (expr.body, expr.guard) if part is not None)
    if isinstance(expr, tuple):
        return any(_has_sum(item) for item in expr)
    if isinstance(expr, prim.ExpressionNode):
        return any(_has_sum(child) for child in init_args(expr))
    return False


def _mentions(expr: Any, names: set[str]) -> bool:
    """Whether ``expr`` mentions a variable among ``names``."""
    if isinstance(expr, prim.Variable):
        return expr.name in names
    if isinstance(expr, tuple):
        return any(_mentions(item, names) for item in expr)
    if isinstance(expr, prim.ExpressionNode):
        return any(_mentions(child, names) for child in init_args(expr))
    return False


def orders(
    left: Spread, right: Spread, until: float | None = None, *, products_only: bool = False
) -> list[tuple[int, ...]]:
    """Find permutations of ``left.binders`` aligning ``left`` with ``right`` up to ring."""
    # An expanded identity coefficient only rearranges product factors.
    right_factors = sorted(_factors(right.body)) if products_only else None
    size = len(left.binders)
    if size != len(right.binders) or size == 0 or size > MAX_SUMS:
        return []
    unverified: list[tuple[int, ...]] = []
    for order in itertools.permutations(range(size)):
        if until is not None and time.monotonic() > until:
            break
        if not all(
            left.binders[order[place]][1] == right.binders[place][1] for place in range(size)
        ):
            continue
        renaming = {
            left.binders[order[place]][0].name: right.binders[place][0]
            for place in range(size)
        }
        renamed = substitute(left.body, renaming)
        verdict = (
            sorted(_factors(renamed)) == right_factors
            if products_only else _same(renamed, right.body)
        )
        if verdict is True:
            return [order]
        if verdict is None and len(unverified) < _UNVERIFIED:
            unverified.append(order)
    return unverified


def _same(left: Any, right: Any) -> bool | None:
    """Whether two summands are equal up to ``ring``; ``None`` where that cannot be told."""
    if sorted(_factors(left)) == sorted(_factors(right)):
        return True
    try:
        import sympy
    except ImportError:
        return None
    functions: dict[str, Any] = {}
    try:
        difference = _to_sympy(sympy, left, functions) - _to_sympy(sympy, right, functions)
    except _Unreadable:
        return None
    if sympy.expand(difference) == 0:
        return True
    # a normal form for rational functions, and cheap: simplify, tried for
    # each of up to MAX_SUMS! orders of a claim that is false, was not
    try:
        return bool(sympy.cancel(difference) == 0)
    except (TypeError, ValueError, NotImplementedError):  # pragma: no cover - sympy's own limits
        return None


def _factors(expr: Any) -> list[str]:
    """The factors of a product, each as its text, with the numbers multiplied out first."""
    from lanky.terms import render

    coefficient: Any = 1
    found: list[str] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Product):
            stack.extend(node.children)
        elif isinstance(node, numbers.Number) and not isinstance(node, bool):
            coefficient *= node
        else:
            found.append(render(node))
    return [str(coefficient), *found]


class _Unreadable(Exception):
    """A summand :func:`_to_sympy` cannot read."""


def _to_sympy(sympy: Any, expr: Any, functions: dict[str, Any]) -> Any:
    """A summand as a sympy expression: a family's application is an undefined function's."""
    from lanky.cas import _ELEMENTARY_NAMES, Untranslatable
    from lanky.cas import _number as cas_number

    if isinstance(expr, bool):
        raise _Unreadable("a truth value")
    if isinstance(expr, prim.Variable):
        return sympy.Symbol(expr.name)
    if isinstance(expr, numbers.Number):
        try:
            return cas_number(expr, sympy)
        except Untranslatable as exc:
            raise _Unreadable(str(exc)) from exc
    if isinstance(expr, prim.Call | prim.Subscript):
        head, arguments = _application(expr)
        if head is None:
            raise _Unreadable("an application of something that is not a family")
        function = functions.setdefault(head, sympy.Function(head))
        return function(*(_to_sympy(sympy, argument, functions) for argument in arguments))
    if isinstance(expr, prim.Sum):
        return sympy.Add(*(_to_sympy(sympy, child, functions) for child in expr.children))
    if isinstance(expr, prim.Product):
        return sympy.Mul(*(_to_sympy(sympy, child, functions) for child in expr.children))
    if isinstance(expr, prim.Quotient):
        return _to_sympy(sympy, expr.numerator, functions) / _to_sympy(
            sympy, expr.denominator, functions
        )
    if isinstance(expr, prim.Power):
        return sympy.Pow(
            _to_sympy(sympy, expr.base, functions), _to_sympy(sympy, expr.exponent, functions)
        )
    if isinstance(expr, Elementary):
        attr = _ELEMENTARY_NAMES.get(expr.function)
        if attr is None:
            raise _Unreadable(f"the function {expr.function}")
        return getattr(sympy, attr)(_to_sympy(sympy, expr.argument, functions))
    if isinstance(expr, Abs):
        return sympy.Abs(_to_sympy(sympy, expr.operand, functions))
    if isinstance(expr, Extremum):
        arguments = [_to_sympy(sympy, argument, functions) for argument in expr.arguments]
        return (sympy.Max if expr.function == "max" else sympy.Min)(*arguments)
    raise _Unreadable(type(expr).__name__)


def mentioned(expr: Any, found: set[str] | None = None) -> set[str]:
    """Every name ``expr`` mentions, free or bound, so that a fresh one is none of them."""
    found = set() if found is None else found
    if isinstance(expr, prim.Variable):
        found.add(expr.name)
    elif isinstance(expr, Forall | Exists | Sum):
        for var, domain in expr.binders:
            found.add(var.name)
            if isinstance(domain, FinType):
                mentioned(domain.bound, found)
        for part in (expr.body, expr.guard):
            if part is not None:
                mentioned(part, found)
    elif isinstance(expr, tuple):
        for item in expr:
            mentioned(item, found)
    elif isinstance(expr, prim.ExpressionNode):
        for child in init_args(expr):
            mentioned(child, found)
    return found
