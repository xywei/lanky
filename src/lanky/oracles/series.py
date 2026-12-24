"""Decide how close a polynomial is to ``exp``, ``cos`` or ``sin`` on an interval, without Lean.

What it takes: inequalities, and ``and`` over inequalities, about one real variable that the
conditions keep between two numbers, made of polynomials and of ``exp``, ``cos`` and ``sin``
of a multiple of that variable. Everything else is left to the other oracles.

The bound on the rest of a series is a theorem, and what is left is arithmetic on whole
numbers (see :mod:`lanky.series_bounds`, which says what the checker trusts). A decimal in
the claim is the number the float holds, exactly. The claim is about real numbers: how a
program rounds while it evaluates the polynomial is not part of it.
"""

from __future__ import annotations

from typing import Any

from lanky.ledger import Fact, Status
from lanky.prelude import Refined, Sort
from lanky.series_bounds import Problem, decided, read
from lanky.terms import Forall, conjuncts

__all__ = ["SeriesOracle"]


def _problem(term: Any) -> Problem | None:
    if not isinstance(term, Forall) or len(term.binders) != 1:
        return None
    ((variable, sort),) = term.binders
    hypotheses = list(conjuncts(term.guard))
    while isinstance(sort, Refined):
        hypotheses += [part for prop in sort.props for part in conjuncts(prop)]
        sort = sort.base
    if not isinstance(sort, Sort) or sort.name != "Real":
        return None
    return read(variable.name, hypotheses, term.body)


class SeriesOracle:
    """Takes a bound on ``exp``, ``cos`` or ``sin`` as decided when its reason checks."""

    name = "series"

    def trust_class(self) -> str:
        """Every answer is right: a theorem on the rest of the series, and exact arithmetic."""
        return "decision-procedure"

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` is a bound this oracle reads."""
        return _problem(fact.term) is not None

    def establish(self, fact: Fact, /) -> Fact | None:
        """``DECIDED``, or why it is not. A false bound is left to the tester to refute."""
        problem = _problem(fact.term)
        if problem is None:
            return None
        reason = decided(problem)
        if reason is None:
            why = "no proof found: the bound may be false, or reached exactly"
            return fact.with_status(fact.status, declined=f"{self.name}: {why}")
        pieces = sum(len(margin["pieces"]) for margin in reason["margins"])
        return fact.with_status(
            Status.DECIDED, self.name, series_terms=reason["terms"], series_pieces=pieces
        )
