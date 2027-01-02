"""How much one claim may use of Lean: counts first, and seconds as the last resort.

Lean stops an attempt at its heartbeats, which it counts the same on every machine, and
a ladder ends after a number of attempts that used theirs up. What a clock stopped
before that is marked, for :data:`lanky.deadline.TIMED_OUT`.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

from lanky.backends.lean.session import heartbeats
from lanky.deadline import ran_late
from lanky.ledger import Fact

#: Seconds for a claim's whole ladder, and for a vacuity question: the last resort.
DEFAULT_BUDGET = 600.0
DEFAULT_VACUITY_BUDGET = 150.0
#: How many attempts of a ladder may use up their heartbeats before the rest is left out.
EXHAUSTED_ATTEMPTS = 16
EXHAUSTED_VACUITY_ATTEMPTS = 4
VACUITY_KINDS = frozenset({"hypotheses", "goal-guard"})


def seconds_for(oracle: Any, fact: Any) -> float | None:
    """The seconds ``oracle`` has for ``fact``, ``None`` for no limit."""
    heartbeats()  # a count that is no number is refused here, before Lean is asked
    vacuity = fact.kind in VACUITY_KINDS
    given = oracle.vacuity_budget if vacuity else oracle.budget
    if given is not None and not math.isfinite(given):
        keyword = "vacuity_budget" if vacuity else "budget"
        raise ValueError(
            f"the oracle's {keyword} is {given!r}, which is not a finite number of seconds"
        )
    if given is None:
        variable = "LANKY_LEAN_VACUITY_BUDGET" if vacuity else "LANKY_LEAN_BUDGET"
        text = os.environ.get(variable)
        if text is None:
            given = DEFAULT_VACUITY_BUDGET if vacuity else DEFAULT_BUDGET
        else:
            try:
                given = float(text)
            except ValueError:
                given = math.nan
            if not math.isfinite(given):
                raise ValueError(f"{variable} is {text!r}, which is not a finite number of seconds")
    return given if given > 0 else None


def limits_of(oracle: Any) -> dict[str, float | None]:
    """The limits ``oracle`` works under, by the names the cost report gives them."""
    return {
        "heartbeats_per_attempt": heartbeats(),
        "seconds_per_attempt": oracle.timeout,
        "seconds_per_claim": seconds_for(oracle, SimpleNamespace(kind="claim")),
        "seconds_per_vacuity_question": seconds_for(oracle, SimpleNamespace(kind="hypotheses")),
    }


def exhausted_limit(fact: Fact) -> int:
    """How many attempts at ``fact`` may use up their heartbeats."""
    return EXHAUSTED_VACUITY_ATTEMPTS if fact.kind in VACUITY_KINDS else EXHAUSTED_ATTEMPTS


def out_of_steps(tried: int, rungs: int, exhausted: int, last: str) -> dict[str, Any]:
    """What a ladder says that stopped at a count of steps, the same on every machine."""
    return {
        "lean_tried": tried,
        "lean_reason": (
            f"{exhausted} of the first {tried} attempts used up their {heartbeats()} heartbeats, "
            f"so the other {rungs - tried} were not made; the last: {last}"
        ),
    }


def search_cut(fact: Fact, budget: float | None) -> Fact:
    """``fact``, marked where the search for an induction's multipliers took all its seconds.

    The ladder may then lack a rung that a faster machine would have.
    """
    said = f"the search for the proof's steps took its {budget:g} s"
    return fact.with_status(fact.status, **ran_late(fact.provenance, "lean", said))


def with_outcome(fact: Fact, outcome: dict[str, Any] | None) -> Fact:
    """``fact`` with what a check that did not prove it left, beside the time marks it has."""
    fields = dict(outcome or {})
    late = [*(fact.provenance.get("timed_out") or ()), *(fields.pop("timed_out", None) or ())]
    if late:
        fields["timed_out"] = list(dict.fromkeys(late))
    return fact.with_status(fact.status, **fields)


def stopped_by_the_clock(outcome: dict[str, Any], cut: int, timeout: float) -> dict[str, Any]:
    """``outcome``, marked as left by ``cut`` attempts that a clock stopped."""
    said = outcome.get("lean_reason")
    if "lean_budget" not in outcome or not said:
        attempts = "one attempt" if cut == 1 else f"{cut} attempts"
        said = f"{attempts} had no answer in {timeout:g} s"
    return {**outcome, "timed_out": [f"lean: {said}"]}


def settled(fact: Fact) -> Fact:
    """``fact`` without the mark of a clock: what decided it is not what the clock stopped."""
    if "timed_out" not in fact.provenance:
        return fact
    kept = {key: value for key, value in fact.provenance.items() if key != "timed_out"}
    return replace(fact, provenance=kept)
