"""Library facts proved at release: what their receipts let through, and what they refuse."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

import lanky
from lanky import known
from lanky.ledger import Fact, Status
from lanky.oracles import known as table
from lanky.oracles import release
from lanky.prelude import Nat, Real
from lanky.terms import exp, log
from lanky.theory import Claim, claim

ENTRIES = [getattr(known, name) for name in known.__all__]


@pytest.fixture(autouse=True)
def without_lean(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setenv("LANKY_CAS_DISABLE", "1")


@pytest.fixture
def shipped(monkeypatch) -> dict[str, Any]:
    """The receipts, in a copy a test may tamper with."""
    receipts = copy.deepcopy(json.loads(release.RECEIPTS.read_text(encoding="utf-8")))
    monkeypatch.setattr(release, "_shipped", lambda: receipts)
    return receipts


def claimed(entry: Claim) -> Fact:
    """The claim's own row after a check."""
    (fact,) = [fact for fact in lanky.check(entry) if not fact.is_reading]
    return fact


def as_library_fact(other: Claim) -> Fact:
    """``other``'s statement under the id of the library fact it is named like."""
    fact = getattr(known, other.__name__).fact()
    return replace(other.fact(), id=fact.id, owner=fact.owner)


@pytest.mark.parametrize("entry", ENTRIES, ids=known.__all__)
def test_every_receipt_fits_the_library_as_it_is(entry: Claim) -> None:
    """After a change to a fact, its proof or the printer: python -m
    lanky.oracles.make_receipts, where Lean and Mathlib are."""
    assert release.refusal(entry.fact()) is None


def test_without_lean_a_library_fact_holds_in_one_line() -> None:
    assert repr(lanky.check(known.exp_of_a_sum)) == (
        "exp_of_a_sum holds: proved at release, and true at all 200 points tried here."
    )
    fact = claimed(known.exp_of_a_sum)
    assert (fact.status, fact.decided_by) == (Status.PROVED, "lean")
    table_row = lanky.check(known.exp_of_a_sum).render().splitlines()[2]
    assert table_row.startswith("proved at release  tested     lean ")


def test_a_module_is_checked_a_line_for_each_of_its_claims(monkeypatch) -> None:
    lines = repr(lanky.check(known, fact_filter="triangle_inequality")).splitlines()
    assert [line.split()[0] for line in lines] == [
        "triangle_inequality",
        "complex_triangle_inequality",
        "triangle_inequality_for_sums",
    ]


# {{{ what voids a receipt


def test_one_changed_character_of_a_statement_voids_its_receipt() -> None:
    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(x):
        """y became x."""

    @claim
    def log_of_a_power(x: Real, n: Nat) -> log(x**n) == n + log(x):
        """* became +."""

    for changed in (exp_of_a_sum, log_of_a_power):
        why = release.refusal(as_library_fact(changed))
        assert why == "its statement has changed since release"


def _statement(receipts: dict[str, Any]) -> None:
    kept = receipts["facts"]["exp_of_a_sum"]
    kept["statement"] = ("0" if kept["statement"][0] != "0" else "1") + kept["statement"][1:]


def _another_facts(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"] = receipts["facts"]["collect"]


def _proof(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"]["proof"] = "0" * 64


def _axiom(receipts: dict[str, Any]) -> None:
    receipts["facts"]["exp_of_a_sum"]["axioms"].append("sorryAx")


def _lean(receipts: dict[str, Any]) -> None:
    receipts["lean"] = "v4.28.0"


def _mathlib(receipts: dict[str, Any]) -> None:
    receipts["mathlib"] = None


def _missing(receipts: dict[str, Any]) -> None:
    del receipts["facts"]["exp_of_a_sum"]


def _malformed(receipts: dict[str, Any]) -> None:
    receipts["facts"] = ["exp_of_a_sum"]


@pytest.mark.parametrize(
    ("tamper", "why"),
    [
        (_statement, "its statement has changed since release"),
        (_another_facts, "its statement has changed since release"),
        (_proof, "its proof has changed since release"),
        (_axiom, "its proof at release rests on an axiom lanky does not take"),
        (_lean, "it was proved with another version of Lean or Mathlib"),
        (_mathlib, "it was proved with another version of Lean or Mathlib"),
        (_missing, "no proof of it was checked at release"),
        (_malformed, "no proof of it was checked at release"),
    ],
)
def test_a_receipt_that_does_not_fit_is_refused(
    shipped: dict[str, Any], tamper: Callable[[dict[str, Any]], None], why: str
) -> None:
    tamper(shipped)
    assert claimed(known.exp_of_a_sum).status is Status.TESTED
    assert repr(lanky.check(known.exp_of_a_sum)) == (
        f"exp_of_a_sum is not proved: {why}, but it is true at all 200 points tried here."
    )


def test_a_changed_proof_voids_its_receipt(monkeypatch) -> None:
    monkeypatch.setitem(table.PROOFS, "exp_of_a_sum", "exact Real.exp_add y x")
    assert release.refusal(known.exp_of_a_sum.fact()) == "its proof has changed since release"


def test_a_fitting_receipt_for_a_false_statement_is_refused_by_a_draw(
    shipped: dict[str, Any],
) -> None:
    """A receipt anyone wrote to fit is caught without Lean only where a draw breaks it."""

    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) + exp(y):
        """False, under a receipt made for it."""

    fact = as_library_fact(exp_of_a_sum)
    shipped["facts"]["exp_of_a_sum"] = release.receipt(fact, ["propext"])
    assert release.refusal(fact) is None
    refused = release.ReleaseOracle().establish(fact)
    assert refused.status is Status.ASSUMED
    assert refused.provenance["release_refused"] == "an input tried here breaks it"


def test_lean_here_comes_before_a_receipt() -> None:
    fact = known.exp_of_a_sum.fact()
    rejected = fact.with_status(fact.status, lean_tried=1, lean_reason="unsolved goals")
    assert release.refusal(rejected) == "Lean did not accept its proof here"
    not_started = fact.with_status(fact.status, lean_tried=0, lean_reason="no session")
    assert release.refusal(not_started) is None


def test_a_claim_named_like_a_library_fact_has_no_receipt() -> None:
    @claim
    def exp_of_a_sum(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):
        """The user's own."""

    assert not release.ReleaseOracle().can_establish(exp_of_a_sum.fact())


# }}}


# {{{ the answer in words


def test_the_answer_says_where_a_claim_breaks_and_what_is_not_proved() -> None:
    @claim
    def too_strong(x: Real) -> exp(x) >= 1 + x + x**2 / 2:
        """False for negative x."""

    @claim
    def tangent(x: Real) -> exp(x) >= 1 + x:
        """True, and nobody here proves it."""

    lines = repr(lanky.check([too_strong, tangent])).splitlines()
    assert lines[0].startswith("too_strong is false: it breaks at x = -")
    assert lines[1] == "tangent is not proved: true at all 200 points tried here."


def test_the_answer_for_a_proof_made_here_and_for_one_that_rests_on_an_open_fact() -> None:
    proved = Fact("claim:a", "claim", "a", status=Status.PROVED, decided_by="lean", owner="a")
    open_fact = Fact("claim:b", "claim", "b", owner="b")
    assert repr(lanky.Ledger([proved])) == "a holds: proved here."
    resting = replace(proved, rests_on=("claim:b",))
    assert repr(lanky.Ledger([resting, open_fact])).splitlines() == [
        "a is not settled: it rests on b.",
        "b is not settled: nothing here could prove it or try it.",
    ]
    doubted = proved.with_status(Status.PROVED, semantics_disagreement="they differ")
    assert "holds" not in repr(lanky.Ledger([doubted]))
    assert repr(lanky.Ledger()) == "nothing to check"


# }}}
