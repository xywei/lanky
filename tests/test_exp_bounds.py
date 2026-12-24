"""Bounds on a polynomial beside ``exp``: read, tested where they are worst, and proved."""

from __future__ import annotations

import copy
from fractions import Fraction

import pytest

from lanky import Fin, Fn, Nat, Real, claim, exp, exp_bounds
from lanky.ledger import Status
from lanky.oracles.lean import LeanOracle, claim_statement
from lanky.testing import check


def fast_exp(x):
    return 1 + x + x**2 / 2


@claim
def close(x: Real, small: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0004: ...


def _too_close():
    # inside a function, so that pytest does not collect a false claim
    @claim
    def too_close(x: Real, small: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0003: ...

    return too_close


@claim
def one_side(x: Real, small: -1 / 2 <= x < 1 / 2) -> (x + 1 <= exp(x) + 1e-6) & (
    exp(x) < 1 + x + x**2 + 1e-6
): ...


@claim
def tight(x: Real, small: abs(x) <= 1 / 8) -> (
    abs(exp(x) - (1 + x + x**2 / 2 + x**3 / 6)) <= 1.05e-5
): ...


def _problem(theorem):
    statement = claim_statement(theorem.fact(), True)
    name = statement.binders[0][0]
    return exp_bounds.read(name, statement.hypothesis_terms, statement.goal_term), statement


def test_a_chained_comparison_is_all_of_its_links():
    assert "x >= 0 and x <= 0.125" in close.fact().statement
    assert close(0.1) is True
    assert close.fact().provenance.get("unfaithful") is None


def test_a_chain_inside_a_quantifier_is_read_too():
    @claim
    def between(n: Nat, a: Fn[Fin[n], Real], h: all(0 <= a[i] <= 1 for i in Fin[n])) -> all(
        a[i] >= 0 for i in Fin[n] if 0 <= i < n
    ): ...

    assert "a[i] <= 1" in between.fact().statement.replace("a(i)", "a[i]")


def test_a_real_kept_in_an_interval_is_drawn_from_it():
    fact = close.fact()
    x = fact.term.binders[0][0]
    report = check([("x", Real)], [fact.term.guard], x <= 1 / 10)
    assert not report.ok
    assert Fraction(1, 10) < Fraction(report.counterexample["x"]) <= Fraction(1, 8)


def test_a_bound_that_is_slightly_too_small_is_refuted_where_it_is_worst():
    term = _too_close().fact().term
    report = check([("x", Real)], [term.guard], term.body)
    assert not report.ok
    assert report.counterexample == {"x": Fraction(1, 8)}
    assert report.reason.endswith("where it says 0.000335953 <= 0.0003")


@pytest.mark.parametrize("theorem", [close, one_side, tight])
def test_the_pieces_say_what_the_polynomial_is(theorem):
    problem, _ = _problem(theorem)
    reason = exp_bounds.search(problem)
    for margin in reason["margins"]:
        whole, pieces = margin["polynomial"], margin["pieces"]
        degree = len(whole) - 1
        assert pieces[0][0] == 0 and pieces[-1][1] == reason["cells"]
        assert all(a[1] == b[0] for a, b in zip(pieces, pieces[1:], strict=False))
        for start, end, terms in pieces:
            assert min(terms) >= 0
            for t in (start, end, Fraction(2 * start + end, 3), Fraction(-7, 3)):
                total = sum(
                    c * (t - start) ** i * (end - t) ** (degree - i) for i, c in enumerate(terms)
                )
                value = sum(c * t**k for k, c in enumerate(whole))
                assert total == value * (end - start) ** degree


def test_no_reason_is_found_for_a_false_bound():
    problem, _ = _problem(_too_close())
    assert exp_bounds.search(problem) is None


def test_what_is_outside_is_left_alone():
    @claim
    def far(x: Real, large: 0 <= x <= 3) -> exp(x) <= 21: ...

    @claim
    def product(x: Real, small: 0 <= x <= 1) -> x * exp(x) <= 3: ...

    @claim
    def open_ended(x: Real, small: 0 <= x) -> 1 + x <= exp(x): ...

    assert all(_problem(theorem)[0] is None for theorem in (far, product, open_ended))


@pytest.fixture
def oracle(mathlib_project, monkeypatch):
    if mathlib_project is None:
        pytest.skip("no Mathlib project")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", "off")
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    oracle = LeanOracle()
    if not oracle.availability()[0]:
        pytest.skip(oracle.availability()[1])
    return oracle


@pytest.mark.parametrize("theorem", [close, one_side, tight])
def test_lean_proves_it(oracle, theorem):
    fact = oracle.establish(theorem.fact())
    assert fact.status is Status.PROVED, fact.provenance
    assert "series of exp" in fact.provenance["found_proof"]["how"]


def test_lean_refuses_a_reason_with_one_number_changed(oracle):
    problem, statement = _problem(tight)
    reason = exp_bounds.search(problem)
    changed = copy.deepcopy(reason)
    changed["margins"][0]["pieces"][0][2][1] += 1
    fact = tight.fact()
    oracle.tactics[fact.id] = exp_bounds.script(problem, changed, statement.binders[0][0])
    assert oracle.establish(fact).status is not Status.PROVED
