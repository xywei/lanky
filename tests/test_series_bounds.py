"""Bounds on a polynomial beside ``exp``, ``cos`` or ``sin``: read, tested, and proved."""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from lanky import Fin, Fn, Nat, Real, claim, cos, exp, pi, series_bounds, sin
from lanky._cli_report import refutation_lines
from lanky.cli import main
from lanky.ledger import Status
from lanky.oracles.lean import LeanOracle, claim_statement
from lanky.oracles.series import SeriesOracle
from lanky.oracles.test import TestOracle as SamplingOracle
from lanky.testing import check

EXAMPLE = Path(__file__).parent.parent / "examples" / "fast_exp.py"


def fast_exp(x):
    return 1 + x + x**2 / 2


@claim
def close(x: Real, given: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0004: ...


def _too_close():
    # inside a function, so that pytest does not collect a false claim
    @claim
    def too_close(x: Real, given: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.0003: ...

    return too_close


@claim
def one_side(x: Real, small: -1 / 2 <= x < 1 / 2) -> (x + 1 <= exp(x) + 1e-6) & (
    exp(x) < 1 + x + x**2 + 1e-6
): ...


@claim
def tight(x: Real, small: abs(x) <= 1 / 8) -> (
    abs(exp(x) - (1 + x + x**2 / 2 + x**3 / 6)) <= 1.05e-5
): ...


@claim
def with_minus(x: Real, given: 0 <= x <= 1) -> (
    abs(exp(-x) - (1 - x + x**2 / 2 - x**3 / 6 + x**4 / 24)) <= 0.0085
): ...


@claim
def wide(x: Real, given: -8 <= x <= 0) -> exp(x) <= 1.0001 + x / 9: ...


@claim
def of_cos(x: Real, small: abs(x) <= 1.6) -> (
    abs(cos(x) - (1 - x**2 / 2 + x**4 / 24 - x**6 / 720)) <= 1.2e-3
): ...


@claim
def of_sin(x: Real, small: abs(x) <= 1.6) -> abs(sin(x) - (x - x**3 / 6 + x**5 / 120)) <= 6e-3: ...


@claim
def of_both(x: Real, given: 0 <= x <= 1.5) -> cos(2 * x) + sin(x) / 2 <= 1.0626: ...


# what a program stores: floats, none of them a short decimal
STORED = [1 / math.factorial(k) for k in range(8)]


@claim
def stored(x: Real, given: -1 / 2 <= x <= 0) -> (
    abs(exp(x) - sum(STORED[k] * x**k for k in range(8))) <= 1e-7
): ...


MORE = [with_minus, wide, of_cos, of_sin, of_both, stored]


def _problem(theorem):
    statement = claim_statement(theorem.fact(), True)
    name = statement.binders[0][0]
    return series_bounds.read(name, statement.hypothesis_terms, statement.goal_term), statement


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


def _broken_at_one_point():
    @claim
    def not_three(x: Real, given: 0 <= x <= 10) -> x != 3: ...

    @claim
    def not_a_third(x: Real, given: 0 <= x <= 1) -> 3 * x != 1: ...

    @claim
    def not_two(x: Real, given: 0 <= x <= 7) -> (x - 2) * (x - 2) > 0: ...

    @claim
    def not_five(x: Real, low: x >= 0, high: x <= 100) -> (x - 5) ** 2 > 0: ...

    return [
        (not_three, Fraction(3)),
        (not_a_third, Fraction(1, 3)),
        (not_two, Fraction(2)),
        (not_five, Fraction(5)),
    ]


@pytest.mark.parametrize(("theorem", "where"), _broken_at_one_point())
def test_whole_numbers_and_simple_fractions_in_an_interval_are_still_tried(theorem, where):
    fact = SamplingOracle().establish(theorem.fact())
    assert fact.status is Status.REFUTED
    assert fact.provenance["counterexample"] == {"x": where}


@pytest.mark.parametrize("seed", range(5))
def test_the_draws_every_claim_gets_come_first(seed):
    # the point that breaks it is the same with and without the interval being noticed
    x = close.fact().term.binders[0][0]
    noticed = check([("x", Real)], [x >= 0, x <= 7], x != 3, seed=seed)
    hidden = check([("x", Real)], [x * x * x >= 0, x * x * x <= 343], x != 3, seed=seed)
    assert noticed.samples == hidden.samples
    assert noticed.counterexample == hidden.counterexample == {"x": Fraction(3)}


def _said(theorem):
    fact = SamplingOracle().establish(theorem.fact())
    assert fact.status is Status.REFUTED
    return refutation_lines(fact)


def test_a_broken_bound_says_its_number_once():
    lines = _said(_too_close())
    assert sum("0.000335953" in line for line in lines) == 1
    assert lines[-1].startswith("at x = 1/8, abs(") and lines[-1].endswith("is 0.000335953")


def test_two_sides_that_look_equal_get_more_digits():
    @claim
    def rounded(x: Real, given: 0 <= x <= 1) -> exp(x) <= 2.718281828459045: ...

    assert _said(rounded)[-1] == "at x = 1, exp(x) is 2.7182818284590452"


def test_the_example_prints_its_largest_error():
    printed = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    ).stdout
    assert printed == "largest error at 0, 1/32, ..., 1/8: 0.000336\n"


@pytest.mark.parametrize("theorem", [close, one_side, tight])
def test_the_pieces_say_what_the_polynomial_is(theorem):
    problem, _ = _problem(theorem)
    reason = series_bounds.search(problem)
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
    assert series_bounds.search(problem) is None


def test_what_is_outside_is_left_alone():
    @claim
    def product(x: Real, small: 0 <= x <= 1) -> x * exp(x) <= 3: ...

    @claim
    def open_ended(x: Real, small: 0 <= x) -> 1 + x <= exp(x): ...

    @claim
    def two_functions(x: Real, given: 0 <= x <= 1) -> abs(exp(x) * sin(x)) <= 3: ...

    @claim
    def nested(x: Real, given: 0 <= x <= 1) -> exp(cos(x)) <= 3: ...

    @claim
    def shifted(x: Real, given: 0 <= x <= 1) -> exp(x + 1) <= 8: ...

    @claim
    def with_pi(x: Real, given: 0 <= x <= 1) -> exp(x) <= pi: ...

    @claim
    def up_to_pi(x: Real, given: 0 <= x <= pi / 4) -> exp(x) <= 3: ...

    claims = (product, open_ended, two_functions, nested, shifted, with_pi, up_to_pi)
    assert all(_problem(theorem)[0] is None for theorem in claims)
    assert not any(SeriesOracle().can_establish(theorem.fact()) for theorem in claims)

    # the parts it does read are still read beside a condition it does not
    @claim
    def also_below_pi(x: Real, given: 0 <= x <= 1, more: x <= pi) -> exp(x) <= 3: ...

    problem = _problem(also_below_pi)[0]
    assert (problem.low, problem.high) == (0, 1)


@claim
def far_from_zero(x: Real, given: -30 <= x <= 5) -> cos(x) <= 1.5: ...


@pytest.mark.parametrize("theorem", [close, one_side, tight, *MORE, far_from_zero])
def test_it_is_decided_without_lean(theorem):
    fact = SeriesOracle().establish(theorem.fact())
    assert (fact.status, fact.decided_by) == (Status.DECIDED, "series"), fact.provenance


def test_a_float_is_read_as_the_number_it_holds():
    @claim
    def one_tenth(x: Real, given: 0 <= x <= 1) -> exp(x) >= 1 + 0.1 * x: ...

    ((polynomial, _),) = _problem(one_tenth)[0].margins
    assert polynomial[1] == -Fraction(0.1)


def _false_ones():
    @claim
    def a_coefficient(x: Real, small: abs(x) <= 1.6) -> (
        abs(cos(x) - (1 - x**2 / 2 + x**4 / 24 - x**6 / 700)) <= 1.2e-3
    ): ...

    @claim
    def an_interval(x: Real, small: abs(x) <= 2) -> (
        abs(sin(x) - (x - x**3 / 6 + x**5 / 120)) <= 6e-3
    ): ...

    @claim
    def a_sign(x: Real, given: -8 <= x <= 0) -> exp(x) >= 1.0001 + x / 9: ...

    return [_too_close(), a_coefficient, an_interval, a_sign]


@pytest.mark.parametrize("theorem", _false_ones())
def test_a_false_bound_is_refuted_and_never_decided(theorem):
    fact = SeriesOracle().establish(theorem.fact())
    assert fact.status is Status.ASSUMED
    assert "no proof found" in fact.provenance["declined"]
    assert SamplingOracle().establish(theorem.fact()).status is Status.REFUTED


@pytest.mark.parametrize("theorem", [close, of_cos, of_both])
def test_a_changed_reason_is_not_accepted(theorem):
    problem, _ = _problem(theorem)
    reason = series_bounds.search(problem)
    assert series_bounds.accepts(problem, reason)
    first = reason["margins"][0]
    _, _, terms = first["pieces"][0]
    for change in (
        lambda new: new["pieces"][0][2].__setitem__(1, terms[1] + 1),
        lambda new: new["pieces"].pop(),
        lambda new: new["pieces"].pop(0),
        lambda new: new["polynomial"].__setitem__(0, first["polynomial"][0] + 1),
    ):
        changed = copy.deepcopy(reason)
        change(changed["margins"][0])
        assert not series_bounds.accepts(problem, changed)
    for name, less in (("terms", 1), ("cells", reason["cells"] - 1)):
        short = copy.deepcopy(reason)
        short[name] -= less
        assert not series_bounds.accepts(problem, short)
    # nor is a reason for one claim a reason for another
    assert not series_bounds.accepts(_problem(_too_close())[0], reason)


def test_a_strict_bound_needs_room():
    @claim
    def breaks_at_zero(x: Real, given: 0 <= x <= 1) -> (exp(x) <= 30) & (0 < x): ...

    @claim
    def allows_zero(x: Real, given: 0 <= x <= 1) -> (exp(x) <= 30) & (0 <= x): ...

    @claim
    def cancels(x: Real, given: 0 <= x <= 1) -> (exp(x) <= 30) & (exp(x) < x + exp(x)): ...

    series = SeriesOracle()
    for theorem in (breaks_at_zero, cancels):
        assert series.establish(theorem.fact()).status is Status.ASSUMED
        assert SamplingOracle().establish(theorem.fact()).status is Status.REFUTED
    assert series.establish(allows_zero.fact()).status is Status.DECIDED
    # the reason for the bound with <= is no reason for the one with <
    reason = series_bounds.search(_problem(allows_zero)[0])
    assert not series_bounds.accepts(_problem(breaks_at_zero)[0], reason)


def test_a_changed_claim_that_holds_keeps_no_old_reason():
    """The reason names its own numbers: it does not carry over to a tighter bound."""

    @claim
    def tighter(x: Real, given: 0 <= x <= 1 / 8) -> abs(exp(x) - fast_exp(x)) <= 0.00034: ...

    reason = series_bounds.search(_problem(close)[0])
    problem, _ = _problem(tighter)
    assert not series_bounds.accepts(problem, reason)
    assert series_bounds.decided(problem) is not None


def test_the_example_answers_in_one_line(capsys):
    assert main(["check", "--no-lean", str(EXAMPLE)]) == 0
    first = capsys.readouterr().out.splitlines()[0]
    assert first == "fast_exp_is_close holds: series decided it."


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


@pytest.mark.parametrize("theorem", [close, one_side, tight, *MORE])
def test_lean_proves_it(oracle, theorem):
    fact = oracle.establish(theorem.fact())
    assert fact.status is Status.PROVED, fact.provenance
    assert "by the series of " in fact.provenance["found_proof"]["how"]


def test_lean_refuses_a_reason_with_one_number_changed(oracle):
    problem, _ = _problem(tight)
    reason = series_bounds.search(problem)
    changed = copy.deepcopy(reason)
    changed["margins"][0]["pieces"][0][2][1] += 1
    fact = tight.fact()
    oracle.tactics[fact.id] = series_bounds.script(problem, changed, {("exp", 1): "x"})
    assert oracle.establish(fact).status is not Status.PROVED
