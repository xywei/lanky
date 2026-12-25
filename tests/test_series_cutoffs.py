"""Where a series can be cut: ``rest_of_a_series``, and the spherical Bessel example.

All numbers are fractions, so nothing here is rounded.
"""

from __future__ import annotations

import importlib.util
import os
from fractions import Fraction
from pathlib import Path

import pytest

from lanky import ConditionNotMet, claim
from lanky.check import check_path
from lanky.known import rest_of_a_series
from lanky.ledger import Status
from lanky.prelude import Nat, Real

PATH = Path(__file__).resolve().parent.parent / "examples" / "spherical_bessel.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("spherical_bessel", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exp_terms(x: Fraction, terms: int) -> list[Fraction]:
    row = [Fraction(1)]
    for k in range(terms):
        row.append(row[k] * x / (k + 1))
    return row


def off_by(term: list[Fraction], kept: int) -> Fraction:
    return abs(sum(term[kept:-1]))


# {{{ the fact, on three kinds of series


def test_a_geometric_series_comes_as_close_to_the_bound_as_you_like() -> None:
    q = Fraction(1, 3)
    term = [q**k for k in range(41)]
    assert rest_of_a_series(4, 40, q, term)
    assert off_by(term, 4) > Fraction(999, 1000) * term[4] / (1 - q)


@pytest.mark.parametrize("x", [Fraction(1, 2), Fraction(-3), Fraction(0)])
def test_the_series_of_exp(x: Fraction) -> None:
    kept, terms = 8, 30
    term = exp_terms(x, terms)
    q = abs(x) / (kept + 1)
    assert rest_of_a_series(kept, terms, q, term)
    assert off_by(term, kept) <= abs(term[kept]) / (1 - q)


def test_a_multipole_sum() -> None:
    """Coefficients that do not grow, times powers of a ratio: the order follows from it."""
    ratio, order = Fraction(1, 2), 20
    term = [(-1) ** k * Fraction(1, k + 1) * ratio**k for k in range(61)]
    assert rest_of_a_series(order, 60, ratio, term)
    assert off_by(term, order) <= 2 * ratio**order


@pytest.mark.parametrize("q", [Fraction(1, 4), Fraction(1)])
def test_a_ratio_that_does_not_hold_or_is_not_below_one_is_refused(q: Fraction) -> None:
    halves = [Fraction(1, 2**k) for k in range(21)]
    with pytest.raises(ConditionNotMet, match="q"):
        rest_of_a_series(3, 20, q, halves)


def test_the_harmonic_series_has_no_ratio() -> None:
    """Its terms shrink, and still what is left out grows past any bound."""
    term = [Fraction(1, k + 1) for k in range(301)]
    with pytest.raises(ConditionNotMet):
        rest_of_a_series(3, 300, Fraction(99, 100), term)
    assert off_by(term, 3) > 10 * term[3]


def test_the_first_term_left_out_alone_is_no_bound() -> None:
    @claim
    def first_term_is_enough(first: Real, q: Real, ratio: 0 <= q < 1) -> (
        abs(first + q * first) <= abs(first)
    ):
        """Wrong on purpose: the 1 - q is left out."""

    assert not first_term_is_enough.report(n=100, seed=1).ok


# }}}


# {{{ the example


@pytest.mark.parametrize("n", [0, 1, 7, 40])
@pytest.mark.parametrize("sign", [1, -1])
def test_three_terms_are_enough_near_zero(example, n: int, sign: int) -> None:
    z = sign * Fraction(1, 10**4)
    term = [example.bessel_term(n, z, k) for k in range(13)]
    assert example.what_a_cut_leaves_out(n, 3, 12, z, term)
    assert off_by(term, 3) <= Fraction(4, 10**16)


def test_two_terms_are_not_and_neither_is_a_larger_x(example) -> None:
    near, far = ([example.bessel_term(0, z, k) for k in range(13)] for z in (Fraction(1, 10**4), 1))
    assert off_by(near, 2) > Fraction(4, 10**16)
    assert off_by(far, 3) > Fraction(4, 10**16)

    @claim
    def third_term_is_tiny(n: Nat, z: Real, near_zero: abs(z) <= 1 / 10**4) -> (
        abs(z**2 / (8 * (2 * n + 3) * (2 * n + 5))) <= 2 / 10**16
    ):
        """Wrong on purpose: one term too few."""

    assert not third_term_is_tiny.report(n=200, seed=1).ok


def test_the_terms_are_those_of_sinh(example) -> None:
    """i_0(x) is sinh(x) / x, whose terms are x**(2*k) / (2*k + 1)!."""
    z, factorial = Fraction(2, 7), 1
    for k in range(6):
        assert example.bessel_term(0, z, k) == z**k / factorial
        factorial *= (2 * k + 2) * (2 * k + 3)


def statuses() -> set[Status]:
    """What the check says of the three claims of the example."""
    own = [fact for fact in check_path(PATH) if fact.kind == "claim" and not fact.is_reading]
    own = [fact for fact in own if "lanky.known" not in fact.id]
    assert len(own) == 3
    return {fact.status for fact in own}


def test_the_example_is_tested_without_lean(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    assert statuses() == {Status.TESTED}


def test_the_example_is_proved_with_mathlib(monkeypatch, mathlib_project) -> None:
    if mathlib_project is None:
        if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
            pytest.fail("LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but no project is named")
        pytest.skip("LANKY_LEAN_MATHLIB names no Lake project with Mathlib")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    assert statuses() == {Status.PROVED}


# }}}
