# ruff: noqa: F821 - parameters are in scope in Lanky annotations
"""Functions a statement keeps by their name, and the example that reads with them."""

from __future__ import annotations

import runpy
import subprocess
import sys
from functools import cache
from math import log
from pathlib import Path

import pytest

from lanky import Int, Nat, Real, claim, evaluate, render
from lanky.lean import claim_statement
from lanky.oracles.test import TestOracle as SamplingOracle
from lanky.terms import NumbersOnly

EXAMPLE = Path(__file__).parent.parent / "examples" / "primes_and_zeros.py"


def square(x: Real) -> Real:
    return x * x


@cache
def digits(n: Nat) -> Nat:
    return len(str(int(n)))


def untyped(n):
    return len(range(int(n)))


def test_a_formula_still_opens_up():
    @claim
    def opened(x: Real) -> square(x) >= 0: ...

    assert "square" not in render(opened.goal)


def test_a_body_that_needs_numbers_keeps_its_name():
    @claim
    def named(n: Nat) -> digits(n) >= 1: ...

    assert render(named.goal) == "digits(n) >= 1"
    assert evaluate(named.goal, {"n": 1234}) is True
    assert named(1234) is True


def misspelt(x: Real) -> Real:
    return x + offest


def misspelt_later(x: Real) -> Real:
    return offest if x > 0 else 1


def wrong_attribute(x: Real) -> Real:
    return x.rounded


def adds_text(x: Real) -> Real:
    return x + "1"


def test_a_misspelt_name_in_a_body_is_said():
    with pytest.raises(NameError, match="offest"):

        @claim
        def refused(x: Real) -> misspelt(x) >= 0: ...


def test_other_mistakes_in_a_body_are_said():
    with pytest.raises(AttributeError, match="rounded"):

        @claim
        def no_attribute(x: Real) -> wrong_attribute(x) >= 0: ...

    with pytest.raises(TypeError, match="unsupported operand"):

        @claim
        def no_sum(x: Real) -> adds_text(x) >= 0: ...


def test_a_misspelt_name_the_tester_meets_is_said():
    @claim
    def later(x: Real) -> misspelt_later(x) >= 0: ...

    fact = SamplingOracle().establish(later.fact())
    assert "'offest' is not defined" in fact.provenance["declined"]


def by_choice(x: Real) -> Real:
    return 1 if x > 0 else 2


def by_loop(n: Nat) -> Nat:
    return sum(1 for _ in range(n + 1))


def by_whole_part(x: Real) -> Int:
    return int(x)


def by_float(x: Real) -> Real:
    return float(x)


def by_math(x: Real) -> Real:
    return log(x * x + 1)


def test_a_choice_a_loop_and_a_conversion_need_numbers():
    @claim
    def named(x: Real, n: Nat) -> (
        (by_choice(x) >= 1) & (by_loop(n) >= 1) & (by_whole_part(x) <= n) & (by_float(x) <= n)
    ): ...

    said = render(named.goal)
    for call in ("by_choice(x)", "by_loop(n)", "by_whole_part(x)", "by_float(x)"):
        assert call in said


def test_a_function_lanky_has_is_named_in_a_body_too():
    with pytest.raises(NumbersOnly, match="log comes from math .* from lanky import log"):

        @claim
        def refused(x: Real) -> by_math(x) >= 0: ...


def test_two_statements_mean_the_same_function():
    @claim
    def first(n: Nat) -> digits(n) >= 1: ...

    @claim
    def second(n: Nat) -> digits(n) >= 1: ...

    assert first.goal.left.symbol is second.goal.left.symbol


def test_lean_is_told_nothing_about_the_body():
    @claim
    def false_in_general(n: Nat) -> digits(n) >= 1: ...

    names = [name for name, _type in claim_statement(false_in_general.fact(), True).binders]
    assert "digits" in names


def test_an_untyped_function_is_refused_as_before():
    try:

        @claim
        def refused(n: Nat) -> untyped(n) >= 0: ...

    except Exception:  # noqa: BLE001 - whichever refusal the body raises
        return
    raise AssertionError("an untyped body that needs numbers was read")


def test_the_example():
    page = runpy.run_path(str(EXAMPLE))
    assert page["smallest_factor"](18481) == 18481
    assert abs(page["zeta"](2) - 1.6449340668) < 1e-9
    assert abs(page["zeta"](0.5 + 14.134725j)) < 1e-6
    # the end of the range the page gives, by mpmath: error 1.4e-6 at 100i, the most it has
    assert abs(page["zeta"](100j) - (6.51721042625301 + 0.181288425337917j)) < 5e-6
    assert abs(page["zeta"](0) + 1 / 2) < 1e-9
    primes = page["prime_sum"](1000) - page["trend"](1000)
    # a wave x ** (z - 1) adds up to 1 / (s - z), large only where s is near z
    for z, s in ((0.75, 0.8), (0.75 + 14j, 0.8), (0.75 + 14j, 0.8 + 14j)):
        size = abs(page["total"](lambda x, z=z: x ** (z - 1), s))
        assert abs(size - 1 / abs(s - z)) < 0.01 / abs(s - z) + 0.01
    waves = sum(page["wave"](0.5 + 1j * t, 1000) for t in page["HEIGHTS"])
    assert abs(primes - waves) < 1e-4
    assert page["turning_only_cancels"](lambda k: 1j**k, 7) is True
    with pytest.raises(ValueError, match="infinitely many values of Complex"):
        page["riemann_hypothesis"]()
    assert "excess(x, d)" in render(page["primes_never_run_far_ahead"].goal)


def test_every_number_in_the_example_is_computed():
    printed = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    ).stdout.lower()
    text = EXAMPLE.read_text(encoding="utf-8").lower()
    for line in filter(None, printed.splitlines()):
        assert line.strip() in text
