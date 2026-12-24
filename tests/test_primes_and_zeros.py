# ruff: noqa: F821 - parameters are in scope in Lanky annotations
"""Functions a statement keeps by their name, and the example that reads with them."""

from __future__ import annotations

import runpy
import subprocess
import sys
from functools import cache
from pathlib import Path

from lanky import Nat, Real, claim, evaluate, render
from lanky.lean import claim_statement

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
    primes = page["prime_sum"](1000) - page["trend"](1000)
    waves = sum(page["wave"](0.5 + 1j * t, 1000) for t in page["HEIGHTS"])
    assert abs(primes - waves) < 1e-4
    assert page["turning_only_cancels"](lambda k: 1j**k, 7) is True
    assert "excess(x, d)" in render(page["primes_never_run_far_ahead"].goal)


def test_every_number_in_the_example_is_computed():
    printed = subprocess.run(
        [sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True
    ).stdout.lower()
    text = EXAMPLE.read_text(encoding="utf-8").lower()
    for line in filter(None, printed.splitlines()):
        assert line.strip() in text
