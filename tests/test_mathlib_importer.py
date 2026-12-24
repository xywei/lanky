"""The importer's translation of a Mathlib theorem into a Lanky claim. No Lean is needed."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / "tools" / "mathlib_importer"


@pytest.fixture(scope="module")
def tool():
    """The importer's two modules, which live outside the package."""
    sys.path.insert(0, str(TOOL))
    try:
        import importer
        import translate

        yield importer, translate
    finally:
        sys.path.remove(str(TOOL))


def var(name):
    return {"v": name, "t": "Real"}


def num(value):
    return {"n": value, "t": "Real"}


def call(head, *args, t="Real"):
    return {"c": head, "a": list(args), "t": t}


def real(name):
    return {"name": name, "type": "Real", "prop": False, "instance": False, "says": None}


def fact(says):
    return {"name": "h", "type": "LT.lt", "prop": True, "instance": False, "says": says}


def entry(goal, *binders):
    return {"theorem": "Real.some_theorem", "binders": list(binders), "goal": goal}


def test_a_condition_is_named_by_what_it_says(tool):
    _, translate = tool
    says = call("LT.lt", num(0), var("x"), t="Prop")
    goal = call("Eq", call("Real.exp", call("Real.log", var("x"))), var("x"), t="Prop")
    claim = translate.translate(entry(goal, real("x"), fact(says)), translate.TODAY)
    assert not claim.gaps
    assert claim.source == (
        "@claim\ndef exp_of_log_is_x(x: Real, x_positive: x > 0) -> exp(log(x)) == x:\n    ...\n"
    )


def test_every_gap_of_a_theorem_is_reported(tool):
    _, translate = tool
    goal = call("Eq", call("Real.tan", var("x")), call("Real.arcsin", var("x")), t="Prop")
    claim = translate.translate(entry(goal, real("x")), translate.TODAY)
    assert claim.gaps == {"tan, cot", "arcsin, arccos, arctan, angle of a number"}


def test_a_fraction_python_rounds_is_a_gap(tool):
    _, translate = tool
    bound = call("HDiv.hDiv", num(5), num(9))
    goal = call("LE.le", call("Real.exp", var("x")), bound, t="Prop")
    claim = translate.translate(entry(goal, real("x")), translate.TODAY)
    assert claim.gaps == {"a decimal or a fraction that means what it says"}
    half = call("LE.le", call("Real.exp", var("x")), call("HDiv.hDiv", num(1), num(2)), t="Prop")
    assert not translate.translate(entry(half, real("x")), translate.TODAY).gaps


def test_a_complex_version_of_a_real_claim_is_seen(tool):
    importer, _ = tool
    real = "(x: Real) -> (sin(x) != 0) == all(k * pi != x for k in Int):\n    ...\n"
    twin = "(z: Complex) -> (sin(z) != 0) == all(z != n * pi for n in Int):\n    ...\n"
    real, twin = "@claim\ndef when_sin_is_not_zero" + real, "@claim\ndef complex_sin" + twin
    alone = "@claim\ndef periodic(x: Complex) -> exp(x + 2 * pi * 1j) == exp(x):\n    ...\n"
    records = [{"source": text} for text in (real, twin, alone)]
    assert importer.complex_twins(records) == [records[1]]


def test_a_claim_python_cannot_evaluate_is_seen(tool):
    importer, _ = tool
    wrong = "@claim\ndef log_of_0() -> log(0) == 0:\n    ...\n"
    fine = "@claim\ndef log_of_1() -> log(1) == 0:\n    ...\n"
    assert importer.no_value_at(wrong, {}) == {}
    assert importer.no_value_at(fine, {}) is None
    guarded = "@claim\ndef f(x: Real, x_positive: x > 0) -> exp(log(x)) == x:\n    ...\n"
    assert importer.no_value_at(guarded, {}) is None
