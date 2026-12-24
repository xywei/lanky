"""Functions as data: ``sin``, ``cos`` and ``pi`` are their bodies, with nothing else written."""

from __future__ import annotations

import copy
import math
import os
import pickle
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import NoReturn

import numpy
import pytest

import lanky
from conftest import claims
from lanky import Real, Var, claim, cos, evaluate, exp, functions, pi, render, sin, tan
from lanky.check import check_path
from lanky.cli import main
from lanky.definitions import Constant, Definition, definition, library
from lanky.intervals import Interval
from lanky.lean import statement_of
from lanky.ledger import Status
from lanky.oracles.lean import LeanOracle, LeanSession
from lanky.terms import exact_reading

WRONG = "below_the_parabola is false: at t = 1, cos(t) is 0.540302 and 1 - t**2 / 2 is 0.5."
PAGE = Path(__file__).resolve().parent.parent / "examples" / "alternating_current.py"


def turn(x):
    """A helper of the reader's own, which a claim reads through."""
    return x + 2 * pi


def of(value: Definition | Constant) -> Definition:
    return value.definition if isinstance(value, Constant) else value


# {{{ in a program they are numbers


def test_in_a_program_they_compute_what_python_computes() -> None:
    for x in (0, 1, -2.5, Fraction(1, 3), 40.0):
        assert sin(x) == pytest.approx(math.sin(x), abs=1e-15)
        assert cos(x) == pytest.approx(math.cos(x), abs=1e-15)
    assert float(pi) == math.pi
    assert sin(pi / 6) == pytest.approx(0.5)
    assert exp(pi) == math.exp(math.pi)


def test_pi_is_a_number_wherever_a_program_wants_one() -> None:
    assert type(2 * pi) is float and 2 * pi == math.tau
    assert (pi < 4) is True and (pi == math.pi) is True
    assert repr(pi) == repr(math.pi) and f"{pi:.2f}" == "3.14"
    assert math.cos(pi) == -1 and numpy.cos(pi) == -1
    assert numpy.array_equal(numpy.arange(3) * pi, numpy.arange(3) * math.pi)
    assert numpy.linspace(0, pi, 3)[-1] == math.pi


def test_a_complex_argument_is_refused_in_words() -> None:
    with pytest.raises(TypeError, match="sin takes real numbers, not 1j"):
        sin(1j)
    with pytest.raises(TypeError, match=r"sin\(x\) got 2 arguments"):
        sin(1, 2)


def test_a_copy_is_the_same_function() -> None:
    for value in (sin, pi):
        assert pickle.loads(pickle.dumps(value)) is value
        assert copy.deepcopy(value) is value


# }}}


# {{{ in a statement they are exact


def test_in_a_statement_pi_is_not_rounded() -> None:
    @claim
    def round_trip(x: Real) -> sin(turn(x)) == sin(x):
        """One turn changes nothing."""

    assert render(round_trip.term) == "forall x in Real. sin(x + 2*pi) == sin(x)"
    assert "3.14" not in statement_of(round_trip.term, "round_trip", mathlib=True).goal
    assert round_trip.report(n=30, seed=1).ok


def test_pi_reaches_a_statement_in_every_position() -> None:
    @claim
    def everywhere(x: Real, near: x == pi) -> (
        (max(x, pi) >= pi) & (pi - 3 > 0) & (-pi < 0) & (abs(pi) == pi) & (exp(pi) > 23)
    ):
        """Bare, first, second, negated, and as an argument."""

    text = statement_of(everywhere.term, "everywhere", mathlib=True)
    assert "3.14" not in text.goal and text.goal.count("Real.pi") == 7
    assert text.hypotheses[-1][1] == "x = Real.pi"


def test_the_rounded_pi_is_told_from_pi() -> None:
    @claim
    def rounded(x: Real) -> pi == math.pi:
        """The float is not the number."""

    assert not rounded.report(n=5, seed=1).ok


@pytest.mark.parametrize("name", ["sin", "cos"])
def test_the_enclosure_holds_the_value_and_is_narrow(name: str) -> None:
    mpmath = pytest.importorskip("mpmath")
    for x in (Fraction(1, 3), Fraction(-7, 2), Fraction(355, 113), Fraction(1000)):
        with exact_reading(), mpmath.workdps(60):
            got = evaluate(getattr(lanky, name)(Var("x")), {"x": x})
            true = getattr(mpmath, name)(mpmath.mpf(x.numerator) / x.denominator)
            assert isinstance(got, Interval)
            lo, hi = (mpmath.mpf(q.numerator) / q.denominator for q in (got.lo, got.hi))
            assert lo <= true <= hi and hi - lo < mpmath.mpf(10) ** -30


# }}}


# {{{ the value is the body's

#: Points of every sign and size, and one on each side of the tangent's jump at pi / 2.
POINTS = (0.0, 0.5, -2.5, 1 / 3, 1.57, 1.58, 40.0, -1000.0)


def wrong_values(value: Definition | Constant) -> list[tuple[float, ...]]:
    """The points where Python's value is not the one the body has, to 13 digits."""
    made, wrong = of(value), []
    width = len(made.parameters)
    turned = [(POINTS[i:] + POINTS[:i])[:width] for i in range(len(POINTS))]
    for point in turned if width else [()]:
        exact = made.value(tuple(map(Fraction, point)), exact=True)
        lo, hi = (exact.lo, exact.hi) if isinstance(exact, Interval) else (exact, exact)
        given = Fraction(float(made(*point) if width else value))
        slack = Fraction(1, 10**13) * max(1, abs(lo), abs(hi))
        if not lo - slack <= given <= hi + slack:
            wrong.append(point)
    return wrong


@pytest.mark.parametrize("name", sorted(library()))
def test_what_python_computes_is_what_the_body_says(name: str) -> None:
    """Lean checks the body, so a value from anywhere else would carry its label unearned."""
    assert wrong_values(library()[name]) == []


def test_a_value_that_is_not_the_bodys_is_caught() -> None:
    def half(x: Real) -> Real:
        """The sine in a statement, and 7 in a program."""
        return 7.0 if isinstance(x, float) else functions.sin(x)

    half.__module__ = "lanky.functions"
    planted = definition(half)
    assert planted(0.5) == 7.0 and render(planted.unfold(Var("x"))) == "sin(x)"
    assert wrong_values(planted) == [(x,) for x in POINTS]


# }}}


# {{{ the same names from elsewhere


def _checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], imports: str, body: str
) -> str:
    file = tmp_path / "page.py"
    file.write_text(
        f"from __future__ import annotations\n{imports}\nfrom lanky import Real, claim\n\n\n"
        f"def turn(x):\n    return {body}\n\n\n"
        "@claim\ndef same(x: Real) -> turn(x) == turn(x + 1):\n    pass\n",
        encoding="utf-8",
    )
    assert main(["check", "--no-lean", "--no-cas", str(file)]) == 1
    return capsys.readouterr().out


@pytest.mark.parametrize(
    ("imports", "body", "home"),
    [
        ("from math import sin", "sin(x)", "math"),
        ("from numpy import sin", "sin(x)", "numpy"),
        ("import math", "2 * math.sin(x)", "math"),
        ("import numpy as np", "np.sin(x) + 1", "numpy"),
    ],
)
def test_a_sine_from_elsewhere_is_answered_in_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], imports: str, body: str, home: str
) -> None:
    pytest.importorskip(home)
    assert _checked(tmp_path, capsys, imports, body) == (
        f"lanky check: page.py:7: sin comes from {home} here and works on numbers only. "
        "Write: from lanky import sin\n"
    )


def test_a_sine_from_elsewhere_in_the_claim_itself() -> None:
    from lanky.terms import NumbersOnly

    def small(x: Real) -> (sin(x) <= math.pi) & (math.cos(x) <= 1):
        """One from lanky, one from math."""

    with pytest.raises(NumbersOnly, match="cos comes from math here and works on numbers"):
        claim(small)


def test_another_mistake_in_a_statement_keeps_its_own_message() -> None:
    def broken(x: Real) -> sin(x, x) == math.pi:
        """Two angles."""

    with pytest.raises(TypeError, match=r"sin\(x\) got 2 arguments"):
        claim(broken)


@pytest.mark.parametrize("home", ["math", "numpy"])
def test_a_rounded_pi_is_named_where_it_breaks_a_claim(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], home: str
) -> None:
    pytest.importorskip(home)
    file = tmp_path / "page.py"
    file.write_text(
        f"from __future__ import annotations\nfrom {home} import pi\n"
        "from lanky import Real, claim, sin\n\n\n"
        "@claim\ndef same(x: Real) -> sin(x + 2 * pi) == sin(x):\n    pass\n",
        encoding="utf-8",
    )
    for table in ((), ("--table",)):
        assert main(["check", "--no-lean", "--no-cas", *table, str(file)]) == 1
        printed = capsys.readouterr().out
        assert "The pi here is rounded to 16 digits. Write: from lanky import pi\n" in printed
        if not table:
            assert printed.startswith("same is false: ") and printed.count("\n") == 1


def test_two_sides_that_look_the_same_are_told_apart_or_left_out() -> None:
    from lanky.ledger import sides

    x = Var("x")
    assert sides(exp(x) <= 2.7182818284, {"x": 1}) == "at x = 1, exp(x) is 2.7182818284590452"
    assert sides(exp(x) == exp(x) + 0, {"x": 1}) == ""


# }}}


# {{{ adding one


def test_a_new_function_is_one_def_and_no_other_change(monkeypatch: pytest.MonkeyPatch) -> None:
    def sinh(x: Real) -> Real:
        """The hyperbolic sine: how far exp grows past its mirror image."""
        return (exp(x) - exp(-x)) / 2

    sinh.__module__ = "lanky.functions"
    monkeypatch.setattr(functions, "sinh", definition(sinh), raising=False)
    monkeypatch.setitem(globals(), "sinh", lanky.sinh)
    monkeypatch.delitem(vars(lanky), "sinh")
    assert lanky.sinh is functions.sinh and "sinh" in dir(lanky)
    assert lanky.sinh(1) == pytest.approx(math.sinh(1))

    @claim
    def above(x: Real, positive: x >= 0) -> sinh(x) >= x:
        """It grows faster than its angle."""

    assert above.report(n=30, seed=1).ok
    assert statement_of(above.term, "above", mathlib=True).goal == "Real.sinh x ≥ x"
    # what a compiler with no sinh of its own compiles
    assert render(lanky.sinh.unfold(Var("t"))) == "(exp(t) - exp(-t)) / 2"


def test_a_function_of_your_own_is_a_plain_def() -> None:
    def tan(x: Real) -> Real:
        """The slope."""
        return sin(x) / cos(x)

    with pytest.raises(TypeError, match="write a plain def"):
        definition(tan)


def test_every_definition_says_what_it_is_and_hides_no_exported_name() -> None:
    assert {"sin", "cos", "pi"} <= set(library())
    assert not set(library()) & set(lanky._EXPORTS)
    assert set(library()) <= set(lanky.__all__)
    assert all(value.__doc__ for value in library().values())


# }}}


# {{{ sympy


def test_sympy_reads_them_and_hands_them_back() -> None:
    sympy = pytest.importorskip("sympy")
    from lanky.cas import from_sympy, to_sympy

    x = sympy.Symbol("x", real=True)
    term = sin(Var("x") + pi.term)
    assert to_sympy(term, {"x": x}) == -sympy.sin(x)
    assert render(from_sympy(sympy.cos(x) + sympy.pi)) in ("pi + cos(x)", "cos(x) + pi")


@pytest.mark.parametrize("name", sorted(library()))
def test_sympy_does_not_dispute_a_body(name: str) -> None:
    sympy = pytest.importorskip("sympy")
    from lanky.cas import equations

    (says,) = equations(of(library()[name]).agreement().term)
    for value in (Fraction(1, 3), Fraction(-5, 2)):
        point = {symbol: sympy.Rational(value) for symbol in says.left.free_symbols}
        difference = (says.left - says.right).subs(point)
        assert abs(complex(sympy.N(difference, 30))) < 1e-25


# }}}


# {{{ the page


@pytest.mark.parametrize("table", [(), ("--table",)])
def test_the_wrong_claim_is_refuted_with_the_numbers_that_break_it(
    table: tuple[str, ...],
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    assert main(["check", *table, str(PAGE)]) == 1
    printed = capsys.readouterr().out
    if not table:
        assert printed.splitlines() == [
            "repeats_every_half_turn is not proved: true at all 200 points tried here.",
            "at_most_one_half is not proved: true at all 200 points tried here.",
            WRONG,
        ]
        return
    assert "  at t = 1, cos(t) is 0.540302 and 1 - t**2 / 2 is 0.5" in printed
    assert "UNPROVED" not in printed


def test_a_proof_whose_last_line_is_the_claim_needs_no_closing_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    file = tmp_path / "square.py"
    file.write_text(
        "from __future__ import annotations\n"
        "from lanky import Real, claim\n\n\n"
        "@claim\n"
        "def finished(x: Real) -> 2 * x <= x**2 + 1:\n"
        "    assert (x - 1) ** 2 >= 0\n"
        "    assert 2 * x <= x**2 + 1\n\n\n"
        "@claim\n"
        "def unfinished(x: Real) -> 2 * x <= x**2 + 1:\n"
        "    assert (x - 1) ** 2 >= 0\n",
        encoding="utf-8",
    )
    main(["check", "--table", str(file)])
    printed = capsys.readouterr().out
    assert "UNPROVED unfinished" in printed and "no closing line" in printed
    assert "UNPROVED finished" not in printed


def _without_mathlib(reason: str) -> NoReturn:
    if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_MATHLIB_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def mathlib_oracle(mathlib_project: str | None) -> Iterator[LeanOracle]:
    pytest.importorskip("lean_interact", reason="the Lean oracle needs lean-interact")
    if mathlib_project is None:
        _without_mathlib("LANKY_LEAN_MATHLIB names no Lake project with Mathlib")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_mathlib("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    timeout = float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120"))
    oracle = LeanOracle(session=LeanSession(timeout, mathlib=mathlib_project))
    available, reason = oracle.availability()
    if not available:
        _without_mathlib(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_mathlib(f"the Mathlib session did not open: {oracle.session.error}")
    yield oracle
    oracle.session.close()


@pytest.mark.parametrize("name", sorted(library()))
def test_with_mathlib_lean_proves_that_the_body_is_its_function(
    mathlib_oracle: LeanOracle, name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What makes a label on ``sin`` a label on the ``sin`` a reader sees."""
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", "off")
    proved = mathlib_oracle.establish(of(library()[name]).agreement())
    assert proved is not None and proved.status is Status.PROVED, proved


def test_with_mathlib_the_page_is_proved_and_refuted(
    mathlib_oracle: LeanOracle,
    mathlib_project: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    found = {fact.owner: fact.status for fact in claims(check_path(str(PAGE)))}
    assert found == {
        "repeats_every_half_turn": Status.PROVED,
        "at_most_one_half": Status.PROVED,
        "below_the_parabola": Status.REFUTED,
    }
    assert main(["check", str(PAGE)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "repeats_every_half_turn holds: Lean proved it.",
        "at_most_one_half holds: Lean proved it.",
        WRONG,
    ]


def test_with_mathlib_a_claim_where_python_has_no_value_does_not_hold(
    mathlib_oracle: LeanOracle, mathlib_project: str, monkeypatch: pytest.MonkeyPatch, cas: object
) -> None:
    """``tan(x) * cos(x) == sin(x)`` read ``holds``, and Lean proves that it fails at pi / 2."""
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)

    @claim
    def slope(x: Real) -> tan(x) * cos(x) == sin(x):
        """Not at a quarter turn, where Python's tangent has no exact value."""

    @claim
    def quarter(x: Real) -> tan(pi / 2) == 0:
        """Lean's convention, and no value of Python's."""

    printed = repr(lanky.check([slope, quarter]))
    assert "slope is not proved: SymPy simplifies it to true." in printed
    assert "holds" not in printed


# }}}
