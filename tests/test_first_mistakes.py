"""What a first file gets wrong, and the one plain line ``lanky check`` answers."""

from __future__ import annotations

import pytest

from lanky.cli import main
from lanky.ledger import Fact, Ledger, Status

FUTURE = "from __future__ import annotations\n"
TOO_EARLY = (
    "Python read this def before Lanky could. "
    "Put this line at the top of the file: from __future__ import annotations"
)
HAS = "It has cos, exp, log, sin, sqrt and tan. A def can combine them."


@pytest.fixture
def says(tmp_path, capsys, monkeypatch):
    """The lines ``lanky check`` prints for a file, on a plain install."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setenv("LANKY_CAS_DISABLE", "1")
    count = iter(range(100))

    def run(source: str, code: int = 0) -> list[str]:
        directory = tmp_path / str(next(count))
        directory.mkdir()
        path = directory / "first.py"
        path.write_text(source, encoding="utf-8")
        assert main(["check", str(path)]) == code
        return capsys.readouterr().out.splitlines()

    return run


def _claim(goal: str, parameters: str = "x: Real", imports: str = "Real, claim") -> str:
    return (
        f"{FUTURE}from lanky import {imports}\n\n\n"
        f"@claim\ndef c({parameters}) -> {goal}:\n    '''A claim.'''\n"
    )


# {{{ a repair, tried before it is named


@pytest.mark.parametrize(
    ("goal", "parameters", "repair"),
    [
        ("n - 1 >= 0", "n: Nat", "Add n > 0: then it is true at all 200 points tried here."),
        ("a % m < m", "a: Int, m: Int", "Add m > 0: then it is true at all "),
        ("x / d * d == x", "x: Real, d: Real", "Add d != 0: then exact algebra decides it."),
        (
            "sqrt(x) ** 2 == x", "x: Real",
            "Add x >= 0: without it, the claim has no value at some points.",
        ),
        (
            "log(x * y) == log(x) + log(y)", "x: Real, y: Real",
            "Add x > 0 and y > 0: without them, the claim has no value at some points.",
        ),
    ],
)
def test_the_plain_line_names_a_repair_that_helps(says, goal, parameters, repair) -> None:
    source = _claim(goal, parameters, "Int, Nat, Real, claim, log, sqrt")
    (line,) = says(source, int(goal in ("n - 1 >= 0", "a % m < m")))
    assert repair in line


@pytest.mark.parametrize(
    ("goal", "parameters"),
    [
        ("a <= b", "a: Nat, b: Nat"),  # the only idea is the claim itself
        ("1 / n >= 1", "n: Int"),  # n != 0 is suggested, and does not help
        ("a * b <= (a + b) ** 2 / 4 - 1", "a: Real, b: Real"),
    ],
)
def test_a_repair_that_does_not_help_is_not_named(says, goal, parameters) -> None:
    (line,) = says(_claim(goal, parameters, "Int, Nat, Real, claim"), 1)
    assert line.startswith("c is false: it breaks at ")
    assert "Add " not in line


def test_the_plain_line_names_a_condition_of_the_file(says) -> None:
    condition = "@condition\ndef cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)):\n    '''CFL.'''\n"
    claim = _claim(
        "abs(u - nu * (u - v)) <= max(abs(u), abs(v))", "nu: Real, u: Real, v: Real",
        "Real, claim, condition",
    )
    head, body = claim.split("@claim", 1)
    met, line = says(f"{head}{condition}\n\n@claim{body}", 1)
    assert met == "cfl can be met."
    assert ". Put it under with cfl as (nu, stable): then it is true at all " in line


# }}}


# {{{ a name nothing defines


@pytest.mark.parametrize(
    ("goal", "parameters", "instead"),
    [
        ("atan(x) <= abs(x)", "x: Real", f"Lanky has no atan. {HAS}"),
        (
            "sin(x) ** 2 + cos(x) ** 2 == 1", "x: Real",
            "cos and sin are not imported. Write: from lanky import cos, sin.",
        ),
        ("x <= x + pi", "x: Real", "pi is not imported. Write: from lanky import pi."),
        ("x <= x + 1", "x: real", "real is not a type. Write Real."),
        ("alpha <= alhpa", "alpha: Real", "alhpa is not defined. Did you mean alpha?"),
        ("x <= q", "x: Real", "q is not defined. Make it a parameter, or import it."),
    ],
)
def test_an_unknown_name_in_a_claim_is_named(says, goal, parameters, instead) -> None:
    assert says(_claim(goal, parameters)) == [f"c is not settled (first.py:5): {instead}"]


def test_an_unknown_import_is_one_line(says) -> None:
    said = says(_claim("atan(x) <= abs(x)", imports="Real, atan, claim"), 1)
    assert said == [f"lanky check: first.py:2: Lanky has no atan. {HAS}"]
    said = says(_claim("x <= x + 1", imports="Reals, claim"), 1)
    assert said == ["lanky check: first.py:2: Lanky has no Reals. Did you mean Real?"]


@pytest.mark.parametrize(
    ("line", "goal", "said"),
    [
        (
            "import math", "math.atan(x) <= x",
            f"atan comes from math here and works on numbers only. Lanky has no atan. {HAS}",
        ),
        (
            "import numpy as np", "np.arctan(x) <= x",
            f"arctan comes from numpy here and works on numbers only. Lanky has no arctan. {HAS}",
        ),
        (
            "import math", "math.floor(x) <= x",
            "math.floor(x) applies Python's math.floor to a symbolic value, which lanky has no "
            "term for: math.floor computes on a number, and x is no number until it is "
            "evaluated. Write x // 1, which is the floor of x as a term",
        ),
        ("import lanky as lk", "lk.tanh(x) <= 1", f"Lanky has no tanh. {HAS}"),
    ],
)
def test_a_function_lanky_does_not_have_is_one_line(says, line, goal, said) -> None:
    source = _claim(goal).replace(FUTURE, f"{FUTURE}{line}\n")
    assert says(source, 1) == [f"lanky check: first.py:6: {said}"]


def test_a_def_can_combine_the_functions_there_are(says) -> None:
    head, body = _claim("tanh(x) <= 1", imports="Real, claim, exp").split("@claim", 1)
    tanh = (
        "def tanh(x: Real) -> Real:\n"
        "    return (exp(x) - exp(-x)) / (exp(x) + exp(-x))\n\n\n"
    )
    assert says(f"{head}{tanh}@claim{body}") == [
        "c is not proved: true at all 200 points tried here."
    ]


# }}}


# {{{ a file without the line for the annotations


@pytest.mark.parametrize(
    ("above", "goal"),
    [
        ("", "x ** 2 >= 0"),
        ("x = 3", "x == 3"),  # Python reads 3 == 3, which is no claim about x
        ("n = 5", "all(i < n for i in Fin[n])"),
        ("n = Dim('n')", "all(i < n for i in Fin[n])"),
    ],
)
def test_a_missing_future_line_is_named(says, above, goal) -> None:
    claim = _claim(goal, "x: Real, n: Nat", "Dim, Fin, Nat, Real, claim").replace(FUTURE, "\n")
    source = claim.replace("claim\n", f"claim\n{above}", 1)
    (line,) = says(source, 1)
    assert line == f"lanky check: first.py:6: {TOO_EARLY}"


def test_a_file_that_does_not_need_the_line_is_left_alone(says) -> None:
    source = (
        "from lanky import Dim, Fin, Fn, Nat, Real, claim\nn = Dim('n')\n\n\n"
        "@claim\ndef c(n: Nat, u: Fn[Fin[n], Real]) -> n + 1 > n:\n    '''A claim.'''\n"
    )
    (line,) = says(source)
    assert line.startswith("c ") and "Python read" not in line


def test_another_error_in_the_file_keeps_its_traceback(says) -> None:
    said = says(f"{FUTURE}\ndef helper(x):\n    return y + x\n\n\nhelper(1)\n", 1)
    assert said[0].endswith("first.py could not be imported")
    assert said[-1] == "NameError: name 'y' is not defined"


def test_a_syntax_error_is_one_line(says) -> None:
    (line,) = says(f"import math\n{FUTURE}", 1)
    assert line == (
        "lanky check: first.py:2: from __future__ imports must occur at the beginning of the file"
    )


# }}}


# {{{ what a plugin refuted


@pytest.mark.parametrize(
    ("provenance", "said"),
    [
        (
            {"witness": (1,), "reason": "u[i + 1] is read at a cell u has not, [a0=1] at [n=1]\nx"},
            "is false: u[i + 1] is read at a cell u has not, [a0=1] at [n=1].",
        ),
        (
            {"witness": {"n": 4}, "reason": "u[i + 1] is read past the end."},
            "is false: u[i + 1] is read past the end, at n = 4.",
        ),
        ({"witness": (3, 4)}, "is false: it breaks at (3, 4)."),
        ({"witness": 0}, "is false: it breaks at 0."),
        ({"witness": (), "reason": "It can not be read."}, "is false: It can not be read."),
        (
            {"reason": "TypeError: x + 1 is no index; write x[i + 1]."},
            "is false: x + 1 is no index; write x[i + 1].",
        ),
        ({"reason": f"It is out of bounds. {'More. ' * 50}"}, "is false: It is out of bounds."),
        ({}, "is false."),
    ],
)
def test_the_plain_line_gives_the_reason_and_the_witness(provenance, said) -> None:
    fact = Fact(
        id="bounds:shift", kind="bounds", statement="u[i + 1] is in bounds", term=None,
        status=Status.REFUTED, decided_by="isl", provenance=provenance, owner="shift",
    )
    ledger = Ledger()
    ledger.add(fact)
    assert repr(ledger) == f"shift {said}"


# }}}
