"""Equations of polynomials, decided by expanding both sides exactly (#287)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

import lanky
from conftest import claims
from lanky import Complex, Fin, Fn, Int, Nat, Real, claim, cli, conj, exp, imag, real
from lanky.check import check_path
from lanky.functions import pi
from lanky.ledger import Fact, Status
from lanky.oracles.polynomials import PolynomialOracle
from lanky.plugins import registry
from lanky.polynomials import OutsideFragment, TooLong, at_most, scalar
from lanky.prelude import Bool
from lanky.terms import Comparison, Forall, Var, evaluate, exact_reading, forall, render, sum_

a, b, i, n, x, y, z = map(Var, "abinxyz")
f, T = Var("f"), Var("T")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "octant_transform.py"


def ask(goal, guard=None, steps=None, **sorts) -> Fact | None:
    """What the oracle says of ``goal`` for variables of ``sorts``; ``None`` if it says nothing."""
    binders = tuple((Var(name), sort) for name, sort in sorts.items())
    term = Forall(binders, goal, guard) if binders else goal
    fact = Fact(id="claim:asked", kind="claim", statement=render(term), term=term, owner="asked")
    oracle = PolynomialOracle() if steps is None else PolynomialOracle(steps)
    return oracle.establish(fact) if oracle.can_establish(fact) else None


def verdict(goal, guard=None, **sorts) -> str:
    said = ask(goal, guard, **sorts)
    return "nothing" if said is None else said.status.value


# {{{ what holds


@pytest.mark.parametrize("sort", [Nat, Int, Real, Complex])
def test_an_identity_holds_over_every_sort_of_number(sort) -> None:
    assert verdict((a + b) * (a - b) == a**2 - b**2, a=sort, b=sort) == "decided"
    assert verdict((a + b) ** 3 == a**3 + 3 * a**2 * b + 3 * a * b**2 + b**3, a=sort, b=sort) == (
        "decided"
    )


def test_a_float_is_the_binary_number_it_is() -> None:
    assert verdict(0.5 * x + 0.5 * x == x, x=Real) == "decided"
    assert verdict((x + 0.1) - 0.1 == x, x=Real) == "decided"
    assert verdict(0.1 * x == x / 10, x=Real) == "refuted"
    assert verdict(Fraction(1, 10) * x == x / 10, x=Real) == "decided"
    # the sum Python rounded is not the sum of the two numbers
    assert verdict(0.1 * x + 0.2 * x == 0.3 * x, x=Real) == "refuted"
    assert verdict(float("nan") * x == x, x=Real) == "nothing"


def test_a_number_with_more_digits_than_a_float_is_not_rounded() -> None:
    np = pytest.importorskip("numpy")
    long = np.longdouble(1) + np.finfo(np.longdouble).eps
    if float(long) == long:
        pytest.skip("long doubles are doubles here")
    with pytest.raises(OutsideFragment, match="more digits"):
        scalar(long)


def test_parts_of_complex_numbers() -> None:
    assert verdict(conj(z * x) == conj(z) * conj(x), z=Complex, x=Complex) == "decided"
    assert verdict(real(z * conj(z)) == real(z) ** 2 + imag(z) ** 2, z=Complex) == "decided"
    assert verdict(real(z) + 1j * imag(z) == z, z=Complex) == "decided"
    assert verdict(conj(x) == x, x=Real) == "decided"
    wrong = ask(conj(z) == z, z=Complex)
    assert (wrong.status, wrong.provenance["counterexample"]) == (Status.REFUTED, {"z": 1j})


def test_sums_over_a_fixed_range() -> None:
    over = Fn[Fin[4], Real]
    sums = sum_(f(i) for i in Fin[Var("four")])
    assert verdict(sums == f(0) + f(1), f=over) == "nothing"  # nothing says what ``four`` is

    @claim
    def split(f: Fn[Fin[4], Real]) -> sum(f(k) for k in Fin[4]) == (
        sum(f(k) for k in Fin[4] if k % 2 == 0) + f(1) + f(3)
    ):
        pass

    @claim
    def dropped(f: Fn[Fin[4], Real]) -> sum(f(k) for k in Fin[4]) == f(0) + f(1) + f(2):
        pass

    @claim
    def powers(x: Real) -> (1 - x) * sum(x**k for k in Fin[6]) == 1 - x**6:
        pass

    ledger = lanky.check([split, dropped, powers], no_lean=True, no_cas=True)
    said = {fact.owner.rsplit(".", 1)[-1]: fact for fact in claims(ledger)}
    assert {name: fact.status.value for name, fact in said.items()} == {
        "split": "decided", "dropped": "refuted", "powers": "decided",
    }
    assert said["dropped"].provenance["counterexample"] == {"f": [0, 0, 0, 1]}


def test_an_index_of_a_fixed_range_takes_only_its_values() -> None:
    assert verdict(i * (i - 1) == 0, i=Fin[2]) == "decided"
    said = ask(i * (i - 1) == 0, i=Fin[3])
    assert (said.status, said.provenance["counterexample"]) == (Status.REFUTED, {"i": 2})
    # and where it need not be walked, a long range costs nothing
    assert verdict((i + 1) ** 2 == i**2 + 2 * i + 1, i=Fin[10**9]) == "decided"


def test_a_condition_on_fixed_numbers_is_read_as_written() -> None:
    some = ((i > 0) & (i < 2)) | (i == 3)
    assert verdict((i - 1) * (i - 3) == 0, some, i=Fin[5]) == "decided"
    assert verdict((i - 1) * (i - 3) == 0, ~some, i=Fin[5]) == "refuted"
    assert verdict(i == 3, (i != 0) & (1 / i <= Fraction(1, 3)), i=Fin[4]) == "decided"


def test_a_variable_that_hides_another_is_not_mixed_up_with_it() -> None:
    inner = Forall(((x, Real),), x / x == 1)
    assert verdict(inner, x != 0, x=Real) == "assumed"
    inner = Forall(((x, Real),), x == y)
    assert ask(inner, y=Real, x=Real).status is Status.REFUTED


# }}}


# {{{ divisors


def test_a_divisor_has_to_be_known_not_to_be_zero() -> None:
    said = ask(x / x == 1, x=Real)
    assert said.status is Status.ASSUMED
    assert said.provenance["declined"] == (
        "polynomials: it divides by x, and nothing says that is not 0"
    )
    assert verdict(x / x == 1, x != 0, x=Real) == "decided"
    # it holds in Lean, where x / 0 is 0, and has no value in Python
    assert verdict(x / y + z / y == (x + z) / y, x=Real, y=Real, z=Real) == "assumed"
    assert verdict(x**0 == 1, x=Real) == "decided"
    assert verdict(x**-1 * x == 1, x=Real) == "assumed"
    assert verdict((x / x) ** 0 == 1, x=Real) == "assumed"
    assert verdict(x / 0 == x / 0, x=Real) == "assumed"


@pytest.mark.parametrize(
    ("divisor", "guard", "sort"),
    [
        (x, x > 0, Real), (x, x < 0, Real), (x, 0 < x, Int), (x, x >= 1, Int),
        (x, (x > 3) & (y == y), Real), (x * y, (x != 0) & (y != 0), Real), (x, x * y != 0, Real),
        (x**2, x != 0, Complex), (2 * x - 2 * y, x != y, Real), (x - y, y > x, Real),
        (x + y, (x > 0) & (y >= 0), Real), (x + 1, None, Nat), (x + 2 * y, x + 2 * y >= 5, Real),
        (x / y, (x != 0) & (y != 0), Real), (1 + 1 / x, (x > 0) & (1 + 1 / x != 0), Real),
        (x, x == 1, Real),
    ],
)
def test_what_shows_a_divisor_is_not_zero(divisor, guard, sort) -> None:
    left = (a + 1) / divisor - 1 / divisor
    assert verdict(left == a / divisor, guard, a=Real, x=sort, y=sort) == "decided"
    assert verdict(left == (a + 1) / divisor, guard, a=Real, x=sort, y=sort) != "decided"


@pytest.mark.parametrize(
    ("divisor", "guard", "sort"),
    [
        (x, x >= 0, Real), (x, x > -1, Real), (x, x <= 0, Real), (x, x != 1, Real), (x, None, Nat),
        (x, x == 0, Real), (x + y, (x != 0) & (y != 0), Real), (x - 1, None, Nat),
        (x + y, (x >= 0) & (y >= 0), Real), (x - y, (x > 0) & (y > 0), Real),
        (x, (x != 0) | (y != 0), Real), (x + 1, x != 0, Complex), (x, x + y > 0, Real),
        (x + 1, x < 5, Real), (x, x < 1, Real),
    ],
)
def test_what_does_not(divisor, guard, sort) -> None:
    left = (a + 1) / divisor - 1 / divisor
    assert verdict(left == a / divisor, guard, a=Real, x=sort, y=sort) in ("assumed", "nothing")


def test_rational_functions() -> None:
    guard = (x > 0) & (y > 0)
    assert verdict(1 / x + 1 / y == (x + y) / (x * y), guard, x=Real, y=Real) == "decided"
    assert verdict(1 / (1 / x + 1 / y) == x * y / (x + y), guard, x=Real, y=Real) == "assumed"
    assert verdict(1 / (1 / x) == x, guard, x=Real, y=Real) == "decided"
    assert verdict((x**2 - y**2) / (x - y) == x + y, x != y, x=Real, y=Real) == "decided"
    assert verdict((x**2 + y**2) / (x - y) == x + y, x != y, x=Real, y=Real) == "assumed"


# }}}


# {{{ what is refused


def test_what_is_no_equation_of_polynomials_is_left_to_the_others() -> None:
    assert verdict(x**2 >= 0, x=Real) == "nothing"
    assert verdict(exp(x) == exp(x), x=Real) == "nothing"
    assert verdict(abs(x) ** 2 == x**2, x=Real) == "nothing"
    assert verdict(x**n * x == x ** (n + 1), x=Real, n=Nat) == "nothing"
    assert verdict((x**2) ** 0.5 == x, x=Real) == "nothing"
    assert verdict((n + n) // 2 == n, n=Int) == "nothing"
    assert verdict((n + n) % 2 == 0, n=Int) == "nothing"
    assert verdict(x + y == y + x, x=Real) == "nothing"  # nothing binds y
    assert verdict(x == x, x=Bool) == "nothing"
    assert verdict(f == f, f=Fn[Fin[2], Real]) == "nothing"
    assert verdict(f(n) + 1 == 1 + f(n), n=Nat, f=Fn[Nat, Real]) == "nothing"
    assert verdict(f(3) == f(3), f=Fn[Fin[3], Real]) == "nothing"
    assert verdict(forall(f(i) == f(i) for i in Fin[n]), n=Nat, f=Fn[Fin[n], Real]) == "nothing"
    assert verdict(pi * x == x * pi, x=Real) == "nothing"
    assert verdict(Comparison(pi, "==", 3.141592653589793), x=Real) == "nothing"
    # a condition that cannot hold is no polynomial identity: other checkers answer that
    oracle = PolynomialOracle()
    term = Forall(((x, Real),), False, x != x)
    assert not oracle.can_establish(Fact(id="q", kind="hypotheses", statement="", term=term))


def test_integer_division_of_fixed_numbers_rounds_down_as_python_does() -> None:
    down = forall(x * ((i - 3) // 2) + x * ((3 - i) // 2) == -x * (i % 2) for i in Fin[Var("m")])
    assert verdict(down, x=Real, m=Nat) == "nothing"
    assert verdict(x * ((i - 3) // 2) + x * ((4 - i) // 2) == 0 * x, x=Real, i=Fin[5]) == "decided"
    assert verdict(x * ((i - 3) % 2) == x * ((i + 1) % 2), x=Real, i=Fin[5]) == "decided"


def test_an_assumption_the_identity_needs_is_not_used_and_said() -> None:
    # An equational hypothesis that implies the identity IS decided (#287)
    decided = ask(x**2 == y**2, x == y, x=Real, y=Real)
    assert decided is not None and decided.status is Status.DECIDED
    # An inequality assumption that the polynomial oracle cannot discharge is still declined
    said = ask(x**2 == y**2, x <= y, x=Real, y=Real)
    assert said.status is Status.ASSUMED
    assert said.provenance["declined"] == (
        "polynomials: the sides of x**2 == y**2 differ by x**2 - y**2, and only an assumption "
        "could mend that"
    )


def test_a_claim_too_long_to_expand_is_not_settled() -> None:
    said = ask((a + b + x + y + 1) ** 40 == 0, steps=1000, a=Real, b=Real, x=Real, y=Real)
    assert said.provenance["declined"] == (
        "polynomials: not settled: expanding it takes more than 1000 steps"
    )
    with pytest.raises(TooLong), at_most(1000):
        scalar(Var("q") * 3 ** Fraction(1)) ** 10**9

    # nor is one whose counterexample would be a table of ten billion entries
    assert verdict(T[0, 1] == T[1, 0], T=Fn[Fin[10**5], Fin[10**5], Real]) == "assumed"

    @claim
    def long(a: Real, b: Real, x: Real, y: Real) -> (a + b + x + y + 1) ** 40 == (
        (1 + y + x + b + a) ** 40
    ):
        pass

    line = repr(lanky.check(long, no_lean=True, no_cas=True, no_egraph=True))
    assert line == "long is not settled: too long to expand here, but true at all 200 points " + (
        "tried here."
    )


# }}}


# {{{ a point for what is false


@pytest.mark.parametrize(
    ("goal", "sorts"),
    [
        ((a + b) ** 2 == a**2 + b**2, dict(a=Real, b=Real)),
        (a * (a - 1) * (a - 2) * (a - 3) == 0, dict(a=Nat)),
        ((a - b) * (a + b - 7) * a == 0, dict(a=Int, b=Int)),
        (a == a + Fraction(1, 10**30), dict(a=Real)),
        ((1 + 1j) * z == 2 * z, dict(z=Complex)),
        (T[0, 1] * T[1, 0] == T[0, 0] * T[1, 1], dict(T=Fn[Fin[2], Fin[2], Int])),
        (1 / (n + 1) == 1, dict(n=Nat)),
    ],
)
def test_a_false_equation_comes_with_a_point_that_breaks_it(goal, sorts) -> None:
    said = ask(goal, **sorts)
    assert said.status is Status.REFUTED
    point = said.provenance["counterexample"]
    if "T" in point:
        point = {"T": {(r, c): row[c] for r, row in enumerate(point["T"]) for c in range(2)}}
    with exact_reading():
        assert evaluate(goal, dict(point)) is False


def test_a_point_the_evaluator_does_not_confirm_refutes_nothing(monkeypatch) -> None:
    monkeypatch.setattr("lanky.oracles.polynomials.evaluate", lambda term, context: True)
    assert ask(x == x + 1, x=Real) is None


# }}}


# {{{ in a check


def test_it_stands_after_lean_and_before_the_heuristics() -> None:
    names = [oracle.name for oracle in registry.sorted_oracles()]
    ours = names.index("polynomials")
    assert names.index("lean") < ours < names.index("cas") < names.index("property-test")
    assert PolynomialOracle().trust_class() == "decision-procedure"


def test_lean_answers_first(mathlib_project, monkeypatch) -> None:
    """With Mathlib, the same line says that Lean proved it."""
    if mathlib_project is None:
        pytest.skip("requires a Mathlib project")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)

    @claim
    def squares(a: Real, b: Real) -> (a + b) * (a - b) == a**2 - b**2:
        pass

    assert repr(lanky.check(squares)) == "squares holds: Lean proved it."


def test_the_example_holds_without_lean_and_without_sympy(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    ledger = check_path(EXAMPLE)
    assert [str(ledger.sentence(fact)) for fact in claims(ledger)] == [
        f"{name} holds: exact algebra decided it."
        for name in (
            "three_passes",
            "twice_is_eight_times",
            "a_turn_only_moves_entries",
            "half_a_turn_only_changes_signs",
            "sectoral_harmonic",
        )
    ]


def test_a_claim_that_holds_is_not_said_to_lack_lean(monkeypatch, capsys) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    assert cli.main(["check", "--table", str(EXAMPLE)]) == 0
    printed = capsys.readouterr().out
    assert "10 facts: 5 decided, 5 tested" in printed
    assert "WITHOUT" not in printed


@pytest.mark.parametrize(
    ("right", "wrong", "broken"),
    [
        ("q[i - bit] - q[i]", "q[i] - q[i - bit]", "three_passes"),
        ("for bit in (1, 2, 4)", "for bit in (1, 2)", "three_passes"),
        ("== 8 * q[i]", "== 4 * q[i]", "twice_is_eight_times"),
        ("(-1, 0, 0))", "(1, 0, 0))", "a_turn_only_moves_entries"),
        ("T[k][m] * TURN[j][m]", "T[m][k] * TURN[j][m]", "a_turn_only_moves_entries"),
        ("- 3 * y**2", "- 3.0000000000000004 * y**2", "sectoral_harmonic"),
    ],
)
def test_a_wrong_sign_or_entry_in_the_example_is_caught(
    tmp_path, monkeypatch, right, wrong, broken
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    text = EXAMPLE.read_text(encoding="utf-8")
    assert text.count(right) == 1
    path = tmp_path / "wrong.py"
    path.write_text(text.replace(right, wrong), encoding="utf-8")
    said = {fact.owner: fact for fact in claims(check_path(path))}
    assert (said[broken].status, said[broken].decided_by) == (Status.REFUTED, "polynomials")


def test_there_is_one_polynomial_class() -> None:
    rules = (EXAMPLE.parent / "layer_potentials.py").read_text(encoding="utf-8")
    assert "from lanky.polynomials import" in rules
    assert "class Poly" not in rules


# }}}
