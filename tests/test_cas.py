"""The CAS oracle and its bridge: identities sympy simplifies to zero, read strictly.

sympy is the ``cas`` extra and not a dependency, so everything here that needs
it asks for the ``cas`` fixture (see ``conftest.py``), which switches the
oracle on for the test and skips where sympy is not installed. What holds
without sympy, that lanky imports without it and says why the oracle is not
there, is tested without the fixture.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from fractions import Fraction

import pytest

from conftest import claims
from lanky import cli
from lanky.cas import Untranslatable, equations, from_sympy, symbol_for, to_sympy
from lanky.check import check_path
from lanky.ledger import Fact, Status
from lanky.oracles.cas import CasOracle, _deadline
from lanky.plugins import registry
from lanky.prelude import Bool, Complex, Fin, Int, Nat, Real, Sort
from lanky.terms import (
    Comparison,
    Elementary,
    Forall,
    LogicalAnd,
    Quotient,
    Var,
    abs_,
    exp,
    log,
    render,
    sqrt,
    structurally_equal,
)

x, y, z, n = Var("x"), Var("y"), Var("z"), Var("n")


def fact_of(term, owner: str = "claim") -> Fact:
    """A fact with ``term``, as a theory would hand it to the oracles."""
    statement = render(term)
    return Fact(id=f"claim:{owner}", kind="claim", statement=statement, term=term, owner=owner)


def write(tmp_path, body: str) -> str:
    """A file of theorems, with the imports every one of them needs."""
    path = tmp_path / "identities.py"
    path.write_text(
        "from __future__ import annotations\n\n"
        "from lanky import abs_, exp, log, sqrt, claim\n"
        "from lanky.prelude import Complex, Fin, Fn, Nat, Real\n\n" + body,
        encoding="utf-8",
    )
    return str(path)


# {{{ without sympy


def test_lanky_imports_without_importing_sympy() -> None:
    """The oracle is registered with lanky, and sympy is imported on the first fact."""
    code = "import sys, lanky; print('sympy' in sys.modules)"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "False"


def test_a_statement_of_another_shape_is_refused_before_sympy_is_imported(cas) -> None:
    """An order, or a sum, costs a check nothing for the oracle's being installed."""
    code = (
        "import sys\n"
        "from lanky.ledger import Fact\n"
        "from lanky.oracles.cas import CasOracle\n"
        "from lanky.prelude import Real\n"
        "from lanky.terms import Forall, Var\n"
        "x = Var('x')\n"
        "term = Forall(((x, Real),), x <= x + 1)\n"
        "fact = Fact(id='t', kind='theorem', statement='', term=term)\n"
        "print(CasOracle().can_establish(fact), 'sympy' in sys.modules)\n"
        "term = Forall(((x, Real),), x + x == 2 * x)\n"
        "fact = Fact(id='t', kind='theorem', statement='', term=term)\n"
        "print(CasOracle().can_establish(fact), 'sympy' in sys.modules)\n"
        "print(CasOracle().establish(fact).status.value, 'sympy' in sys.modules)\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    # an equation is taken on its shape alone, and sympy is imported to decide it (#77)
    assert run.stdout.split() == ["False", "False", "True", "False", "decided", "True"]


def test_the_oracle_is_registered_as_a_heuristic() -> None:
    """Between Lean, the kernel, and the property tester, the test."""
    import lanky  # noqa: F401 - registers the built-in oracles

    names = [oracle.name for oracle in registry.sorted_oracles()]
    assert names.index("lean") < names.index("cas") < names.index("property-test")
    (oracle,) = [oracle for oracle in registry.oracles if oracle.name == "cas"]
    assert isinstance(oracle, CasOracle)
    assert oracle.trust_class() == "heuristic"


def test_the_oracle_says_why_it_is_not_there(monkeypatch) -> None:
    """Switched off by the variable, or with no sympy to ask."""
    monkeypatch.setenv("LANKY_CAS_DISABLE", "1")
    assert CasOracle().availability() == (False, "disabled by LANKY_CAS_DISABLE")
    monkeypatch.delenv("LANKY_CAS_DISABLE")
    monkeypatch.setattr("lanky.oracles.cas.find_spec", lambda name: None)
    assert CasOracle().availability() == (
        False,
        'sympy is not installed (pip install "lanky[cas]")',
    )


def test_a_check_without_the_oracle_reads_as_it_did(tmp_path, monkeypatch) -> None:
    """With the oracle off, an identity sympy decides is the property tester's, as before."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = write(
        tmp_path, "@claim\ndef double(x: Real) -> exp(x) + exp(x) == 2 * exp(x):\n    pass\n"
    )
    (fact,) = claims(check_path(path))
    assert (fact.status, fact.decided_by) == (Status.TESTED, "property-test")
    assert "declined" not in fact.provenance


# }}}


# {{{ lanky to sympy


def test_each_sort_is_a_symbol_with_what_it_grants(cas) -> None:
    """A real symbol for ``Real``, and integers that are not negative for ``Nat`` and ``Fin``.

    A refinement is read as its sort, and the exactness class changes nothing.
    """
    assert symbol_for("x", Real).is_real is True
    assert symbol_for("x", Real.exact).is_real is True
    assert symbol_for("z", Complex).is_real is None
    assert symbol_for("k", Int).is_integer is True
    assert symbol_for("k", Int).is_nonnegative is None
    for domain in (Nat, Fin[n], Nat & (n > 2)):
        symbol = symbol_for("k", domain)
        assert (symbol.is_integer, symbol.is_nonnegative) == (True, True)


@pytest.mark.parametrize("domain", [Bool, Sort("Operator"), "C2Boundary"])
def test_a_sort_that_is_not_a_set_of_numbers_is_refused(cas, domain) -> None:
    """An operator need not commute, so a simplifier may not treat it as a number."""
    with pytest.raises(Untranslatable, match="not a set of numbers"):
        symbol_for("s", domain)


def test_numbers_cross_exactly(cas) -> None:
    """A float is the rational it holds, as the tester and the Lean printer read it."""
    sympy = cas
    assert to_sympy(3, {}) == sympy.Integer(3)
    assert to_sympy(Fraction(-2, 6), {}) == sympy.Rational(-1, 3)
    assert to_sympy(0.1, {}) == sympy.Rational(3602879701896397, 36028797018963968)
    assert to_sympy(1j, {}) == sympy.I
    assert to_sympy(0.5 - 2j, {}) == sympy.Rational(1, 2) - 2 * sympy.I
    for value in (True, float("inf"), float("nan"), "1", None):
        with pytest.raises(Untranslatable):
            to_sympy(value, {})


def test_arithmetic_and_the_elementary_functions_cross(cas) -> None:
    sympy = cas
    sx = symbol_for("x", Real)
    term = abs_(x) + exp(x) * log(x**2 + 1) / sqrt(abs_(x)) - x**3
    assert to_sympy(term, {"x": sx}) == (
        sympy.Abs(sx) + sympy.exp(sx) * sympy.log(sx**2 + 1) / sympy.sqrt(sympy.Abs(sx)) - sx**3
    )


@pytest.mark.parametrize(
    "term",
    [log(x), sqrt(x), sqrt(x - 1), log(-1 + 0 * x), sqrt(abs_(x) - 1), sqrt(sqrt(x**2) - x)],
)
def test_a_real_logarithm_or_square_root_of_what_may_be_negative_is_refused(cas, term) -> None:
    """Below zero sympy's value is complex, Python's math raises and Mathlib's is real.

    So the argument has to be one sympy can show is not negative, under what
    the sorts grant: ``x**2 + 1``, ``abs(x)``, a natural.
    """
    with pytest.raises(Untranslatable, match="sympy cannot show is not negative"):
        to_sympy(term, {"x": symbol_for("x", Real)})


def test_a_logarithm_or_square_root_crosses_where_its_argument_is_not_negative(cas) -> None:
    """A real argument sympy sees is not negative, and any complex one, which is ``cmath``'s."""
    sympy = cas
    sx, sn, sz = symbol_for("x", Real), symbol_for("n", Nat), symbol_for("z", Complex)
    symbols = {"x": sx, "n": sn, "z": sz}
    assert to_sympy(sqrt(x**2), symbols) == sympy.Abs(sx)
    assert to_sympy(log(exp(x)), symbols) == sx
    assert to_sympy(sqrt(n) + log(n), symbols) == sympy.sqrt(sn) + sympy.log(sn)
    assert to_sympy(log(sqrt(x**2 + 1)), symbols) == sympy.log(sympy.sqrt(sx**2 + 1))
    assert to_sympy(sqrt(z) + log(z), symbols) == sympy.sqrt(sz) + sympy.log(sz)


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        (x // 2, "floor division"),
        (x % 2, "remainder"),
        (Var("f")(x), "a family applied to an argument"),
        (Var("a")[x], "a subscript"),
        ((x > 1) + 1, "a proposition used as a number"),
        (y + 1, "y is not bound by a quantifier"),
    ],
)
def test_what_the_bridge_does_not_take_is_refused_with_the_reason(cas, term, reason) -> None:
    with pytest.raises(Untranslatable, match=reason):
        to_sympy(term, {"x": symbol_for("x", Real)})


def test_equations_are_read_through_conjunctions_and_universals(cas) -> None:
    """The binders give the symbols, nested ones included, and the guards are not read."""
    term = Forall(
        ((x, Real),),
        LogicalAnd((x + x == 2 * x, Forall(((n, Nat),), x**n == x**n, n > 3))),
        x > 0,
    )
    first, second = equations(term)
    assert first.left.free_symbols == {symbol_for("x", Real)}
    assert {symbol.name for symbol in second.left.free_symbols} == {"x", "n"}
    assert structurally_equal(second.term, x**n == x**n)


@pytest.mark.parametrize(
    "term",
    [
        Forall(((x, Real),), x <= x + 1),
        Forall(((x, Real),), x != x + 1),
        Forall(((x, Real),), (x == 1) | (x == 2)),
        Forall(((x, Real),), ~(x == 1)),
        LogicalAnd(()),
    ],
)
def test_a_statement_that_asserts_no_equation_is_refused(cas, term) -> None:
    with pytest.raises(Untranslatable):
        equations(term)


# }}}


# {{{ sympy to lanky


def test_a_sympy_expression_becomes_lanky_terms(cas) -> None:
    """Rationals as fractions, negative powers as quotients, half powers as square roots."""
    sympy = cas
    sx, sy = sympy.symbols("x y", real=True)
    assert from_sympy(sympy.Rational(3, 4)) == Fraction(3, 4)
    assert from_sympy(sympy.Integer(5)) == 5
    assert from_sympy(sympy.I) == 1j
    assert structurally_equal(from_sympy(sympy.E), Elementary("exp", 1))
    assert structurally_equal(from_sympy(sympy.sqrt(sx)), Elementary("sqrt", x))
    assert structurally_equal(from_sympy(1 / sympy.sqrt(sx)), Quotient(1, Elementary("sqrt", x)))
    assert structurally_equal(from_sympy(sx ** sympy.Rational(3, 2)), Elementary("sqrt", x) ** 3)
    term = from_sympy(-2 * sx / (sx**2 + sy**2))
    assert isinstance(term, Quotient)
    assert render(term) == "-2*x / (x**2 + y**2)"
    assert render(from_sympy(sx - 2 * sy - sx * sy / 3)) == "x - 2*y - 1/3*x*y"
    assert structurally_equal(from_sympy(sympy.Eq(sx, sy)), Comparison(x, "==", y))
    named = Var("x")
    assert from_sympy(sx, {"x": named}) is named


@pytest.mark.parametrize("expression", ["EulerGamma", "Float(0.1)", "gamma(x)", "oo", "zoo"])
def test_what_has_no_lanky_counterpart_is_refused(cas, expression) -> None:
    sympy = cas
    with pytest.raises(Untranslatable):
        from_sympy(sympy.sympify(expression, locals={"x": sympy.Symbol("x")}))


def test_a_function_of_the_library_is_handed_back_by_name(cas) -> None:
    x = cas.Symbol("x", real=True)
    assert render(from_sympy(cas.sin(x))) == "sin(x)"
    assert render(from_sympy(cas.pi)) == "pi"


def test_a_fully_substituted_sympy_expression_has_its_numeric_value(cas) -> None:
    sx, sy = cas.symbols("x y", real=True)
    expression = sx**2 / (3 * sy)
    assert from_sympy(expression, {"x": Fraction(1, 2), "y": 2}) == Fraction(1, 24)
    assert from_sympy(cas.Eq(sx, sy), {"x": 1, "y": 2}) is False
    assert isinstance(from_sympy(expression, {"x": 2}), Quotient)


def test_a_plain_claim_can_compare_cas_coefficients_through_a_literal_order(
    cas, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "coefficients.py"
    path.write_text(
        "from __future__ import annotations\nfrom sympy import Symbol\n"
        "from lanky import claim\nfrom lanky.cas import from_sympy\n"
        "from lanky.prelude import Real\n"
        "sx = Symbol('x')\ncoefficients = (sx, sx**2 / 2)\n"
        "def coefficient(i, x): return from_sympy(coefficients[i], {'x': x})\n"
        "@claim\ndef series(x: Real) -> all(coefficient(i, x) == (x if i == 0 else x**2 / 2) "
        "for i in range(2)): pass\n",
        encoding="utf-8",
    )
    ledger = check_path(path)
    (reading,) = [fact for fact in ledger if fact.is_reading]
    assert reading.status is Status.TESTED, reading.provenance
    assert not any(fact.status is Status.REFUTED for fact in ledger)


def test_a_round_trip_keeps_the_expression(cas) -> None:
    """sympy to lanky and back is the same sympy expression, up to sympy's own normal form."""
    sympy = cas
    sx, sy = sympy.symbols("x y", real=True)
    symbols = {"x": sx, "y": sy}
    for expression in (
        (sx**2 - sy**2) / (sx**2 + sy**2) ** 3,
        sympy.log(sympy.sqrt(sx**2 + sy**2)),
        sympy.exp(-sx) * sympy.Abs(sy) - sympy.Rational(1, 3) * sympy.I,
        24 * sx * sy * (sx - sy) * (sx + sy) / (sx**2 + sy**2) ** 4,
    ):
        assert sympy.simplify(to_sympy(from_sympy(expression), symbols) - expression) == 0
        assert to_sympy(from_sympy(expression), symbols) == expression


# }}}


# {{{ the oracle


def test_an_identity_sympy_simplifies_to_zero_is_decided(cas) -> None:
    """``decided``, by ``cas``, with how many equations and which sympy."""
    oracle = CasOracle()
    term = Forall(((x, Real), (y, Real)), exp(x + y) == exp(x) * exp(y))
    fact = fact_of(term)
    assert oracle.can_establish(fact)
    result = oracle.establish(fact)
    assert (result.status, result.decided_by) == (Status.DECIDED, "cas")
    assert result.provenance["cas_equations"] == 1
    assert result.provenance["cas_version"] == f"sympy {cas.__version__}"


def test_a_difference_left_over_is_a_decline_and_not_a_refutation(cas) -> None:
    """sympy may not see an identity, so what it leaves is no counterexample."""
    oracle = CasOracle()
    fact = fact_of(Forall(((x, Real),), x + 1 == x))
    result = oracle.establish(fact)
    assert result.status is Status.ASSUMED
    assert result.provenance["declined"] == (
        "cas: sympy simplifies the difference of the sides of x + 1 == x to 1, not 0"
    )


def test_a_conjunction_is_decided_equation_by_equation(cas) -> None:
    oracle = CasOracle()
    good = Forall(((x, Real),), LogicalAnd((x + x == 2 * x, x * x == x**2)))
    assert oracle.establish(fact_of(good)).provenance["cas_equations"] == 2
    bad = Forall(((x, Real),), LogicalAnd((x + x == 2 * x, x * x == 2 * x)))
    declined = oracle.establish(fact_of(bad)).provenance["declined"]
    assert "x*x == 2*x" in declined
    assert "to x**2 - 2*x, not 0" in declined or "to x*(x - 2), not 0" in declined


def test_a_variable_is_read_with_its_sort(cas) -> None:
    """``sqrt(x**2)`` is ``abs(x)`` for a real ``x`` and a natural, and not for a complex one."""
    oracle = CasOracle()
    real = oracle.establish(fact_of(Forall(((x, Real),), sqrt(x**2) == abs_(x))))
    assert real.status is Status.DECIDED
    natural = oracle.establish(fact_of(Forall(((n, Nat),), sqrt(n**2) == n)))
    assert natural.status is Status.DECIDED
    complex_ = oracle.establish(fact_of(Forall(((z, Complex),), sqrt(z**2) == abs_(z))))
    assert complex_.status is Status.ASSUMED
    assert complex_.provenance["declined"].startswith("cas: sympy simplifies the difference")


def test_a_statement_with_no_value_in_python_is_not_decided(cas) -> None:
    """``x * sqrt(-1) == x * 1j`` holds to sympy, has no value in Python, and is false in Lean.

    ``sqrt(x)**2 == x`` over ``Real`` holds where Python gives it a value, and
    to sympy, and is false in Lean below zero. Neither is taken: the decision
    would be made in a reading of sympy's own.
    """
    oracle = CasOracle()
    for term in (
        Forall(((x, Real),), x * sqrt(-1 + 0 * x) == x * 1j),
        Forall(((x, Real),), sqrt(x) ** 2 == x),
        Forall(((x, Real),), exp(log(x)) == x),
        Forall(((x, Real), (y, Real)), sqrt(x) * sqrt(y) == sqrt(x * y)),
    ):
        # whether the argument may be negative is sympy's to say, so it is
        # said in the translation, within the deadline (#77), and declined
        fact = fact_of(term)
        assert oracle.can_establish(fact)
        result = oracle.establish(fact)
        assert result.status is Status.ASSUMED
        assert "sympy cannot show is not negative" in result.provenance["declined"]
    natural = oracle.establish(fact_of(Forall(((n, Nat),), sqrt(n) ** 2 == n)))
    assert (natural.status, natural.decided_by) == (Status.DECIDED, "cas")


def test_the_hypotheses_are_not_read(cas) -> None:
    """``sqrt(x**2) == x`` holds where ``x > 0``, and is declined: an identity is asked for."""
    oracle = CasOracle()
    fact = fact_of(Forall(((x, Real),), sqrt(x**2) == x, x > 0))
    assert oracle.establish(fact).status is Status.ASSUMED


def test_what_the_bridge_refuses_is_not_taken(cas) -> None:
    """Not taken at all, so nothing is recorded: the fact is left to the weaker oracles."""
    oracle = CasOracle()
    for term in (
        Forall(((x, Real),), x <= x + 1),
        Forall(((n, Nat),), n // 2 == n // 2),
        Forall(((Var("f"), "Fn"),), Var("f")(x) == Var("f")(x)),
        True,
        None,
    ):
        assert not oracle.can_establish(fact_of(term))


def test_the_deadline_declines_a_simplification_that_runs_long(cas, monkeypatch) -> None:
    """A fact gets its seconds, and is declined when they run out, as a Lean attempt is."""

    def slow(expression):
        time.sleep(30)
        return expression

    monkeypatch.setattr(cas, "simplify", slow)
    started = time.monotonic()
    result = CasOracle(timeout=0.2).establish(fact_of(Forall(((x, Real),), x == x)))
    assert time.monotonic() - started < 10
    assert result.status is Status.ASSUMED
    assert result.provenance["declined"] == "cas: sympy did not finish within 0.2 s"
    assert result.provenance["timed_out"] == ["cas: sympy did not finish within 0.2 s"]


def test_a_deadline_set_around_the_oracle_is_raised_again(cas, monkeypatch) -> None:
    """The oracle's deadline is its own: an outer one's expiry is its caller's, and not a decline.

    Under a deadline set around it, the oracle's own sets no timer, and the
    outer one's ``Expired`` was taken for sympy running out of time, so the
    caller's cancellation came back as a fact declined (Codex, #109).
    """
    from lanky.deadline import Expired, deadline

    def slow(expression):
        time.sleep(30)
        return expression

    monkeypatch.setattr(cas, "simplify", slow)
    outer = object()
    started = time.monotonic()
    with pytest.raises(Expired) as raised, deadline(0.2, outer):
        CasOracle(timeout=60).establish(fact_of(Forall(((x, Real),), x == x)))
    assert raised.value.owner is outer
    assert time.monotonic() - started < 10


def test_the_deadline_covers_the_translation(cas, monkeypatch) -> None:
    """#77: sympy's constructors evaluate as they build, and that is inside the deadline now.

    The statement was translated twice before the timer was armed, once by
    ``can_establish`` to see whether the oracle could take it, and once by
    ``establish``, so a translation that ran long ran outside the per-fact
    limit. ``can_establish`` reads the shape alone, and translates nothing.
    """
    import lanky.cas

    def slow(expr, symbols):
        time.sleep(5)
        raise AssertionError("the translation was not cut short")

    monkeypatch.setattr(lanky.cas, "to_sympy", slow)
    fact = fact_of(Forall(((x, Real),), x + x == 2 * x))
    started = time.monotonic()
    assert CasOracle(timeout=0.2).can_establish(fact)
    result = CasOracle(timeout=0.2).establish(fact)
    assert time.monotonic() - started < 3
    assert result.status is Status.ASSUMED
    assert result.provenance["declined"] == (
        "cas: sympy did not finish translating the statement within 0.2 s"
    )


def test_the_shape_is_checked_without_building_anything(cas, monkeypatch) -> None:
    """What refuses a side is its nodes and its variables' sorts, read without sympy (#77)."""
    import lanky.cas
    from lanky.cas import check_shape

    def refused(expr, symbols):
        raise AssertionError("translated")

    monkeypatch.setattr(lanky.cas, "to_sympy", refused)
    (found,) = check_shape(Forall(((x, Real),), exp(x) * abs_(x) / 2 == x**Fraction(1, 2)))
    ((bound, domain),) = found[1]
    assert bound is x and domain is Real
    for term, reason in (
        (Forall(((x, Real),), x // 2 == x), "floor division"),
        (Forall(((x, Real),), Var("f")(x) == x), "a family applied to an argument"),
        (Forall(((x, Real),), y == x), "y is not bound by a quantifier"),
        (Forall(((x, Bool),), x == x), "not a set of numbers"),
        (Forall(((x, Real),), x == float("inf")), "not a finite number"),
        (Forall(((x, Real),), x <= x), "not an equation"),
    ):
        with pytest.raises(Untranslatable, match=reason):
            check_shape(term)
        assert not CasOracle().can_establish(fact_of(term))


def test_the_deadline_reads_the_variable(cas, monkeypatch) -> None:
    """When the fact is offered, so that a variable set after lanky is imported counts."""
    monkeypatch.delenv("LANKY_CAS_TIMEOUT", raising=False)
    assert CasOracle()._seconds() == 60
    monkeypatch.setenv("LANKY_CAS_TIMEOUT", "7.5")
    assert CasOracle()._seconds() == 7.5
    assert CasOracle(timeout=3)._seconds() == 3
    monkeypatch.setenv("LANKY_CAS_TIMEOUT", "a minute")
    result = CasOracle().establish(fact_of(Forall(((x, Real),), x == x)))
    assert result.provenance["declined"] == (
        "cas: LANKY_CAS_TIMEOUT is 'a minute', which is not a finite number of seconds"
    )


@pytest.mark.parametrize("given", ["nan", "inf", "-inf"])
def test_a_deadline_that_is_not_finite_is_declined_and_leaves_sigalrm_alone(
    cas, monkeypatch, given
) -> None:
    """``float`` reads ``nan`` and ``inf``, which no timer takes.

    The handler the oracle installs for its deadline used to stay installed
    when the timer refused the value, so a later ``SIGALRM`` meant for
    someone else raised the oracle's ``_Expired``.
    """
    import signal

    before = signal.getsignal(signal.SIGALRM)
    monkeypatch.setenv("LANKY_CAS_TIMEOUT", given)
    result = CasOracle().establish(fact_of(Forall(((x, Real),), x == x)))
    assert result.provenance["declined"] == (
        f"cas: LANKY_CAS_TIMEOUT is {given!r}, which is not a finite number of seconds"
    )
    assert signal.getsignal(signal.SIGALRM) is before


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), 1e300])
def test_a_deadline_the_timer_will_not_take_is_none(cas, seconds) -> None:
    """The block runs without one, and the ``SIGALRM`` handler is the one there was."""
    import signal

    before = signal.getsignal(signal.SIGALRM)
    with _deadline(seconds):
        assert signal.getsignal(signal.SIGALRM) is before
        assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) is before
    result = CasOracle(timeout=seconds).establish(fact_of(Forall(((x, Real),), x == x)))
    assert (result.status, result.decided_by) == (Status.DECIDED, "cas")
    assert signal.getsignal(signal.SIGALRM) is before


def test_a_deadline_that_expires_as_its_block_ends_puts_the_handler_back(monkeypatch) -> None:
    """A ``SIGALRM`` between the block's end and the timer's stop raises there.

    The handler then ran in the ``finally`` that stops the timer, and the
    line after it, which puts the handler there was back, never ran: the
    deadline's own handler stayed installed, and the next ``SIGALRM``,
    meant for someone else, raised its :class:`lanky.deadline.Expired`.
    """
    import signal

    from lanky.deadline import Expired, deadline

    real = signal.setitimer

    def setitimer(which, seconds, *rest):
        answer = real(which, seconds, *rest)
        if seconds == 0:
            # the timer went off as the block ended, and its handler runs now
            signal.getsignal(signal.SIGALRM)(signal.SIGALRM, None)
        return answer

    monkeypatch.setattr(signal, "setitimer", setitimer)
    before = signal.getsignal(signal.SIGALRM)
    owner = object()
    with pytest.raises(Expired) as raised, deadline(60, owner):
        pass
    assert raised.value.owner is owner
    assert signal.getsignal(signal.SIGALRM) is before
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0


def test_no_deadline_off_the_main_thread_or_over_another_timer(cas) -> None:
    """The interval timer is the process's: the oracle leaves it alone where it cannot own it."""
    import signal

    found = []

    def run() -> None:
        with _deadline(0.01):
            time.sleep(0.05)
        found.append(CasOracle(timeout=1).establish(fact_of(Forall(((x, Real),), x == x))))

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(30)
    assert found and found[0].status is Status.DECIDED

    signal.setitimer(signal.ITIMER_REAL, 100)
    try:
        with _deadline(0.01):
            time.sleep(0.05)
        assert signal.getitimer(signal.ITIMER_REAL)[0] > 90
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def test_a_simplifier_that_raises_declines(cas, monkeypatch) -> None:
    def broken(expression):
        raise RecursionError("too deep")

    monkeypatch.setattr(cas, "simplify", broken)
    result = CasOracle().establish(fact_of(Forall(((x, Real),), x == x)))
    assert result.provenance["declined"] == "cas: sympy raised RecursionError: too deep"


# }}}


# {{{ in a check


def test_a_check_decides_an_identity_and_says_it_is_a_heuristic(
    cas, tmp_path, monkeypatch, capsys
) -> None:
    """The row reads ``decided (heuristic)  cas``, and the property tester still samples it."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = write(
        tmp_path,
        "@claim\n"
        "def product(x: Real, y: Real) -> exp(x + y) == exp(x) * exp(y):\n"
        "    pass\n\n\n"
        "@claim\n"
        "def order(x: Real) -> x <= x + 1:\n"
        "    pass\n",
    )
    product, order = claims(check_path(path))
    assert (product.status, product.decided_by) == (Status.DECIDED, "cas")
    assert product.provenance["trust_class"] == "heuristic"
    assert (order.status, order.decided_by) == (Status.TESTED, "property-test")
    assert "declined" not in order.provenance
    assert cli.main(["check", "--table", path, "--verbose"]) == 0
    printed = capsys.readouterr().out
    assert f"cas (heuristic): available (sympy {cas.__version__})" in printed
    rows = [line for line in printed.splitlines() if "product" in line and "|-" in line]
    # the decision rests on the claim's reading, which the draws tested (#91)
    assert rows[-1].startswith("decided (heuristic)  tested     cas ")


def test_a_check_leaves_a_square_root_of_what_may_be_negative_to_the_tester(
    cas, tmp_path, monkeypatch
) -> None:
    """Over ``Real`` the row is the tester's, as without the oracle; over ``Nat``, sympy's."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = write(
        tmp_path,
        "@claim\n"
        "def real(x: Real) -> sqrt(x) ** 2 == x:\n"
        "    pass\n\n\n"
        "@claim\n"
        "def nowhere(x: Real) -> x * sqrt(-1 + 0 * x) == x * 1j:\n"
        "    pass\n\n\n"
        "@claim\n"
        "def natural(n: Nat) -> sqrt(n) ** 2 == n:\n"
        "    pass\n",
    )
    real, nowhere, natural = claims(check_path(path))
    assert (real.status, real.decided_by) == (Status.TESTED, "property-test")
    assert (nowhere.status, nowhere.decided_by) == (Status.ASSUMED, None)
    # taken on its shape and declined in the translation (#77), with the reason
    for fact in (real, nowhere):
        assert "sympy cannot show is not negative" in fact.provenance["declined"]
    assert (natural.status, natural.decided_by) == (Status.DECIDED, "cas")


def test_a_check_with_the_oracle_off_says_so(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("LANKY_CAS_DISABLE", "1")
    path = write(
        tmp_path, "@claim\ndef double(x: Real) -> exp(x) + exp(x) == 2 * exp(x):\n    pass\n"
    )
    assert cli.main(["check", "--table", path, "--verbose"]) == 0
    assert "cas (heuristic): unavailable: disabled by LANKY_CAS_DISABLE" in capsys.readouterr().out


def test_a_counterexample_overrules_a_wrong_simplification(cas, tmp_path, monkeypatch) -> None:
    """A simplifier that took every difference to zero is overruled by the tester's draw."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    monkeypatch.setattr(cas, "simplify", lambda expression: 0)
    path = write(tmp_path, "@claim\ndef wrong(x: Real) -> exp(x) + 1 == exp(x):\n    pass\n")
    (fact,) = claims(check_path(path))
    assert (fact.status, fact.decided_by) == (Status.REFUTED, "property-test")
    assert fact.provenance["overruled"] == "cas, a heuristic, decided it"


def test_a_decline_is_kept_when_the_tester_settles_the_fact(cas, tmp_path, monkeypatch) -> None:
    """Sympy leaves ``1``, and the tester refutes the claim, with the decline kept."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = write(tmp_path, "@claim\ndef off_by_one(x: Real) -> exp(x) + 1 == exp(x):\n    pass\n")
    (fact,) = claims(check_path(path))
    assert (fact.status, fact.decided_by) == (Status.REFUTED, "property-test")
    assert fact.provenance["declined"] == (
        "cas: sympy simplifies the difference of the sides of "
        "exp(x) + 1 == exp(x) to 1, not 0"
    )


# }}}
