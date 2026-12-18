# ruff: noqa: F821 - parameters are in scope in Lanky annotations
"""A declared numerical function, its independent Lean variable and cited recurrences."""

from __future__ import annotations

from fractions import Fraction

import pytest

from lanky import Fn, Int, Real, Undecided, Var, claim, evaluate, opaque, render
from lanky.cas import Untranslatable, simplify_difference, to_sympy
from lanky.lean import claim_statement
from lanky.terms import exact_reading


def test_numerical_and_exact_readers():
    f = opaque("f", 1, evaluate=lambda x: 2 * x, signature=Fn[Real, Real])
    assert f(3) == 6
    assert render(f(Var("x"))) == "f(x)"
    with exact_reading():
        assert evaluate(f(Var("x")), {"x": Fraction(2, 3)}) == Fraction(4, 3)
        approximate = opaque("f", 1, evaluate=lambda x: 0.1)
        with pytest.raises(Undecided, match="approximation"):
            evaluate(approximate(Var("x")), {"x": 0})
    with pytest.raises(TypeError, match="takes 1"):
        f(1, 2)
    with pytest.raises(TypeError, match="2 arguments"):
        opaque("f", 2, signature=Fn[Real, Real])


def test_explicit_sympy_metadata_and_unknown_sympy_meanings():
    mp = pytest.importorskip("mpmath")
    sympy = pytest.importorskip("sympy")
    h = opaque("H", 2, evaluate=mp.hankel1, sympy_name="hankel1", expand_func=True)
    x, sx = Var("x"), sympy.Symbol("x")
    assert h(0, 1) == mp.hankel1(0, 1)
    assert to_sympy(h(0, x), {"x": sx}) == sympy.hankel1(0, sx)
    assert h.expand_func is True
    # General metadata works for any SymPy special function, not just hankel1
    j = opaque(
        "J", 2, evaluate=mp.besselj, signature=Fn[Int, Real, Real], sympy_name="besselj"
    )
    assert to_sympy(j(0, x), {"x": sx}) == sympy.besselj(0, sx)
    impostor = opaque("hankel1", 2, evaluate=lambda n, z: 0)
    with pytest.raises(Untranslatable, match="no declared SymPy"):
        to_sympy(impostor(0, x), {"x": sx})
    with exact_reading(), pytest.raises(Undecided, match="enclosure"):
        evaluate(h(0, x), {"x": 1})
    with pytest.raises(ValueError, match="Python identifier"):
        opaque("bad", 1, sympy_name="not valid")
    with pytest.raises(TypeError, match="bool"):
        opaque("bad", 1, expand_func="yes")  # type: ignore[arg-type]


def test_simplify_difference_expands_only_when_requested():
    sympy = pytest.importorskip("sympy")
    z = sympy.Symbol("z", positive=True)
    diff = sympy.hankel1(0, z) + sympy.hankel1(2, z) - (2 / z) * sympy.hankel1(1, z)
    assert simplify_difference(diff, expand_func=True) == 0


def test_lean_binds_symbols_hygienically_even_under_shadowing(monkeypatch):
    f = opaque("x", 1, signature=Fn[Int, Int])
    g = opaque("x", 1, signature=Fn[Int, Int])
    monkeypatch.setitem(globals(), "f", f)
    monkeypatch.setitem(globals(), "g", g)

    @claim
    def two(x: Int) -> f(x) == g(x):
        ...

    header = claim_statement(two.fact(), False)
    assert header.binders == (("x_1", "Int → Int"), ("x_2", "Int → Int"), ("x", "Int"))
    assert header.goal == "x_1 x = x_2 x"


def test_written_numeral_stays_an_opaque_call(monkeypatch):
    f = opaque("f", 1, evaluate=lambda _: 42, signature=Fn[Int, Int])
    monkeypatch.setitem(globals(), "f", f)

    @claim
    def answer() -> f(1) == 42:
        ...

    assert claim_statement(answer.fact(), False).goal == "f 1 = 42"
    assert answer()


def test_only_explicit_citations_on_the_same_declaration_are_assumed(monkeypatch):
    f = opaque("H", 1, signature=Fn[Int, Int])
    other = opaque("H", 1, signature=Fn[Int, Int])
    monkeypatch.setitem(globals(), "f", f)
    monkeypatch.setitem(globals(), "other", other)

    @claim(cite="reference one")
    def recurrence(n: Int) -> f(n + 1) == f(n):
        ...

    @claim(cite="reference two")
    def unrelated(n: Int) -> other(n) == 0:
        ...

    @claim(uses=[unrelated, recurrence])
    def consequence(n: Int) -> f(n + 1) == f(n):
        ...

    @claim
    def alone(n: Int) -> f(n + 1) == f(n):
        ...

    fact = consequence.fact()
    conditional = claim_statement(fact, False)
    assert conditional.hypotheses == (("recurrence", "∀ n : Int, H (n + 1) = H n"),)
    assert "∀ n : Int, H (n + 1) = H n" in conditional.as_cited
    assert claim_statement(alone.fact(), False).hypotheses == ()
    assert recurrence.fact().provenance["cite"] == "reference one"
    assert fact.rests_on == (unrelated.fact_id, recurrence.fact_id)


def test_written_recurrence_uses_the_same_function_and_refuses_an_unrelated_one(tmp_path):
    from lanky.check import import_path
    from lanky.proofs.compile import compile_proof
    from lanky.proofs.trace import ProofError, trace_proof

    file = tmp_path / "written_opaque.py"
    file.write_text(
        "from __future__ import annotations\n"
        "from lanky import claim, by, opaque, Fn, Int\n"
        "F = opaque('F', 1, signature=Fn[Int,Int])\n"
        "G = opaque('F', 1, signature=Fn[Int,Int])\n"
        "@claim(cite='named source')\n"
        "def fixed(n: Int) -> F(n) == n: ...\n"
        "@claim(uses=fixed)\n"
        "def twice(n: Int) -> F(n) + F(n) == n + n:\n"
        "    assert F(n) == n, by(fixed(n))\n"
        "    return by()\n"
        "@claim(uses=fixed)\n"
        "def unrelated(n: Int) -> G(n) == n:\n"
        "    return by(fixed(n))\n"
    )
    module = import_path(file)
    built = compile_proof(trace_proof(module.twice), False)
    assert "(fixed : ∀ n : Int, F n = n)" in built.source
    assert "(fixed : ∀ F" not in built.source
    with pytest.raises(ProofError, match="no proved text"):
        compile_proof(trace_proof(module.unrelated), False)


def test_mathlib_checks_both_hankel_consequences_and_retains_their_sources(
    mathlib_project, monkeypatch
):
    from pathlib import Path

    from lanky.check import check_path
    from lanky.ledger import Status

    if mathlib_project is None:
        pytest.skip("requires the pinned Mathlib project")
    pytest.importorskip("mpmath")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    path = Path(__file__).resolve().parents[1] / "examples" / "hankel_recurrence.py"
    facts = {f.owner: f for f in check_path(path) if not f.is_reading}
    for name, source in (("order_two", "recurrence"), ("derivative_sum", "derivative")):
        assert facts[name].status is Status.PROVED
        assert facts[name].decided_by == "lean"
        assert facts[source].id in facts[name].rests_on
        assert facts[source].is_cited and facts[source].status is Status.ASSUMED
        assert "DLMF" in facts[source].provenance["cite"]


def test_sympy_reads_back_only_an_unambiguous_recognized_declaration():
    sympy = pytest.importorskip("sympy")
    mpmath = pytest.importorskip("mpmath")
    from lanky import Complex
    from lanky.cas import Untranslatable, from_sympy
    from lanky.terms import OpaqueCall, Var

    first = opaque(
        "H", 2, evaluate=mpmath.hankel1, signature=Fn[Int, Real, Complex], sympy_name="hankel1"
    )
    other = opaque(
        "G", 2, evaluate=mpmath.hankel1, signature=Fn[Int, Real, Complex], sympy_name="hankel1"
    )
    fake = opaque("hankel1", 2, evaluate=lambda n, z: z, signature=Fn[Int, Real, Complex])
    n, z = sympy.symbols("n z")
    value = sympy.hankel1(n, z)
    point = Var("t")
    term = from_sympy(value, {"z": point}, functions=(first,))
    assert isinstance(term, OpaqueCall) and term.symbol is first and term.arguments[1] is point
    with pytest.raises(Untranslatable, match="multiple opaque"):
        from_sympy(value, functions=(first, other))
    with pytest.raises(Untranslatable, match="no known SymPy interpretation"):
        from_sympy(value, functions=(fake,))
    with pytest.raises(Untranslatable, match="no lanky counterpart"):
        from_sympy(value)



def test_copied_evaluator_preserves_its_declared_special_function():
    from lanky import Complex

    mp = pytest.importorskip("mpmath")
    symbol = opaque(
        "H",
        2,
        evaluate=mp.hankel1,
        signature=Fn[Int, Real, Complex],
        sympy_name="hankel1",
        expand_func=True,
    )
    frozen = symbol._with_frozen_evaluator(lambda n, z: mp.hankel1(n, z))
    assert frozen.sympy_name == "hankel1"
    assert frozen.expand_func is True
