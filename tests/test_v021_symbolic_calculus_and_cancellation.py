"""Comprehensive tests for v0.21 symbolic calculus, multivariate Taylor & cancellation rules.

Covers:
1. Exact symbolic differentiation (:func:`diff`, :func:`grad`, :func:`jacobian`,
   :func:`hessian`, :func:`laplacian`) across arithmetic, powers, ``sqrt``, ``exp``,
   ``expm1``, ``log``, ``log1p``, ``sin``, ``cos``, ``tan``, ``sinh``, ``cosh``,
   ``tanh``, inverse trig/hyperbolic, ``atan2``, ``hypot``, ``fma``, ``abs``, and
   finite ``Sum`` reductions, plus E-graph CSE/cancellation simplification.
2. Exact univariate and multivariate Taylor expansion (:func:`taylor_expand`,
   :func:`taylor_series`, :func:`taylor_coefficients`) around numeric and symbolic
   points, with exact multi-index coefficients and algebraic verification via
   ``EGraphOracle``, ``PolynomialOracle``, and refutation of false claims.
3. Additional verified cancellation & recurrence rewrite rules
   (``cosh(x) - 1 <-> 2*sinh(x/2)^2``, ``cosh(x)^2 - 1``, ``1 - cos(x)^2``,
   ``hypot`` / ``atan2`` identities, domain-guarded ``sqrt(a) - sqrt(b)``,
   and ``RECURRENCE_RULES``) with ``replay_proof``, ``CancellationCostModel``,
   and interval verification.
4. Live Lean 4 (both core ``core-rat`` / ``core-int`` and Mathlib ``mathlib-real``)
   kernel replay for polynomial Taylor shift / binomial identities and hyperbolic /
   square-root cancellation rewrites, verifying ``lean-proved``, zero ``sorry``,
   and ``#print axioms`` audit.
5. Lazy import hygiene & architectural invariants.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import lanky
from lanky.backends.lean import (
    LeanOracle,
    LeanSession,
    replay_cancellation_rewrite_in_lean,
    replay_proof_ir,
)
from lanky.calculus import (
    DifferentiationError,
    TaylorExpansion,
    TaylorIdentityResult,
    diff,
    grad,
    hessian,
    jacobian,
    laplacian,
    taylor_coefficients,
    taylor_expand,
    taylor_series,
    verify_taylor_identity,
)
from lanky.egraph import (
    CANCELLATION_RULES,
    RECURRENCE_RULES,
    RING_RULES,
    CancellationCostModel,
    CseCostModel,
    EGraph,
    Expr,
    const,
    eclass_is_nonneg,
    eclass_is_pos,
    replay_proof,
    rewrite_cancellation_free,
    var,
)
from lanky.functions import cos, pi, sin, tan
from lanky.ir import (
    Abs,
    Call,
    Elementary,
    Quotient,
    Sum,
    Var,
    evaluate,
    exp,
    log,
    sqrt,
    structurally_equal,
)
from lanky.prelude import Fin, Int, Real
from lanky.proof_ir import EvidenceTier

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _fn(name: str, *args: Any) -> Call:
    return Call(Var(name), args)


def _eval_numeric(expr: Any, env: dict[str, float]) -> float:
    """Evaluate a TermIR expression containing trig/hyperbolic/special calls numerically."""
    from lanky.ir.nodes import Add, OpaqueCall, Power, Product, Term

    if isinstance(expr, (int, float, Fraction)):
        return float(expr)
    if not isinstance(expr, Term):
        return float(expr)
    if isinstance(expr, Var):
        return float(env[expr.name])
    if isinstance(expr, Add):
        return sum(_eval_numeric(c, env) for c in expr.children)
    if isinstance(expr, Product):
        acc = 1.0
        for c in expr.children:
            acc *= _eval_numeric(c, env)
        return acc
    if isinstance(expr, Quotient):
        return _eval_numeric(expr.numerator, env) / _eval_numeric(expr.denominator, env)
    if isinstance(expr, Power):
        return _eval_numeric(expr.base, env) ** _eval_numeric(expr.exponent, env)
    if isinstance(expr, Abs):
        return abs(_eval_numeric(expr.operand, env))
    if isinstance(expr, Elementary):
        val = _eval_numeric(expr.argument, env)
        return {
            "exp": math.exp,
            "log": math.log,
            "sqrt": math.sqrt,
            "real": lambda z: z,
            "imag": lambda _z: 0.0,
            "conj": lambda z: z,
        }[expr.function](val)
    if isinstance(expr, OpaqueCall):
        args = [_eval_numeric(a, env) for a in expr.arguments]
        return float(expr.symbol.value(tuple(args)))
    if isinstance(expr, Call) and isinstance(expr.function, Var):
        args = [_eval_numeric(a, env) for a in expr.parameters]
        table = {
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "sinh": math.sinh,
            "cosh": math.cosh,
            "tanh": math.tanh,
            "asin": math.asin,
            "acos": math.acos,
            "atan": math.atan,
            "asinh": math.asinh,
            "acosh": math.acosh,
            "atanh": math.atanh,
            "expm1": math.expm1,
            "log1p": math.log1p,
            "atan2": math.atan2,
            "hypot": math.hypot,
            "fma": lambda a, b, c: a * b + c,
        }
        return float(table[expr.function.name](*args))
    raise AssertionError(f"unexpected node in _eval_numeric: {expr!r}")


def _central_fd(expr: Any, vname: str, env: dict[str, float], h: float = 1e-6) -> float:
    plus = {**env, vname: env[vname] + h}
    minus = {**env, vname: env[vname] - h}
    return (_eval_numeric(expr, plus) - _eval_numeric(expr, minus)) / (2.0 * h)


def _assert_clean_lean_source(source: str) -> None:
    assert "set_option autoImplicit false in" in source
    assert "#print axioms _root_.Lanky." in source
    for forbidden in ("sorry", "admit", "native_decide", "axiom "):
        assert forbidden not in source, f"forbidden token {forbidden!r} in:\n{source}"


@pytest.fixture(scope="module")
def core_lean_session() -> Iterator[LeanSession]:
    if os.environ.get("LANKY_LEAN_DISABLE"):
        pytest.skip("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    sess = LeanSession(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    if not sess.ready():
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED set, but core Lean unavailable: {sess.error}")
        pytest.skip(f"core Lean REPL unavailable: {sess.error}")
    yield sess
    sess.close()


@pytest.fixture(scope="module")
def mathlib_session(mathlib_project: str | None) -> Iterator[LeanSession]:
    if os.environ.get("LANKY_LEAN_DISABLE"):
        pytest.skip("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    mathlib_root = (mathlib_project or os.environ.get("LANKY_LEAN_MATHLIB", "")).strip()
    if not mathlib_root or not Path(mathlib_root).is_dir():
        pytest.skip("LANKY_LEAN_MATHLIB is not configured")
    sess = LeanSession(
        timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")),
        mathlib=mathlib_root,
    )
    if not sess.ready():
        if os.environ.get("LANKY_LEAN_MATHLIB_TEST_REQUIRED"):
            pytest.fail(f"Mathlib Lean REPL failed to start: {sess.error}")
        pytest.skip(f"Mathlib Lean REPL unavailable: {sess.error}")
    yield sess
    sess.close()


# {{{ 1. Symbolic differentiation: diff, grad, jacobian, hessian, laplacian


def test_diff_arithmetic_powers_and_constant_simplification() -> None:
    """Exact polynomial, product, quotient, power, and higher-order differentiation."""
    x, y = Var("x"), Var("y")

    assert diff(42, x) == 0
    assert diff(pi, x) == 0
    assert diff(y, x) == 0
    assert diff(x, x) == 1
    assert diff(x, "x") == 1
    assert diff(x, x, order=0) is x
    assert diff(3 * x + 5, x) == 3
    assert diff(3 * x + 5, x, order=2) == 0

    # Polynomial power rule + higher orders
    p = x**4 - 2 * x**3 + Fraction(1, 2) * x**2 - 7 * x + 9
    dp = diff(p, x)
    d2p = diff(p, x, order=2)
    d3p = diff(p, x, order=3)
    d4p = diff(p, x, order=4)
    d5p = diff(p, x, order=5)

    for xv in (-2.0, -0.5, 0.0, 1.5, 3.0):
        assert evaluate(dp, {"x": xv}) == pytest.approx(4 * xv**3 - 6 * xv**2 + xv - 7)
        assert evaluate(d2p, {"x": xv}) == pytest.approx(12 * xv**2 - 12 * xv + 1)
        assert evaluate(d3p, {"x": xv}) == pytest.approx(24 * xv - 12)
    assert d4p == 24
    assert d5p == 0

    # Quotient rule and constant-base / variable-exponent powers
    q = (x**2 + 1) / (x + 2)
    dq = diff(q, x)
    assert _eval_numeric(dq, {"x": 1.3}) == pytest.approx(_central_fd(q, "x", {"x": 1.3}), rel=1e-6)

    exp_base = 2**x
    d_exp_base = diff(exp_base, x)
    assert _eval_numeric(d_exp_base, {"x": 1.2}) == pytest.approx(
        (2**1.2) * math.log(2), rel=1e-12
    )

    x_pow_x = x**x
    d_xx = diff(x_pow_x, x)
    assert _eval_numeric(d_xx, {"x": 1.7}) == pytest.approx(
        (1.7**1.7) * (math.log(1.7) + 1.0), rel=1e-12
    )


@pytest.mark.parametrize(
    ("expr_fn", "pt"),
    [
        (lambda x, y: sqrt(x**2 + 1), {"x": 1.2, "y": 0.5}),
        (lambda x, y: exp(x * y), {"x": 0.7, "y": -0.4}),
        (lambda x, y: _fn("expm1", 2 * x + y), {"x": 0.3, "y": 0.2}),
        (lambda x, y: log(x**2 + 2), {"x": 0.8, "y": 0.5}),
        (lambda x, y: _fn("log1p", x * y), {"x": 0.6, "y": 0.5}),
        (lambda x, y: sin(x**2 + y), {"x": 0.9, "y": 0.4}),
        (lambda x, y: cos(3 * x - y), {"x": 0.5, "y": 0.2}),
        (lambda x, y: tan(x / 2), {"x": 0.7, "y": 0.1}),
        (lambda x, y: _fn("sinh", x * y), {"x": 0.8, "y": 0.6}),
        (lambda x, y: _fn("cosh", x + 2 * y), {"x": 0.4, "y": 0.3}),
        (lambda x, y: _fn("tanh", x**2 - y), {"x": 0.7, "y": 0.2}),
        (lambda x, y: _fn("asin", x / 2), {"x": 0.6, "y": 0.1}),
        (lambda x, y: _fn("acos", x / 2), {"x": 0.6, "y": 0.1}),
        (lambda x, y: _fn("atan", x * y), {"x": 0.8, "y": 0.5}),
        (lambda x, y: _fn("asinh", x + y), {"x": 0.7, "y": 0.3}),
        (lambda x, y: _fn("acosh", x + 2), {"x": 0.7, "y": 0.3}),
        (lambda x, y: _fn("atanh", x / 3), {"x": 0.7, "y": 0.3}),
        (lambda x, y: _fn("atan2", y, x), {"x": 1.3, "y": 0.8}),
        (lambda x, y: _fn("hypot", x, y), {"x": 1.3, "y": 0.8}),
        (lambda x, y: _fn("fma", x, y, x**2), {"x": 1.1, "y": -0.6}),
        (lambda x, y: abs(x * y - 1), {"x": 2.0, "y": 0.8}),
        (lambda x, y: abs(x * y - 1), {"x": 0.2, "y": 0.8}),
    ],
)
def test_diff_transcendentals_and_special_ops_match_fd(expr_fn, pt) -> None:
    """Every supported elementary/trig/hyperbolic/special op matches high-accuracy FD."""
    x, y = Var("x"), Var("y")
    expr = expr_fn(x, y)
    dx = diff(expr, x)
    dy = diff(expr, y)
    assert _eval_numeric(dx, pt) == pytest.approx(_central_fd(expr, "x", pt), rel=1e-6, abs=1e-7)
    assert _eval_numeric(dy, pt) == pytest.approx(_central_fd(expr, "y", pt), rel=1e-6, abs=1e-7)


def test_diff_sum_and_error_cases() -> None:
    """Differentiating inside finite ``Sum`` respects shadowing and rejects invalid inputs."""
    x, i, n = Var("x"), Var("i"), Var("n")
    s = Sum(((i, Fin[n]),), i * x**2)
    ds = diff(s, x)
    assert isinstance(ds, Sum)
    assert evaluate(ds, {"n": 4, "x": Fraction(3)}) == Fraction(36)  # sum_{i=0}^3 2*i*3 = 36
    # Shadowed binder variable differentiates to 0
    assert diff(s, i) == 0

    with pytest.raises(ValueError, match="order must be >= 0"):
        diff(x, x, order=-1)
    with pytest.raises(TypeError, match="order"):
        diff(x, x, order=True)  # type: ignore[arg-type]
    with pytest.raises(DifferentiationError):
        diff(x == 0, x)
    with pytest.raises(DifferentiationError):
        diff(x // 2, x)
    with pytest.raises(DifferentiationError):
        diff(_fn("unknown_op", x), x)


def test_diff_with_egraph_cse_and_cancellation_simplify() -> None:
    """``diff(..., simplify=True)`` works with ``CseCostModel`` & ``CancellationCostModel``."""
    x, a, b = Var("x"), Var("a"), Var("b")
    expr = (x**2 + x) * (x**2 + x)
    d_cse = diff(expr, x, simplify=True, cost_model=CseCostModel())
    for xv in (-1.5, 0.5, 2.0):
        assert evaluate(d_cse, {"x": xv}) == pytest.approx(evaluate(diff(expr, x), {"x": xv}))

    # Derivative yielding exp(x) - 1 simplifies to expm1(x) under CancellationCostModel
    expr2 = exp(x) - x
    d_cancel = diff(expr2, x, simplify=True, cost_model=CancellationCostModel())
    assert structurally_equal(d_cancel, _fn("expm1", x))
    assert structurally_equal(diff(a * b, x, simplify=True), 0)


def test_grad_jacobian_hessian_and_laplacian() -> None:
    """``grad``, ``jacobian``, ``hessian``, and ``laplacian`` compute exact vector/tensor ops."""
    x, y, z = Var("x"), Var("y"), Var("z")

    g = grad(x**2 * y + y**3, (x, y))
    assert len(g) == 2
    assert evaluate(g[0], {"x": 2, "y": 3}) == 12
    assert evaluate(g[1], {"x": 2, "y": 3}) == 31

    # Polar-to-Cartesian Jacobian determinant = r
    r, th = Var("r"), Var("th")
    J = jacobian((r * cos(th), r * sin(th)), (r, th))
    assert len(J) == 2 and len(J[0]) == 2
    pt = {"r": 2.5, "th": 0.7}
    det = _eval_numeric(J[0][0], pt) * _eval_numeric(J[1][1], pt) - _eval_numeric(
        J[0][1], pt
    ) * _eval_numeric(J[1][0], pt)
    assert det == pytest.approx(2.5, rel=1e-12)

    # Hessian symmetry (Schwarz's theorem)
    f = x**3 * y + exp(x * y)
    H = hessian(f, (x, y))
    pt_xy = {"x": 0.8, "y": -0.4}
    assert _eval_numeric(H[0][1], pt_xy) == pytest.approx(_eval_numeric(H[1][0], pt_xy), rel=1e-12)

    # Harmonic functions have identically zero Laplacian!
    assert laplacian(x**2 - y**2, (x, y)) == 0
    assert laplacian(x**3 - 3 * x * y**2, (x, y)) == 0
    lap_log = laplacian(log(x**2 + y**2), (x, y))
    assert _eval_numeric(lap_log, {"x": 1.3, "y": -0.7}) == pytest.approx(0.0, abs=1e-12)
    # 3D quadratic Laplacian = 6
    assert laplacian(x**2 + y**2 + z**2, (x, y, z)) == 6
    assert laplacian(x**2, ()) == 0


# }}}


# {{{ 2. Univariate & multivariate Taylor expansion + algebraic identity verification


def test_univariate_maclaurin_and_shifted_taylor_expansions() -> None:
    """Exact univariate Maclaurin and shifted Taylor polynomials with exact rational coeffs."""
    x, a = Var("x"), Var("a")

    # exp(x) around 0 to order 4
    t_exp = taylor_series(exp(x), (x, 0), order=4)
    assert isinstance(t_exp, TaylorExpansion)
    assert t_exp.coefficients[(0,)] == 1
    assert t_exp.coefficients[(1,)] == 1
    assert t_exp.coefficients[(2,)] == Fraction(1, 2)
    assert t_exp.coefficients[(3,)] == Fraction(1, 6)
    assert t_exp.coefficients[(4,)] == Fraction(1, 24)
    expected_exp = 1 + x + Fraction(1, 2) * x**2 + Fraction(1, 6) * x**3 + Fraction(1, 24) * x**4
    assert verify_taylor_identity(exp(x), {x: 0}, 4, expected=expected_exp).is_proved

    # sin(x) around 0 to order 5
    expected_sin = x - Fraction(1, 6) * x**3 + Fraction(1, 120) * x**5
    res_sin = verify_taylor_identity(sin(x), (x, 0), 5, expected=expected_sin)
    assert res_sin.is_proved

    # cos(x) around 0 to order 4
    expected_cos = 1 - Fraction(1, 2) * x**2 + Fraction(1, 24) * x**4
    res_cos = verify_taylor_identity(cos(x), {x: 0}, 4, expected=expected_cos)
    assert res_cos.is_proved

    # log(1 + x) around 0 to order 3: x - x^2/2 + x^3/3
    expected_log1p = x - Fraction(1, 2) * x**2 + Fraction(1, 3) * x**3
    res_log = verify_taylor_identity(log(1 + x), {x: 0}, 3, expected=expected_log1p)
    assert res_log.is_proved

    # Exact shifted polynomial Taylor identity: x**3 around symbolic a
    res_shift = verify_taylor_identity(x**3, {x: a}, order=3)
    assert isinstance(res_shift, TaylorIdentityResult)
    assert res_shift.is_proved
    assert res_shift.evidence_tier in (EvidenceTier.EGRAPH_PROVED, EvidenceTier.CAS_CHECKED)

    # False expected Taylor polynomial is cleanly refuted with a counterexample!
    bad = verify_taylor_identity(
        x**2, {x: a}, order=2, expected=x**2 + 1, backend="polynomials"
    )
    assert not bad.is_proved
    assert bad.status == "refuted"
    assert bad.evidence_tier == EvidenceTier.REFUTED
    assert bad.counterexample is not None


def test_multivariate_taylor_expand_and_identity_verification() -> None:
    """Exact multivariate Taylor coefficients and exact polynomial shift identities."""
    x, y, a, b = Var("x"), Var("y"), Var("a"), Var("b")

    # exp(x + y) around (0, 0) to order 2: 1 + x + y + x^2/2 + x*y + y^2/2
    coeffs = taylor_coefficients(exp(x + y), {x: 0, y: 0}, order=2)
    assert coeffs[(0, 0)] == 1
    assert coeffs[(1, 0)] == 1
    assert coeffs[(0, 1)] == 1
    assert coeffs[(2, 0)] == Fraction(1, 2)
    assert coeffs[(1, 1)] == 1
    assert coeffs[(0, 2)] == Fraction(1, 2)

    expected_mv = (
        1 + x + y + Fraction(1, 2) * x**2 + x * y + Fraction(1, 2) * y**2
    )
    res_mv = verify_taylor_identity(exp(x + y), {x: 0, y: 0}, 2, expected=expected_mv)
    assert res_mv.is_proved

    # Multivariate binomial / Taylor-shift identity: (x + y)**3 around symbolic (a, b)
    res_binom = verify_taylor_identity((x + y) ** 3, {x: a, y: b}, order=3)
    assert res_binom.is_proved

    # Linear multivariate Taylor shift verified directly via EGraphOracle (egraph-proved!)
    res_egraph = verify_taylor_identity(
        2 * x + 3 * y + 1, {x: a, y: b}, order=1, backend="egraph"
    )
    assert res_egraph.is_proved
    assert res_egraph.evidence_tier == EvidenceTier.EGRAPH_PROVED

    # Higher-term multivariate quadratic shift verified via auto (EGraph -> PolynomialOracle)
    res_mv_q = verify_taylor_identity(x**2 + x * y + y**2, {x: a, y: b}, order=2)
    assert res_mv_q.is_proved
    assert res_mv_q.evidence_tier == EvidenceTier.CAS_CHECKED

    # Optional E-graph CSE simplification on taylor_expand
    t_simp = taylor_expand(exp(x + y), {x: 0, y: 0}, order=2, simplify=True)
    assert evaluate(t_simp, {"x": Fraction(1, 2), "y": Fraction(1, 3)}) == evaluate(
        expected_mv, {"x": Fraction(1, 2), "y": Fraction(1, 3)}
    )


# }}}


# {{{ 3. Additional cancellation & recurrence rewrite rules


def test_hyperbolic_trig_hypot_and_atan2_cancellation_rules() -> None:
    """New hyperbolic, Pythagorean, hypot, and guarded atan2 rules rewrite with replay proofs."""
    x, a, b, y = var("x"), var("a"), var("b"), var("y")
    rules = RING_RULES + CANCELLATION_RULES

    # 1. cosh(x) - 1 -> 2 * sinh(x / 2)**2 (with interval verification!)
    xv = Var("x")
    res_cosh = rewrite_cancellation_free(
        _fn("cosh", xv) - 1,
        boxes={"x": (Fraction(1, 10**4), Fraction(1, 2))},
        max_iters=6,
        max_nodes=3000,
    )
    assert res_cosh.changed
    assert res_cosh.interval_verified is True
    assert "hyp.cosh_minus_one_half_angle" in res_cosh.proof.lemmas_used
    assert replay_proof(res_cosh.proof, rules)
    assert str(res_cosh.proof.target) == "2*sinh(x / 2)**2"

    # 2. cosh(x)**2 - 1 -> sinh(x)**2 and cosh(x)**2 - sinh(x)**2 -> 1
    res_cosh_sq = rewrite_cancellation_free(
        Expr("call", (x,), "cosh") ** const(2) - const(1), max_iters=6, max_nodes=3000
    )
    assert res_cosh_sq.changed
    assert str(res_cosh_sq.rewritten_term) == "sinh(x)**2"
    assert replay_proof(res_cosh_sq.proof, rules)

    res_hyp_id = rewrite_cancellation_free(
        Expr("call", (x,), "cosh") ** const(2) - Expr("call", (x,), "sinh") ** const(2),
        max_iters=6,
        max_nodes=3000,
    )
    assert res_hyp_id.changed
    assert str(res_hyp_id.rewritten_term) == "1"
    assert replay_proof(res_hyp_id.proof, rules)

    # 3. 1 - cos(x)**2 -> sin(x)**2 and 1 - sin(x)**2 -> cos(x)**2
    res_1mcos2 = rewrite_cancellation_free(
        const(1) - Expr("call", (x,), "cos") ** const(2), max_iters=6, max_nodes=3000
    )
    assert res_1mcos2.changed
    assert str(res_1mcos2.rewritten_term) == "sin(x)**2"
    assert replay_proof(res_1mcos2.proof, rules)

    # 4. sqrt(a**2 + b**2) -> hypot(a, b) with interval check
    av, bv = Var("a"), Var("b")
    res_hypot = rewrite_cancellation_free(
        sqrt(av**2 + bv**2),
        boxes={"a": (Fraction(1), Fraction(3)), "b": (Fraction(2), Fraction(4))},
        max_iters=6,
        max_nodes=3000,
    )
    assert res_hypot.changed
    assert res_hypot.interval_verified is True
    assert "real.hypot_def" in res_hypot.proof.lemmas_used
    assert structurally_equal(res_hypot.rewritten_term, _fn("hypot", av, bv))
    assert replay_proof(res_hypot.proof, rules)

    # 5. Guarded atan(y / x) -> atan2(y, x) fires when x > 0 and refuses when x can be negative!
    yv = Var("y")
    res_atan_pos = rewrite_cancellation_free(
        _fn("atan", yv / xv),
        boxes={"x": (Fraction(1, 2), Fraction(3)), "y": (Fraction(-1), Fraction(1))},
        max_iters=6,
        max_nodes=3000,
    )
    assert res_atan_pos.changed
    assert res_atan_pos.interval_verified is True
    assert structurally_equal(res_atan_pos.rewritten_term, _fn("atan2", yv, xv))
    assert "trig.atan_div_to_atan2" in res_atan_pos.proof.lemmas_used
    assert replay_proof(res_atan_pos.proof, rules)

    # Refuses when x <= 0 is possible (mathematically unsound for x < 0!)
    res_atan_neg = rewrite_cancellation_free(
        _fn("atan", yv / xv),
        boxes={"x": (Fraction(-2), Fraction(-1)), "y": (Fraction(1), Fraction(2))},
        max_iters=6,
        max_nodes=3000,
    )
    assert not res_atan_neg.changed

    # 6. Guarded atan2(2*y, 2*x) -> atan2(y, x) (positive scale invariance)
    res_scale = rewrite_cancellation_free(
        Expr("call", (const(2) * y, const(2) * x), "atan2"), max_iters=6, max_nodes=3000
    )
    assert res_scale.changed
    assert str(res_scale.rewritten_term) == "atan2(y, x)"
    assert "trig.atan2_pos_scale" in res_scale.proof.lemmas_used
    assert replay_proof(res_scale.proof, rules)

    # Negative scale atan2((-2)*y, (-2)*x) MUST NOT cancel to atan2(y, x)!
    res_neg_scale = rewrite_cancellation_free(
        Expr("call", (const(-2) * y, const(-2) * x), "atan2"), max_iters=6, max_nodes=3000
    )
    assert str(res_neg_scale.rewritten_term) != "atan2(y, x)"

    # 7. E-class nonneg/pos structural analyzer
    eg = EGraph()
    c_sq = eg.add_expr(a * a)
    c_exp = eg.add_expr(Expr("elementary", (b,), "exp"))
    c_neg = eg.add_expr(const(-3))
    assert eclass_is_nonneg(eg, c_sq)
    assert eclass_is_pos(eg, c_exp)
    assert not eclass_is_nonneg(eg, c_neg)


def test_sqrt_diff_domain_guard_enforces_nonnegativity() -> None:
    """``sqrt(a) - sqrt(b) <-> (a - b)/(sqrt(a) + sqrt(b))`` enforces ``a >= 0, b >= 0``."""
    a, b = Var("a"), Var("b")
    rules = RING_RULES + CANCELLATION_RULES

    # 1. Valid nonnegative box: rewrites and interval-verifies cleanly
    ok = rewrite_cancellation_free(
        sqrt(a) - sqrt(b),
        boxes={"a": (Fraction(1), Fraction(2)), "b": (Fraction(1), Fraction(2))},
        max_iters=6,
        max_nodes=3000,
    )
    assert ok.changed
    assert ok.interval_verified is True
    assert "real.sqrt_diff_rationalize" in ok.proof.lemmas_used
    assert replay_proof(ok.proof, rules)

    # 2. Negative constant argument: blocked directly by E-graph rule guard!
    neg_const = rewrite_cancellation_free(
        Expr("elementary", (const(-4),), "sqrt") - Expr("elementary", (const(1),), "sqrt"),
        max_iters=6,
        max_nodes=3000,
    )
    assert not neg_const.changed

    # 3. Box allowing negative a: blocked by domain guard (never applies rewrite)
    bad_box = rewrite_cancellation_free(
        sqrt(a) - sqrt(b),
        boxes={"a": (Fraction(-1), Fraction(2)), "b": (Fraction(1), Fraction(2))},
        max_iters=6,
        max_nodes=3000,
    )
    assert not bad_box.changed

    # 4. Strict domain guard mode refuses unguarded vars, accepts declared nonneg_vars
    strict_refused = rewrite_cancellation_free(
        sqrt(a) - sqrt(b), strict_domain_guards=True, max_iters=6, max_nodes=3000
    )
    assert not strict_refused.changed

    strict_ok = rewrite_cancellation_free(
        sqrt(a) - sqrt(b),
        nonneg_vars=("a", "b"),
        strict_domain_guards=True,
        max_iters=6,
        max_nodes=3000,
    )
    assert strict_ok.changed
    assert replay_proof(strict_ok.proof, rules)

    # 5. Bidirectional: (a - b)/(sqrt(a) + sqrt(b)) is equivalent to sqrt(a) - sqrt(b)
    eg = EGraph()
    eg._domain_nonneg = frozenset({"a", "b"})  # type: ignore[attr-defined]
    eg._strict_domain_guards = True  # type: ignore[attr-defined]
    sa = Expr("elementary", (var("a"),), "sqrt")
    sb = Expr("elementary", (var("b"),), "sqrt")
    lhs_id = eg.add_expr(sa - sb)
    rhs_id = eg.add_expr((var("a") - var("b")) / (sa + sb))
    eg.saturate(CANCELLATION_RULES, max_iters=4, max_nodes=1000)
    assert eg.equivalent(lhs_id, rhs_id)
    proof = eg.explain(rhs_id, lhs_id)
    assert replay_proof(proof, CANCELLATION_RULES)


def test_recurrence_rules_replay_cleanly() -> None:
    """``RECURRENCE_RULES`` prove double-angle and finite-difference telescoping identities."""
    x, a = var("x"), var("a")
    rules = RING_RULES + RECURRENCE_RULES

    cases = [
        (
            Expr("call", (const(2) * x,), "cosh"),
            const(2) * (Expr("call", (x,), "cosh") ** const(2)) - const(1),
        ),
        (
            Expr("call", (const(2) * x,), "cos"),
            const(2) * (Expr("call", (x,), "cos") ** const(2)) - const(1),
        ),
        (((a + const(1)) ** const(2)) - (a ** const(2)), const(2) * a + const(1)),
        (
            const(1) / (a * (a + const(1))),
            (const(1) / a) - (const(1) / (a + const(1))),
        ),
    ]
    for lhs, rhs in cases:
        eg = EGraph()
        l_id = eg.add_expr(lhs)
        r_id = eg.add_expr(rhs)
        eg.saturate(rules, max_iters=5, max_nodes=2000)
        assert eg.equivalent(l_id, r_id), f"failed to equate {lhs} == {rhs}"
        proof = eg.explain(l_id, r_id)
        assert replay_proof(proof, rules)


# }}}


# {{{ 4. Live Lean 4 replay tests (core Lean + Mathlib)


def test_taylor_identity_lean_source_preview_without_lean() -> None:
    """``replay_proof_ir(res, check_in_lean=False)`` renders clean zero-sorry Lean source."""
    x, a = Var("x"), Var("a")
    res = verify_taylor_identity(x**3, {x: a}, order=3)
    assert res.is_proved

    preview = replay_proof_ir(res, check_in_lean=False, mathlib=False)
    assert preview.evidence_tier == res.evidence_tier
    assert preview.metadata["lean_checked"] is False
    _assert_clean_lean_source(str(preview.metadata["lean_source"]))


def test_live_core_lean_replay_taylor_shift_and_binomial_identities(
    core_lean_session: LeanSession,
) -> None:
    """Live core Lean 4 upgrades polynomial Taylor shift identities to ``lean-proved``."""
    x, y, a, b = Var("x"), Var("y"), Var("a"), Var("b")

    # 1. Univariate cubic Taylor shift: x^3 == a^3 + 3a^2(x-a) + 3a(x-a)^2 + (x-a)^3
    res_cubic = verify_taylor_identity(x**3, {x: a}, order=3, sort=Int)
    assert res_cubic.is_proved
    lean_cubic = replay_proof_ir(
        res_cubic, check_in_lean=True, mathlib=False, session=core_lean_session
    )
    assert lean_cubic.status == "proved", lean_cubic.metadata
    assert lean_cubic.evidence_tier == EvidenceTier.LEAN_PROVED
    assert lean_cubic.lean_witness is not None
    _assert_clean_lean_source(str(lean_cubic.metadata["lean_source"]))

    # 2. Multivariate binomial Taylor shift over Real (core-rat dialect, zero Mathlib!)
    res_mv = verify_taylor_identity((x + y) ** 2, {x: a, y: b}, order=2, sort=Real)
    assert res_mv.is_proved
    lean_mv = replay_proof_ir(
        res_mv, check_in_lean=True, mathlib=False, session=core_lean_session
    )
    assert lean_mv.status == "proved", lean_mv.metadata
    assert lean_mv.evidence_tier == EvidenceTier.LEAN_PROVED
    assert lean_mv.lean_witness is not None
    _assert_clean_lean_source(str(lean_mv.metadata["lean_source"]))

    # 3. Direct LeanOracle dispatch via verify_taylor_identity(..., oracle=LeanOracle())
    res_direct = verify_taylor_identity(
        3 * x + 5, {x: a}, order=1, sort=Int, oracle=LeanOracle(session=core_lean_session)
    )
    assert res_direct.is_proved
    assert res_direct.evidence_tier == EvidenceTier.LEAN_PROVED


def test_live_mathlib_replay_hyperbolic_and_sqrt_cancellation(
    mathlib_session: LeanSession,
) -> None:
    """Live Mathlib Lean 4 replays ``cosh(x) - 1 = 2*sinh(x/2)^2`` and guarded ``sqrt``."""
    x, a, b = Var("x"), Var("a"), Var("b")

    # 1. Hyperbolic half-angle cancellation: cosh(x) - 1 == 2 * sinh(x / 2)^2
    cert_cosh = replay_cancellation_rewrite_in_lean(
        _fn("cosh", x) - 1,
        2 * _fn("sinh", x / 2) ** 2,
        params=(("x", Real),),
        check_in_lean=True,
        mathlib=True,
        session=mathlib_session,
    )
    assert cert_cosh.status == "proved", cert_cosh.metadata
    assert cert_cosh.evidence_tier == EvidenceTier.LEAN_PROVED
    assert cert_cosh.lean_witness is not None
    _assert_clean_lean_source(str(cert_cosh.metadata["lean_source"]))

    # 2. Hyperbolic Pythagorean identity: cosh(x)^2 - 1 == sinh(x)^2
    cert_cosh_sq = replay_cancellation_rewrite_in_lean(
        _fn("cosh", x) ** 2 - 1,
        _fn("sinh", x) ** 2,
        params=(("x", Real),),
        check_in_lean=True,
        mathlib=True,
        session=mathlib_session,
    )
    assert cert_cosh_sq.status == "proved", cert_cosh_sq.metadata
    assert cert_cosh_sq.evidence_tier == EvidenceTier.LEAN_PROVED

    # 3. Guarded sqrt rationalization: a >= 0, b > 0 |- sqrt(a) - sqrt(b) == (a-b)/(sqrt(a)+sqrt(b))
    cert_sqrt = replay_cancellation_rewrite_in_lean(
        sqrt(a) - sqrt(b),
        (a - b) / (sqrt(a) + sqrt(b)),
        params=(("a", Real), ("b", Real)),
        hypotheses=(a >= 0, b > 0),
        check_in_lean=True,
        mathlib=True,
        session=mathlib_session,
    )
    assert cert_sqrt.status == "proved", cert_sqrt.metadata
    assert cert_sqrt.evidence_tier == EvidenceTier.LEAN_PROVED

    # 4. Rational-coefficient multivariate Taylor identity in Mathlib Real
    y = Var("y")
    res_mv3 = verify_taylor_identity((x + y) ** 3, {x: a, y: b}, order=3, sort=Real)
    cert_mv3 = replay_proof_ir(
        res_mv3, check_in_lean=True, mathlib=True, session=mathlib_session
    )
    assert cert_mv3.status == "proved", cert_mv3.metadata
    assert cert_mv3.evidence_tier == EvidenceTier.LEAN_PROVED

    # 5. Direct Mathlib LeanOracle dispatch on quadratic Taylor shift
    res_quad_lean = verify_taylor_identity(
        x**2 + 2 * x + 1,
        {x: a},
        order=2,
        sort=Real,
        oracle=LeanOracle(session=mathlib_session),
    )
    assert res_quad_lean.is_proved
    assert res_quad_lean.evidence_tier == EvidenceTier.LEAN_PROVED


# }}}


# {{{ 5. Top-level lazy exports & zero eager heavy imports


def test_top_level_calculus_exports_and_zero_eager_heavy_imports() -> None:
    """Top-level ``lanky`` exports calculus lazily and ``lanky.calculus`` stays backend-free."""
    assert lanky.diff is diff
    assert lanky.grad is grad
    assert lanky.jacobian is jacobian
    assert lanky.hessian is hessian
    assert lanky.laplacian is laplacian
    assert lanky.taylor_expand is taylor_expand
    assert lanky.taylor_series is taylor_series
    assert lanky.taylor_coefficients is taylor_coefficients
    assert lanky.verify_taylor_identity is verify_taylor_identity
    assert lanky.RECURRENCE_RULES is RECURRENCE_RULES
    assert lanky.CseCostModel is CseCostModel

    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    code = (
        "import sys, lanky.calculus\n"
        "forbidden = ('sympy', 'numpy', 'pymbolic', 'lean_interact', "
        "'lanky.lean', 'lanky.backends.lean', 'lanky.oracles')\n"
        "leaked = [\n"
        "    m for m in sys.modules\n"
        "    if any(m == f or m.startswith(f + '.') for f in forbidden)\n"
        "]\n"
        "assert not leaked, f'eagerly imported forbidden modules: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# }}}
