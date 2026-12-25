"""Certified Horner & Estrin floating-point rounding error bounds (#288)."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

import lanky
from lanky import ConditionNotMet, Real, claim, exp
from lanky.intervals import (
    IEEE754_FP32_U,
    IEEE754_FP64_U,
    certify_polynomial_approximation,
    estrin_rounding_bound,
    horner_rounding_bound,
)
from lanky.known import (
    estrin_rounding_bound as known_estrin_rounding_bound,
)
from lanky.known import (
    horner_rounding_bound as known_horner_rounding_bound,
)


def _eval_horner_float(coeffs: list[float], x: float) -> list[float]:
    n = len(coeffs) - 1
    h = [0.0] * (n + 1)
    h[n] = coeffs[n]
    for k in range(n - 1, -1, -1):
        h[k] = coeffs[k] + x * h[k + 1]
    return h


def _eval_horner_exact(coeffs: list[Fraction], x: Fraction) -> list[Fraction]:
    n = len(coeffs) - 1
    p = [Fraction(0)] * (n + 1)
    p[n] = coeffs[n]
    for k in range(n - 1, -1, -1):
        p[k] = coeffs[k] + x * p[k + 1]
    return p


def _eval_estrin_float(coeffs: list[float], x: float) -> tuple[list[float], list[list[float]]]:
    n = len(coeffs)
    depth = max(0, (n - 1).bit_length())
    width = 1 << depth
    padded = list(coeffs) + [0.0] * (width - n)
    xhat = [x]
    for _ in range(depth - 1):
        xhat.append(xhat[-1] * xhat[-1])
    levels = [padded]
    for level in range(depth):
        prev = levels[-1]
        xp = xhat[level]
        levels.append([prev[2 * j] + xp * prev[2 * j + 1] for j in range(len(prev) // 2)])
    return xhat, levels


def _eval_estrin_exact(
    coeffs: list[Fraction], x: Fraction
) -> tuple[list[Fraction], list[list[Fraction]]]:
    n = len(coeffs)
    depth = max(0, (n - 1).bit_length())
    width = 1 << depth
    padded = list(coeffs) + [Fraction(0)] * (width - n)
    xpows = [x]
    for _ in range(depth - 1):
        xpows.append(xpows[-1] * xpows[-1])
    levels = [padded]
    for level in range(depth):
        prev = levels[-1]
        xp = xpows[level]
        levels.append([prev[2 * j] + xp * prev[2 * j + 1] for j in range(len(prev) // 2)])
    return xpows, levels


# {{{ 1. Lean-proved lanky.known Horner & Estrin theorems


@pytest.mark.parametrize("x", [-0.73, 0.0, 0.37, 1.15])
def test_known_horner_rounding_bound_on_fp64_evaluation(x: float) -> None:
    coeffs_f = [1.0, -1.0, 0.5, -1.0 / 6.0, 1.0 / 24.0, -1.0 / 120.0, 1.0 / 720.0]
    n = len(coeffs_f) - 1
    h_f = _eval_horner_float(coeffs_f, x)
    a = [Fraction(c) for c in coeffs_f]
    xf = Fraction(x)
    h = [Fraction(v) for v in h_f]
    p = _eval_horner_exact(a, xf)
    size = [abs(a[k]) + abs(xf * h[k + 1]) for k in range(n)]
    eps = (1 + IEEE754_FP64_U) ** 2 - 1

    assert known_horner_rounding_bound(n=n, x=xf, eps=eps, a=a, p=p, h=h, size=size)
    bound = eps * sum(abs(xf) ** k * size[k] for k in range(n))
    assert abs(h[0] - p[0]) <= bound

    # Corrupting a step beyond eps is refused
    h_bad = list(h)
    h_bad[2] += Fraction(1, 2**30)
    with pytest.raises(ConditionNotMet):
        known_horner_rounding_bound(n=n, x=xf, eps=eps, a=a, p=p, h=h_bad, size=size)


@pytest.mark.parametrize("x", [-0.61, 0.0, 0.43, 0.99])
def test_known_estrin_rounding_bound_on_fp64_evaluation(x: float) -> None:
    coeffs_f = [1.0, -1.0, 0.5, -1.0 / 6.0, 1.0 / 24.0, -1.0 / 120.0, 1.0 / 720.0, -1.0 / 5040.0]
    L = 3
    xhat_f, q_f = _eval_estrin_float(coeffs_f, x)
    a = [Fraction(c) for c in coeffs_f]
    xf = Fraction(x)
    xpows, p_levels = _eval_estrin_exact(a, xf)
    xhat = [Fraction(v) for v in xhat_f]
    q_levels = [[Fraction(v) for v in row] for row in q_f]
    eta = [abs(xhat[level] - xpows[level]) for level in range(L)]
    eps = (1 + IEEE754_FP64_U) ** 2 - 1

    S = [
        [
            abs(q_levels[level][2 * j]) + abs(xhat[level] * q_levels[level][2 * j + 1])
            for j in range(1 << (L - level - 1))
        ]
        for level in range(L)
    ]
    E: list[list[Fraction]] = [[Fraction(0)] * (1 << L)]
    for level in range(L):
        prev = E[-1]
        row = []
        for j in range(1 << (L - level - 1)):
            row.append(
                eps * S[level][j]
                + prev[2 * j]
                + abs(xpows[level]) * prev[2 * j + 1]
                + eta[level] * abs(q_levels[level][2 * j + 1])
            )
        E.append(row)

    assert known_estrin_rounding_bound(
        L=L, eps=eps, X=xpows, Xhat=xhat, eta=eta, P=p_levels, Q=q_levels, S=S, E=E
    )
    assert abs(q_levels[L][0] - p_levels[L][0]) <= E[L][0]

    # Too-tight root bound is refused
    E_bad = [list(row) for row in E]
    E_bad[L][0] = Fraction(0)
    if E[L][0] > 0:
        with pytest.raises(ConditionNotMet):
            known_estrin_rounding_bound(
                L=L, eps=eps, X=xpows, Xhat=xhat, eta=eta, P=p_levels, Q=q_levels, S=S, E=E_bad
            )


# }}}


# {{{ 2. Exact-interval uniform Horner & Estrin rounding bounds (FP64 & FP32)


def test_interval_horner_and_estrin_bounds_enclose_actual_fp64_errors() -> None:
    # Degree-7 Taylor polynomial of exp(-u) on [0, 1/4]
    coeffs = [Fraction((-1) ** k, math.factorial(k)) for k in range(8)]
    coeffs_f = [float(c) for c in coeffs]
    domain = (Fraction(0), Fraction(1, 4))

    h_cert = horner_rounding_bound(coeffs, domain, u=IEEE754_FP64_U, fma=False, pieces=4)
    e_cert = estrin_rounding_bound(coeffs, domain, u=IEEE754_FP64_U, fma=False, pieces=4)
    h_fma = horner_rounding_bound(coeffs, domain, u=IEEE754_FP64_U, fma=True, pieces=4)
    e_fma = estrin_rounding_bound(coeffs, domain, u=IEEE754_FP64_U, fma=True, pieces=4)

    assert h_cert.scheme == "horner" and h_cert.degree == 7
    assert e_cert.scheme == "estrin" and e_cert.degree == 7 and e_cert.depth == 3
    assert h_fma.bound < h_cert.bound
    assert e_fma.bound < e_cert.bound
    # Both bounds are tiny (~1e-15 in FP64)
    assert h_cert.bound < Fraction(1, 10**14)
    assert e_cert.bound < Fraction(1, 10**14)

    # Dense spot-check against exact rational evaluation confirms strict enclosure
    for i in range(101):
        xf = Fraction(i, 400)
        x = float(xf)
        exact_val = _eval_horner_exact(coeffs, Fraction(x))[0]
        h_val = Fraction(_eval_horner_float(coeffs_f, x)[0])
        _, e_levels = _eval_estrin_float(coeffs_f, x)
        e_val = Fraction(e_levels[-1][0])
        # Account for coefficient float rounding separately: evaluate using exact float coeffs
        exact_f_val = _eval_horner_exact([Fraction(c) for c in coeffs_f], Fraction(x))[0]
        assert abs(h_val - exact_f_val) <= h_cert.bound
        assert abs(e_val - exact_f_val) <= e_cert.bound
        assert abs(exact_val - exact_f_val) < Fraction(1, 10**15)


def test_fp32_rounding_bounds_and_pairing_with_series_oracle() -> None:
    # Pair directly with #293's SeriesOracle on exp(-x) on [0, 1/8]:
    # p(x) = 1 - x + x^2/2 - x^3/6 + x^4/24
    coeffs = [Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-1, 6), Fraction(1, 24)]
    approx_tol = Fraction(1, 3_000_000)

    @claim
    def exp_neg_approx(x: Real, given: 0 <= x <= Fraction(1, 8)) -> (
        abs(exp(-x) - (1 - x + x**2 / 2 - x**3 / 6 + x**4 / 24)) <= Fraction(1, 3_000_000)
    ):
        """Degree-4 Taylor polynomial approximates exp(-x) on [0, 1/8] within 1/3e6."""

    ledger = lanky.check(exp_neg_approx, no_lean=True, no_cas=True)
    (fact,) = [f for f in ledger if not f.is_reading]
    assert fact.status.value == "decided"
    assert fact.decided_by == "series"

    # Combine with FP32 and FP64 Estrin rounding certificates
    cert64, total64 = certify_polynomial_approximation(
        coeffs, (0, Fraction(1, 8)), approx_tol, scheme="estrin", u=IEEE754_FP64_U
    )
    cert32, total32 = certify_polynomial_approximation(
        coeffs, (0, Fraction(1, 8)), approx_tol, scheme="estrin", u=IEEE754_FP32_U
    )
    assert cert64.bound < cert32.bound
    assert total64 == approx_tol + cert64.bound
    assert total32 == approx_tol + cert32.bound
    assert total32 < Fraction(1, 1_000_000)  # < 1e-6 total FP32 error uniformly on [0, 1/8]


def test_interval_rounding_validation_errors() -> None:
    with pytest.raises(ValueError, match="constant term"):
        horner_rounding_bound([], (0, 1))
    with pytest.raises(ValueError, match="lo <= hi"):
        estrin_rounding_bound([1, 2], (1, 0))
    with pytest.raises(ValueError, match="scheme"):
        certify_polynomial_approximation([1, 2], (0, 1), Fraction(1, 100), scheme="unknown")


# }}}
