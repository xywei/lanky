"""Symbolic transcendental Taylor + Bernstein positivity certification helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from lanky.ir.nodes import (
    Add,
    Comparison,
    Elementary,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Term,
    Var,
)
from lanky.proof_ir.types import (
    Certificate,
    Discharge,
    EvidenceTier,
    IntervalCert,
    Obligation,
)


def _as_exact_fraction(value: Any) -> Fraction | None:
    """Convert an exact numeric literal or unary-negated constant to a ``Fraction``."""
    from lanky.intervals.core import _rational

    if isinstance(value, Product) and len(value.children) == 2:
        a, b = value.children
        qa, qb = _as_exact_fraction(a), _as_exact_fraction(b)
        if qa is not None and qb is not None:
            return qa * qb
        return None
    return _rational(value)


def _detect_transcendentals(node: Any) -> frozenset[str]:
    """Return the set of elementary transcendental names occurring in ``node``."""

    found: set[str] = set()

    def walk(cur: Any) -> None:
        if not isinstance(cur, Term):
            return
        if isinstance(cur, Elementary) and cur.function in ("exp", "log", "sqrt"):
            found.add(cur.function)
        elif isinstance(cur, OpaqueCall):
            lean_name = getattr(cur.symbol, "lean_name", None)
            if cur.symbol.name in ("sin", "cos") or lean_name in ("Real.sin", "Real.cos"):
                found.add(cur.symbol.name)
        for child in cur.children():
            walk(child)

    walk(node)
    return frozenset(found)


def _poly_add(
    p: tuple[Fraction, ...],
    q: tuple[Fraction, ...],
    scale: Fraction = Fraction(1),
) -> tuple[Fraction, ...]:
    n = max(len(p), len(q))
    z = Fraction(0)
    out = [
        (p[i] if i < len(p) else z) + scale * (q[i] if i < len(q) else z)
        for i in range(n)
    ]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return tuple(out)


def _poly_mul(p: tuple[Fraction, ...], q: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        if a == 0:
            continue
        for j, b in enumerate(q):
            out[i + j] += a * b
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return tuple(out)


def _poly_deriv(p: tuple[Fraction, ...]) -> tuple[Fraction, ...]:
    if len(p) <= 1:
        return (Fraction(0),)
    out = [p[k] * k for k in range(1, len(p))]
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return tuple(out)


def _poly_eval(p: tuple[Fraction, ...], x: Fraction) -> Fraction:
    acc = Fraction(0)
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _poly_pow(p: tuple[Fraction, ...], exp: int) -> tuple[Fraction, ...]:
    res: tuple[Fraction, ...] = (Fraction(1),)
    base = p
    k = exp
    while k > 0:
        if k & 1:
            res = _poly_mul(res, base)
        k >>= 1
        if k:
            base = _poly_mul(base, base)
    return res


def _term_to_univariate_poly(expr: Any, var_name: str) -> tuple[Fraction, ...] | None:
    """Convert a pure polynomial ``Term`` in ``var_name`` to exact ``Fraction`` coefficients."""

    q = _as_exact_fraction(expr)
    if q is not None:
        return (q,)
    if isinstance(expr, Var):
        return (Fraction(0), Fraction(1)) if expr.name == var_name else None
    if isinstance(expr, Add):
        acc: tuple[Fraction, ...] = (Fraction(0),)
        for child in expr.children:
            cp = _term_to_univariate_poly(child, var_name)
            if cp is None:
                return None
            acc = _poly_add(acc, cp)
        return acc
    if isinstance(expr, Product):
        acc = (Fraction(1),)
        for child in expr.children:
            cp = _term_to_univariate_poly(child, var_name)
            if cp is None:
                return None
            acc = _poly_mul(acc, cp)
        return acc
    if isinstance(expr, Quotient):
        num = _term_to_univariate_poly(expr.numerator, var_name)
        den = _as_exact_fraction(expr.denominator)
        if num is None or den is None or den == 0:
            return None
        return tuple(c / den for c in num)
    if isinstance(expr, Power):
        base = _term_to_univariate_poly(expr.base, var_name)
        exp_q = _as_exact_fraction(expr.exponent)
        if base is None or exp_q is None or exp_q.denominator != 1 or exp_q < 0 or exp_q > 24:
            return None
        return _poly_pow(base, int(exp_q))
    return None


def _bernstein_min(poly: tuple[Fraction, ...], lo: Fraction, hi: Fraction) -> Fraction:
    """Exact minimum Bernstein coefficient of ``poly`` on ``[lo, hi]``."""

    deg = len(poly) - 1
    if deg == 0:
        return poly[0]
    width = hi - lo
    # Shift poly(lo + width * t) -> coefficients in t in [0, 1]
    shifted = list(poly)
    for i in range(deg):
        for k in range(deg - 1, i - 1, -1):
            shifted[k] += lo * shifted[k + 1]
    scaled = [shifted[k] * (width**k) for k in range(deg + 1)]
    # Convert power basis in t to Bernstein basis coefficients b_i
    coeffs: list[Fraction] = []
    for i in range(deg + 1):
        val = Fraction(0)
        for k in range(i + 1):
            val += scaled[k] * Fraction(math.comb(i, k), math.comb(deg, k))
        coeffs.append(val)
    return min(coeffs)


def _poly_nonneg_on(
    poly: tuple[Fraction, ...],
    lo: Fraction,
    hi: Fraction,
    *,
    strict: bool = False,
    depth: int = 5,
) -> bool:
    """Sound exact-rational Bernstein check that ``poly(x) >= 0`` (or ``> 0``) on ``[lo, hi]``."""
    bmin = _bernstein_min(poly, lo, hi)
    if (bmin > 0) if strict else (bmin >= 0):
        return True
    if depth <= 0 or lo == hi:
        return False
    mid = (lo + hi) / 2
    return _poly_nonneg_on(poly, lo, mid, strict=strict, depth=depth - 1) and _poly_nonneg_on(
        poly, mid, hi, strict=strict, depth=depth - 1
    )


def _poly_bounds_on(
    poly: tuple[Fraction, ...], lo: Fraction, hi: Fraction
) -> tuple[Fraction, Fraction]:
    """Sound exact-rational lower/upper bounds on ``poly`` over ``[lo, hi]`` via Bernstein."""
    p_lo = _bernstein_min(poly, lo, hi)
    p_hi = -_bernstein_min(tuple(-c for c in poly), lo, hi)
    return p_lo, p_hi


def _taylor_poly_exp(u_poly: tuple[Fraction, ...], terms: int) -> tuple[Fraction, ...]:

    acc: tuple[Fraction, ...] = (Fraction(0),)
    u_pow: tuple[Fraction, ...] = (Fraction(1),)
    for k in range(terms):
        acc = _poly_add(acc, u_pow, Fraction(1, math.factorial(k)))
        if k + 1 < terms:
            u_pow = _poly_mul(u_pow, u_poly)
    return acc


def _unwrap_transcendental_call(node: Any) -> tuple[str, Any] | None:

    if isinstance(node, Elementary) and node.function in ("exp", "log", "sqrt"):
        return node.function, node.argument
    if isinstance(node, OpaqueCall) and len(node.arguments) == 1:
        lean_name = getattr(node.symbol, "lean_name", None)
        if node.symbol.name in ("sin", "cos") or lean_name in ("Real.sin", "Real.cos"):
            return node.symbol.name, node.arguments[0]
    return None


def _certify_single_transcendental_cmp(
    small: Any,
    large: Any,
    strict: bool,
    var_name: str,
    lo: Fraction,
    hi: Fraction,
) -> dict[str, Any] | None:
    """Certify one elementary comparison ``small <= large`` (or ``<``) on ``[lo, hi]``."""

    small_call = _unwrap_transcendental_call(small)
    large_call = _unwrap_transcendental_call(large)

    # Pattern 1: poly <= f(u)
    if small_call is None and large_call is not None:
        fn, arg = large_call
        p_poly = _term_to_univariate_poly(small, var_name)
        u_poly = _term_to_univariate_poly(arg, var_name)
        if p_poly is None or u_poly is None:
            return None
        u_lo, u_hi = _poly_bounds_on(u_poly, lo, hi)
        if fn == "exp":
            # Global 1 + u <= exp(u)
            if _poly_nonneg_on(
                _poly_add(_poly_add((Fraction(1),), u_poly), p_poly, Fraction(-1)),
                lo,
                hi,
                strict=strict,
            ):
                return {"kind": "exp_add_one", "fn": "exp"}
            # Nonnegative u: sum_{k<N} u^k / k! <= exp(u)
            if u_lo >= 0:
                for n_terms in (2, 3, 4, 5, 6, 8):
                    t_poly = _taylor_poly_exp(u_poly, n_terms)
                    if _poly_nonneg_on(
                        _poly_add(t_poly, p_poly, Fraction(-1)), lo, hi, strict=strict
                    ):
                        return {"kind": "exp_nonneg_taylor", "fn": "exp", "terms": n_terms}
            # General Taylor lower bound T_N(u) - 2 * M^N / N! >= P(x)
            m_rad = max(abs(u_lo), abs(u_hi))
            min_n = max(4, math.ceil(2 * m_rad) + 1)
            for n_terms in range(min_n, min(min_n + 10, 20)):
                rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
                t_poly = _poly_add(_taylor_poly_exp(u_poly, n_terms), (rem,), Fraction(-1))
                if _poly_nonneg_on(_poly_add(t_poly, p_poly, Fraction(-1)), lo, hi, strict=strict):
                    return {"kind": "exp_taylor_lower", "fn": "exp", "terms": n_terms}
        elif fn == "log":
            if u_lo <= 0:
                return None
            # Derivative monotonicity from left endpoint where u(lo) = 1, P(lo) <= 0
            if (
                not strict
                and lo < hi
                and _poly_eval(u_poly, lo) == 1
                and _poly_eval(p_poly, lo) <= 0
            ):
                du_poly = _poly_deriv(u_poly)
                dp_poly = _poly_deriv(p_poly)
                num_poly = _poly_add(du_poly, _poly_mul(u_poly, dp_poly), Fraction(-1))
                if _poly_nonneg_on(num_poly, lo, hi, strict=False):
                    return {"kind": "log_deriv_mono", "fn": "log"}
            # P <= log(u)  <=>  exp(P) <= u
            p_lo, p_hi = _poly_bounds_on(p_poly, lo, hi)
            m_rad = max(abs(p_lo), abs(p_hi))
            min_n = max(4, math.ceil(2 * m_rad) + 1)
            for n_terms in range(min_n, min(min_n + 10, 18)):
                rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
                exp_hi = _poly_add(_taylor_poly_exp(p_poly, n_terms), (rem,))
                if _poly_nonneg_on(
                    _poly_add(u_poly, exp_hi, Fraction(-1)), lo, hi, strict=strict
                ):
                    return {"kind": "log_via_exp_upper", "fn": "log", "terms": n_terms}
        elif fn == "sqrt":
            if u_lo < 0:
                return None
            # P <= sqrt(u) holds if P <= 0 or P^2 <= u
            if _poly_nonneg_on(tuple(-c for c in p_poly), lo, hi, strict=strict):
                return {"kind": "sqrt_nonneg", "fn": "sqrt"}
            if _poly_nonneg_on(
                _poly_add(u_poly, _poly_mul(p_poly, p_poly), Fraction(-1)), lo, hi, strict=strict
            ):
                return {"kind": "sqrt_sq_lower", "fn": "sqrt"}
        elif fn == "cos":
            # Global alternating lower bounds: 1 - u^2/2 <= cos(u)
            u2 = _poly_mul(u_poly, u_poly)
            c2 = _poly_add((Fraction(1),), u2, Fraction(-1, 2))
            if _poly_nonneg_on(_poly_add(c2, p_poly, Fraction(-1)), lo, hi, strict=strict):
                return {"kind": "cos_quad_lower", "fn": "cos"}
        elif fn == "sin":
            # For u >= 0: u - u^3/6 <= sin(u), and for 0 <= u <= 3: 0 <= sin(u)
            if u_lo >= 0:
                if u_hi <= 3 and _poly_nonneg_on(tuple(-c for c in p_poly), lo, hi, strict=strict):
                    return {"kind": "sin_nonneg", "fn": "sin"}
                u3 = _poly_pow(u_poly, 3)
                s3 = _poly_add(u_poly, u3, Fraction(-1, 6))
                if _poly_nonneg_on(_poly_add(s3, p_poly, Fraction(-1)), lo, hi, strict=strict):
                    return {"kind": "sin_cubic_lower", "fn": "sin"}
        return None

    # Pattern 2: f(u) <= poly
    if small_call is not None and large_call is None:
        fn, arg = small_call
        u_poly = _term_to_univariate_poly(arg, var_name)
        q_poly = _term_to_univariate_poly(large, var_name)
        if u_poly is None or q_poly is None:
            return None
        u_lo, u_hi = _poly_bounds_on(u_poly, lo, hi)
        if fn == "exp":
            m_rad = max(abs(u_lo), abs(u_hi))
            min_n = max(4, math.ceil(2 * m_rad) + 1)
            for n_terms in range(min_n, min(min_n + 10, 20)):
                rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
                t_poly = _poly_add(_taylor_poly_exp(u_poly, n_terms), (rem,))
                if _poly_nonneg_on(_poly_add(q_poly, t_poly, Fraction(-1)), lo, hi, strict=strict):
                    return {"kind": "exp_taylor_upper", "fn": "exp", "terms": n_terms}
        elif fn == "log":
            if u_lo <= 0:
                return None
            # Global log(u) <= u - 1
            if _poly_nonneg_on(
                _poly_add(q_poly, _poly_add(u_poly, (Fraction(-1),)), Fraction(-1)),
                lo,
                hi,
                strict=strict,
            ):
                return {"kind": "log_sub_one", "fn": "log"}
            # log(u) <= Q  <=>  u <= exp(Q)
            q_lo, q_hi = _poly_bounds_on(q_poly, lo, hi)
            if q_lo >= 0:
                for n_terms in (2, 3, 4, 5, 6, 8):
                    exp_lo = _taylor_poly_exp(q_poly, n_terms)
                    if _poly_nonneg_on(
                        _poly_add(exp_lo, u_poly, Fraction(-1)), lo, hi, strict=strict
                    ):
                        return {"kind": "log_via_exp_nonneg", "fn": "log", "terms": n_terms}
            m_rad = max(abs(q_lo), abs(q_hi))
            min_n = max(4, math.ceil(2 * m_rad) + 1)
            for n_terms in range(min_n, min(min_n + 10, 18)):
                rem = Fraction(2) * (m_rad**n_terms) / math.factorial(n_terms)
                exp_lo = _poly_add(_taylor_poly_exp(q_poly, n_terms), (rem,), Fraction(-1))
                if _poly_nonneg_on(_poly_add(exp_lo, u_poly, Fraction(-1)), lo, hi, strict=strict):
                    return {"kind": "log_via_exp_lower", "fn": "log", "terms": n_terms}
        elif fn == "sqrt":
            if u_lo < 0:
                return None
            # sqrt(u) <= Q  <=>  Q >= 0 and u <= Q^2
            if _poly_nonneg_on(q_poly, lo, hi, strict=False) and _poly_nonneg_on(
                _poly_add(_poly_mul(q_poly, q_poly), u_poly, Fraction(-1)), lo, hi, strict=strict
            ):
                return {"kind": "sqrt_sq_upper", "fn": "sqrt"}
        elif fn == "sin":
            if u_lo >= 0 and _poly_nonneg_on(
                _poly_add(q_poly, u_poly, Fraction(-1)), lo, hi, strict=strict
            ):
                return {"kind": "sin_le_self", "fn": "sin"}
            if _poly_nonneg_on(_poly_add(q_poly, (Fraction(-1),)), lo, hi, strict=strict):
                return {"kind": "sin_le_one", "fn": "sin"}
        elif fn == "cos":
            if _poly_nonneg_on(_poly_add(q_poly, (Fraction(-1),)), lo, hi, strict=strict):
                return {"kind": "cos_le_one", "fn": "cos"}
            u2 = _poly_mul(u_poly, u_poly)
            u4 = _poly_mul(u2, u2)
            c4 = _poly_add(_poly_add((Fraction(1),), u2, Fraction(-1, 2)), u4, Fraction(1, 24))
            if _poly_nonneg_on(_poly_add(q_poly, c4, Fraction(-1)), lo, hi, strict=strict):
                return {"kind": "cos_quartic_upper", "fn": "cos"}
        return None

    return None


def _try_certify_transcendental_taylor(
    obligation: Obligation,
    box: Mapping[str, tuple[Fraction, Fraction]],
    transcendentals: frozenset[str],
) -> Certificate | None:
    """Certify a univariate transcendental inequality via exact Taylor/monotone witnesses."""
    from lanky.ir.nodes import Abs
    from lanky.ir.pretty import conjuncts
    from lanky.proof_ir.types import Certificate
    from lanky.series_bounds import decided as series_decided
    from lanky.series_bounds import read as series_read

    if len(box) != 1:
        return None
    ((var_name, (lo, hi)),) = box.items()

    # 1. Try lanky.series_bounds exact Taylor + Bernstein decision procedure for exp/sin/cos
    if transcendentals <= {"exp", "sin", "cos"} and lo < hi:
        problem = series_read(var_name, obligation.hypotheses, obligation.goal)
        if problem is not None:
            reason = series_decided(problem)
            if reason is not None:
                pieces = sum(len(m["pieces"]) for m in reason["margins"])
                icert = IntervalCert(
                    bounds=box,
                    scheme="transcendental-taylor",
                    subboxes=max(1, pieces),
                    subdivisions=(box,),
                    detail=(
                        f"transcendental Taylor series ({', '.join(sorted(transcendentals))}, "
                        f"terms={reason['terms']}, pieces={pieces})"
                    ),
                )
                return Certificate(
                    obligation_id=obligation.id,
                    status="proved",
                    evidence_tier=EvidenceTier.INTERVAL_PROVED,
                    proof=Discharge(
                        justification=icert, goal=obligation.goal, origin=obligation.origin
                    ),
                    counterexample=None,
                    backend="intervals",
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "subboxes": max(1, pieces),
                        "transcendentals": sorted(transcendentals),
                        "taylor_terms": int(reason["terms"]),
                        "strategy": "series_bounds",
                    },
                )

    # 2. Try exact one-sided / inversion / algebraic elementary witnesses per conjunct
    witnesses: list[dict[str, Any]] = []
    for part in conjuncts(obligation.goal):
        if not isinstance(part, Comparison) or part.operator not in ("<=", "<", ">=", ">"):
            return None
        strict = part.operator in ("<", ">")
        small, large = (
            (part.left, part.right)
            if part.operator in ("<=", "<")
            else (part.right, part.left)
        )
        if isinstance(small, Abs):
            w1 = _certify_single_transcendental_cmp(small.operand, large, strict, var_name, lo, hi)
            w2 = _certify_single_transcendental_cmp(-small.operand, large, strict, var_name, lo, hi)
            if w1 is None or w2 is None:
                return None
            witnesses.extend([w1, w2])
        else:
            w = _certify_single_transcendental_cmp(small, large, strict, var_name, lo, hi)
            if w is None:
                return None
            witnesses.append(w)

    icert = IntervalCert(
        bounds=box,
        scheme="transcendental-taylor",
        subboxes=1,
        subdivisions=(box,),
        detail=(
            f"transcendental elementary enclosure ({', '.join(sorted(transcendentals))}: "
            f"{', '.join(w['kind'] for w in witnesses)})"
        ),
    )
    return Certificate(
        obligation_id=obligation.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=icert, goal=obligation.goal, origin=obligation.origin),
        counterexample=None,
        backend="intervals",
        metadata={
            "obligation_digest": obligation.digest(),
            "subboxes": 1,
            "transcendentals": sorted(transcendentals),
            "strategy": "elementary_taylor",
            "witnesses": witnesses,
        },
    )

