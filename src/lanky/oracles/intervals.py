"""Exact outward-rounded interval enclosure oracle emitting :mod:`lanky.proof_ir` certificates.

Discharges bounded real/integer inequality obligations by exact rational interval
enclosure evaluation with adaptive box bisection, and lifts
:class:`~lanky.intervals.RoundingCertificate` objects into unified
:class:`~lanky.proof_ir.Certificate` records with ``evidence_tier="interval-proved"``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lanky.intervals.rounding import RoundingCertificate
    from lanky.proof_ir.types import Certificate, Obligation

__all__ = [
    "DEFAULT_MAX_SPLITS",
    "IntervalOracle",
    "certify_higham_rounding",
    "certify_rounding_obligation",
]

#: Default maximum number of interval sub-boxes evaluated before giving up.
DEFAULT_MAX_SPLITS = 64


def _as_exact_fraction(value: Any) -> Fraction | None:
    """Convert an exact numeric literal or unary-negated constant to a ``Fraction``."""
    from lanky.intervals.core import _rational
    from lanky.ir.nodes import Product

    if isinstance(value, Product) and len(value.children) == 2:
        a, b = value.children
        qa, qb = _as_exact_fraction(a), _as_exact_fraction(b)
        if qa is not None and qb is not None:
            return qa * qb
        return None
    return _rational(value)


def _extract_bounds(
    obligation: Obligation,
) -> tuple[dict[str, tuple[Fraction | None, Fraction | None]], list[Any]]:
    """Extract per-variable ``(lo, hi)`` bounds from ``obligation.params`` and ``hypotheses``."""
    from lanky.ir.nodes import Comparison, Var
    from lanky.ir.pretty import conjuncts
    from lanky.prelude import FinType, Refined, Sort

    lows: dict[str, Fraction] = {}
    highs: dict[str, Fraction] = {}
    extra_hyps: list[Any] = []

    def tighten_lo(name: str, val: Fraction) -> None:
        prev = lows.get(name)
        if prev is None or val > prev:
            lows[name] = val

    def tighten_hi(name: str, val: Fraction) -> None:
        prev = highs.get(name)
        if prev is None or val < prev:
            highs[name] = val

    all_hyps: list[Any] = []
    for name, dom in obligation.params:
        cur = dom
        while isinstance(cur, Refined):
            for prop in cur.props:
                all_hyps.extend(conjuncts(prop))
            cur = cur.base
        if isinstance(cur, FinType):
            tighten_lo(name, Fraction(0))
            bound_q = _as_exact_fraction(cur.bound)
            if bound_q is not None:
                tighten_hi(name, bound_q - 1)
        elif isinstance(cur, Sort) and cur.name == "Nat":
            tighten_lo(name, Fraction(0))

    for hyp in obligation.hypotheses:
        all_hyps.extend(conjuncts(hyp))

    for prop in all_hyps:
        extra_hyps.append(prop)
        if not isinstance(prop, Comparison):
            continue
        left, op, right = prop.left, prop.operator, prop.right
        if isinstance(left, Var):
            q = _as_exact_fraction(right)
            if q is not None:
                if op in (">=", ">"):
                    tighten_lo(left.name, q)
                elif op in ("<=", "<"):
                    tighten_hi(left.name, q)
                elif op == "==":
                    tighten_lo(left.name, q)
                    tighten_hi(left.name, q)
        elif isinstance(right, Var):
            q = _as_exact_fraction(left)
            if q is not None:
                if op in ("<=", "<"):
                    tighten_lo(right.name, q)
                elif op in (">=", ">"):
                    tighten_hi(right.name, q)
                elif op == "==":
                    tighten_lo(right.name, q)
                    tighten_hi(right.name, q)

    var_names = [name for name, _ in obligation.params]
    for name in sorted((set(lows) | set(highs)) - set(var_names)):
        var_names.append(name)
    bounds = {name: (lows.get(name), highs.get(name)) for name in var_names}
    return bounds, extra_hyps


def _point_satisfies(point: Mapping[str, Fraction], hyps: Sequence[Any]) -> bool:
    """Return True iff every hypothesis evaluates to True at concrete rational ``point``."""
    from lanky.ir import exact_reading
    from lanky.ir.errors import Undecided
    from lanky.ir.eval import evaluate

    if not hyps:
        return True
    try:
        with exact_reading():
            return all(bool(evaluate(h, dict(point))) for h in hyps)
    except (Undecided, ZeroDivisionError, ValueError, TypeError, OverflowError):
        return False


def _eval_goal(goal: Any, env: Mapping[str, Any]) -> bool | None:
    """Evaluate ``goal`` under ``exact_reading()``; return ``None`` on ``Undecided``."""
    from lanky.ir import exact_reading
    from lanky.ir.errors import Undecided
    from lanky.ir.eval import evaluate

    try:
        with exact_reading():
            return bool(evaluate(goal, dict(env)))
    except Undecided:
        return None


def _eval_margin_bounds(goal: Any, env: Mapping[str, Any]) -> tuple[Fraction, Fraction] | None:
    """Compute exact ``Fraction`` enclosure ``(lo, hi)`` of ``left - right`` on a comparison."""
    from lanky.intervals.core import _bounds
    from lanky.ir import exact_reading
    from lanky.ir.errors import Undecided
    from lanky.ir.eval import evaluate
    from lanky.ir.nodes import Comparison

    if not isinstance(goal, Comparison):
        return None
    try:
        with exact_reading():
            diff_val = evaluate(goal.left - goal.right, dict(env))
        return _bounds(diff_val)
    except (Undecided, ZeroDivisionError, ValueError, TypeError, OverflowError):
        return None


def _try_counterexample(
    goal: Any,
    box: Mapping[str, tuple[Fraction, Fraction]],
    hyps: Sequence[Any],
) -> dict[str, Fraction] | None:
    """Probe the midpoint (and endpoints for 1-D boxes) for a concrete refutation."""
    candidates: list[dict[str, Fraction]] = []
    if not box:
        candidates.append({})
    else:
        mid = {k: (lo + hi) / 2 for k, (lo, hi) in box.items()}
        candidates.append(mid)
        if len(box) == 1:
            (k, (lo, hi)), = box.items()
            candidates.append({k: lo})
            candidates.append({k: hi})
    for pt in candidates:
        if not _point_satisfies(pt, hyps):
            continue
        try:
            verdict = _eval_goal(goal, pt)
        except (ZeroDivisionError, ValueError, TypeError, OverflowError):
            continue
        if verdict is False:
            return pt
    return None


def certify_higham_rounding(
    *,
    scheme: str = "dot_product",
    n: int = 8,
    u: Fraction | int | None = None,
    precision: str = "fp64",
    upper_bound: Fraction | int | None = None,
    degree: int | None = None,
    fma: bool = False,
    obligation_id: str | None = None,
) -> tuple[Obligation, Certificate]:
    """Build and certify a Higham IEEE-754 forward rounding error obligation.

    Produces a paired ``(Obligation, Certificate)`` carrying an exact-rational
    :class:`~lanky.proof_ir.RoundingCert` justification with
    ``evidence_tier="interval-proved"`` (ready for kernel-checked Lean 4 replay
    via :func:`~lanky.backends.lean.replay.replay_certificate_in_lean`).

    Supported ``scheme`` values:

    * ``"gamma_monotonicity"``: symbolic well-definedness & monotonicity
      ``u >= 0, 0 <= n1 <= n2, n2 * u < 1 -> 0 <= gamma(n1, u) <= gamma(n2, u)``.
    * ``"gamma_bound"``: concrete FP64/FP32 exact rational ``gamma_n`` well-definedness
      and upper bound ``(n * u < 1) & (0 <= gamma_n) & (gamma_n <= upper_bound)``.
    * ``"fma_step"``: single fused (``fma=True``, ``gamma_1``) or unfused
      (``fma=False``, ``gamma_2``) multiply-add rounding step bound.
    * ``"summation"``: Higham recursive summation bound
      ``|fl(sum x) - sum x| <= gamma_n * sum |x|`` for ``n`` terms.
    * ``"dot_product"``: Higham Theorem 3.1 inner-product bound
      ``|fl(x · y) - x · y| <= gamma_n * (|x| · |y|)`` for length ``n >= 1``.
    * ``"horner"``: Higham Theorem 5.1 Horner polynomial evaluation bound
      ``|fl(p(x)) - p(x)| <= gamma_{2d} * p_abs(|x|)`` (or ``gamma_d`` for ``fma=True``).
    """
    from lanky.intervals.rounding import IEEE754_FP32_U, IEEE754_FP64_U
    from lanky.ir.nodes import Abs, Comparison, Forall, LogicalAnd, Subscript, Var
    from lanky.prelude import Fin, Fn, Nat, Real
    from lanky.proof_ir.types import (
        ROUNDING_SCHEMES,
        Certificate,
        Discharge,
        EvidenceTier,
        Obligation,
        RoundingCert,
    )

    if scheme not in ROUNDING_SCHEMES:
        raise ValueError(
            f"scheme must be one of {sorted(ROUNDING_SCHEMES)}, got {scheme!r}"
        )

    if u is None:
        if precision == "fp64":
            u_q = IEEE754_FP64_U
        elif precision == "fp32":
            u_q = IEEE754_FP32_U
        else:
            raise ValueError(
                f"precision must be 'fp64' or 'fp32' when u is omitted, got {precision!r}"
            )
    else:
        if isinstance(u, bool):
            raise TypeError(f"u must be a rational number, got {u!r}")
        u_q = u if isinstance(u, Fraction) else Fraction(u)
        if precision == "fp64" and u_q == IEEE754_FP32_U:
            precision = "fp32"
        elif u_q not in (IEEE754_FP64_U, IEEE754_FP32_U):
            precision = "custom"

    if scheme == "horner":
        deg = n if degree is None else degree
        if isinstance(deg, bool) or not isinstance(deg, int) or deg < 0:
            raise ValueError(f"horner degree must be a nonnegative int, got {deg!r}")
        eff_n = deg if fma else 2 * deg
    elif scheme == "fma_step":
        deg = None
        eff_n = 1 if fma else 2
    else:
        deg = degree
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be a nonnegative int, got {n!r}")
        if scheme == "dot_product" and n < 1:
            raise ValueError(f"dot_product requires n >= 1, got {n}")
        eff_n = n

    nu = Fraction(eff_n) * u_q
    if nu >= 1:
        raise ValueError(
            f"Higham side condition n * u < 1 violated: n={eff_n}, u={u_q}, n*u={nu}"
        )
    gamma_q = nu / (Fraction(1) - nu)
    if upper_bound is None:
        ub_q = gamma_q
    else:
        if isinstance(upper_bound, bool):
            raise TypeError(f"upper_bound must be rational, got {upper_bound!r}")
        ub_q = upper_bound if isinstance(upper_bound, Fraction) else Fraction(upper_bound)
        if ub_q < gamma_q:
            raise ValueError(
                f"upper_bound={ub_q} is smaller than exact gamma_{eff_n}={gamma_q}"
            )

    ob_id = obligation_id or f"higham_{scheme}_{precision}_n{eff_n}"
    if scheme == "gamma_monotonicity":
        u_v, n1_v, n2_v = Var("u"), Var("n1"), Var("n2")
        g1 = (n1_v * u_v) / (1 - n1_v * u_v)
        g2 = (n2_v * u_v) / (1 - n2_v * u_v)
        ob = Obligation(
            id=ob_id,
            params=(("u", Real), ("n1", Real), ("n2", Real)),
            hypotheses=(u_v >= 0, n1_v >= 0, n1_v <= n2_v, n2_v * u_v < 1),
            goal=LogicalAnd((Comparison(0, "<=", g1), Comparison(g1, "<=", g2))),
            tags=("rounding", "higham", scheme, precision),
        )
    elif scheme == "gamma_bound":
        from lanky.ir.nodes import Add, Product, Quotient

        nu_term = Product((eff_n, u_q))
        den_term = Add((1, Product((-1, nu_term))))
        g_expr = Quotient(nu_term, den_term)
        ob = Obligation(
            id=ob_id,
            params=(),
            hypotheses=(),
            goal=LogicalAnd(
                (
                    Comparison(nu_term, "<", 1),
                    Comparison(0, "<=", g_expr),
                    Comparison(g_expr, "<=", ub_q),
                )
            ),
            tags=("rounding", "higham", scheme, precision),
        )
    elif scheme == "fma_step":
        a_v, b_v, c_v = Var("a"), Var("b"), Var("c")
        if fma:
            d_v = Var("d")
            ob = Obligation(
                id=ob_id,
                params=(("a", Real), ("b", Real), ("c", Real), ("d", Real)),
                hypotheses=(Abs(d_v) <= u_q,),
                goal=Comparison(
                    Abs((a_v * b_v + c_v) * (1 + d_v) - (a_v * b_v + c_v)),
                    "<=",
                    ub_q * (Abs(a_v) * Abs(b_v) + Abs(c_v)),
                ),
                tags=("rounding", "higham", scheme, precision),
            )
        else:
            dm_v, da_v = Var("dm"), Var("da")
            ob = Obligation(
                id=ob_id,
                params=(
                    ("a", Real),
                    ("b", Real),
                    ("c", Real),
                    ("dm", Real),
                    ("da", Real),
                ),
                hypotheses=(Abs(dm_v) <= u_q, Abs(da_v) <= u_q),
                goal=Comparison(
                    Abs(((a_v * b_v) * (1 + dm_v) + c_v) * (1 + da_v) - (a_v * b_v + c_v)),
                    "<=",
                    ub_q * (Abs(a_v) * Abs(b_v) + Abs(c_v)),
                ),
                tags=("rounding", "higham", scheme, precision),
            )
    elif scheme == "summation":
        k = Var("k")
        xv, sv, shv, sabsv, dv = Var("x"), Var("s"), Var("sh"), Var("s_abs"), Var("d")
        fn_t = Fn[Nat, Real]
        ob = Obligation(
            id=ob_id,
            params=(("x", fn_t), ("s", fn_t), ("sh", fn_t), ("s_abs", fn_t), ("d", fn_t)),
            hypotheses=(
                Comparison(Subscript(sv, 0), "==", 0),
                Comparison(Subscript(shv, 0), "==", 0),
                Comparison(Subscript(sabsv, 0), "==", 0),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(Subscript(sv, k + 1), "==", Subscript(sv, k) + Subscript(xv, k)),
                ),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(
                        Subscript(shv, k + 1),
                        "==",
                        (Subscript(shv, k) + Subscript(xv, k)) * (1 + Subscript(dv, k)),
                    ),
                ),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(
                        Subscript(sabsv, k + 1),
                        "==",
                        Subscript(sabsv, k) + Abs(Subscript(xv, k)),
                    ),
                ),
                Forall(((k, Fin[eff_n]),), Comparison(Abs(Subscript(dv, k)), "<=", u_q)),
            ),
            goal=Comparison(
                Abs(Subscript(shv, eff_n) - Subscript(sv, eff_n)),
                "<=",
                ub_q * Subscript(sabsv, eff_n),
            ),
            tags=("rounding", "higham", scheme, precision),
        )
    elif scheme == "dot_product":
        k = Var("k")
        xv, yv = Var("x"), Var("y")
        sv, shv, sabsv = Var("s"), Var("sh"), Var("s_abs")
        dmv, dav = Var("dm"), Var("da")
        fn_t = Fn[Nat, Real]
        ob = Obligation(
            id=ob_id,
            params=(
                ("x", fn_t),
                ("y", fn_t),
                ("s", fn_t),
                ("sh", fn_t),
                ("s_abs", fn_t),
                ("dm", fn_t),
                ("da", fn_t),
            ),
            hypotheses=(
                Comparison(Subscript(sv, 0), "==", 0),
                Comparison(Subscript(shv, 0), "==", 0),
                Comparison(Subscript(sabsv, 0), "==", 0),
                Comparison(Subscript(dav, 0), "==", 0),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(
                        Subscript(sv, k + 1),
                        "==",
                        Subscript(sv, k) + Subscript(xv, k) * Subscript(yv, k),
                    ),
                ),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(
                        Subscript(shv, k + 1),
                        "==",
                        (
                            Subscript(shv, k)
                            + (Subscript(xv, k) * Subscript(yv, k)) * (1 + Subscript(dmv, k))
                        )
                        * (1 + Subscript(dav, k)),
                    ),
                ),
                Forall(
                    ((k, Fin[eff_n]),),
                    Comparison(
                        Subscript(sabsv, k + 1),
                        "==",
                        Subscript(sabsv, k) + Abs(Subscript(xv, k)) * Abs(Subscript(yv, k)),
                    ),
                ),
                Forall(((k, Fin[eff_n]),), Comparison(Abs(Subscript(dmv, k)), "<=", u_q)),
                Forall(((k, Fin[eff_n]),), Comparison(Abs(Subscript(dav, k)), "<=", u_q)),
            ),
            goal=Comparison(
                Abs(Subscript(shv, eff_n) - Subscript(sv, eff_n)),
                "<=",
                ub_q * Subscript(sabsv, eff_n),
            ),
            tags=("rounding", "higham", scheme, precision),
        )
    else:  # scheme == "horner"
        assert deg is not None
        k = Var("k")
        xv = Var("x")
        bv, pv, hv, pabsv = Var("b"), Var("p"), Var("h"), Var("p_abs")
        dmv, dav = Var("dm"), Var("da")
        fn_t = Fn[Nat, Real]
        common_hyps: list[Any] = [
            Comparison(Subscript(pv, 0), "==", Subscript(bv, 0)),
            Comparison(Subscript(hv, 0), "==", Subscript(bv, 0)),
            Comparison(Subscript(pabsv, 0), "==", Abs(Subscript(bv, 0))),
            Forall(
                ((k, Fin[deg]),),
                Comparison(
                    Subscript(pv, k + 1), "==", Subscript(pv, k) * xv + Subscript(bv, k + 1)
                ),
            ),
            Forall(
                ((k, Fin[deg]),),
                Comparison(
                    Subscript(pabsv, k + 1),
                    "==",
                    Subscript(pabsv, k) * Abs(xv) + Abs(Subscript(bv, k + 1)),
                ),
            ),
        ]
        if fma:
            params: tuple[tuple[str, Any], ...] = (
                ("x", Real),
                ("b", fn_t),
                ("p", fn_t),
                ("h", fn_t),
                ("p_abs", fn_t),
                ("da", fn_t),
            )
            common_hyps.extend(
                [
                    Forall(
                        ((k, Fin[deg]),),
                        Comparison(
                            Subscript(hv, k + 1),
                            "==",
                            (Subscript(hv, k) * xv + Subscript(bv, k + 1))
                            * (1 + Subscript(dav, k)),
                        ),
                    ),
                    Forall(((k, Fin[deg]),), Comparison(Abs(Subscript(dav, k)), "<=", u_q)),
                ]
            )
        else:
            params = (
                ("x", Real),
                ("b", fn_t),
                ("p", fn_t),
                ("h", fn_t),
                ("p_abs", fn_t),
                ("dm", fn_t),
                ("da", fn_t),
            )
            common_hyps.extend(
                [
                    Forall(
                        ((k, Fin[deg]),),
                        Comparison(
                            Subscript(hv, k + 1),
                            "==",
                            (
                                (Subscript(hv, k) * xv) * (1 + Subscript(dmv, k))
                                + Subscript(bv, k + 1)
                            )
                            * (1 + Subscript(dav, k)),
                        ),
                    ),
                    Forall(((k, Fin[deg]),), Comparison(Abs(Subscript(dmv, k)), "<=", u_q)),
                    Forall(((k, Fin[deg]),), Comparison(Abs(Subscript(dav, k)), "<=", u_q)),
                ]
            )
        ob = Obligation(
            id=ob_id,
            params=params,
            hypotheses=tuple(common_hyps),
            goal=Comparison(
                Abs(Subscript(hv, deg) - Subscript(pv, deg)),
                "<=",
                ub_q * Subscript(pabsv, deg),
            ),
            tags=("rounding", "higham", scheme, precision),
        )

    rcert = RoundingCert(
        u=u_q,
        n=eff_n,
        gamma_n=gamma_q,
        scheme=scheme,
        upper_bound=ub_q,
        degree=deg,
        fma=fma,
        precision=precision,
        detail=(
            f"Higham {scheme} ({precision}, n={eff_n}, u={u_q}, "
            f"gamma_n={gamma_q}, bound={ub_q})"
        ),
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=rcert, goal=ob.goal, origin=ob.origin),
        counterexample=None,
        backend="intervals",
        metadata={
            "obligation_digest": ob.digest(),
            "scheme": scheme,
            "precision": precision,
            "n": eff_n,
            "degree": deg,
            "fma": fma,
            "u": u_q,
            "gamma_n": gamma_q,
            "upper_bound": ub_q,
        },
    )
    return ob, cert


def certify_rounding_obligation(
    obligation: Obligation,
    cert: RoundingCertificate,
    *,
    detail: str = "",
) -> Certificate:
    """Wrap a :class:`~lanky.intervals.RoundingCertificate` into a :class:`Certificate`."""
    from lanky.proof_ir.types import Certificate, Discharge, EvidenceTier, IntervalCert

    icert = IntervalCert(
        bounds={},
        scheme=cert.scheme,
        error_bound=cert.bound,
        domain=cert.domain,
        subboxes=cert.pieces,
        detail=detail or f"{cert.scheme} degree-{cert.degree} rounding bound <= {cert.bound}",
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
            "scheme": cert.scheme,
            "degree": cert.degree,
            "depth": cert.depth,
            "fma": cert.fma,
            "pieces": cert.pieces,
            "bound": cert.bound,
        },
    )


def _detect_transcendentals(node: Any) -> frozenset[str]:
    """Return the set of elementary transcendental names occurring in ``node``."""
    from lanky.ir.nodes import Elementary, OpaqueCall, Term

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
    from lanky.ir.nodes import Add, Power, Product, Quotient, Var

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
    import math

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
    import math

    acc: tuple[Fraction, ...] = (Fraction(0),)
    u_pow: tuple[Fraction, ...] = (Fraction(1),)
    for k in range(terms):
        acc = _poly_add(acc, u_pow, Fraction(1, math.factorial(k)))
        if k + 1 < terms:
            u_pow = _poly_mul(u_pow, u_poly)
    return acc


def _unwrap_transcendental_call(node: Any) -> tuple[str, Any] | None:
    from lanky.ir.nodes import Elementary, OpaqueCall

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
    import math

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
    from lanky.ir.nodes import Abs, Comparison
    from lanky.ir.pretty import conjuncts
    from lanky.proof_ir.types import Certificate, Discharge, EvidenceTier, IntervalCert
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


class IntervalOracle:
    """Exact outward-rounded interval oracle emitting :mod:`lanky.proof_ir` certificates."""

    name = "intervals"

    def __init__(self, *, max_splits: int = DEFAULT_MAX_SPLITS) -> None:
        if max_splits < 1:
            raise ValueError(f"max_splits must be >= 1, got {max_splits}")
        self.max_splits = max_splits

    def trust_class(self) -> str:
        """Exact outward-rounded rational interval arithmetic is a sound decision procedure."""
        return "decision"

    def availability(self) -> tuple[bool, str]:
        """Always available (100% pure Python stdlib)."""
        return True, "exact outward-rounded interval arithmetic"

    def certify_rounding(
        self, obligation: Obligation, cert: RoundingCertificate, *, detail: str = ""
    ) -> Certificate:
        """Lift a :class:`~lanky.intervals.RoundingCertificate` into a :class:`Certificate`."""
        return certify_rounding_obligation(obligation, cert, detail=detail)

    def prove_obligation(
        self,
        obligation: Obligation,
        /,
        *,
        max_splits: int | None = None,
    ) -> Certificate:
        """Discharge or refute ``obligation`` over bounded intervals using exact enclosures."""
        from lanky.intervals.core import Interval
        from lanky.ir.pretty import free_variables
        from lanky.proof_ir.types import Certificate, Discharge, EvidenceTier, IntervalCert

        limit = self.max_splits if max_splits is None else max_splits
        transcendentals = _detect_transcendentals(obligation.goal)
        raw_bounds, all_hyps = _extract_bounds(obligation)
        needed_vars = set(free_variables(obligation.goal))
        box: dict[str, tuple[Fraction, Fraction]] = {}
        for var in sorted(needed_vars):
            pair = raw_bounds.get(var)
            if pair is None or pair[0] is None or pair[1] is None:
                return Certificate(
                    obligation_id=obligation.id,
                    status="declined",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": f"variable {var!r} lacks finite lower and upper bounds",
                    },
                )
            lo, hi = pair
            if lo > hi:
                return Certificate(
                    obligation_id=obligation.id,
                    status="declined",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": f"empty interval domain for {var!r}: [{lo}, {hi}]",
                    },
                )
            box[var] = (lo, hi)

        queue: deque[dict[str, tuple[Fraction, Fraction]]] = deque([box])
        proved_subboxes: list[dict[str, tuple[Fraction, Fraction]]] = []
        margin_lo: Fraction | None = None
        margin_hi: Fraction | None = None
        evaluated = 0

        while queue:
            current = queue.popleft()
            evaluated += 1
            env = {
                name: (lo if lo == hi else Interval(lo, hi))
                for name, (lo, hi) in current.items()
            }
            try:
                verdict = _eval_goal(obligation.goal, env)
            except (ZeroDivisionError, ValueError, TypeError, OverflowError) as exc:
                cex = _try_counterexample(obligation.goal, current, all_hyps)
                if cex is not None:
                    return Certificate(
                        obligation_id=obligation.id,
                        status="refuted",
                        evidence_tier=EvidenceTier.REFUTED,
                        proof=None,
                        counterexample=cex,
                        backend=self.name,
                        metadata={
                            "obligation_digest": obligation.digest(),
                            "subboxes": evaluated,
                        },
                    )
                return Certificate(
                    obligation_id=obligation.id,
                    status="unproved",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": f"interval evaluation raised {type(exc).__name__}: {exc}",
                    },
                )

            if verdict is True:
                proved_subboxes.append(current)
                margin = _eval_margin_bounds(obligation.goal, env)
                if margin is not None:
                    m_lo, m_hi = margin
                    margin_lo = m_lo if margin_lo is None else min(margin_lo, m_lo)
                    margin_hi = m_hi if margin_hi is None else max(margin_hi, m_hi)
                continue

            cex = _try_counterexample(obligation.goal, current, all_hyps)
            if cex is not None:
                return Certificate(
                    obligation_id=obligation.id,
                    status="refuted",
                    evidence_tier=EvidenceTier.REFUTED,
                    proof=None,
                    counterexample=cex,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "subboxes": evaluated,
                    },
                )

            # For transcendental inequalities not settled on the whole box, try a single-shot
            # exact Taylor / elementary witness before falling back to multi-box subdivision.
            if transcendentals and evaluated == 1:
                taylor_cert = _try_certify_transcendental_taylor(
                    obligation, box, transcendentals
                )
                if taylor_cert is not None:
                    return taylor_cert

            # Subdivide widest non-degenerate variable interval if budget permits
            splittable = [
                (hi - lo, name, lo, hi)
                for name, (lo, hi) in current.items()
                if hi > lo
            ]
            if not splittable or evaluated + len(queue) >= limit:
                return Certificate(
                    obligation_id=obligation.id,
                    status="unproved",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "subboxes": evaluated,
                        "reason": "interval enclosure undecided within subdivision budget",
                    },
                )
            splittable.sort(key=lambda item: (item[0], item[1]), reverse=True)
            _width, var_name, lo, hi = splittable[0]
            mid = (lo + hi) / 2
            left_box = {**current, var_name: (lo, mid)}
            right_box = {**current, var_name: (mid, hi)}
            queue.append(left_box)
            queue.append(right_box)

        proved_boxes = len(proved_subboxes)
        out_bounds = (
            (margin_lo, margin_hi)
            if margin_lo is not None and margin_hi is not None
            else None
        )
        scheme = "transcendental-monotone" if transcendentals else "interval"
        icert = IntervalCert(
            bounds=box,
            scheme=scheme,
            subboxes=proved_boxes,
            output_bounds=out_bounds,
            subdivisions=tuple(proved_subboxes),
            detail=(
                f"transcendental ({', '.join(sorted(transcendentals))}) proved across "
                f"{proved_boxes} exact interval sub-box(es)"
                if transcendentals
                else f"proved across {proved_boxes} exact interval sub-box(es)"
            ),
        )
        meta: dict[str, Any] = {
            "obligation_digest": obligation.digest(),
            "subboxes": proved_boxes,
        }
        if transcendentals:
            meta["transcendentals"] = sorted(transcendentals)
        return Certificate(
            obligation_id=obligation.id,
            status="proved",
            evidence_tier=EvidenceTier.INTERVAL_PROVED,
            proof=Discharge(
                justification=icert,
                goal=obligation.goal,
                origin=obligation.origin,
            ),
            counterexample=None,
            backend=self.name,
            metadata=meta,
        )
