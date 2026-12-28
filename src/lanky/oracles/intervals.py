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

__all__ = ["DEFAULT_MAX_SPLITS", "IntervalOracle", "certify_rounding_obligation"]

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
        icert = IntervalCert(
            bounds=box,
            scheme="interval",
            subboxes=proved_boxes,
            output_bounds=out_bounds,
            subdivisions=tuple(proved_subboxes),
            detail=f"proved across {proved_boxes} exact interval sub-box(es)",
        )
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
            metadata={
                "obligation_digest": obligation.digest(),
                "subboxes": proved_boxes,
            },
        )
