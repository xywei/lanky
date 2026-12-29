"""Static catastrophic-cancellation auditing and ``CondBoundCert`` emission.

Walks any :mod:`lanky.ir` expression over exact rational interval input boxes,
bounding the subtraction/summation condition number

    cond_sub = sum(|t_i|) / |sum(t_i)|

(and division propagation / near-pole amplification for ``a / (x - x_j)``) via
exact outward-rounded interval arithmetic with adaptive box subdivision.

Emits a structured :class:`CondBoundCert` wrapping a backend-agnostic
:class:`lanky.proof_ir.Certificate` with concrete cancellation witnesses and
optional cancellation-free rewrite suggestions.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lanky.intervals.float_format import (
    _as_bounds_pair,
    _box_env,
    _enclose_node,
    _split_boxes,
    _to_fraction,
    normalize_boxes,
)
from lanky.ir.errors import Undecided, UndefinedValue
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    Extremum,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Term,
    Var,
)
from lanky.ir.pretty import render

if TYPE_CHECKING:
    from lanky.proof_ir.types import Certificate, Origin

__all__ = [
    "DEFAULT_MAX_COND",
    "CancellationAudit",
    "CancellationHotspot",
    "CondBoundCert",
    "audit_cancellation",
]

#: Default condition-number threshold (~4 lost decimal digits).
DEFAULT_MAX_COND: Fraction = Fraction(10_000)


# {{{ Data structures


@dataclass(frozen=True)
class CancellationHotspot:
    """One subtraction, summation, or division site exhibiting high cancellation amplification."""

    expr_str: str
    op: str
    cond_lower: Fraction
    cond_upper: Fraction | None
    digits_lost: float
    witness: Mapping[str, Fraction] | None = None
    witness_cond: Fraction | None = None
    witness_digits_lost: float | None = None
    sub_box: Mapping[str, tuple[Fraction, Fraction]] | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.witness is not None and not isinstance(self.witness, MappingProxyType):
            object.__setattr__(self, "witness", MappingProxyType(dict(self.witness)))
        if self.sub_box is not None and not isinstance(self.sub_box, MappingProxyType):
            object.__setattr__(self, "sub_box", MappingProxyType(dict(self.sub_box)))


@dataclass(frozen=True, eq=False)
class CondBoundCert:
    """Interval-certified cancellation condition-number verdict wrapping a ProofIR ``Certificate``.

    When to use / Gotchas:
        * Returned by :meth:`CancellationAudit.audit` and :func:`audit_cancellation`.
        * Inspect ``cancellation_free``, ``max_cond_upper`` (``None`` when a pole
          or zero-crossing makes cancellation unbounded), ``max_digits_lost``, and
          ``hotspots`` (each with concrete witness points).
        * Call :func:`~lanky.diagnose.synthesize_safe_piecewise` when
          ``cancellation_free`` is ``False`` to synthesize guarded safe branches.

    Example:
        >>> from lanky import audit_cancellation
        >>> from lanky.ir import Var
        >>> cert = audit_cancellation(Var("a") - Var("b"), {"a": (10, 12), "b": (1, 2)})
        >>> cert.cancellation_free, cert.evidence_tier
        (True, 'interval-proved')

    Trust / Evidence:
        ``interval-proved`` when ``cancellation_free`` is ``True``; ``refuted``
        with a concrete witness when ``max_cond`` is exceeded or a pole is hit;
        upgradeable to ``lean-proved`` via :func:`lanky.backends.lean.replay_proof_ir`.
    """

    expr_str: str
    bounds: Mapping[str, tuple[Fraction, Fraction]]
    threshold: Fraction
    max_cond_upper: Fraction | None
    max_digits_lost: float
    cancellation_free: bool
    hotspots: tuple[CancellationHotspot, ...]
    certificate: Certificate
    suggested_rewrite: Any | None = None
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.bounds, MappingProxyType):
            object.__setattr__(self, "bounds", MappingProxyType(dict(self.bounds)))
        object.__setattr__(self, "hotspots", tuple(self.hotspots))

    def __eq__(self, other: object) -> bool:
        if type(other) is not CondBoundCert:
            return NotImplemented
        from lanky.proof_ir.types import _struct_eq

        return (
            self.expr_str == other.expr_str
            and self.bounds == other.bounds
            and self.threshold == other.threshold
            and self.max_cond_upper == other.max_cond_upper
            and self.max_digits_lost == other.max_digits_lost
            and self.cancellation_free == other.cancellation_free
            and self.hotspots == other.hotspots
            and self.certificate == other.certificate
            and _struct_eq(self.suggested_rewrite, other.suggested_rewrite)
            and self.summary == other.summary
        )

    def __hash__(self) -> int:
        from lanky.proof_ir.types import _struct_key

        return hash(
            (
                self.expr_str,
                _struct_key(self.bounds),
                self.threshold,
                self.max_cond_upper,
                self.max_digits_lost,
                self.cancellation_free,
                self.hotspots,
                self.certificate,
                _struct_key(self.suggested_rewrite),
                self.summary,
            )
        )

    @property
    def obligation_id(self) -> str:
        return self.certificate.obligation_id

    @property
    def status(self) -> str:
        return self.certificate.status

    @property
    def evidence_tier(self) -> str | None:
        return self.certificate.evidence_tier

    @property
    def is_proved(self) -> bool:
        return self.certificate.is_proved

    @property
    def is_refuted(self) -> bool:
        return self.certificate.is_refuted

    @property
    def proof(self) -> Any:
        return self.certificate.proof

    @property
    def counterexample(self) -> Mapping[str, Any] | None:
        return self.certificate.counterexample

    def digest(self) -> str:
        """Deterministic SHA-256 digest of the underlying ProofIR certificate."""
        return self.certificate.digest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this certificate to a JSON-compatible dictionary via ProofIR serde."""
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "cond_bound_cert",
            "expr_str": self.expr_str,
            "bounds": {
                k: [_encode_value(lo), _encode_value(hi)] for k, (lo, hi) in self.bounds.items()
            },
            "threshold": _encode_value(self.threshold),
            "max_cond_upper": (
                None if self.max_cond_upper is None else _encode_value(self.max_cond_upper)
            ),
            "max_digits_lost": (
                None if math.isinf(self.max_digits_lost) else self.max_digits_lost
            ),
            "cancellation_free": self.cancellation_free,
            "hotspots": [
                {
                    "expr_str": h.expr_str,
                    "op": h.op,
                    "cond_lower": _encode_value(h.cond_lower),
                    "cond_upper": (
                        None if h.cond_upper is None else _encode_value(h.cond_upper)
                    ),
                    "digits_lost": None if math.isinf(h.digits_lost) else h.digits_lost,
                    "witness": (
                        None
                        if h.witness is None
                        else {k: _encode_value(v) for k, v in h.witness.items()}
                    ),
                    "witness_cond": (
                        None if h.witness_cond is None else _encode_value(h.witness_cond)
                    ),
                    "witness_digits_lost": (
                        None
                        if (h.witness_digits_lost is None or math.isinf(h.witness_digits_lost))
                        else h.witness_digits_lost
                    ),
                    "sub_box": (
                        None
                        if h.sub_box is None
                        else {
                            k: [_encode_value(lo), _encode_value(hi)]
                            for k, (lo, hi) in h.sub_box.items()
                        }
                    ),
                    "detail": h.detail,
                }
                for h in self.hotspots
            ],
            "suggested_rewrite": (
                None if self.suggested_rewrite is None else _encode_value(self.suggested_rewrite)
            ),
            "certificate": self.certificate.to_dict(),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CondBoundCert:
        """Reconstruct a :class:`CondBoundCert` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import _decode_value
        from lanky.proof_ir.types import Certificate

        bounds = {
            str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
            for k, pair in (data.get("bounds") or {}).items()
        }
        raw_upper = data.get("max_cond_upper")
        raw_digits = data.get("max_digits_lost")
        raw_sug = data.get("suggested_rewrite")
        hotspots = tuple(
            CancellationHotspot(
                expr_str=str(h["expr_str"]),
                op=str(h["op"]),
                cond_lower=_decode_value(h["cond_lower"]),
                cond_upper=(
                    None if h.get("cond_upper") is None else _decode_value(h["cond_upper"])
                ),
                digits_lost=(
                    math.inf if h.get("digits_lost") is None else float(h["digits_lost"])
                ),
                witness=(
                    None
                    if h.get("witness") is None
                    else {str(k): _decode_value(v) for k, v in h["witness"].items()}
                ),
                witness_cond=(
                    None if h.get("witness_cond") is None else _decode_value(h["witness_cond"])
                ),
                witness_digits_lost=(
                    None
                    if h.get("witness_digits_lost") is None
                    else float(h["witness_digits_lost"])
                ),
                sub_box=(
                    None
                    if h.get("sub_box") is None
                    else {
                        str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
                        for k, pair in h["sub_box"].items()
                    }
                ),
                detail=str(h.get("detail", "")),
            )
            for h in data.get("hotspots", ())
        )
        return cls(
            expr_str=str(data["expr_str"]),
            bounds=bounds,
            threshold=_decode_value(data["threshold"]),
            max_cond_upper=None if raw_upper is None else _decode_value(raw_upper),
            max_digits_lost=math.inf if raw_digits is None else float(raw_digits),
            cancellation_free=bool(data["cancellation_free"]),
            hotspots=hotspots,
            certificate=Certificate.from_dict(data["certificate"]),
            suggested_rewrite=None if raw_sug is None else _decode_value(raw_sug),
            summary=str(data.get("summary", "")),
        )


# }}}


# {{{ Interval condition-number analysis & witness search


def _digits_lost(cond: Fraction | None) -> float:
    if cond is None:
        return math.inf
    if cond <= 1:
        return 0.0
    try:
        return math.log10(float(cond))
    except (OverflowError, ValueError):
        return (cond.numerator.bit_length() - cond.denominator.bit_length()) * math.log10(2.0)


def _abs_bounds(lo: Fraction, hi: Fraction) -> tuple[Fraction, Fraction]:
    if lo >= 0:
        return lo, hi
    if hi <= 0:
        return -hi, -lo
    return Fraction(0), max(-lo, hi)


def _add_cond_bounds(
    child_bounds: list[tuple[Fraction, Fraction]],
    sum_bounds: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction | None]:
    """Rigorous lower/upper bounds on ``sum(|t_i|) / |sum(t_i)|`` over a sub-box."""
    all_nonneg = all(lo >= 0 for lo, _ in child_bounds)
    all_nonpos = all(hi <= 0 for _, hi in child_bounds)
    if all_nonneg or all_nonpos:
        return Fraction(1), Fraction(1)

    num_lo = Fraction(0)
    num_hi = Fraction(0)
    for lo, hi in child_bounds:
        a_lo, a_hi = _abs_bounds(lo, hi)
        num_lo += a_lo
        num_hi += a_hi

    if num_hi == 0:
        return Fraction(1), Fraction(1)

    den_lo, den_hi = _abs_bounds(sum_bounds[0], sum_bounds[1])
    if den_lo == 0:
        # Sum enclosure contains 0 while summands can be nonzero -> unbounded cancellation.
        c_lo = Fraction(1) if den_hi == 0 else max(Fraction(1), num_lo / den_hi)
        return c_lo, None

    c_lo = max(Fraction(1), num_lo / den_hi) if den_hi > 0 else Fraction(1)
    c_hi = max(Fraction(1), num_hi / den_lo)
    return c_lo, c_hi


def _concrete_add_cond(
    node: Add, point: Mapping[str, Fraction]
) -> tuple[Fraction | None, bool]:
    """Evaluate ``cond_sub(node)`` at a concrete rational ``point``.

    Returns ``(cond, ok)`` where ``cond is None`` with ``ok=True`` means exact
    total cancellation (nonzero terms summing to exact zero).
    """
    try:
        child_vals = [_as_bounds_pair(_enclose_node(c, point)) for c in node.children]
        sum_lo, sum_hi = _as_bounds_pair(_enclose_node(node, point))
    except (ZeroDivisionError, OverflowError, Undecided, UndefinedValue, ValueError, TypeError):
        return None, False

    num_lo = sum(_abs_bounds(lo, hi)[0] for lo, hi in child_vals)
    num_hi = sum(_abs_bounds(lo, hi)[1] for lo, hi in child_vals)
    if num_hi == 0:
        return Fraction(1), True
    den_lo, den_hi = _abs_bounds(sum_lo, sum_hi)
    if den_lo == 0 and den_hi == 0:
        return None, True
    if den_hi == 0:
        return None, True
    # Sound lower bound on the concrete condition number at this point (guaranteed real!).
    return max(Fraction(1), num_lo / den_hi), True


def _sample_points(sub_box: Mapping[str, tuple[Fraction, Fraction]]) -> list[dict[str, Fraction]]:
    names = sorted(sub_box)
    if not names:
        return [{}]
    mid = {k: (sub_box[k][0] + sub_box[k][1]) / 2 for k in names}
    pts: list[dict[str, Fraction]] = [mid]
    if len(names) <= 4:
        corners = [
            [sub_box[k][0], sub_box[k][1]] if sub_box[k][0] != sub_box[k][1] else [sub_box[k][0]]
            for k in names
        ]
        for combo in itertools.product(*corners):
            pts.append(dict(zip(names, combo, strict=True)))
    return pts


def _probe_add_witness(
    node: Add,
    sub_box: Mapping[str, tuple[Fraction, Fraction]],
    threshold: Fraction,
) -> tuple[dict[str, Fraction] | None, Fraction | None]:
    """Find a concrete point in ``sub_box`` maximizing cancellation on ``node``."""
    best_pt: dict[str, Fraction] | None = None
    best_cond: Fraction | None = Fraction(0)

    candidates = _sample_points(sub_box)
    # If node changes sign between two corners, bisect linearly along that segment to find a
    # tight cancellation witness close to zero.
    neg_pt: dict[str, Fraction] | None = None
    pos_pt: dict[str, Fraction] | None = None
    for pt in candidates:
        cond, ok = _concrete_add_cond(node, pt)
        if not ok:
            continue
        if cond is None:
            return pt, None
        if best_cond is not None and cond > best_cond:
            best_cond = cond
            best_pt = pt
        try:
            lo, hi = _as_bounds_pair(_enclose_node(node, pt))
            if hi < 0 and neg_pt is None:
                neg_pt = pt
            elif lo > 0 and pos_pt is None:
                pos_pt = pt
        except (ZeroDivisionError, OverflowError, Undecided, UndefinedValue, ValueError, TypeError):
            pass

    if neg_pt is not None and pos_pt is not None and (
        best_cond is not None and best_cond <= threshold
    ):
        a_pt, b_pt = dict(neg_pt), dict(pos_pt)
        for _ in range(28):
            m_pt = {k: (a_pt[k] + b_pt[k]) / 2 for k in a_pt}
            cond, ok = _concrete_add_cond(node, m_pt)
            if ok:
                if cond is None:
                    return m_pt, None
                if best_cond is not None and cond > best_cond:
                    best_cond = cond
                    best_pt = m_pt
                if best_cond is not None and best_cond > threshold * 100:
                    break
            try:
                lo, hi = _as_bounds_pair(_enclose_node(node, m_pt))
            except (ZeroDivisionError, OverflowError, Undecided, UndefinedValue, ValueError):
                break
            if hi < 0:
                a_pt = m_pt
            elif lo > 0:
                b_pt = m_pt
            else:
                break

    if best_pt is None:
        return None, None
    return best_pt, best_cond


def _cond_more_severe(
    a_upper: Fraction | None, b_upper: Fraction | None
) -> bool:
    if a_upper is None:
        return b_upper is not None
    if b_upper is None:
        return False
    return a_upper > b_upper


def _audit_box(
    expr: Any,
    sub_box: Mapping[str, tuple[Fraction, Fraction]],
    threshold: Fraction,
    site_records: dict[
        tuple[str, str],
        tuple[Any, str, Fraction, Fraction | None, Mapping[str, tuple[Fraction, Fraction]]],
    ],
) -> None:
    """Walk ``expr`` over ``sub_box`` and update worst-case condition bounds per site."""
    env = _box_env(sub_box)

    def _record(
        node: Any, op: str, c_lo: Fraction, c_hi: Fraction | None
    ) -> None:
        label = render(node) if isinstance(node, Term) else str(node)
        key = (op, label)
        prev = site_records.get(key)
        if prev is None or _cond_more_severe(c_hi, prev[3]):
            site_records[key] = (node, op, c_lo, c_hi, sub_box)

    def _walk(node: Any) -> tuple[Fraction | None, Fraction | None, Any]:
        """Return ``(inner_cond_lo, inner_cond_hi, enclosed_val_or_None)``."""
        if not isinstance(node, Term):
            return Fraction(1), Fraction(1), _enclose_node(node, env)

        if isinstance(node, Var):
            return Fraction(1), Fraction(1), _enclose_node(node, env)

        if isinstance(node, Add):
            child_bounds: list[tuple[Fraction, Fraction]] = []
            acc: Any = None
            eval_ok = True
            for idx, child in enumerate(node.children):
                _, _, c_val = _walk(child)
                if c_val is None:
                    eval_ok = False
                    continue
                child_bounds.append(_as_bounds_pair(c_val))
                acc = c_val if idx == 0 else acc + c_val
            if not eval_ok or acc is None:
                _record(node, "sub", Fraction(1), None)
                return Fraction(1), None, None
            s_bounds = _as_bounds_pair(acc)
            c_lo, c_hi = _add_cond_bounds(child_bounds, s_bounds)
            has_mixed = not (
                all(lo >= 0 for lo, _ in child_bounds) or all(hi <= 0 for _, hi in child_bounds)
            )
            op_tag = "sub" if has_mixed else "add"
            if has_mixed:
                _record(node, op_tag, c_lo, c_hi)
            return c_lo, c_hi, acc

        if isinstance(node, Quotient):
            _, _, num_val = _walk(node.numerator)
            den_clo, den_chi, den_val = _walk(node.denominator)
            if den_val is None:
                _record(node, "div", Fraction(1), None)
                return Fraction(1), None, None
            d_lo, d_hi = _as_bounds_pair(den_val)
            if d_lo <= 0 <= d_hi:
                # Divisor reaches zero (pole / total cancellation).
                _record(node, "div", max(Fraction(1), den_clo or Fraction(1)), None)
                return Fraction(1), None, None
            # Propagate denominator subtraction cancellation directly to the quotient site.
            if den_chi is None or den_chi > 1:
                _record(node, "div", den_clo or Fraction(1), den_chi)
            if num_val is None:
                return den_clo, den_chi, None
            try:
                q_val = num_val / den_val
            except (ZeroDivisionError, Undecided, UndefinedValue):
                _record(node, "div", Fraction(1), None)
                return Fraction(1), None, None
            return den_clo, den_chi, q_val

        if isinstance(node, Product):
            acc = None
            eval_ok = True
            for idx, child in enumerate(node.children):
                _, _, c_val = _walk(child)
                if c_val is None:
                    eval_ok = False
                elif eval_ok:
                    acc = c_val if idx == 0 else acc * c_val
            return Fraction(1), Fraction(1), acc if eval_ok else None

        if isinstance(node, Power):
            _, _, b_val = _walk(node.base)
            _, _, e_val = _walk(node.exponent)
            if b_val is None or e_val is None:
                return Fraction(1), Fraction(1), None
            try:
                from lanky.intervals.elem import power

                return Fraction(1), Fraction(1), power(b_val, e_val)
            except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                return Fraction(1), Fraction(1), None

        if isinstance(node, Abs):
            c_lo, c_hi, inner = _walk(node.operand)
            return c_lo, c_hi, None if inner is None else abs(inner)

        if isinstance(node, Elementary):
            _, _, inner = _walk(node.argument)
            if inner is None:
                return Fraction(1), Fraction(1), None
            try:
                from lanky.intervals.float_format import _eval_call_interval

                val = _eval_call_interval(node.function, (inner,))
            except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                _record(node, node.function, Fraction(1), None)
                return Fraction(1), None, None
            if node.function == "log" and isinstance(node.argument, Add):
                v_lo, v_hi = _as_bounds_pair(val)
                a_lo, a_hi = _abs_bounds(v_lo, v_hi)
                if a_lo == 0:
                    c_lo = Fraction(1) if a_hi == 0 else max(Fraction(1), Fraction(1) / a_hi)
                    _record(node, "log", c_lo, None)
                    return c_lo, None, val
                c_lo = max(Fraction(1), Fraction(1) / a_hi) if a_hi > 0 else Fraction(1)
                c_hi = max(Fraction(1), Fraction(1) / a_lo)
                if c_hi > 1:
                    _record(node, "log", c_lo, c_hi)
                return c_lo, c_hi, val
            return Fraction(1), Fraction(1), val

        if isinstance(node, Extremum):
            vals = [_walk(a)[2] for a in node.arguments]
            if any(v is None for v in vals):
                return Fraction(1), Fraction(1), None
            try:
                return Fraction(1), Fraction(1), _enclose_node(node, env)
            except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                return Fraction(1), Fraction(1), None

        if isinstance(node, Call):
            args = [_walk(p)[2] for p in node.parameters]
            if any(a is None for a in args):
                return Fraction(1), Fraction(1), None
            try:
                from lanky.intervals.float_format import _eval_call_interval

                fn_name = (
                    node.function.name if isinstance(node.function, Var) else str(node.function)
                )
                return Fraction(1), Fraction(1), _eval_call_interval(fn_name, args)
            except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                return Fraction(1), Fraction(1), None

        if isinstance(node, OpaqueCall):
            args = [_walk(p)[2] for p in node.arguments]
            if any(a is None for a in args):
                return Fraction(1), Fraction(1), None
            try:
                from lanky.intervals.float_format import _eval_call_interval

                return Fraction(1), Fraction(1), _eval_call_interval(node.symbol.name, args)
            except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                return Fraction(1), Fraction(1), None

        return Fraction(1), Fraction(1), None

    _walk(expr)


# }}}


# {{{ Public CancellationAudit & audit_cancellation API


def audit_cancellation(
    expr: Any,
    boxes: Mapping[str, Any],
    *,
    max_cond: Any = DEFAULT_MAX_COND,
    max_subdivisions: int = 32,
    suggest_rewrites: bool = True,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> CondBoundCert:
    """Statically audit ``expr`` over ``boxes`` for catastrophic cancellation amplification.

    Args:
        expr: A :mod:`lanky.ir` expression to audit.
        boxes: Mapping ``{var_name: (lo, hi)}`` defining input intervals.
        max_cond: Condition-number threshold above which a site is flagged as a hotspot
            (default ``10_000``, corresponding to 4 lost decimal digits).
        max_subdivisions: Maximum adaptive interval bisections to tighten enclosures.
        suggest_rewrites: When ``True``, invokes :func:`lanky.egraph.rewrite_cancellation_free`
            when hotspots are detected to suggest a cancellation-free rewrite if available.
        obligation_id: Optional custom ProofIR obligation identifier.
        origin: Optional ProofIR :class:`~lanky.proof_ir.Origin`.
    """
    from lanky.prelude import Real
    from lanky.proof_ir.types import (
        Certificate,
        Discharge,
        EvidenceTier,
        IntervalCert,
        Obligation,
    )

    thresh = _to_fraction(max_cond, "max_cond")
    if thresh < 1:
        raise ValueError(f"max_cond must be >= 1, got {thresh}")
    norm_boxes = normalize_boxes(boxes)
    expr_str = render(expr) if isinstance(expr, Term) else str(expr)
    sub_boxes = _split_boxes(norm_boxes, max_subdivisions)

    site_records: dict[
        tuple[str, str],
        tuple[Any, str, Fraction, Fraction | None, Mapping[str, tuple[Fraction, Fraction]]],
    ] = {}
    for sub in sub_boxes:
        _audit_box(expr, sub, thresh, site_records)

    worst_upper: Fraction | None = Fraction(1)
    hotspots: list[CancellationHotspot] = []
    first_refuting_witness: dict[str, Fraction] | None = None

    for (_op_key, label), (node, op, c_lo, c_hi, sub) in site_records.items():
        if _cond_more_severe(c_hi, worst_upper):
            worst_upper = c_hi
        if c_hi is None or c_hi > thresh:
            probe_target = (
                node.denominator
                if (isinstance(node, Quotient) and isinstance(node.denominator, Add))
                else node
            )
            w_pt: dict[str, Fraction] | None = None
            w_cond: Fraction | None = None
            if isinstance(probe_target, Add):
                w_pt, w_cond = _probe_add_witness(probe_target, sub, thresh)
            elif isinstance(node, Elementary) and node.function == "log":
                for pt in _sample_points(sub):
                    try:
                        v_lo, v_hi = _as_bounds_pair(_enclose_node(node, pt))
                        a_lo, a_hi = _abs_bounds(v_lo, v_hi)
                        if a_hi == 0:
                            w_pt, w_cond = pt, None
                            break
                        c_pt = max(Fraction(1), Fraction(1) / a_hi)
                        if c_pt > thresh and (w_cond is None or c_pt > w_cond):
                            w_pt, w_cond = pt, c_pt
                    except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                        w_pt, w_cond = pt, None
                        break
            elif isinstance(node, Quotient):
                for pt in _sample_points(sub):
                    try:
                        d_lo, d_hi = _as_bounds_pair(_enclose_node(node.denominator, pt))
                        if d_lo <= 0 <= d_hi:
                            w_pt, w_cond = pt, None
                            break
                    except (ZeroDivisionError, Undecided, UndefinedValue, ValueError):
                        w_pt, w_cond = pt, None
                        break

            confirmed = w_pt is not None and (w_cond is None or w_cond > thresh)
            if confirmed and first_refuting_witness is None:
                first_refuting_witness = w_pt

            effective_lower = c_lo
            if w_cond is not None and w_cond > effective_lower:
                effective_lower = w_cond
            d_lost = _digits_lost(c_hi)
            w_digits = (
                None if w_pt is None else (math.inf if w_cond is None else _digits_lost(w_cond))
            )
            if c_hi is None:
                detail = (
                    f"{op} hotspot '{label}': unbounded cancellation (denominator reaches 0)"
                )
            else:
                detail = (
                    f"{op} hotspot '{label}': cond_sub <= {float(c_hi):.3e} "
                    f"(~{d_lost:.1f} digits lost, threshold {float(thresh):.3e})"
                )
            hotspots.append(
                CancellationHotspot(
                    expr_str=label,
                    op=op,
                    cond_lower=effective_lower,
                    cond_upper=c_hi,
                    digits_lost=d_lost,
                    witness=w_pt,
                    witness_cond=w_cond,
                    witness_digits_lost=w_digits,
                    sub_box=sub,
                    detail=detail,
                )
            )

    hotspots.sort(
        key=lambda h: (0 if h.cond_upper is None else 1, -(float(h.cond_upper or 0))),
    )
    cancellation_free = worst_upper is not None and worst_upper <= thresh
    max_digits = _digits_lost(worst_upper)

    suggested: Any | None = None
    if suggest_rewrites and not cancellation_free and isinstance(expr, Term):
        try:
            from lanky.egraph.cancellation import rewrite_cancellation_free

            rw = rewrite_cancellation_free(
                expr, norm_boxes, max_subdivisions=min(max_subdivisions, 16)
            )
            if rw.changed:
                suggested = rw.rewritten_term
        except Exception:  # noqa: BLE001
            suggested = None

    # Build ProofIR Obligation & Certificate.
    params = tuple((k, Real) for k in sorted(norm_boxes))
    hyps: list[Any] = []
    for k in sorted(norm_boxes):
        lo, hi = norm_boxes[k]
        v = Var(k)
        hyps.append(Comparison(v, ">=", lo))
        hyps.append(Comparison(v, "<=", hi))

    goal = Comparison(Var("cond_sub"), "<=", thresh)
    ob_id = obligation_id or f"cancellation:{expr_str}"
    ob = Obligation(
        id=ob_id,
        params=params,
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=("cancellation", "conditioning"),
    )
    meta: dict[str, Any] = {
        "obligation_digest": ob.digest(),
        "expr": expr_str,
        "threshold": thresh,
        "max_cond_upper": worst_upper,
        "max_digits_lost": None if math.isinf(max_digits) else max_digits,
        "hotspot_count": len(hotspots),
        "cancellation_free": cancellation_free,
    }
    if suggested is not None:
        meta["suggested_rewrite"] = (
            render(suggested) if isinstance(suggested, Term) else str(suggested)
        )

    if cancellation_free:
        assert worst_upper is not None
        icert = IntervalCert(
            bounds=norm_boxes,
            scheme="cancellation_cond_bound",
            error_bound=worst_upper,
            subboxes=len(sub_boxes),
            output_bounds=(Fraction(1), worst_upper),
            subdivisions=tuple(sub_boxes),
            detail=(
                f"{expr_str}: certified cond_sub <= {float(worst_upper):.3e} "
                f"(<= threshold {float(thresh):.3e})"
            ),
        )
        cert = Certificate(
            obligation_id=ob.id,
            status="proved",
            evidence_tier=EvidenceTier.INTERVAL_PROVED,
            proof=Discharge(justification=icert, goal=ob.goal, origin=origin),
            counterexample=None,
            backend="cancellation_audit",
            metadata=meta,
        )
        summary = (
            f"{expr_str}: cancellation-free (max cond <= {float(worst_upper):.3e}, "
            f"<= {max_digits:.2f} digits lost)"
        )
    elif first_refuting_witness is not None:
        cert = Certificate(
            obligation_id=ob.id,
            status="refuted",
            evidence_tier=EvidenceTier.REFUTED,
            proof=None,
            counterexample=first_refuting_witness,
            backend="cancellation_audit",
            metadata=meta,
        )
        summary = (
            f"{expr_str}: {len(hotspots)} cancellation hotspot(s) confirmed "
            f"(first: {hotspots[0].expr_str})"
        )
    else:
        cert = Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="cancellation_audit",
            metadata=meta,
        )
        summary = (
            f"{expr_str}: {len(hotspots)} potential cancellation hotspot(s) "
            f"(interval bound exceeds {float(thresh):.3e})"
        )

    return CondBoundCert(
        expr_str=expr_str,
        bounds=norm_boxes,
        threshold=thresh,
        max_cond_upper=worst_upper,
        max_digits_lost=max_digits,
        cancellation_free=cancellation_free,
        hotspots=tuple(hotspots),
        certificate=cert,
        suggested_rewrite=suggested,
        summary=summary,
    )


class CancellationAudit:
    """Static catastrophic-cancellation auditor over :mod:`lanky.ir` expressions and exact boxes.

    When to use / Gotchas:
        * Bounds ``cond_sub = sum(|t_i|) / |sum(t_i)|`` (and near-pole division
          amplification) via outward-rounded interval arithmetic + adaptive
          subdivision (``max_subdivisions``).
        * Pass exact ``Fraction``, ``(lo, hi)`` tuples, or :class:`Interval` in
          ``boxes``; ``max_cond`` defaults to ``10_000`` (~4 lost decimal digits)
          and must be ``>= 1``.
        * Set ``suggest_rewrites=False`` in hot inner loops when you only need
          the bound; use :func:`synthesize_safe_piecewise` to repair hotspots.

    Example:
        >>> from fractions import Fraction
        >>> from lanky import CancellationAudit
        >>> from lanky.ir import Var
        >>> cert = CancellationAudit(max_cond=Fraction(100)).audit(
        ...     Var("a") - Var("b"), {"a": (10, 12), "b": (1, 2)}
        ... )
        >>> cert.cancellation_free
        True

    Trust / Evidence:
        Emits a :class:`CondBoundCert` labeled ``interval-proved`` (safe),
        ``refuted`` (witness exceeds ``max_cond`` or hits pole), or ``None``
        (``unproved``); upgradeable to ``lean-proved`` via ``replay_proof_ir``.
    """

    def __init__(
        self,
        *,
        max_cond: Any = DEFAULT_MAX_COND,
        max_subdivisions: int = 32,
        suggest_rewrites: bool = True,
    ) -> None:
        thresh = _to_fraction(max_cond, "max_cond")
        if thresh < 1:
            raise ValueError(f"max_cond must be >= 1, got {thresh}")
        self.max_cond: Fraction = thresh
        self.max_subdivisions: int = max_subdivisions
        self.suggest_rewrites: bool = suggest_rewrites

    def audit(
        self,
        expr: Any,
        boxes: Mapping[str, Any],
        *,
        obligation_id: str | None = None,
        origin: Origin | None = None,
    ) -> CondBoundCert:
        """Audit ``expr`` over ``boxes`` and emit a :class:`CondBoundCert`."""
        return audit_cancellation(
            expr,
            boxes,
            max_cond=self.max_cond,
            max_subdivisions=self.max_subdivisions,
            suggest_rewrites=self.suggest_rewrites,
            obligation_id=obligation_id,
            origin=origin,
        )

    __call__ = audit


# }}}
