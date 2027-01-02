"""Static IEEE-754 float-format range, overflow, underflow, and subnormal certification.

Certifies whether a :mod:`lanky.ir` expression evaluated over exact rational input
boxes stays inside the normal representable envelope of ``f16``, ``bf16``, ``f32``,
or ``f64`` — flagging overflow, underflow, and subnormal traps (such as x86-64
FP32 subnormal-assist slowdowns around ``|x| < 1.175e-38``).

Emits a structured :class:`FloatFormatCert` wrapping a backend-agnostic
:class:`lanky.proof_ir.Certificate` plus format/FTZ advisories for downstream
compilers.
"""

from __future__ import annotations

import itertools
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lanky.intervals.core import (
    Interval,
    _bounds,
    _enclosure,
    _rational,
)
from lanky.intervals.elem import _cos_sin, atan2_value, exp_value, log_value, power, sqrt_value
from lanky.ir.errors import Undecided, UndefinedValue
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Comparison,
    Elementary,
    Extremum,
    LogicalAnd,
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
    "IEEE_FORMATS",
    "FloatFormatCert",
    "FloatFormatHotspot",
    "FloatFormatSpec",
    "certify_float_format",
    "enclose_term",
    "normalize_boxes",
    "resolve_float_format",
]


# {{{ Exact IEEE-754 format specifications


@dataclass(frozen=True)
class FloatFormatSpec:
    """Exact rational envelope specification for an IEEE-754 / bfloat format."""

    name: str
    precision_bits: int
    exp_min: int
    exp_max: int
    unit_roundoff: Fraction
    max_finite: Fraction
    min_normal: Fraction
    min_subnormal: Fraction


def _make_format(name: str, precision_bits: int, exp_min: int, exp_max: int) -> FloatFormatSpec:
    # max_finite = (2 - 2**(-(p-1))) * 2**exp_max = ((2**p) - 1) * 2**(exp_max - (p - 1))
    sig_max = (1 << precision_bits) - 1
    shift = exp_max - (precision_bits - 1)
    max_finite = Fraction(sig_max << shift, 1) if shift >= 0 else Fraction(sig_max, 1 << -shift)
    min_normal = Fraction(1, 1 << -exp_min)
    min_subnormal = Fraction(1, 1 << (-exp_min + precision_bits - 1))
    unit_roundoff = Fraction(1, 1 << precision_bits)
    return FloatFormatSpec(
        name=name,
        precision_bits=precision_bits,
        exp_min=exp_min,
        exp_max=exp_max,
        unit_roundoff=unit_roundoff,
        max_finite=max_finite,
        min_normal=min_normal,
        min_subnormal=min_subnormal,
    )


#: Exact rational specifications for ``f16``, ``bf16``, ``f32``, and ``f64``.
IEEE_FORMATS: Mapping[str, FloatFormatSpec] = MappingProxyType(
    {
        "f16": _make_format("f16", precision_bits=11, exp_min=-14, exp_max=15),
        "bf16": _make_format("bf16", precision_bits=8, exp_min=-126, exp_max=127),
        "f32": _make_format("f32", precision_bits=24, exp_min=-126, exp_max=127),
        "f64": _make_format("f64", precision_bits=53, exp_min=-1022, exp_max=1023),
    }
)

_FORMAT_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "f16": "f16",
        "fp16": "f16",
        "float16": "f16",
        "binary16": "f16",
        "bf16": "bf16",
        "bfloat16": "bf16",
        "f32": "f32",
        "fp32": "f32",
        "float32": "f32",
        "binary32": "f32",
        "f64": "f64",
        "fp64": "f64",
        "float64": "f64",
        "binary64": "f64",
    }
)

_RECOMMEND_LADDER: tuple[str, ...] = ("f16", "f32", "f64")


def resolve_float_format(fmt: str | FloatFormatSpec) -> FloatFormatSpec:
    """Resolve a format name/alias (``'f16'``, ``'bf16'``, ``'f32'``, ``'f64'``) to its spec."""
    if isinstance(fmt, FloatFormatSpec):
        return fmt
    if not isinstance(fmt, str):
        raise TypeError(f"float format must be str or FloatFormatSpec, got {type(fmt).__name__}")
    key = _FORMAT_ALIASES.get(fmt.strip().lower())
    if key is None:
        raise ValueError(
            f"unknown float format {fmt!r}; expected one of {sorted(IEEE_FORMATS)}"
        )
    return IEEE_FORMATS[key]


# }}}


# {{{ Exact interval box normalization & TermIR enclosure evaluation


def _to_fraction(value: Any, label: str) -> Fraction:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a finite real number, got bool")
    q = _rational(value)
    if q is None:
        raise ValueError(f"{label} must be a finite real number, got {value!r}")
    return q


def normalize_boxes(
    boxes: Mapping[str, Any],
) -> dict[str, tuple[Fraction, Fraction]]:
    """Normalize variable interval boxes into ``{name: (Fraction(lo), Fraction(hi))}``."""
    out: dict[str, tuple[Fraction, Fraction]] = {}
    for name, raw in boxes.items():
        key = name.name if isinstance(name, Var) else str(name)
        if isinstance(raw, Interval):
            lo, hi = raw.lo, raw.hi
        elif isinstance(raw, tuple | list) and len(raw) == 2:
            lo = _to_fraction(raw[0], f"boxes[{key!r}][0]")
            hi = _to_fraction(raw[1], f"boxes[{key!r}][1]")
        else:
            q = _to_fraction(raw, f"boxes[{key!r}]")
            lo, hi = q, q
        if lo > hi:
            raise ValueError(f"boxes[{key!r}] requires lo <= hi, got [{lo}, {hi}]")
        out[key] = (lo, hi)
    return out


def _box_env(box: Mapping[str, tuple[Fraction, Fraction]]) -> dict[str, Fraction | Interval]:
    env: dict[str, Fraction | Interval] = {}
    for name, (lo, hi) in box.items():
        env[name] = lo if lo == hi else Interval(lo, hi)
    return env


def _as_bounds_pair(val: Any) -> tuple[Fraction, Fraction]:
    pair = _bounds(val)
    if pair is None:
        raise ValueError(f"expression evaluated to non-real value {val!r}")
    return pair


def _eval_call_interval(fn_name: str, args: Sequence[Any]) -> Any:
    if fn_name == "exp" and len(args) == 1:
        return exp_value(args[0])
    if fn_name == "expm1" and len(args) == 1:
        return exp_value(args[0]) - Fraction(1)
    if fn_name == "log" and len(args) == 1:
        return log_value(args[0])
    if fn_name == "log1p" and len(args) == 1:
        return log_value(Fraction(1) + args[0])
    if fn_name == "sqrt" and len(args) == 1:
        return sqrt_value(args[0])
    if fn_name == "abs" and len(args) == 1:
        return abs(args[0])
    if fn_name == "cos" and len(args) == 1:
        return _cos_sin(args[0])[0]
    if fn_name == "sin" and len(args) == 1:
        return _cos_sin(args[0])[1]
    if fn_name == "tan" and len(args) == 1:
        c, s = _cos_sin(args[0])
        return s / c
    if fn_name == "sinh" and len(args) == 1:
        return (exp_value(args[0]) - exp_value(-args[0])) / Fraction(2)
    if fn_name == "cosh" and len(args) == 1:
        return (exp_value(args[0]) + exp_value(-args[0])) / Fraction(2)
    if fn_name == "tanh" and len(args) == 1:
        ep, em = exp_value(args[0]), exp_value(-args[0])
        return (ep - em) / (ep + em)
    if fn_name == "hypot" and len(args) == 2:
        return sqrt_value(args[0] * args[0] + args[1] * args[1])
    if fn_name == "atan2" and len(args) == 2:
        return atan2_value(args[0], args[1])
    if fn_name == "atan" and len(args) == 1:
        return atan2_value(args[0], Fraction(1))
    if fn_name == "fma" and len(args) == 3:
        return args[0] * args[1] + args[2]
    raise ValueError(f"unsupported function call in interval evaluator: {fn_name!r}")


def _enclose_node(
    node: Any,
    env: Mapping[str, Fraction | Interval],
    records: list[tuple[Any, str, tuple[Fraction, Fraction]]] | None = None,
) -> Fraction | Interval:
    """Evaluate ``node`` over interval environment ``env``, optionally recording subexpressions."""
    if isinstance(node, bool):
        raise TypeError("boolean literal is not a real expression")
    if isinstance(node, (int, float, Fraction, numbers.Real)):
        q = _to_fraction(node, "literal")
        return q
    if isinstance(node, Var):
        if node.name not in env:
            raise KeyError(f"missing input interval box for variable {node.name!r}")
        val = env[node.name]
        if records is not None:
            records.append((node, node.name, _as_bounds_pair(val)))
        return val
    if isinstance(node, Add):
        if not node.children:
            return Fraction(0)
        acc: Any = _enclose_node(node.children[0], env, records)
        for child in node.children[1:]:
            acc = acc + _enclose_node(child, env, records)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(acc)))
        return acc
    if isinstance(node, Product):
        if not node.children:
            return Fraction(1)
        acc = _enclose_node(node.children[0], env, records)
        for child in node.children[1:]:
            acc = acc * _enclose_node(child, env, records)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(acc)))
        return acc
    if isinstance(node, Quotient):
        num = _enclose_node(node.numerator, env, records)
        den = _enclose_node(node.denominator, env, records)
        res = num / den
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, Power):
        base = _enclose_node(node.base, env, records)
        exp = _enclose_node(node.exponent, env, records)
        res = power(base, exp)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, Abs):
        inner = _enclose_node(node.operand, env, records)
        res = abs(inner)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, Elementary):
        inner = _enclose_node(node.argument, env, records)
        res = _eval_call_interval(node.function, (inner,))
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, Extremum):
        vals = [_as_bounds_pair(_enclose_node(a, env, records)) for a in node.arguments]
        if node.function == "min":
            res = _enclosure(min(lo for lo, _ in vals), min(hi for _, hi in vals))
        elif node.function == "max":
            res = _enclosure(max(lo for lo, _ in vals), max(hi for _, hi in vals))
        else:
            raise ValueError(f"unsupported extremum {node.function!r}")
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, Call):
        fn_name = node.function.name if isinstance(node.function, Var) else str(node.function)
        args = [_enclose_node(p, env, records) for p in node.parameters]
        res = _eval_call_interval(fn_name, args)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    if isinstance(node, OpaqueCall):
        fn_name = node.symbol.name
        args = [_enclose_node(p, env, records) for p in node.arguments]
        res = _eval_call_interval(fn_name, args)
        if records is not None:
            records.append((node, render(node), _as_bounds_pair(res)))
        return res
    raise TypeError(f"unsupported TermIR node for interval enclosure: {type(node).__name__}")


def enclose_term(
    expr: Any,
    boxes: Mapping[str, Any],
) -> tuple[Fraction, Fraction]:
    """Compute an exact outward-rounded interval enclosure ``(lo, hi)`` of ``expr`` on ``boxes``."""
    norm = normalize_boxes(boxes)
    val = _enclose_node(expr, _box_env(norm))
    return _as_bounds_pair(val)


def _split_boxes(
    box: dict[str, tuple[Fraction, Fraction]],
    max_subdivisions: int,
) -> list[dict[str, tuple[Fraction, Fraction]]]:
    """Bisect ``box`` along widest variable edges up to ``max_subdivisions`` leaf boxes."""
    if max_subdivisions <= 1 or not box:
        return [box]
    leaves: list[dict[str, tuple[Fraction, Fraction]]] = [box]
    while len(leaves) < max_subdivisions:
        best_idx = -1
        best_var = ""
        best_width = Fraction(0)
        for idx, cur in enumerate(leaves):
            for name, (lo, hi) in cur.items():
                w = hi - lo
                if w > best_width:
                    best_width = w
                    best_idx = idx
                    best_var = name
        if best_idx < 0 or best_width == 0:
            break
        cur = leaves.pop(best_idx)
        lo, hi = cur[best_var]
        mid = (lo + hi) / 2
        left = dict(cur)
        right = dict(cur)
        left[best_var] = (lo, mid)
        right[best_var] = (mid, hi)
        leaves.append(left)
        leaves.append(right)
    return leaves


# }}}


# {{{ FloatFormatHotspot & FloatFormatCert


@dataclass(frozen=True)
class FloatFormatHotspot:
    """One subexpression or root value violating the target float format's normal range."""

    expr_str: str
    bounds: tuple[Fraction, Fraction] | None
    risk_kind: str
    witness: Mapping[str, Fraction] | None = None
    witness_value: Fraction | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.witness is not None and not isinstance(self.witness, MappingProxyType):
            object.__setattr__(self, "witness", MappingProxyType(dict(self.witness)))


def _classify_interval(
    lo: Fraction, hi: Fraction, spec: FloatFormatSpec
) -> tuple[bool, bool, bool, Fraction, Fraction | None]:
    """Classify ``[lo, hi]`` against ``spec``.

    Returns ``(overflow_free, underflow_free, subnormal_free, max_abs, min_nonzero_abs)``.
    """
    max_abs = max(abs(lo), abs(hi))
    overflow_free = max_abs <= spec.max_finite
    if lo == 0 and hi == 0:
        return overflow_free, True, True, Fraction(0), None
    if lo > 0:
        min_abs = lo
        underflow_free = min_abs >= spec.min_normal
        enters_subnormal = min_abs < spec.min_normal and max_abs >= spec.min_subnormal
        return overflow_free, underflow_free, not enters_subnormal, max_abs, min_abs
    if hi < 0:
        min_abs = -hi
        underflow_free = min_abs >= spec.min_normal
        enters_subnormal = min_abs < spec.min_normal and max_abs >= spec.min_subnormal
        return overflow_free, underflow_free, not enters_subnormal, max_abs, min_abs
    # Interval straddles or touches zero with max_abs > 0: arbitrarily small nonzero
    # values lie in the box.
    enters_subnormal = max_abs >= spec.min_subnormal
    return overflow_free, False, not enters_subnormal, max_abs, Fraction(0)


def _probe_witness(
    node: Any,
    sub_box: Mapping[str, tuple[Fraction, Fraction]],
    spec: FloatFormatSpec,
) -> tuple[dict[str, Fraction], Fraction | None, str] | None:
    """Search concrete sample points in ``sub_box`` for a confirmed format violation."""
    names = sorted(sub_box)
    candidates: list[dict[str, Fraction]] = []
    if not names:
        candidates.append({})
    else:
        mid = {k: (sub_box[k][0] + sub_box[k][1]) / 2 for k in names}
        candidates.append(mid)
        if len(names) <= 4:
            per_var: list[list[Fraction]] = []
            for k in names:
                lo, hi = sub_box[k]
                pts = [lo, hi] if lo != hi else [lo]
                # If a variable straddles zero, probe a subnormal-scale offset near zero.
                if lo <= 0 <= hi and lo < hi:
                    eps = spec.min_normal / 2
                    if lo <= eps <= hi:
                        pts.append(eps)
                    elif lo <= -eps <= hi:
                        pts.append(-eps)
                per_var.append(pts)
            for combo in itertools.product(*per_var):
                candidates.append(dict(zip(names, combo, strict=True)))

    for pt in candidates:
        try:
            val = _enclose_node(node, pt)
            lo, hi = _as_bounds_pair(val)
        except (ZeroDivisionError, OverflowError):
            return pt, None, "overflow"
        except (Undecided, UndefinedValue, ValueError, TypeError):
            continue
        # Point enclosure [lo, hi] (tight to 128 bits): confirm strictly outside normal range.
        if abs(lo) > spec.max_finite and abs(hi) > spec.max_finite:
            return pt, (lo + hi) / 2, "overflow"
        if (lo > 0 and hi < spec.min_normal) or (hi < 0 and -lo < spec.min_normal):
            mid_v = (lo + hi) / 2
            kind = "subnormal" if abs(mid_v) >= spec.min_subnormal else "underflow"
            return pt, mid_v, kind
    return None


def _compose_risk_kind(
    overflow_free: bool, underflow_free: bool, subnormal_free: bool
) -> str:
    if overflow_free and underflow_free and subnormal_free:
        return "normal_safe"
    if not overflow_free and not subnormal_free:
        return "overflow_and_subnormal_risk"
    if not overflow_free and not underflow_free:
        return "overflow_and_underflow_risk"
    if not overflow_free:
        return "overflow_risk"
    if not subnormal_free:
        return "subnormal_risk"
    return "underflow_risk"


@dataclass(frozen=True)
class FloatFormatCert:
    """IEEE-754 float-format range, overflow, underflow, and subnormal safety certificate.

    When to use / Gotchas:
        * Built by :func:`certify_float_format` for ``"f16"``, ``"bf16"``,
          ``"f32"``, or ``"f64"`` over exact rational input boxes.
        * Check ``overflow_free``, ``underflow_free``, ``subnormal_free``,
          ``risk_kind``, and ``recommended_format``; call :meth:`ftz_safe_for_tol`
          to decide whether flush-to-zero (FTZ) stays within your error budget
          (e.g. avoiding x86-64 FP32 subnormal traps at ``|x| < 1.175e-38``).
        * Pass exact ``Fraction`` bounds (not raw floats) when testing near
          format thresholds like ``2**-126``.

    Example:
        >>> from fractions import Fraction
        >>> from lanky import certify_float_format
        >>> from lanky.ir import Var
        >>> cert = certify_float_format(Var("x") * Var("y"), {"x": (1, 2), "y": (3, 4)}, "f32")
        >>> cert.overflow_free, cert.subnormal_free, cert.evidence_tier
        (True, True, 'interval-proved')

    Trust / Evidence:
        ``interval-proved`` when normal-safe; ``refuted`` with a witness when an
        overflow/underflow/subnormal violation is found; upgradeable to
        ``lean-proved`` via ``replay_proof_ir(cert, expr=...)``.
    """

    format_name: str
    expr_str: str
    bounds: Mapping[str, tuple[Fraction, Fraction]]
    output_bounds: tuple[Fraction, Fraction] | None
    overflow_free: bool
    underflow_free: bool
    subnormal_free: bool
    max_abs: Fraction | None
    min_nonzero_abs: Fraction | None
    risk_kind: str
    recommended_format: str | None
    needs_ftz_or_rescale: bool
    ftz_error_bound: Fraction
    hotspots: tuple[FloatFormatHotspot, ...]
    certificate: Certificate
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.bounds, MappingProxyType):
            object.__setattr__(self, "bounds", MappingProxyType(dict(self.bounds)))
        object.__setattr__(self, "hotspots", tuple(self.hotspots))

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

    def ftz_safe_for_tol(self, tol: Any) -> bool:
        """Return ``True`` iff overflow-free and flushing subnormals to zero stays ``<= tol``.

        When to use / Gotchas:
            Use to gate FTZ/DAZ kernel flags: compares exact rational
            ``ftz_error_bound <= Fraction(tol)`` and still requires
            ``overflow_free=True`` (never returns ``True`` if overflow is possible).

        Trust / Evidence:
            Exact rational check against the ``interval-proved`` ``ftz_error_bound``
            (upgradeable to ``lean-proved`` via ``replay_ftz_bound_in_lean``).
        """
        tol_q = _to_fraction(tol, "tol")
        if tol_q < 0:
            raise ValueError(f"tol must be >= 0, got {tol_q}")
        return self.overflow_free and self.ftz_error_bound <= tol_q

    def digest(self) -> str:
        """Deterministic SHA-256 digest of the underlying ProofIR certificate."""
        return self.certificate.digest()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary via ProofIR serde."""
        from lanky.proof_ir.serde import _encode_value

        return {
            "__type__": "float_format_cert",
            "format_name": self.format_name,
            "expr_str": self.expr_str,
            "bounds": {
                k: [_encode_value(lo), _encode_value(hi)] for k, (lo, hi) in self.bounds.items()
            },
            "output_bounds": (
                None
                if self.output_bounds is None
                else [_encode_value(self.output_bounds[0]), _encode_value(self.output_bounds[1])]
            ),
            "overflow_free": self.overflow_free,
            "underflow_free": self.underflow_free,
            "subnormal_free": self.subnormal_free,
            "max_abs": None if self.max_abs is None else _encode_value(self.max_abs),
            "min_nonzero_abs": (
                None if self.min_nonzero_abs is None else _encode_value(self.min_nonzero_abs)
            ),
            "risk_kind": self.risk_kind,
            "recommended_format": self.recommended_format,
            "needs_ftz_or_rescale": self.needs_ftz_or_rescale,
            "ftz_error_bound": _encode_value(self.ftz_error_bound),
            "hotspots": [
                {
                    "expr_str": h.expr_str,
                    "bounds": (
                        None
                        if h.bounds is None
                        else [_encode_value(h.bounds[0]), _encode_value(h.bounds[1])]
                    ),
                    "risk_kind": h.risk_kind,
                    "witness": (
                        None
                        if h.witness is None
                        else {k: _encode_value(v) for k, v in h.witness.items()}
                    ),
                    "witness_value": (
                        None if h.witness_value is None else _encode_value(h.witness_value)
                    ),
                    "detail": h.detail,
                }
                for h in self.hotspots
            ],
            "certificate": self.certificate.to_dict(),
            "summary": self.summary,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FloatFormatCert:
        """Reconstruct a :class:`FloatFormatCert` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import _decode_value
        from lanky.proof_ir.types import Certificate

        bounds = {
            str(k): (_decode_value(pair[0]), _decode_value(pair[1]))
            for k, pair in (data.get("bounds") or {}).items()
        }
        raw_out = data.get("output_bounds")
        out_b = None if raw_out is None else (_decode_value(raw_out[0]), _decode_value(raw_out[1]))
        raw_max = data.get("max_abs")
        raw_min = data.get("min_nonzero_abs")
        hotspots = tuple(
            FloatFormatHotspot(
                expr_str=str(h["expr_str"]),
                bounds=(
                    None
                    if h.get("bounds") is None
                    else (_decode_value(h["bounds"][0]), _decode_value(h["bounds"][1]))
                ),
                risk_kind=str(h["risk_kind"]),
                witness=(
                    None
                    if h.get("witness") is None
                    else {str(k): _decode_value(v) for k, v in h["witness"].items()}
                ),
                witness_value=(
                    None if h.get("witness_value") is None else _decode_value(h["witness_value"])
                ),
                detail=str(h.get("detail", "")),
            )
            for h in data.get("hotspots", ())
        )
        return cls(
            format_name=str(data["format_name"]),
            expr_str=str(data["expr_str"]),
            bounds=bounds,
            output_bounds=out_b,
            overflow_free=bool(data["overflow_free"]),
            underflow_free=bool(data["underflow_free"]),
            subnormal_free=bool(data["subnormal_free"]),
            max_abs=None if raw_max is None else _decode_value(raw_max),
            min_nonzero_abs=None if raw_min is None else _decode_value(raw_min),
            risk_kind=str(data["risk_kind"]),
            recommended_format=(
                None if data.get("recommended_format") is None else str(data["recommended_format"])
            ),
            needs_ftz_or_rescale=bool(data["needs_ftz_or_rescale"]),
            ftz_error_bound=_decode_value(data["ftz_error_bound"]),
            hotspots=hotspots,
            certificate=Certificate.from_dict(data["certificate"]),
            summary=str(data.get("summary", "")),
        )


def _format_fits(
    all_enclosures: Sequence[tuple[Fraction, Fraction]],
    spec: FloatFormatSpec,
) -> bool:
    for lo, hi in all_enclosures:
        ov, uf, sn, _, _ = _classify_interval(lo, hi, spec)
        if not (ov and uf and sn):
            return False
    return True


def certify_float_format(
    expr: Any,
    boxes: Mapping[str, Any],
    fmt: str | FloatFormatSpec = "f32",
    *,
    max_subdivisions: int = 32,
    check_intermediates: bool = True,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> FloatFormatCert:
    """Statically certify IEEE-754 overflow, underflow, and subnormal safety for ``expr``.

    Args:
        expr: A :mod:`lanky.ir` expression (or numeric literal).
        boxes: Mapping ``{var_name: (lo, hi)}`` (or point values) defining input ranges.
        fmt: Target IEEE format (``"f16"``, ``"bf16"``, ``"f32"``, or ``"f64"``).
        max_subdivisions: Maximum adaptive interval bisections to tighten enclosures.
        check_intermediates: When ``True`` (default), audits all intermediate subexpressions
            as well as the root output.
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

    spec = resolve_float_format(fmt)
    norm_boxes = normalize_boxes(boxes)
    expr_str = render(expr) if isinstance(expr, Term) else str(expr)
    sub_boxes = _split_boxes(norm_boxes, max_subdivisions)

    overflow_free = True
    underflow_free = True
    subnormal_free = True
    root_lo: Fraction | None = None
    root_hi: Fraction | None = None
    overall_max_abs: Fraction | None = None
    overall_min_nonzero: Fraction | None = None
    ftz_err = Fraction(0)
    all_enclosures: list[tuple[Fraction, Fraction]] = []
    hotspots_by_expr: dict[str, FloatFormatHotspot] = {}
    first_witness: dict[str, Fraction] | None = None
    eval_failed = False

    for sub in sub_boxes:
        records: list[tuple[Any, str, tuple[Fraction, Fraction]]] | None = (
            [] if check_intermediates else None
        )
        try:
            root_val = _enclose_node(expr, _box_env(sub), records)
            r_lo, r_hi = _as_bounds_pair(root_val)
        except (ZeroDivisionError, OverflowError, Undecided, UndefinedValue) as exc:
            eval_failed = True
            overflow_free = False
            witness_info = _probe_witness(expr, sub, spec)
            w_pt = witness_info[0] if witness_info is not None else None
            w_val = witness_info[1] if witness_info is not None else None
            if w_pt is not None and first_witness is None:
                first_witness = w_pt
            hotspots_by_expr.setdefault(
                expr_str,
                FloatFormatHotspot(
                    expr_str=expr_str,
                    bounds=None,
                    risk_kind="overflow_or_domain_risk",
                    witness=w_pt,
                    witness_value=w_val,
                    detail=f"interval evaluation failed in {spec.name}: {exc}",
                ),
            )
            continue

        root_lo = r_lo if root_lo is None else min(root_lo, r_lo)
        root_hi = r_hi if root_hi is None else max(root_hi, r_hi)

        checked_items: list[tuple[Any, str, tuple[Fraction, Fraction]]] = (
            records if records is not None else [(expr, expr_str, (r_lo, r_hi))]
        )
        if not checked_items:
            checked_items = [(expr, expr_str, (r_lo, r_hi))]

        for node, label, (lo, hi) in checked_items:
            all_enclosures.append((lo, hi))
            ov, uf, sn, m_abs, min_nz = _classify_interval(lo, hi, spec)
            overall_max_abs = m_abs if overall_max_abs is None else max(overall_max_abs, m_abs)
            if min_nz is not None:
                overall_min_nonzero = (
                    min_nz if overall_min_nonzero is None else min(overall_min_nonzero, min_nz)
                )
            if not ov:
                overflow_free = False
            if not uf:
                underflow_free = False
            if not sn:
                subnormal_free = False
            if not (uf and sn):
                ftz_err = max(ftz_err, min(m_abs, spec.min_normal))
            if not (ov and uf and sn):
                r_kind = _compose_risk_kind(ov, uf, sn)
                existing = hotspots_by_expr.get(label)
                if existing is None or existing.witness is None:
                    witness_info = _probe_witness(node, sub, spec)
                    w_pt = witness_info[0] if witness_info is not None else None
                    w_val = witness_info[1] if witness_info is not None else None
                    if w_pt is not None and first_witness is None:
                        first_witness = w_pt
                    detail = (
                        f"{label} in [{float(lo):.3e}, {float(hi):.3e}] triggers {r_kind} "
                        f"in {spec.name} (normal range [{float(spec.min_normal):.3e}, "
                        f"{float(spec.max_finite):.3e}])"
                    )
                    hotspots_by_expr[label] = FloatFormatHotspot(
                        expr_str=label,
                        bounds=(lo, hi),
                        risk_kind=r_kind,
                        witness=w_pt,
                        witness_value=w_val,
                        detail=detail,
                    )

    risk_kind = _compose_risk_kind(overflow_free, underflow_free, subnormal_free)
    all_safe = overflow_free and underflow_free and subnormal_free and not eval_failed
    needs_ftz = not all_safe

    recommended: str | None = None
    if all_safe:
        recommended = spec.name
    elif not eval_failed and all_enclosures:
        candidates = (spec.name, *_RECOMMEND_LADDER)
        seen_c: set[str] = set()
        for cname in candidates:
            if cname in seen_c:
                continue
            seen_c.add(cname)
            if _format_fits(all_enclosures, IEEE_FORMATS[cname]):
                recommended = cname
                break

    output_bounds = (root_lo, root_hi) if (root_lo is not None and root_hi is not None) else None
    hotspots = tuple(hotspots_by_expr.values())

    # Build ProofIR Obligation & Certificate.
    params = tuple((k, Real) for k in sorted(norm_boxes))
    hyps: list[Any] = []
    for k in sorted(norm_boxes):
        lo, hi = norm_boxes[k]
        v = Var(k)
        hyps.append(Comparison(v, ">=", lo))
        hyps.append(Comparison(v, "<=", hi))

    abs_expr = Abs(expr) if isinstance(expr, Term) else abs(expr)
    goal = LogicalAnd(
        (
            Comparison(abs_expr, "<=", spec.max_finite),
            Comparison(abs_expr, ">=", spec.min_normal),
        )
    )
    ob_id = obligation_id or f"float_format:{spec.name}:{expr_str}"
    ob = Obligation(
        id=ob_id,
        params=params,
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=("float_format", spec.name, risk_kind),
    )

    meta: dict[str, Any] = {
        "obligation_digest": ob.digest(),
        "format": spec.name,
        "overflow_free": overflow_free,
        "underflow_free": underflow_free,
        "subnormal_free": subnormal_free,
        "risk_kind": risk_kind,
        "recommended_format": recommended,
        "needs_ftz_or_rescale": needs_ftz,
        "ftz_error_bound": ftz_err,
        "output_bounds": output_bounds,
    }

    if all_safe:
        icert = IntervalCert(
            bounds=norm_boxes,
            scheme=f"float_format_{spec.name}",
            subboxes=len(sub_boxes),
            output_bounds=output_bounds,
            subdivisions=tuple(sub_boxes),
            detail=(
                f"{expr_str} certified normal-safe in {spec.name} across "
                f"{len(sub_boxes)} sub-box(es)"
            ),
        )
        cert = Certificate(
            obligation_id=ob.id,
            status="proved",
            evidence_tier=EvidenceTier.INTERVAL_PROVED,
            proof=Discharge(justification=icert, goal=ob.goal, origin=origin),
            counterexample=None,
            backend="float_format",
            metadata=meta,
        )
        summary = f"{expr_str}: NORMAL_SAFE in {spec.name}"
    elif first_witness is not None:
        cert = Certificate(
            obligation_id=ob.id,
            status="refuted",
            evidence_tier=EvidenceTier.REFUTED,
            proof=None,
            counterexample=first_witness,
            backend="float_format",
            metadata=meta,
        )
        summary = (
            f"{expr_str}: {risk_kind.upper()} in {spec.name} "
            f"(recommended={recommended or 'rescale/ftz'})"
        )
    else:
        cert = Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="float_format",
            metadata=meta,
        )
        summary = (
            f"{expr_str}: {risk_kind.upper()} (interval over-approximation) in {spec.name}"
        )

    return FloatFormatCert(
        format_name=spec.name,
        expr_str=expr_str,
        bounds=norm_boxes,
        output_bounds=output_bounds,
        overflow_free=overflow_free,
        underflow_free=underflow_free,
        subnormal_free=subnormal_free,
        max_abs=overall_max_abs,
        min_nonzero_abs=overall_min_nonzero,
        risk_kind=risk_kind,
        recommended_format=recommended,
        needs_ftz_or_rescale=needs_ftz,
        ftz_error_bound=ftz_err,
        hotspots=hotspots,
        certificate=cert,
        summary=summary,
    )


# }}}
