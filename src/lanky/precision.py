"""Exact rational-arithmetic mixed-precision error-bound and dynamic-range theory.

This module defines exact IEEE-754, OCP FP8, NVIDIA micro-scaled (NVFP4), and
integer-quantized format specifications as immutable :class:`PrecisionFormat`
records using :class:`fractions.Fraction`, together with exact rational decision
procedures that emit :class:`~lanky.ledger.Fact` entries:

- :func:`gamma_n`: Higham's exact rational accumulation factor
  :math:`\\gamma_n(u) = n u / (1 - n u)`.
- :func:`dot_error_bound`: exact first-order Higham mixed-precision dot-product
  error bound :math:`u_{\\text{in}} + \\gamma_n(u_{\\text{acc}})`, cleanly
  distinguishing mixed-precision accumulation (e.g. ``FP16`` inputs with
  ``FP32`` accumulation) from homogeneous low-precision accumulation.
- :func:`dynamic_range_safe`: exact overflow and subnormal/underflow checker
  emitting ``Status.DECIDED`` or ``Status.REFUTED`` with a concrete witness and
  a provably valid rescaling factor when one exists.
- :func:`check_precision_budget`: exact certification or refutation of
  :math:`\\kappa \\cdot \\operatorname{dot\\_error\\_bound}(n, \\text{fmt}_{\\text{in}},
  \\text{fmt}_{\\text{acc}}) \\le \\varepsilon`.
- :func:`select_minimal_precision`: chooses the narrowest provably safe
  ``(fmt_in, fmt_acc)`` pair for a given tolerance ``eps``, inner dimension
  ``n``, and condition-number estimate ``cond_est``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky.ledger import Fact, Status, fact_id

__all__ = [
    "BF16",
    "DEFAULT_PRECISION_CANDIDATES",
    "FORMATS",
    "FP8_E4M3",
    "FP8_E5M2",
    "FP16",
    "FP32",
    "FP64",
    "INT8",
    "NVFP4_E2M1",
    "PrecisionFormat",
    "TF32",
    "W7A8",
    "check_precision_budget",
    "dot_error_bound",
    "dynamic_range_safe",
    "gamma_n",
    "select_minimal_precision",
]

#: Oracle name recorded on facts decided or refuted by this module.
DECIDED_BY = "precision-bounds"


@dataclass(frozen=True)
class PrecisionFormat:
    """Exact specification of a floating-point, block-scaled, or integer format.

    Attributes:
        name: Canonical format name (e.g. ``"FP32"``, ``"FP8_E4M3"``,
            ``"NVFP4_E2M1"``).
        mantissa_bits: Number of explicit trailing significand / magnitude bits
            (excluding the sign bit and any implicit leading bit). For a binary
            format with ``m`` mantissa bits, round-to-nearest unit roundoff is
            ``2**(-(m + 1))``.
        exponent_bits: Number of exponent bits (``0`` for fixed-point / integer
            formats such as ``INT8`` and ``W7A8``).
        unit_roundoff: Exact rational unit roundoff :math:`u`.
        max_finite: Exact largest finite representable magnitude (including the
            hardware block scale factor for micro-scaled formats).
        min_normal: Exact smallest positive normal representable magnitude
            (including the hardware block scale factor for micro-scaled formats).
        block_size: Number of elements sharing a micro-scale factor, or
            ``None`` for unblocked formats.
        block_scale_format: Canonical name of the block scale format (e.g.
            ``"FP8_E4M3"`` for ``NVFP4_E2M1``), or ``None`` if unblocked.
    """

    name: str
    mantissa_bits: int
    exponent_bits: int
    unit_roundoff: Fraction
    max_finite: Fraction
    min_normal: Fraction
    block_size: int | None = None
    block_scale_format: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("PrecisionFormat.name must be non-empty")
        if self.mantissa_bits < 0 or self.exponent_bits < 0:
            raise ValueError(
                f"{self.name}: mantissa_bits and exponent_bits must be non-negative"
            )
        if not isinstance(self.unit_roundoff, Fraction) or self.unit_roundoff <= 0:
            raise ValueError(f"{self.name}: unit_roundoff must be a positive Fraction")
        if not isinstance(self.max_finite, Fraction) or self.max_finite <= 0:
            raise ValueError(f"{self.name}: max_finite must be a positive Fraction")
        if not isinstance(self.min_normal, Fraction) or self.min_normal <= 0:
            raise ValueError(f"{self.name}: min_normal must be a positive Fraction")
        if self.min_normal > self.max_finite:
            raise ValueError(f"{self.name}: min_normal must not exceed max_finite")
        if self.block_size is not None and self.block_size <= 0:
            raise ValueError(f"{self.name}: block_size must be positive when set")

    @property
    def bit_width(self) -> int:
        """Total element bit width: 1 sign bit + exponent bits + mantissa bits."""
        return 1 + self.exponent_bits + self.mantissa_bits

    @property
    def machine_epsilon(self) -> Fraction:
        """Exact spacing at 1.0 (:math:`\\varepsilon_{\\text{mach}} = 2 u`)."""
        return 2 * self.unit_roundoff

    @property
    def is_block_scaled(self) -> bool:
        """Whether this format uses hardware micro-scaling blocks."""
        return self.block_size is not None


# {{{ standard IEEE-754, OCP, NVIDIA micro-scaled, and quantized formats

#: IEEE-754 binary64: 1 sign, 11 exponent, 52 mantissa bits.
FP64 = PrecisionFormat(
    name="FP64",
    mantissa_bits=52,
    exponent_bits=11,
    unit_roundoff=Fraction(1, 1 << 53),
    max_finite=Fraction(((1 << 53) - 1) << 971, 1),
    min_normal=Fraction(1, 1 << 1022),
)

#: IEEE-754 binary32: 1 sign, 8 exponent, 23 mantissa bits.
FP32 = PrecisionFormat(
    name="FP32",
    mantissa_bits=23,
    exponent_bits=8,
    unit_roundoff=Fraction(1, 1 << 24),
    max_finite=Fraction(((1 << 24) - 1) << 104, 1),
    min_normal=Fraction(1, 1 << 126),
)

#: NVIDIA TensorFloat-32: 1 sign, 8 exponent (FP32 range), 10 mantissa bits (FP16 precision).
TF32 = PrecisionFormat(
    name="TF32",
    mantissa_bits=10,
    exponent_bits=8,
    unit_roundoff=Fraction(1, 1 << 11),
    max_finite=Fraction(((1 << 11) - 1) << 117, 1),
    min_normal=Fraction(1, 1 << 126),
)

#: IEEE-754 binary16: 1 sign, 5 exponent, 10 mantissa bits.
FP16 = PrecisionFormat(
    name="FP16",
    mantissa_bits=10,
    exponent_bits=5,
    unit_roundoff=Fraction(1, 1 << 11),
    max_finite=Fraction(65504, 1),
    min_normal=Fraction(1, 1 << 14),
)

#: Google / IEEE-style bfloat16: 1 sign, 8 exponent (FP32 range), 7 mantissa bits.
BF16 = PrecisionFormat(
    name="BF16",
    mantissa_bits=7,
    exponent_bits=8,
    unit_roundoff=Fraction(1, 1 << 8),
    max_finite=Fraction(((1 << 8) - 1) << 120, 1),
    min_normal=Fraction(1, 1 << 126),
)

#: OCP FP8 E4M3 (E4M3FN): 1 sign, 4 exponent (bias 7, no Inf), 3 mantissa bits.
FP8_E4M3 = PrecisionFormat(
    name="FP8_E4M3",
    mantissa_bits=3,
    exponent_bits=4,
    unit_roundoff=Fraction(1, 1 << 4),
    max_finite=Fraction(448, 1),
    min_normal=Fraction(1, 1 << 6),
)

#: OCP FP8 E5M2: 1 sign, 5 exponent (bias 15, IEEE-style Inf/NaN), 2 mantissa bits.
FP8_E5M2 = PrecisionFormat(
    name="FP8_E5M2",
    mantissa_bits=2,
    exponent_bits=5,
    unit_roundoff=Fraction(1, 1 << 3),
    max_finite=Fraction(57344, 1),
    min_normal=Fraction(1, 1 << 14),
)

#: NVIDIA Blackwell NVFP4: block-16 E2M1 elements (max 6, min normal 1, u = 1/4)
#: with per-block FP8 E4M3 scale factor (max 448, min normal 2^-6), giving
#: block-scaled dynamic range [2^-6, 2688].
NVFP4_E2M1 = PrecisionFormat(
    name="NVFP4_E2M1",
    mantissa_bits=1,
    exponent_bits=2,
    unit_roundoff=Fraction(1, 1 << 2),
    max_finite=Fraction(6, 1) * FP8_E4M3.max_finite,
    min_normal=Fraction(1, 1) * FP8_E4M3.min_normal,
    block_size=16,
    block_scale_format="FP8_E4M3",
)

#: Symmetric signed 8-bit integer quantization (1 sign + 7 magnitude bits, [-127, 127]).
INT8 = PrecisionFormat(
    name="INT8",
    mantissa_bits=7,
    exponent_bits=0,
    unit_roundoff=Fraction(1, 1 << 8),
    max_finite=Fraction(127, 1),
    min_normal=Fraction(1, 1),
)

#: Mixed 7-bit signed weight / 8-bit activation integer quantization (limiting weight
#: operand has 1 sign + 6 magnitude bits, [-63, 63], avoiding 16-bit VNNI overflow).
W7A8 = PrecisionFormat(
    name="W7A8",
    mantissa_bits=6,
    exponent_bits=0,
    unit_roundoff=Fraction(1, 1 << 7),
    max_finite=Fraction(63, 1),
    min_normal=Fraction(1, 1),
)

#: Lookup map of all built-in formats by canonical name.
FORMATS: dict[str, PrecisionFormat] = {
    fmt.name: fmt
    for fmt in (
        FP64,
        FP32,
        TF32,
        FP16,
        BF16,
        FP8_E4M3,
        FP8_E5M2,
        NVFP4_E2M1,
        INT8,
        W7A8,
    )
}

#: Default narrow-to-wide floating-point candidate ladder for :func:`select_minimal_precision`.
DEFAULT_PRECISION_CANDIDATES: tuple[tuple[PrecisionFormat, PrecisionFormat], ...] = (
    (NVFP4_E2M1, FP32),
    (FP8_E5M2, FP32),
    (FP8_E4M3, FP32),
    (FP16, FP16),
    (BF16, FP32),
    (FP16, FP32),
    (TF32, FP32),
    (FP32, FP32),
    (FP32, FP64),
    (FP64, FP64),
)

# }}}


# {{{ exact rational helpers


def _as_fraction(
    value: int | float | Fraction,
    *,
    name: str,
    allow_zero: bool = False,
) -> Fraction:
    """Convert a finite real scalar ``value`` to an exact :class:`Fraction`."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(value, Fraction):
        frac = value
    elif isinstance(value, int):
        frac = Fraction(value, 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        frac = Fraction(value)
    else:
        raise TypeError(f"{name} must be int, float, or Fraction, got {type(value).__name__}")

    if allow_zero:
        if frac < 0:
            raise ValueError(f"{name} must be non-negative, got {value!r}")
    else:
        if frac <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    return frac


def _validate_n(n: int) -> int:
    """Validate a non-negative integer inner dimension ``n``."""
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    return n


def _floor_log2(value: Fraction) -> int:
    """Exact :math:`\\lfloor \\log_2(value) \\rfloor` for any positive :class:`Fraction`."""
    if value <= 0:
        raise ValueError(f"value must be positive, got {value}")
    num = value.numerator
    den = value.denominator
    k = num.bit_length() - den.bit_length()
    if k >= 0:
        if num < (den << k):
            k -= 1
    else:
        if (num << (-k)) < den:
            k -= 1
    return k


def _pow2(exponent: int) -> Fraction:
    """Exact :math:`2^{\\text{exponent}}` as a :class:`Fraction`."""
    if exponent >= 0:
        return Fraction(1 << exponent, 1)
    return Fraction(1, 1 << (-exponent))


def _ceil_pow2(value: Fraction) -> Fraction:
    """Smallest exact power of two :math:`2^k \\ge value`."""
    base = _pow2(_floor_log2(value))
    return base if base == value else base * 2


def _floor_pow2(value: Fraction) -> Fraction:
    """Largest exact power of two :math:`2^k \\le value`."""
    return _pow2(_floor_log2(value))


def _format_num(value: Fraction) -> str:
    """Concise human-readable representation of a :class:`Fraction`."""
    if value.denominator == 1 and abs(value.numerator) <= 10**6:
        return str(value.numerator)
    try:
        approx = float(value)
    except OverflowError:
        approx = math.inf
    if math.isfinite(approx):
        return f"{approx:.6g}"
    return str(value)


def _suggest_scale(
    max_frac: Fraction,
    min_frac: Fraction | None,
    fmt: PrecisionFormat,
    *,
    overflow: bool,
    underflow: bool,
) -> tuple[Fraction | None, bool]:
    """Compute a provably valid rescaling factor ``scale`` for ``fmt``, if one exists.

    A scalar ``scale > 0`` eliminates both overflow and underflow iff
    ``max_frac / fmt.max_finite <= scale <= min_frac / fmt.min_normal``.
    Prefers an exact power of two (lossless in binary floating-point) when one
    lies in the feasible interval, falling back to the exact midpoint otherwise.
    """
    s_min = max_frac / fmt.max_finite if max_frac > 0 else Fraction(0)
    if min_frac is None:
        if s_min == 0:
            return Fraction(1, 1), True
        return _ceil_pow2(s_min), True

    s_max = min_frac / fmt.min_normal
    if s_min > s_max:
        return None, False

    if overflow:
        cand = _ceil_pow2(s_min) if s_min > 0 else _floor_pow2(s_max)
        if s_min <= cand <= s_max:
            return cand, True
    if underflow:
        cand = _floor_pow2(s_max)
        if s_min <= cand <= s_max:
            return cand, True

    # Feasible interval does not contain the immediate power-of-two endpoint;
    # any value in [s_min, s_max] is valid, and the midpoint maximizes margin.
    return (s_min + s_max) / 2, True


def _candidate_sort_key(pair: tuple[PrecisionFormat, PrecisionFormat]) -> tuple[int, int, int, int]:
    """Narrowest-first ordering key for ``(fmt_in, fmt_acc)`` candidate pairs."""
    fmt_in, fmt_acc = pair
    return (
        fmt_in.bit_width,
        fmt_acc.bit_width,
        fmt_in.mantissa_bits,
        fmt_acc.mantissa_bits,
    )


# }}}


# {{{ public error-bound and dynamic-range API


def gamma_n(n: int, u: Fraction) -> Fraction:
    """Exact Higham accumulation factor :math:`\\gamma_n(u) = n u / (1 - n u)`.

    Args:
        n: Non-negative operation count (inner dimension).
        u: Positive rational unit roundoff.

    Returns:
        Exact :class:`Fraction` equal to :math:`n u / (1 - n u)`.

    Raises:
        ValueError: If ``n < 0``, ``u <= 0``, or ``n * u >= 1`` (where the
            first-order Higham bound diverges).
    """
    _validate_n(n)
    u_frac = _as_fraction(u, name="u")
    nu = n * u_frac
    if nu >= 1:
        raise ValueError(
            f"Higham gamma_n diverges for n={n}, u={u_frac}: n * u = {nu} >= 1"
        )
    return nu / (1 - nu)


def dot_error_bound(
    n: int,
    fmt_in: PrecisionFormat,
    fmt_acc: PrecisionFormat | None = None,
) -> Fraction:
    """Exact first-order Higham mixed-precision dot-product error bound.

    Computes:

    .. math::

        u_{\\text{in}} + \\gamma_n(u_{\\text{acc}})
        = u_{\\text{in}} + \\frac{n u_{\\text{acc}}}{1 - n u_{\\text{acc}}}

    for ``n >= 1`` (and ``Fraction(0)`` for an empty ``n == 0`` dot product),
    where ``fmt_acc`` defaults to ``fmt_in``. This cleanly separates mixed
    accumulation (such as ``FP16`` inputs accumulated in ``FP32``, where the
    :math:`O(n)` term scales with :math:`u_{\\text{FP32}} = 2^{-24}`) from pure
    ``FP16`` accumulation (where the :math:`O(n)` term scales with
    :math:`u_{\\text{FP16}} = 2^{-11}`).

    Args:
        n: Inner dimension (length of the dot product).
        fmt_in: Input operand precision format.
        fmt_acc: Accumulator precision format. Defaults to ``fmt_in``.

    Returns:
        Exact :class:`Fraction` error bound.

    Raises:
        ValueError: If ``n < 0`` or ``n * fmt_acc.unit_roundoff >= 1``.
    """
    _validate_n(n)
    if n == 0:
        return Fraction(0)
    acc = fmt_in if fmt_acc is None else fmt_acc
    return fmt_in.unit_roundoff + gamma_n(n, acc.unit_roundoff)


def dynamic_range_safe(
    max_abs: int | float | Fraction,
    min_nonzero_abs: int | float | Fraction | None,
    fmt: PrecisionFormat,
    *,
    scale: int | float | Fraction = 1,
    name: str = "",
) -> Fact:
    """Verify overflow and normal-range underflow safety for ``fmt`` in exact rationals.

    Checks ``max_abs / scale <= fmt.max_finite`` and, when ``min_nonzero_abs``
    is provided, ``min_nonzero_abs / scale >= fmt.min_normal``.

    Args:
        max_abs: Maximum magnitude of values to represent (non-negative).
        min_nonzero_abs: Minimum nonzero magnitude to represent without
            entering subnormal/underflow territory, or ``None`` to check only
            overflow.
        fmt: Target :class:`PrecisionFormat`.
        scale: Positive scalar divisor applied prior to quantization/casting.
        name: Optional label used as the emitted fact's owner.

    Returns:
        A :class:`~lanky.ledger.Fact` of kind ``"dynamic-range"`` with status
        ``Status.DECIDED`` if safe, or ``Status.REFUTED`` with an exact
        overflow/underflow witness and ``suggested_scale`` in ``provenance``.
    """
    max_frac = _as_fraction(max_abs, name="max_abs", allow_zero=True)
    scale_frac = _as_fraction(scale, name="scale")
    min_frac: Fraction | None = None
    if min_nonzero_abs is not None:
        min_frac = _as_fraction(min_nonzero_abs, name="min_nonzero_abs")
        if max_frac > 0 and min_frac > max_frac:
            raise ValueError(
                f"min_nonzero_abs ({min_nonzero_abs}) cannot exceed max_abs ({max_abs})"
            )

    scaled_max = max_frac / scale_frac
    scaled_min = None if min_frac is None else min_frac / scale_frac

    overflow = scaled_max > fmt.max_finite
    underflow = scaled_min is not None and scaled_min < fmt.min_normal

    owner = name or fmt.name
    detail = f"{fmt.name}:max={max_frac}:min={min_frac}:scale={scale_frac}"
    fid = fact_id("dynamic-range", owner, detail=detail)

    scale_str = _format_num(scale_frac)
    max_str = _format_num(max_frac)
    if min_frac is None:
        statement = (
            f"max|x| / {scale_str} <= {_format_num(fmt.max_finite)} "
            f"({fmt.name}.max_finite, max|x| = {max_str})"
        )
    else:
        min_str = _format_num(min_frac)
        statement = (
            f"{_format_num(fmt.min_normal)} <= |x| / {scale_str} <= "
            f"{_format_num(fmt.max_finite)} "
            f"({fmt.name}, |x| in [{min_str}, {max_str}])"
        )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
        "format": fmt.name,
        "max_abs": max_frac,
        "min_nonzero_abs": min_frac,
        "scale": scale_frac,
        "scaled_max": scaled_max,
        "scaled_min": scaled_min,
        "max_finite": fmt.max_finite,
        "min_normal": fmt.min_normal,
        "overflow": overflow,
        "underflow": underflow,
    }
    if name:
        provenance["label"] = name

    if not overflow and not underflow:
        if scaled_max > 0:
            provenance["overflow_headroom"] = fmt.max_finite / scaled_max
        if scaled_min is not None:
            provenance["underflow_headroom"] = scaled_min / fmt.min_normal
        return Fact(
            id=fid,
            kind="dynamic-range",
            statement=statement,
            term=None,
            status=Status.DECIDED,
            decided_by=DECIDED_BY,
            provenance=provenance,
            owner=owner,
        )

    suggested_scale, feasible = _suggest_scale(
        max_frac,
        min_frac,
        fmt,
        overflow=overflow,
        underflow=underflow,
    )
    reasons: list[str] = []
    if overflow:
        reasons.append(
            f"overflow in {fmt.name}: scaled max {_format_num(scaled_max)} "
            f"(exact {scaled_max}) > max_finite {_format_num(fmt.max_finite)}"
        )
    if underflow and scaled_min is not None:
        reasons.append(
            f"underflow/subnormal in {fmt.name}: scaled min {_format_num(scaled_min)} "
            f"(exact {scaled_min}) < min_normal {_format_num(fmt.min_normal)}"
        )
    if feasible and suggested_scale is not None:
        reasons.append(
            f"rescale with scale={_format_num(suggested_scale)} (exact {suggested_scale})"
        )
    else:
        reasons.append(
            f"no single scalar scale fits [{_format_num(min_frac or Fraction(0))}, "
            f"{_format_num(max_frac)}] into {fmt.name} normal range"
        )
    reason = "; ".join(reasons)

    counterexample: dict[str, Any] = {
        "format": fmt.name,
        "max_abs": max_frac,
        "scale": scale_frac,
        "scaled_max": scaled_max,
        "max_finite": fmt.max_finite,
    }
    if min_frac is not None and scaled_min is not None:
        counterexample["min_nonzero_abs"] = min_frac
        counterexample["scaled_min"] = scaled_min
        counterexample["min_normal"] = fmt.min_normal

    witness: dict[str, Any] = {
        "format": fmt.name,
        "overflow": overflow,
        "underflow": underflow,
        "scaled_max": scaled_max,
        "max_finite": fmt.max_finite,
        "scaled_min": scaled_min,
        "min_normal": fmt.min_normal,
        "rescaling_feasible": feasible,
        "suggested_scale": suggested_scale,
    }
    if overflow:
        witness["overflow_ratio"] = scaled_max / fmt.max_finite
    if underflow and scaled_min is not None:
        witness["underflow_ratio"] = fmt.min_normal / scaled_min
    if not feasible and min_frac is not None:
        witness["input_dynamic_range"] = max_frac / min_frac
        witness["format_dynamic_range"] = fmt.max_finite / fmt.min_normal

    provenance.update(
        {
            "rescaling_feasible": feasible,
            "suggested_scale": suggested_scale,
            "counterexample": counterexample,
            "witness": witness,
            "reason": reason,
        }
    )

    return Fact(
        id=fid,
        kind="dynamic-range",
        statement=statement,
        term=None,
        status=Status.REFUTED,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
    )


def check_precision_budget(
    eps: int | float | Fraction,
    *,
    n: int,
    cond_est: int | float | Fraction = 1.0,
    fmt_in: PrecisionFormat,
    fmt_acc: PrecisionFormat | None = None,
    name: str = "",
) -> Fact:
    """Certify or refute whether ``cond_est * dot_error_bound(n, fmt_in, fmt_acc) <= eps``.

    Evaluates the exact rational inequality without floating-point rounding
    errors. If ``n * fmt_acc.unit_roundoff >= 1`` (Higham's :math:`\\gamma_n`
    diverges), emits ``Status.REFUTED`` with a divergence witness rather than
    raising.

    Args:
        eps: Positive target relative error budget.
        n: Inner dimension (length of the dot product).
        cond_est: Positive condition-number estimate (default ``1.0``).
        fmt_in: Input operand precision format.
        fmt_acc: Accumulator precision format. Defaults to ``fmt_in``.
        name: Optional label used as the emitted fact's owner.

    Returns:
        A :class:`~lanky.ledger.Fact` of kind ``"precision-budget"`` with
        status ``Status.DECIDED`` or ``Status.REFUTED``.
    """
    _validate_n(n)
    eps_frac = _as_fraction(eps, name="eps")
    cond_frac = _as_fraction(cond_est, name="cond_est")
    acc = fmt_in if fmt_acc is None else fmt_acc

    pair_label = fmt_in.name if fmt_in == acc else f"{fmt_in.name}->{acc.name}"
    owner = name or pair_label
    detail = f"{pair_label}:n={n}:cond={cond_frac}:eps={eps_frac}"
    fid = fact_id("precision-budget", owner, detail=detail)

    statement = (
        f"{_format_num(cond_frac)} * dot_error_bound(n={n}, {fmt_in.name}, {acc.name}) "
        f"<= {_format_num(eps_frac)}"
    )

    provenance: dict[str, Any] = {
        "trust_class": "decision-procedure",
        "format_in": fmt_in.name,
        "format_acc": acc.name,
        "n": n,
        "cond_est": cond_frac,
        "eps": eps_frac,
        "unit_roundoff_in": fmt_in.unit_roundoff,
        "unit_roundoff_acc": acc.unit_roundoff,
    }
    if name:
        provenance["label"] = name

    nu = n * acc.unit_roundoff
    if n > 0 and nu >= 1:
        reason = (
            f"Higham gamma_n diverges for n={n} in {acc.name}: "
            f"n * u_acc = {nu} >= 1 (cannot certify eps={_format_num(eps_frac)})"
        )
        counterexample = {
            "n": n,
            "cond_est": cond_frac,
            "format_in": fmt_in.name,
            "format_acc": acc.name,
            "u_acc": acc.unit_roundoff,
            "n_times_u_acc": nu,
            "eps": eps_frac,
        }
        witness = {
            **counterexample,
            "diverged": True,
        }
        provenance.update(
            {
                "diverged": True,
                "dot_error_bound": None,
                "total_error_bound": None,
                "counterexample": counterexample,
                "witness": witness,
                "reason": reason,
            }
        )
        return Fact(
            id=fid,
            kind="precision-budget",
            statement=statement,
            term=None,
            status=Status.REFUTED,
            decided_by=DECIDED_BY,
            provenance=provenance,
            owner=owner,
        )

    dot_bound = dot_error_bound(n, fmt_in, acc)
    total_bound = cond_frac * dot_bound
    provenance.update(
        {
            "diverged": False,
            "dot_error_bound": dot_bound,
            "total_error_bound": total_bound,
        }
    )

    if total_bound <= eps_frac:
        provenance["headroom"] = eps_frac - total_bound
        return Fact(
            id=fid,
            kind="precision-budget",
            statement=statement,
            term=None,
            status=Status.DECIDED,
            decided_by=DECIDED_BY,
            provenance=provenance,
            owner=owner,
        )

    excess = total_bound - eps_frac
    violation_ratio = total_bound / eps_frac
    reason = (
        f"precision budget exceeded for ({fmt_in.name}, {acc.name}): "
        f"cond_est * dot_error_bound(n={n}) = {_format_num(total_bound)} "
        f"> eps = {_format_num(eps_frac)} "
        f"({_format_num(violation_ratio)}x over budget)"
    )
    counterexample = {
        "n": n,
        "cond_est": cond_frac,
        "format_in": fmt_in.name,
        "format_acc": acc.name,
        "dot_error_bound": dot_bound,
        "total_error_bound": total_bound,
        "eps": eps_frac,
    }
    witness = {
        **counterexample,
        "excess": excess,
        "violation_ratio": violation_ratio,
        "diverged": False,
    }
    provenance.update(
        {
            "excess": excess,
            "violation_ratio": violation_ratio,
            "counterexample": counterexample,
            "witness": witness,
            "reason": reason,
        }
    )
    return Fact(
        id=fid,
        kind="precision-budget",
        statement=statement,
        term=None,
        status=Status.REFUTED,
        decided_by=DECIDED_BY,
        provenance=provenance,
        owner=owner,
    )


def select_minimal_precision(
    eps: int | float | Fraction,
    *,
    n: int = 64,
    cond_est: int | float | Fraction = 1.0,
    candidates: Sequence[tuple[PrecisionFormat, PrecisionFormat]] | None = None,
) -> tuple[PrecisionFormat, PrecisionFormat, Fact]:
    """Select the narrowest provably safe ``(fmt_in, fmt_acc)`` pair for ``eps``.

    Candidates are ordered from narrowest to widest by
    ``(fmt_in.bit_width, fmt_acc.bit_width, fmt_in.mantissa_bits, fmt_acc.mantissa_bits)``,
    and the first pair whose :func:`check_precision_budget` fact has status
    ``Status.DECIDED`` is returned along with its certifying :class:`Fact`.

    Args:
        eps: Positive target relative error budget.
        n: Inner dimension (default ``64``).
        cond_est: Positive condition-number estimate (default ``1.0``).
        candidates: Optional sequence of ``(fmt_in, fmt_acc)`` pairs to search.
            Defaults to :data:`DEFAULT_PRECISION_CANDIDATES`.

    Returns:
        ``(fmt_in, fmt_acc, fact)`` where ``fact.status is Status.DECIDED``.

    Raises:
        ValueError: If ``candidates`` is empty or no candidate satisfies ``eps``.
    """
    _validate_n(n)
    eps_frac = _as_fraction(eps, name="eps")
    cond_frac = _as_fraction(cond_est, name="cond_est")

    pool = DEFAULT_PRECISION_CANDIDATES if candidates is None else tuple(candidates)
    if not pool:
        raise ValueError("candidates must not be empty")

    ordered = sorted(pool, key=_candidate_sort_key)
    best_bound: Fraction | None = None
    best_pair: tuple[PrecisionFormat, PrecisionFormat] | None = None

    for fmt_in, fmt_acc in ordered:
        fact = check_precision_budget(
            eps_frac,
            n=n,
            cond_est=cond_frac,
            fmt_in=fmt_in,
            fmt_acc=fmt_acc,
        )
        if fact.status is Status.DECIDED:
            return fmt_in, fmt_acc, fact
        bound = fact.provenance.get("total_error_bound")
        if isinstance(bound, Fraction) and (best_bound is None or bound < best_bound):
            best_bound = bound
            best_pair = (fmt_in, fmt_acc)

    if best_pair is not None and best_bound is not None:
        raise ValueError(
            f"no candidate satisfies eps={_format_num(eps_frac)} for n={n}, "
            f"cond_est={_format_num(cond_frac)}; tightest candidate "
            f"({best_pair[0].name}, {best_pair[1].name}) achieves {_format_num(best_bound)}"
        )
    raise ValueError(
        f"no candidate satisfies eps={_format_num(eps_frac)} for n={n}, "
        f"cond_est={_format_num(cond_frac)} (all candidates diverged)"
    )


# }}}
