"""Exact reals for the property tester: rationals, and interval enclosures where they stop."""

from __future__ import annotations

import functools
import math
import numbers
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky.terms import Undecided, UndefinedValue, UnorderedComplex

__all__ = [
    "AGREEMENT",
    "EXP_LIMIT",
    "IEEE754_FP32_U",
    "IEEE754_FP64_U",
    "NUMBER_TYPES",
    "PRECISION",
    "ComplexValue",
    "Interval",
    "RoundingCertificate",
    "agree",
    "atan2_value",
    "certify_polynomial_approximation",
    "compare",
    "complex_log_value",
    "complex_sqrt_value",
    "describe",
    "elementary",
    "estrin_rounding_bound",
    "exact",
    "exp_value",
    "horner_rounding_bound",
    "log_value",
    "pi_value",
    "power",
    "quotient",
    "sqrt_value",
]

#: The significant bits an enclosure's endpoints are rounded to. Far more than a
#: comparison of the values the tester draws needs, and few enough to be cheap.
PRECISION = 128

#: The bits two enclosures have to agree to for an equality between them to be
#: evidence (:func:`agree`).
AGREEMENT = 64

#: The largest magnitude of an argument that ``exp``, and the cosine and sine
#: of a complex exponential, are enclosed at. ``exp(16384)`` has some twenty
#: thousand bits; past this, an argument is undecided rather than enclosed.
EXP_LIMIT = 2**14

#: The bits a series is summed with beyond :data:`PRECISION`, which absorb its
#: rounding before the result is rounded outward.
_GUARD = 20

#: ``log 2`` to about sixteen digits, used only to pick the multiple of it to
#: take out of an exponent: any multiple is sound, and this one leaves a small
#: remainder.
_LN2_NEAR = Fraction(0.6931471805599453)


# {{{ rounding


_OBJ_NEW = object.__new__


def _make_frac(num: int, den: int) -> Fraction:
    f = _OBJ_NEW(Fraction)
    f._numerator = num
    f._denominator = den
    return f


_FROM_COPRIME = _make_frac if hasattr(Fraction(1, 2), "_numerator") else getattr(
    Fraction, "_from_coprime_ints", Fraction
)
_F0 = _FROM_COPRIME(0, 1)
_F1 = _FROM_COPRIME(1, 1)
_FM1 = _FROM_COPRIME(-1, 1)
_SMALL_FRAC: dict[int, Fraction] = {k: _FROM_COPRIME(k, 1) for k in range(-64, 65)}


def _int_frac(n: int) -> Fraction:
    return _SMALL_FRAC.get(n) or _FROM_COPRIME(n, 1)


def _dyadic(mantissa: int, shift: int) -> Fraction:
    """``mantissa / 2**shift`` reduced via trailing-zero bit-shift (no GCD)."""
    if mantissa == 0:
        return _F0
    if shift <= 0:
        return _FROM_COPRIME(mantissa << -shift, 1)
    tz = (mantissa & -mantissa).bit_length() - 1
    if tz >= shift:
        return _FROM_COPRIME(mantissa >> shift, 1)
    return _FROM_COPRIME(mantissa >> tz, 1 << (shift - tz))


def _round_ratio(num: int, den: int, up: bool, bits: int = PRECISION) -> Fraction:
    """Round ``num / den`` (``den > 0``) outward to ``bits`` significant bits without GCD."""
    if num == 0:
        return _F0
    if den == 1:
        return _FROM_COPRIME(num, 1)
    if (den & (den - 1)) == 0:
        s = den.bit_length() - 1
        drop = num.bit_length() - bits
        if drop <= 0:
            return _dyadic(num, s)
        m = -((-num) >> drop) if up else (num >> drop)
        return _dyadic(m, s - drop)
    shift = bits - (num.bit_length() - den.bit_length())
    if up:
        m = -((-num << shift) // den) if shift >= 0 else -(-num // (den << -shift))
    else:
        m = (num << shift) // den if shift >= 0 else num // (den << -shift)
    return _dyadic(m, shift)


def _round(q: Fraction, up: bool, bits: int = PRECISION) -> Fraction:
    """Round ``q`` outward to ``bits`` significant bits (up when ``up``, else down)."""
    num, den = q._numerator, q._denominator
    if num.bit_length() + den.bit_length() <= 2 * bits + 2:
        return q
    return _round_ratio(num, den, up, bits)


def describe(q: Any, spec: str = "") -> str:
    """A number for a reason or a repr."""
    if isinstance(q, Interval | ComplexValue):
        return repr(q)
    if isinstance(q, numbers.Rational):
        q = Fraction(int(q.numerator), int(q.denominator))
        if not spec and q.numerator.bit_length() <= 64 and q.denominator.bit_length() <= 64:
            return str(q)
    elif not isinstance(q, numbers.Real):
        return repr(q)
    try:
        number = float(q)
    except OverflowError:
        number = math.inf
    if isinstance(q, Fraction) and q and (number == 0 or math.isinf(number)):
        exponent = q.numerator.bit_length() - q.denominator.bit_length()
        return f"{'-' if q < 0 else ''}2**{exponent} (about)"
    return format(number, spec) if spec else repr(number)


def _text(q: Any) -> str:
    """A part of a complex number as its repr shows it: a fraction as ``1/2``."""
    return repr(q) if isinstance(q, Interval) else str(q)


# }}}


# {{{ reading numbers exactly


def _rational(value: Any) -> Fraction | None:
    """Return ``value`` as a ``Fraction`` if it is a finite real (non-enclosure), else ``None``."""
    cls = type(value)
    if cls is Fraction:
        return value
    if cls is int:
        return _int_frac(value)
    if cls is float:
        return Fraction(value) if math.isfinite(value) else None
    if cls is bool:
        return _F1 if value else _F0
    if isinstance(value, numbers.Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, numbers.Real):
        number = float(value)
        return Fraction(number) if math.isfinite(number) else None
    return None


def _bounds(value: Any) -> tuple[Fraction, Fraction] | None:
    cls = type(value)
    if cls is Interval:
        return value.lo, value.hi
    if cls is Fraction:
        return value, value
    if cls is int:
        f = _int_frac(value)
        return f, f
    if isinstance(value, Interval):
        return value.lo, value.hi
    q = _rational(value)
    return None if q is None else (q, q)


def _nonfinite(value: Any) -> bool:
    cls = type(value)
    if cls is int or cls is Fraction or cls is Interval or cls is bool:
        return False
    if cls is float:
        return not math.isfinite(value)
    if isinstance(value, complex):
        return not (math.isfinite(value.real) and math.isfinite(value.imag))
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, numbers.Rational | Interval)
        and not math.isfinite(float(value))
    )


def _is_nan(value: Any) -> bool:
    cls = type(value)
    if cls is float:
        return math.isnan(value)
    if cls is int or cls is Fraction or cls is Interval or cls is bool:
        return False
    return isinstance(value, numbers.Real) and _nonfinite(value) and math.isnan(float(value))


def _no_infinity(value: Any) -> Undecided:
    """What an infinity or a NaN in the exact reading's arithmetic raises."""
    return Undecided(
        f"{value!r} is an infinity or a NaN, or has one for a part, which is no "
        "real number, and the exact reading does not compute with it, so this draw "
        "decides nothing"
    )


def _operand(value: Any) -> tuple[Fraction, Fraction] | None:
    """The other operand of an enclosure's arithmetic as its bounds, ``None`` if no number."""
    bounds = _bounds(value)
    if bounds is None and _nonfinite(value):
        raise _no_infinity(value)
    return bounds


def _real(value: Any) -> Fraction | Interval:
    """A real number as a rational or an enclosure."""
    if isinstance(value, Interval):
        return value
    q = _rational(value)
    if q is None:
        if _nonfinite(value):
            raise _no_infinity(value)
        raise TypeError(f"{value!r} is not a finite real number")
    return q


def _complex_operand(value: Any) -> tuple[Any, Any] | None:
    """The other operand of a complex number's arithmetic as its parts, ``None`` if no number."""
    parts = _parts(value)
    if parts is None and _nonfinite(value):
        raise _no_infinity(value)
    return parts


def _parts(value: Any) -> tuple[Any, Any] | None:
    """A number as its real and imaginary parts, each a rational or an enclosure."""
    if isinstance(value, ComplexValue):
        return value.real, value.imag
    if isinstance(value, Interval):
        return value, Fraction(0)
    if isinstance(value, complex):
        real, imag = _rational(value.real), _rational(value.imag)
        return None if real is None or imag is None else (real, imag)
    q = _rational(value)
    return None if q is None else (q, Fraction(0))


def _integer(value: Any) -> int | None:
    """An exponent as the integer it is, or ``None`` when it is not one."""
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value)
    return None


def _is_zero(value: Any) -> bool:
    """Whether ``value`` is exactly zero, which an enclosure never is."""
    return not isinstance(value, Interval) and value == 0


def exact(value: Any) -> Any:
    """Return ``value`` in exact reading (floats -> ``Fraction``, complex -> ``ComplexValue``)."""
    cls = type(value)
    if cls is int or cls is Fraction or cls is bool:
        return value
    if cls is float:
        return Fraction(value) if math.isfinite(value) else value
    if cls is complex:
        parts = _parts(value)
        return value if parts is None else ComplexValue(*parts)
    if isinstance(value, numbers.Rational):
        return value
    if isinstance(value, numbers.Real):
        q = _rational(value)
        return value if q is None else q
    return value


# }}}


# {{{ enclosures


def _enclosure(lo: Fraction, hi: Fraction, bits: int = PRECISION) -> Fraction | Interval:
    """The number ``[lo, hi]`` encloses, rounded outward: the rational itself when they meet."""
    if lo.numerator == hi.numerator and lo.denominator == hi.denominator:
        return lo
    return Interval(_round(lo, False, bits), _round(hi, True, bits))


_RESULTS: dict[tuple[Any, ...], tuple[Any, tuple[Any, ...]]] = {}
_RESULTS_KEPT = 1 << 14
_COMMUTATIVE = frozenset(("+", "*"))


def _identity(value: Any) -> tuple[Any, ...]:
    cls = type(value)
    if cls is Interval:
        return (0, id(value))
    if cls is Fraction:
        return (1, value.numerator, value.denominator)
    if cls is int:
        return (1, value, 1)
    if isinstance(value, Interval):
        return (0, id(value))
    q = _rational(value)
    return (1, q.numerator, q.denominator) if q is not None else (2, id(value))


def _key2(operation: str, a: Any, b: Any) -> tuple[Any, ...]:
    k0, k1 = _identity(a), _identity(b)
    if operation in _COMMUTATIVE and k1 < k0:
        return (operation, k1, k0)
    return (operation, k0, k1)


def _store(key: tuple[Any, ...], result: Any, operands: tuple[Any, ...]) -> Any:
    _RESULTS[key] = (result, operands)
    if len(_RESULTS) > _RESULTS_KEPT:
        for old in list(_RESULTS)[: _RESULTS_KEPT >> 2]:
            _RESULTS.pop(old, None)
    return result


def _once(operation: str, operands: tuple[Any, ...], compute: Callable[[], Any]) -> Any:
    """Cache enclosure operations by operand identity so repeated ops yield one object."""
    n = len(operands)
    if n == 2:
        key = _key2(operation, operands[0], operands[1])
    elif n == 1:
        key = (operation, _identity(operands[0]))
    else:
        keys = tuple(_identity(operand) for operand in operands)
        if operation in _COMMUTATIVE:
            keys = tuple(sorted(keys))
        key = (operation, *keys)
    found = _RESULTS.get(key)
    if found is not None:
        return found[0]
    return _store(key, compute(), operands)


def _negation(value: Interval) -> Interval:
    """``-value``, recorded both ways, so that ``-(-value)`` is ``value`` (:func:`_negates`)."""
    negated = Interval(-value.hi, -value.lo)
    _RESULTS[("neg", _identity(negated))] = (value, (negated,))
    return negated


def _negates(a: Interval, b: Interval) -> bool:
    """Whether ``b`` is the object ``-a`` gave, or ``a`` the one ``-b`` gave."""
    found = _RESULTS.get(("neg", _identity(a)))
    return found is not None and found[0] is b


def _add_round(a: Fraction, b: Fraction, up: bool) -> Fraction:
    an, ad, bn, bd = a._numerator, a._denominator, b._numerator, b._denominator
    if ad == bd:
        return _round_ratio(an + bn, ad, up)
    return _round_ratio(an * bd + bn * ad, ad * bd, up)


def _sub_round(a: Fraction, b: Fraction, up: bool) -> Fraction:
    an, ad, bn, bd = a._numerator, a._denominator, b._numerator, b._denominator
    if ad == bd:
        return _round_ratio(an - bn, ad, up)
    return _round_ratio(an * bd - bn * ad, ad * bd, up)


def _mul_round(a: Fraction, b: Fraction, up: bool) -> Fraction:
    return _round_ratio(a._numerator * b._numerator, a._denominator * b._denominator, up)


def _div_round(a: Fraction, b: Fraction, up: bool) -> Fraction:
    num = a._numerator * b._denominator
    den = a._denominator * b._numerator
    if den < 0:
        num, den = -num, -den
    return _round_ratio(num, den, up)


def _enclosure_raw(lo: Fraction, hi: Fraction) -> Fraction | Interval:
    if lo._numerator == hi._numerator and lo._denominator == hi._denominator:
        return lo
    obj = _OBJ_NEW(Interval)
    obj.lo = lo
    obj.hi = hi
    return obj


def _enclosure_mul(a0: Fraction, a1: Fraction, b0: Fraction, b1: Fraction) -> Fraction | Interval:
    if a0._numerator >= 0 and b0._numerator >= 0:
        return _enclosure_raw(_mul_round(a0, b0, False), _mul_round(a1, b1, True))
    if a1._numerator <= 0 and b1._numerator <= 0:
        return _enclosure_raw(_mul_round(a1, b1, False), _mul_round(a0, b0, True))
    if a0._numerator >= 0 and b1._numerator <= 0:
        return _enclosure_raw(_mul_round(a1, b0, False), _mul_round(a0, b1, True))
    if a1._numerator <= 0 and b0._numerator >= 0:
        return _enclosure_raw(_mul_round(a0, b1, False), _mul_round(a1, b0, True))
    return _enclosure(*_product((a0, a1), (b0, b1)))


def _enclosure_div(a0: Fraction, a1: Fraction, b0: Fraction, b1: Fraction) -> Fraction | Interval:
    if b0._numerator <= 0 <= b1._numerator:
        if b0._numerator == 0 and b1._numerator == 0:
            raise ZeroDivisionError("division by zero")
        raise Undecided(
            f"the divisor is enclosed in [{describe(b0)}, {describe(b1)}], which contains "
            "zero, so whether this divides by zero is not known at this draw"
        )
    if b0._numerator > 0:
        if a0._numerator >= 0:
            return _enclosure_raw(_div_round(a0, b1, False), _div_round(a1, b0, True))
        if a1._numerator <= 0:
            return _enclosure_raw(_div_round(a0, b0, False), _div_round(a1, b1, True))
    elif b1._numerator < 0:
        if a0._numerator >= 0:
            return _enclosure_raw(_div_round(a1, b1, False), _div_round(a0, b0, True))
        if a1._numerator <= 0:
            return _enclosure_raw(_div_round(a1, b0, False), _div_round(a0, b1, True))
    return _enclosure(*_quotient((a0, a1), (b0, b1)))


def _product(
    a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]
) -> tuple[Fraction, Fraction]:
    """The endpoints of the product of two enclosures."""
    a0, a1 = a
    b0, b1 = b
    if a0.numerator >= 0 and b0.numerator >= 0:
        return a0 * b0, a1 * b1
    if a1.numerator <= 0 and b1.numerator <= 0:
        return a1 * b1, a0 * b0
    if a0.numerator >= 0 and b1.numerator <= 0:
        return a1 * b0, a0 * b1
    if a1.numerator <= 0 and b0.numerator >= 0:
        return a0 * b1, a1 * b0
    c0, c1, c2, c3 = a0 * b0, a0 * b1, a1 * b0, a1 * b1
    lo = c0 if c0 < c1 else c1
    if c2 < lo:
        lo = c2
    if c3 < lo:
        lo = c3
    hi = c0 if c0 > c1 else c1
    if c2 > hi:
        hi = c2
    if c3 > hi:
        hi = c3
    return lo, hi


def _quotient(
    a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]
) -> tuple[Fraction, Fraction]:
    """The endpoints of the quotient of two enclosures."""
    lo, hi = b
    if lo._numerator <= 0 <= hi._numerator:
        if lo._numerator == 0 and hi._numerator == 0:
            raise ZeroDivisionError("division by zero")
        raise Undecided(
            f"the divisor is enclosed in [{describe(lo)}, {describe(hi)}], which contains "
            "zero, so whether this divides by zero is not known at this draw"
        )
    hn, hd = hi._numerator, hi._denominator
    ln, ld = lo._numerator, lo._denominator
    rhi = _FROM_COPRIME(hd, hn) if hn > 0 else _FROM_COPRIME(-hd, -hn)
    rlo = _FROM_COPRIME(ld, ln) if ln > 0 else _FROM_COPRIME(-ld, -ln)
    return _product(a, (rhi, rlo))


def _power_bound(q: Fraction, k: int, up: bool) -> Fraction:
    """A bound on ``q ** k`` for ``k >= 1``: from above when ``up``, from below otherwise."""
    if q < 0 and k % 2:
        return -_power_bound(-q, k, not up)
    base, result = abs(q), Fraction(1)
    while True:
        if k & 1:
            result = _round(result * base, up)
        k >>= 1
        if not k:
            return result
        base = _round(base * base, up)


def _integer_power(bounds: tuple[Fraction, Fraction], k: int) -> Fraction | Interval:
    """An enclosure to an integer power, as Python's ``**`` of the number it encloses."""
    lo, hi = bounds
    if k == 0:
        return Fraction(1)
    if k < 0:
        inverse = _bounds(_integer_power(bounds, -k))
        return _enclosure(*_quotient((Fraction(1), Fraction(1)), inverse))
    if k % 2 or lo >= 0:
        return _enclosure(_power_bound(lo, k, False), _power_bound(hi, k, True))
    if hi <= 0:
        return _enclosure(_power_bound(hi, k, False), _power_bound(lo, k, True))
    return _enclosure(Fraction(0), _power_bound(max(-lo, hi), k, True))


def _floor(value: Any) -> int:
    """The floor of a number, which an enclosure has only when it lies between two integers."""
    lo, hi = _bounds(value)
    if math.floor(lo) != math.floor(hi):
        raise Undecided(
            f"{describe(value)} lies across an integer, so its floor is not known at this draw"
        )
    return math.floor(lo)


class Interval:
    """An enclosure of one real number: the closed interval ``[lo, hi]``, with ``lo < hi``."""

    __slots__ = ("hi", "lo")

    def __init__(self, lo: Fraction, hi: Fraction) -> None:
        if lo.numerator * hi.denominator >= hi.numerator * lo.denominator:
            raise ValueError(f"an enclosure needs lo < hi, not [{lo}, {hi}]")
        self.lo = lo
        self.hi = hi

    # {{{ arithmetic

    # Each operation is computed once for the same operands (:func:`_once`). An
    # infinity or a NaN as the other operand is undecided (:func:`_operand`).
    # The identities an operation with 0, 1 or -1 has keep the object, since
    # pymbolic evaluates a sum from 0 and a product from 1, and a difference as
    # a sum with -1 times the subtrahend: exp(x) - exp(x) is exp(x) + (-1) *
    # exp(x), which is exp(x) plus its own negation, 0.

    def __add__(self, other: Any) -> Any:
        """Enclose ``self + other``: ``self`` plus ``0`` is itself, and plus ``-self`` is ``0``."""
        ot = type(other)
        if ot is Interval:
            a, b_id = id(self), id(other)
            key: tuple[Any, ...] = (
                ("+", (0, a), (0, b_id)) if a <= b_id else ("+", (0, b_id), (0, a))
            )
            found = _RESULTS.get(key)
            if found is not None:
                return found[0]
            if _negates(self, other):
                return _F0
            res = _enclosure_raw(
                _add_round(self.lo, other.lo, False), _add_round(self.hi, other.hi, True)
            )
            return _store(key, res, (self, other))
        if ot is int:
            if other == 0:
                return self
            key = ("+", (0, id(self)), (1, other, 1))
            found = _RESULTS.get(key)
            if found is not None:
                return found[0]
            f = _int_frac(other)
            res = _enclosure_raw(_add_round(self.lo, f, False), _add_round(self.hi, f, True))
            return _store(key, res, (self, other))
        b = _operand(other)
        if b is None:
            return NotImplemented
        if b[0] is b[1] and b[0]._numerator == 0:
            return self
        key = _key2("+", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        res = _enclosure_raw(_add_round(self.lo, b[0], False), _add_round(self.hi, b[1], True))
        return _store(key, res, (self, other))

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        """Enclose ``self - other``; an enclosure less itself is ``0``, as one number is."""
        if other is self:
            return _F0
        b = _operand(other)
        if b is None:
            return NotImplemented
        if b[0] is b[1] and b[0]._numerator == 0:
            return self
        key = _key2("-", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        res = _enclosure_raw(_sub_round(self.lo, b[1], False), _sub_round(self.hi, b[0], True))
        return _store(key, res, (self, other))

    def __rsub__(self, other: Any) -> Any:
        """Enclose ``other - self``."""
        b = _operand(other)
        if b is None:
            return NotImplemented
        if b[0] is b[1] and b[0]._numerator == 0:
            return -self
        key = _key2("r-", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        res = _enclosure_raw(_sub_round(b[0], self.hi, False), _sub_round(b[1], self.lo, True))
        return _store(key, res, (self, other))

    def __mul__(self, other: Any) -> Any:
        """Enclose ``self * other``: ``self`` times ``1`` is itself, times ``-1`` is ``-self``."""
        ot = type(other)
        if ot is Interval:
            a, b_id = id(self), id(other)
            key: tuple[Any, ...] = (
                ("*", (0, a), (0, b_id)) if a <= b_id else ("*", (0, b_id), (0, a))
            )
            found = _RESULTS.get(key)
            if found is not None:
                return found[0]
            return _store(
                key, _enclosure_mul(self.lo, self.hi, other.lo, other.hi), (self, other)
            )
        b = _operand(other)
        if b is None:
            return NotImplemented
        if b[0] is b[1]:
            bn, bd = b[0]._numerator, b[0]._denominator
            if bn == bd:
                return self
            if bn == -bd:
                return -self
        key = _key2("*", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        return _store(key, _enclosure_mul(self.lo, self.hi, b[0], b[1]), (self, other))

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        """Enclose ``self / other`` (see :func:`_quotient` for a divisor near zero)."""
        if other is self and not self.lo._numerator <= 0 <= self.hi._numerator:
            return _F1
        if type(other) is Interval:
            key: tuple[Any, ...] = ("/", (0, id(self)), (0, id(other)))
            found = _RESULTS.get(key)
            if found is not None:
                return found[0]
            return _store(
                key, _enclosure_div(self.lo, self.hi, other.lo, other.hi), (self, other)
            )
        b = _operand(other)
        if b is None:
            return NotImplemented
        if b[0] is b[1]:
            bn, bd = b[0]._numerator, b[0]._denominator
            if bn == bd:
                return self
            if bn == -bd:
                return -self
        key = _key2("/", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        return _store(key, _enclosure_div(self.lo, self.hi, b[0], b[1]), (self, other))

    def __rtruediv__(self, other: Any) -> Any:
        """Enclose ``other / self``."""
        b = _operand(other)
        if b is None:
            return NotImplemented
        key = _key2("r/", self, other)
        found = _RESULTS.get(key)
        if found is not None:
            return found[0]
        return _store(key, _enclosure_div(b[0], b[1], self.lo, self.hi), (self, other))

    def __floordiv__(self, other: Any) -> Any:
        """``floor(self / other)``, where the enclosure settles it."""
        b = _operand(other)
        if b is None:
            return NotImplemented
        return _floor(_enclosure(*_quotient((self.lo, self.hi), b)))

    def __rfloordiv__(self, other: Any) -> Any:
        """``floor(other / self)``, where the enclosure settles it."""
        b = _operand(other)
        if b is None:
            return NotImplemented
        return _floor(_enclosure(*_quotient(b, (self.lo, self.hi))))

    def __mod__(self, other: Any) -> Any:
        """``self - other * floor(self / other)``, Python's remainder."""
        if _operand(other) is None:
            return NotImplemented
        return self - other * (self // other)

    def __rmod__(self, other: Any) -> Any:
        """``other - self * floor(other / self)``."""
        if _operand(other) is None:
            return NotImplemented
        return other - self * (other // self)

    def __pow__(self, exponent: Any) -> Any:
        """Enclose ``self ** k`` for an integer ``k``; :func:`power` takes the rest."""
        k = _integer(exponent)
        if k is None:
            return NotImplemented
        if k == 1:
            return self
        return _once("**", (self, k), lambda: _integer_power((self.lo, self.hi), k))

    def __neg__(self) -> Interval:
        """Enclose ``-self``; the negation of the negation is ``self``, the same object."""
        return _once("neg", (self,), lambda: _negation(self))

    def __pos__(self) -> Interval:
        """``self``."""
        return self

    def __abs__(self) -> Interval:
        """Enclose ``abs(self)``."""
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return -self
        return _once("abs", (self,), lambda: Interval(Fraction(0), max(-self.lo, self.hi)))

    # }}}

    # {{{ comparisons

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        """``self == other``, where the enclosures settle it."""
        return _settled("==", self, other)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        """``self != other``, where the enclosures settle it."""
        return _settled("!=", self, other)

    def __lt__(self, other: Any) -> Any:
        """``self < other``, where the enclosures settle it."""
        return _settled("<", self, other)

    def __le__(self, other: Any) -> Any:
        """``self <= other``, where the enclosures settle it."""
        return _settled("<=", self, other)

    def __gt__(self, other: Any) -> Any:
        """``self > other``, where the enclosures settle it."""
        return _settled(">", self, other)

    def __ge__(self, other: Any) -> Any:
        """``self >= other``, where the enclosures settle it."""
        return _settled(">=", self, other)

    __hash__ = object.__hash__

    # }}}

    def __bool__(self) -> bool:
        """Refuse: an enclosure is not a truth value."""
        raise TypeError(f"{self!r} is an enclosure of a number, not a truth value")

    def __repr__(self) -> str:
        """The midpoint and the radius, as floats."""
        middle, radius = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        return f"Interval({describe(middle)} ± {describe(radius, '.1e')})"

    __str__ = __repr__


class ComplexValue:
    """A complex number with exact parts, or an enclosure of one."""

    __slots__ = ("imag", "real")

    def __init__(self, real: Any, imag: Any) -> None:
        self.real = real
        self.imag = imag

    def __add__(self, other: Any) -> Any:
        """``self + other``."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return ComplexValue(self.real + b[0], self.imag + b[1])

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        """``self - other``."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return ComplexValue(self.real - b[0], self.imag - b[1])

    def __rsub__(self, other: Any) -> Any:
        """``other - self``."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return ComplexValue(b[0] - self.real, b[1] - self.imag)

    def __mul__(self, other: Any) -> Any:
        """``self * other``."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return _complex_product((self.real, self.imag), b)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        """``self / other``, raising ``ZeroDivisionError`` at zero, as Python does."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return _complex_quotient((self.real, self.imag), b)

    def __rtruediv__(self, other: Any) -> Any:
        """``other / self``."""
        b = _complex_operand(other)
        if b is None:
            return NotImplemented
        return _complex_quotient(b, (self.real, self.imag))

    def __pow__(self, exponent: Any) -> Any:
        """``self ** k`` for an integer ``k``; a complex power of another kind is not taken."""
        k = _integer(exponent)
        if k is None:
            return NotImplemented
        return _complex_power((self.real, self.imag), k)

    def __neg__(self) -> ComplexValue:
        """``-self``."""
        return ComplexValue(-self.real, -self.imag)

    def __pos__(self) -> ComplexValue:
        """``self``."""
        return self

    def __abs__(self) -> Any:
        """The modulus, exact when it is rational and enclosed otherwise."""
        return sqrt_value(self.real**2 + self.imag**2)

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        """``self == other``, where the parts settle it."""
        return _settled("==", self, other)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        """``self != other``, where the parts settle it."""
        return _settled("!=", self, other)

    __hash__ = object.__hash__

    def __bool__(self) -> bool:
        """Refuse: a number is not a truth value."""
        raise TypeError(f"{self!r} is a complex number, not a truth value")

    def __repr__(self) -> str:
        """The two parts, a fraction written ``1/2``."""
        return f"ComplexValue({_text(self.real)}, {_text(self.imag)})"

    __str__ = __repr__


def _complex_product(a: tuple[Any, Any], b: tuple[Any, Any]) -> ComplexValue:
    """``(a0 + a1 i) * (b0 + b1 i)``."""
    return ComplexValue(a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _complex_quotient(a: tuple[Any, Any], b: tuple[Any, Any]) -> ComplexValue:
    """``(a0 + a1 i) / (b0 + b1 i)``, over the squared modulus of the divisor."""
    modulus = b[0] ** 2 + b[1] ** 2
    return ComplexValue(
        (a[0] * b[0] + a[1] * b[1]) / modulus, (a[1] * b[0] - a[0] * b[1]) / modulus
    )


def _complex_power(parts: tuple[Any, Any], k: int) -> ComplexValue:
    """A complex number to an integer power, by repeated squaring."""
    if k < 0:
        return _complex_quotient((Fraction(1), Fraction(0)), _parts(_complex_power(parts, -k)))
    result, base = (Fraction(1), Fraction(0)), parts
    while k:
        if k & 1:
            result = _parts(_complex_product(result, base))
        k >>= 1
        if k:
            base = _parts(_complex_product(base, base))
    return ComplexValue(*result)


#: The number types of the exact reading that Python does not have. A comparison
#: with one of them is answered by :func:`compare`.
NUMBER_TYPES = (Interval, ComplexValue)


# }}}


# {{{ comparisons


def _comparable(value: Any) -> tuple[Any, Any] | None:
    """A number as the bounds a comparison reads: an infinity is its own, as Python has it."""
    bounds = _bounds(value)
    if bounds is None and isinstance(value, numbers.Real) and _nonfinite(value):
        if not _is_nan(value):
            return float(value), float(value)
    return bounds


def _order(op: str, left: Any, right: Any) -> bool | None:
    """``left <op> right`` for two real numbers, or ``None`` where their enclosures overlap."""
    if _is_nan(left) or _is_nan(right):
        return op == "!="
    if left is right:
        return op in ("==", "<=", ">=")
    a, b = _comparable(left), _comparable(right)
    if a is None or b is None:
        return NotImplemented  # type: ignore[return-value]
    (alo, ahi), (blo, bhi) = a, b
    if op == "<":
        return True if ahi < blo else False if alo >= bhi else None
    if op == "<=":
        return True if ahi <= blo else False if alo > bhi else None
    if op == ">":
        return True if alo > bhi else False if ahi <= blo else None
    if op == ">=":
        return True if alo >= bhi else False if ahi < blo else None
    if alo == ahi == blo == bhi:
        equal: bool | None = True
    elif ahi < blo or bhi < alo:
        equal = False
    else:
        equal = None
    if op == "==":
        return equal
    return None if equal is None else not equal


def compare(op: str, left: Any, right: Any) -> bool | None:
    """What the enclosures say about ``left <op> right``: ``True``, ``False``, or ``None``."""
    if isinstance(left, ComplexValue | complex) or isinstance(right, ComplexValue | complex):
        if op not in ("==", "!="):
            raise UnorderedComplex(
                f"'{op}' is not defined between complex numbers, which have no order"
            )
        if left is right:
            return op == "=="
        a, b = _parts(left), _parts(right)
        if (a is None) != (b is None) and _nonfinite(left if a is None else right):
            # a number with finite parts is no number with an infinity or a NaN in it
            return op == "!="
        if a is None or b is None:
            return NotImplemented  # type: ignore[return-value]
        real, imag = _order("==", a[0], b[0]), _order("==", a[1], b[1])
        if real is False or imag is False:
            equal: bool | None = False
        elif real and imag:
            equal = True
        else:
            equal = None
        if op == "==":
            return equal
        return None if equal is None else not equal
    return _order(op, left, right)


def _settled(op: str, left: Any, right: Any) -> Any:
    """``left <op> right`` as a truth value, for a comparison outside the evaluator."""
    answer = compare(op, left, right)
    if answer is None:
        raise Undecided(
            f"{describe(left)} {op} {describe(right)} is not settled by the enclosures, "
            "which overlap"
        )
    return answer


def _narrow(left: Any, right: Any) -> bool:
    """Whether two real numbers are enclosed to :data:`AGREEMENT` bits of their size."""
    a, b = _bounds(left), _bounds(right)
    if a is None or b is None:
        return False
    size = max(Fraction(1), abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]))
    tolerance = size / (1 << AGREEMENT)
    return a[1] - a[0] <= tolerance and b[1] - b[0] <= tolerance


def agree(left: Any, right: Any) -> bool:
    """Whether two numbers the enclosures cannot tell apart are enclosed narrowly."""
    a, b = _parts(left), _parts(right)
    if a is None or b is None:
        return False
    return _narrow(a[0], b[0]) and _narrow(a[1], b[1])


# }}}


# {{{ division and powers


def quotient(numerator: Any, denominator: Any) -> Any:
    """True division in the exact reading: ``n / 2`` of two integers is the fraction."""
    if isinstance(numerator, numbers.Integral) and isinstance(denominator, numbers.Integral):
        return Fraction(int(numerator), int(denominator))
    return numerator / denominator


def power(base: Any, exponent: Any) -> Any:
    """``base ** exponent`` in the exact reading."""
    k = _integer(exponent)
    if k is not None:
        if isinstance(base, numbers.Integral) and k < 0:
            return Fraction(int(base)) ** k
        return base**k
    if isinstance(base, ComplexValue | complex) or isinstance(exponent, ComplexValue | complex):
        raise Undecided(
            f"{describe(base)} ** {describe(exponent)} is a complex power that is not an "
            "integer power, which the tester does not enclose, so this draw decides nothing"
        )
    base, exponent = _real(base), _real(exponent)
    positive = _order(">", base, 0)
    if positive is None:
        raise Undecided(
            f"the base {describe(base)} of a power that is not an integer power may be "
            "zero or negative at this draw, so the power is not known"
        )
    if not positive:
        if not _is_zero(base):
            return _principal_power(base, exponent)
        above = _order(">", exponent, 0)
        if above is None:
            raise Undecided(
                f"0 ** {describe(exponent)} is 0 or a division by zero, and the "
                "exponent's enclosure does not say which"
            )
        if above:
            return Fraction(0)
        raise ZeroDivisionError("0 cannot be raised to a negative power")
    if isinstance(exponent, Fraction) and exponent.denominator == 2:
        return sqrt_value(power(base, exponent.numerator))
    return exp_value(exponent * log_value(base))


def _principal_power(base: Fraction | Interval, exponent: Fraction | Interval) -> ComplexValue:
    """A negative ``base`` to a real ``exponent`` that is not an integer, as Python answers it."""
    modulus = power(-base, exponent)
    if isinstance(exponent, Fraction) and exponent.denominator == 2:
        # i ** numerator, the numerator odd
        turned = modulus if exponent.numerator % 4 == 1 else -modulus
        return ComplexValue(Fraction(0), turned)
    cos_value, sin_value = _cos_sin(exponent * pi_value())
    return ComplexValue(modulus * cos_value, modulus * sin_value)


# }}}


# {{{ the elementary functions


def elementary(function: str, value: Any) -> Any:
    """``exp``, ``log`` or ``sqrt`` of a number, or one of its parts, in the exact reading."""
    if function not in ("exp", "log", "sqrt", "real", "imag", "conj"):
        raise ValueError(f"unknown elementary function {function!r}")
    if isinstance(value, bool) or not isinstance(value, numbers.Complex | Interval | ComplexValue):
        raise TypeError(f"{function} takes a number, not {value!r}")
    if function in ("real", "imag", "conj"):
        parts = _complex_operand(value)
        if parts is None:
            raise TypeError(f"{value!r} is not a number")
        real_part, imag_part = parts
        if isinstance(value, ComplexValue | complex):
            if function == "real":
                return real_part
            if function == "imag":
                return imag_part
            return ComplexValue(real_part, -imag_part)
        # a real number is its own real part and conjugate, and its imaginary
        # part is zero
        return Fraction(0) if function == "imag" else real_part
    if isinstance(value, ComplexValue | complex):
        parts = _complex_operand(value)
        if parts is None:
            raise TypeError(f"{value!r} is not a complex number")
        if function == "exp":
            return _complex_exp(*parts)
        if function == "log":
            return complex_log_value(*parts)
        return complex_sqrt_value(*parts)
    x = _real(value)
    if function == "exp":
        return exp_value(x)
    if function == "log":
        return log_value(x)
    return sqrt_value(x)


def _undefined(function: str, value: Any, why: str) -> UndefinedValue:
    """The gap a function outside its Python domain is, worded as Python's own is."""
    return UndefinedValue(
        f"{function}({describe(value)}) has no value in Python ({why}), while "
        "Mathlib's function is total"
    )


_EXP_CACHE: dict[tuple[int, int], Interval] = {}
_LOG_CACHE: dict[tuple[int, int], Interval] = {}
_SQRT_CACHE: dict[tuple[int, int], Fraction | Interval] = {}
_ELEM_CACHE_LIMIT = 4096


def _put_elem(cache: dict[tuple[int, int], Any], key: tuple[int, int], value: Any) -> Any:
    cache[key] = value
    if len(cache) > _ELEM_CACHE_LIMIT:
        for old in list(cache)[: _ELEM_CACHE_LIMIT >> 2]:
            cache.pop(old, None)
    return value


def exp_value(x: Fraction | Interval) -> Fraction | Interval:
    """``exp(x)``: ``1`` at zero, and an enclosure anywhere else."""
    cls = type(x)
    if cls is Fraction:
        n = x.numerator
        if n == 0:
            return _F1
        key = (n, x.denominator)
        hit = _EXP_CACHE.get(key)
        return hit if hit is not None else _put_elem(_EXP_CACHE, key, Interval(*_exp_bounds(x)))
    if cls is Interval or isinstance(x, Interval):
        return _once("exp", (x,), lambda: _enclosure(_exp_bounds(x.lo)[0], _exp_bounds(x.hi)[1]))
    q = _int_frac(x) if cls is int else Fraction(x)
    if q.numerator == 0:
        return _F1
    key = (q.numerator, q.denominator)
    hit = _EXP_CACHE.get(key)
    return hit if hit is not None else _put_elem(_EXP_CACHE, key, Interval(*_exp_bounds(q)))


def log_value(x: Fraction | Interval) -> Fraction | Interval:
    """``log(x)``: ``0`` at one, and an enclosure at any other positive number."""
    cls = type(x)
    if cls is Fraction:
        n, d = x.numerator, x.denominator
        if n <= 0:
            raise _undefined("log", x, "its argument is not positive")
        if n == d:
            return _F0
        key = (n, d)
        hit = _LOG_CACHE.get(key)
        return hit if hit is not None else _put_elem(_LOG_CACHE, key, Interval(*_log_bounds(x)))
    if cls is Interval or isinstance(x, Interval):
        if x.hi.numerator <= 0:
            raise _undefined("log", x, "its argument is not positive")
        if x.lo.numerator <= 0:
            raise Undecided(
                f"log({x!r}) is of an enclosure that reaches zero, so whether it has a "
                "value in Python is not known at this draw"
            )
        return _once("log", (x,), lambda: _enclosure(_log_bounds(x.lo)[0], _log_bounds(x.hi)[1]))
    q = _int_frac(x) if cls is int else Fraction(x)
    n, d = q.numerator, q.denominator
    if n <= 0:
        raise _undefined("log", x, "its argument is not positive")
    if n == d:
        return _F0
    key = (n, d)
    hit = _LOG_CACHE.get(key)
    return hit if hit is not None else _put_elem(_LOG_CACHE, key, Interval(*_log_bounds(q)))


def sqrt_value(x: Fraction | Interval) -> Fraction | Interval:
    """``sqrt(x)``: exact where it is rational, and an enclosure where it is not."""
    cls = type(x)
    if cls is Fraction:
        n, d = x.numerator, x.denominator
        if n < 0:
            raise _undefined("sqrt", x, "its argument is negative")
        key = (n, d)
        hit = _SQRT_CACHE.get(key)
        if hit is not None:
            return hit
        lo, hi = _sqrt_bounds(x)
        res: Fraction | Interval = lo if lo is hi else Interval(lo, hi)
        return _put_elem(_SQRT_CACHE, key, res)
    if cls is Interval or isinstance(x, Interval):
        if x.hi.numerator < 0:
            raise _undefined("sqrt", x, "its argument is negative")
        if x.lo.numerator < 0:
            raise Undecided(
                f"sqrt({x!r}) is of an enclosure that reaches below zero, so whether "
                "it has a value in Python is not known at this draw"
            )
        return _once("sqrt", (x,), lambda: _enclosure(_sqrt_bounds(x.lo)[0], _sqrt_bounds(x.hi)[1]))
    q = _int_frac(x) if cls is int else Fraction(x)
    if q.numerator < 0:
        raise _undefined("sqrt", x, "its argument is negative")
    key = (q.numerator, q.denominator)
    hit = _SQRT_CACHE.get(key)
    if hit is not None:
        return hit
    lo, hi = _sqrt_bounds(q)
    res = lo if lo is hi else Interval(lo, hi)
    return _put_elem(_SQRT_CACHE, key, res)


@functools.cache
def _ln2_bucket(bits: int) -> tuple[int, int]:
    """Fixed-point bounds ``(lo, hi)`` with ``lo / 2**bits <= ln 2 <= hi / 2**bits``."""
    one = 1 << bits
    total, count, power_of_three = 0, 0, 3
    while term := one // (power_of_three * (2 * count + 1)):
        total += term
        count += 1
        power_of_three *= 9
    return 2 * total, 2 * (total + count + 2)


def _ln2_int(bits: int) -> tuple[int, int]:
    """Fixed-point bounds ``(lo, hi)`` on ``ln(2) * 2**bits`` sliced from bucketed cache."""
    bucket = 256 if bits <= 256 else ((bits + 63) & ~63)
    lo, hi = _ln2_bucket(bucket)
    drop = bucket - bits
    return (lo, hi) if drop == 0 else (lo >> drop, -((-hi) >> drop))


@functools.cache
def _ln2(bits: int) -> tuple[Fraction, Fraction]:
    lo, hi = _ln2_int(bits)
    return _dyadic(lo, bits), _dyadic(hi, bits)


def _exp_bounds(q: Fraction) -> tuple[Fraction, Fraction]:
    """Single-series fixed-point bounds on ``exp(q) = 2**k * exp(r/16)**16``."""
    num, den = q._numerator, q._denominator
    if num == 0:
        return _F1, _F1
    if abs(num) > EXP_LIMIT * den:
        raise Undecided(
            f"exp({describe(q)}) is beyond the arguments the tester encloses "
            f"(|x| <= {EXP_LIMIT}), so this draw decides nothing"
        )
    bits = PRECISION + _GUARD
    k = round((num / den) / 0.6931471805599453)
    ln2_bits = bits + abs(k).bit_length() + 4
    ln2_lo, ln2_hi = _ln2_int(ln2_bits)
    extra = ln2_bits - bits + 4
    q_scaled = num << ln2_bits
    q_lo = q_scaled // den
    q_hi = q_lo if q_scaled % den == 0 else q_lo + 1
    if k >= 0:
        r_lo_big, r_hi_big = q_lo - k * ln2_hi, q_hi - k * ln2_lo
    else:
        r_lo_big, r_hi_big = q_lo - k * ln2_lo, q_hi - k * ln2_hi
    u_lo = r_lo_big >> extra
    u_hi = -((-r_hi_big) >> extra)
    delta = u_hi - u_lo
    # |u| <= 0.025 -> exp'(t) < 1.03 < 2, converges in ~11 terms
    term = total = 1 << bits
    n = 0
    while abs(term) > 1:
        n += 1
        term = (term * u_lo // n) >> bits
        total += term
    margin = 2 * n + 8
    lo_m = total - margin
    hi_m = total + margin + 2 * delta
    for _ in range(4):
        lo_m = (lo_m * lo_m) >> bits
        hi_m = -((-(hi_m * hi_m)) >> bits)
    lo_r = lo_m >> _GUARD
    hi_r = -((-hi_m) >> _GUARD)
    shift = PRECISION - k
    return _dyadic(lo_r, shift), _dyadic(hi_r, shift)


def _log_bounds(q: Fraction) -> tuple[Fraction, Fraction]:
    """Fixed-point bounds on ``log(q) = e * ln 2 + 2 * atanh((m - 1) / (m + 1))``."""
    bits = PRECISION + _GUARD
    num, den = q._numerator, q._denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        m_num, m_den = num, den << e
    else:
        m_num, m_den = num << -e, den
    if m_num < m_den:
        e -= 1
        m_num <<= 1
    elif m_num >= (m_den << 1):
        e += 1
        m_den <<= 1
    if 5 * m_num > 7 * m_den:
        e += 1
        m_den <<= 1
    z_num, z_den = m_num - m_den, m_num + m_den
    if z_num == 0:
        at_lo = at_hi = 0
    else:
        neg = z_num < 0
        if neg:
            z_num = -z_num
        z_fp = (z_num << bits) // z_den
        z2 = (z_fp * z_fp) >> bits
        power_of_z = z_fp
        total, count = 0, 0
        while power_of_z:
            total += power_of_z // (2 * count + 1)
            count += 1
            power_of_z = (power_of_z * z2) >> bits
        if neg:
            at_lo, at_hi = -(total + 3 * count + 8), -total
        else:
            at_lo, at_hi = total, total + 3 * count + 8
    if e == 0:
        lo_m, hi_m = 2 * at_lo, 2 * at_hi
    else:
        ln2_bits = bits + abs(e).bit_length() + 4
        ln2_lo, ln2_hi = _ln2_int(ln2_bits)
        extra = ln2_bits - bits
        if e > 0:
            base_lo = (e * ln2_lo) >> extra
            base_hi = -((-(e * ln2_hi)) >> extra)
        else:
            base_lo = (e * ln2_hi) >> extra
            base_hi = -((-(e * ln2_lo)) >> extra)
        lo_m = base_lo + 2 * at_lo
        hi_m = base_hi + 2 * at_hi
    lo_bits = max(lo_m.bit_length(), hi_m.bit_length())
    drop = max(0, lo_bits - PRECISION)
    if drop:
        return _dyadic(lo_m >> drop, bits - drop), _dyadic(-((-hi_m) >> drop), bits - drop)
    return _dyadic(lo_m, bits), _dyadic(hi_m, bits)


def _sqrt_bounds(q: Fraction) -> tuple[Fraction, Fraction]:
    """Bounds on ``sqrt(q)`` for ``q >= 0`` via scaled integer square root."""
    num, den = q.numerator, q.denominator
    product = num * den
    root = math.isqrt(product)
    if root * root == product:
        exact_root = Fraction(root, den)
        return exact_root, exact_root
    shift = PRECISION + 2 - ((num.bit_length() - den.bit_length()) // 2)
    scaled = (num << (2 * shift)) // den if shift >= 0 else num // (den << (-2 * shift))
    r = math.isqrt(scaled)
    return _dyadic(r, shift), _dyadic(r + 1, shift)


def _cos_sin(x: Fraction | Interval) -> tuple[Any, Any]:
    """``cos(x)`` and ``sin(x)``, exact at zero and enclosed anywhere else."""
    if isinstance(x, Interval):
        middle, radius = (x.lo + x.hi) / 2, (x.hi - x.lo) / 2
        return _once(
            "cos sin", (x,), lambda: tuple(_widen(value, radius) for value in _cos_sin(middle))
        )
    if x == 0:
        return Fraction(1), Fraction(0)
    return _cos_sin_enclosure(Fraction(x))


def _widen(value: Any, radius: Fraction) -> Fraction | Interval:
    """An enclosure of ``value`` widened by ``radius`` on both sides."""
    lo, hi = _bounds(value)
    return _enclosure(lo - radius, hi + radius)


def _square_bounds(a: tuple[Fraction, Fraction], bits: int) -> tuple[Fraction, Fraction]:
    """The endpoints of the square of an enclosure, rounded outward at ``bits``."""
    lo, hi = a
    if lo >= 0:
        low, high = lo * lo, hi * hi
    elif hi <= 0:
        low, high = hi * hi, lo * lo
    else:
        low, high = Fraction(0), max(lo * lo, hi * hi)
    return _round(low, False, bits), _round(high, True, bits)


@functools.lru_cache(maxsize=4096)
def _cos_sin_enclosure(q: Fraction) -> tuple[Interval, Interval]:
    """Enclosures of ``cos(q)`` and ``sin(q)``, halving ``q`` below ``1/2`` and doubling back."""
    if abs(q) > EXP_LIMIT:
        raise Undecided(
            f"the cosine and sine of {describe(q)} are beyond the arguments the tester "
            f"encloses (|x| <= {EXP_LIMIT}), so this draw decides nothing"
        )
    halvings, y = 0, q
    while abs(y) > Fraction(1, 2):
        halvings, y = halvings + 1, y / 2
    bits = PRECISION + _GUARD + 2 * halvings
    one = 1 << bits
    numerator, denominator = y.numerator, y.denominator
    term, cos_sum, sin_sum, n = one, one, 0, 0
    while abs(term) > 1:
        n += 1
        term = term * numerator // (denominator * n)
        if n % 4 == 1:
            sin_sum += term
        elif n % 4 == 2:
            cos_sum -= term
        elif n % 4 == 3:
            sin_sum -= term
        else:
            cos_sum += term
    margin = 2 * n + 8
    cos_b = (_dyadic(cos_sum - margin, bits), _dyadic(cos_sum + margin, bits))
    sin_b = (_dyadic(sin_sum - margin, bits), _dyadic(sin_sum + margin, bits))
    for _ in range(halvings):
        square = _square_bounds(cos_b, bits)
        both = _product(sin_b, cos_b)
        cos_b = (2 * square[0] - 1, 2 * square[1] - 1)
        sin_b = (_round(2 * both[0], False, bits), _round(2 * both[1], True, bits))
    return (
        Interval(_round(cos_b[0], False), _round(cos_b[1], True)),
        Interval(_round(sin_b[0], False), _round(sin_b[1], True)),
    )


def _complex_exp(real: Any, imag: Any) -> ComplexValue:
    """``exp(real + imag i)``, which is ``exp(real) (cos imag + i sin imag)``."""
    real, imag = _real(real), _real(imag)
    if isinstance(real, Interval) or isinstance(imag, Interval):
        return _complex_exp_of(real, imag)
    return _complex_exp_exact(real, imag)


@functools.lru_cache(maxsize=4096)
def _complex_exp_exact(real: Fraction, imag: Fraction) -> ComplexValue:
    """``exp(real + imag i)`` at exact parts, one object per argument."""
    return _complex_exp_of(real, imag)


def _complex_exp_of(real: Fraction | Interval, imag: Fraction | Interval) -> ComplexValue:
    """``exp(real) (cos imag + i sin imag)``."""
    magnitude = exp_value(real)
    if _is_zero(imag):
        return ComplexValue(magnitude, Fraction(0))
    cos_value, sin_value = _cos_sin(imag)
    return ComplexValue(magnitude * cos_value, magnitude * sin_value)


# }}}


# {{{ the arctangent, pi, and the complex logarithm and square root


def _atan_series(z: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Bounds on ``atan(z)`` for ``0 <= z <= 1/2``, from its alternating series in fixed point."""
    if not 0 <= z <= Fraction(1, 2):
        raise ValueError(f"the series is summed for 0 <= z <= 1/2, not at {z}")
    if z:
        bits += max(0, z.denominator.bit_length() - z.numerator.bit_length())
    one = 1 << bits
    numerator, denominator = z.numerator, z.denominator
    square_numerator, square_denominator = numerator * numerator, denominator * denominator
    power_of_z = one * numerator // denominator
    total, count = 0, 0
    while power_of_z:
        term = power_of_z // (2 * count + 1)
        total += -term if count % 2 else term
        count += 1
        power_of_z = power_of_z * square_numerator // square_denominator
    margin = 3 * count + 4
    return _dyadic(total - margin, bits), _dyadic(total + margin, bits)


@functools.cache
def _pi(bits: int) -> tuple[Fraction, Fraction]:
    """Bounds on ``π``, from Machin's ``π/4 = 4 atan(1/5) - atan(1/239)``."""
    fifth_lo, fifth_hi = _atan_series(Fraction(1, 5), bits)
    small_lo, small_hi = _atan_series(Fraction(1, 239), bits)
    return 4 * (4 * fifth_lo - small_hi), 4 * (4 * fifth_hi - small_lo)


def _atan_bounds(q: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Bounds on ``atan(q)`` for any rational ``q``, reduced to the series' range."""
    if q < 0:
        lo, hi = _atan_bounds(-q, bits)
        return -hi, -lo
    if q == 0:
        return Fraction(0), Fraction(0)
    pi_lo, pi_hi = _pi(bits)
    if q > 1:
        lo, hi = _atan_bounds(1 / q, bits)
        return pi_lo / 2 - hi, pi_hi / 2 - lo
    if q > Fraction(1, 2):
        lo, hi = _atan_bounds((q - 1) / (q + 1), bits)
        return pi_lo / 4 + lo, pi_hi / 4 + hi
    return _atan_series(q, bits)


def _arg_bounds(y: Fraction, x: Fraction) -> tuple[Fraction, Fraction]:
    """Bounds on ``atan2(y, x)``, the argument of ``x + y i`` in ``(-π, π]``."""
    bits = PRECISION + _GUARD
    if x > 0:
        return _atan_bounds(y / x, bits)
    pi_lo, pi_hi = _pi(bits)
    if x == 0:
        return (pi_lo / 2, pi_hi / 2) if y > 0 else (-pi_hi / 2, -pi_lo / 2)
    lo, hi = _atan_bounds(y / x, bits)
    if y > 0:
        return lo + pi_lo, hi + pi_hi
    return lo - pi_hi, hi - pi_lo


def pi_value() -> Interval:
    """An enclosure of ``π``, one object."""
    return _pi_enclosure()


@functools.cache
def _pi_enclosure() -> Interval:
    """:func:`pi_value`, computed once."""
    lo, hi = _pi(PRECISION + _GUARD)
    return Interval(_round(lo, False), _round(hi, True))


def _contains_zero(value: Fraction | Interval) -> bool:
    """Whether ``value`` is zero, or an enclosure with zero in it."""
    lo, hi = _bounds(value)
    return lo <= 0 <= hi


def _on_the_cut(real: Fraction | Interval, imag: Fraction | Interval, *, zero: bool) -> bool:
    """Whether ``real + imag i`` is, or its enclosure meets, the non-positive real axis."""
    if not _contains_zero(imag):
        return False
    lo = _bounds(real)[0]
    return lo <= 0 if zero else lo < 0


def _undecided_cut(function: str, real: Any, imag: Any) -> Undecided:
    """What a complex logarithm or square root on its branch cut raises."""
    return Undecided(
        f"{function}({describe(ComplexValue(real, imag))}) is on the branch cut of the "
        "complex " + ("logarithm" if function == "log" else "square root")
        + ", or its enclosure meets it, and Python picks a side of the cut by the sign "
        "of a zero imaginary part, which an exact number does not have, so this draw "
        "decides nothing"
    )


def atan2_value(y: Fraction | Interval, x: Fraction | Interval) -> Fraction | Interval:
    """``atan2(y, x)``, the argument of ``x + y i`` in ``(-π, π]``, off its branch cut."""
    y, x = _real(y), _real(x)
    if _on_the_cut(x, y, zero=True):
        raise Undecided(
            f"atan2({describe(y)}, {describe(x)}) is on the non-positive real axis, or "
            "its enclosure meets it, where the argument is pi or -pi by the sign of a "
            "zero, which an exact number does not have"
        )
    if isinstance(x, Interval) or isinstance(y, Interval):
        return _once("atan2", (y, x), lambda: _arg_of_box(_bounds(y), _bounds(x)))
    return _arg_exact(y, x)


@functools.lru_cache(maxsize=4096)
def _arg_exact(y: Fraction, x: Fraction) -> Fraction | Interval:
    """``atan2(y, x)`` at exact parts, one object per argument."""
    lo, hi = _arg_bounds(y, x)
    return _enclosure(lo, hi)


def _arg_of_box(y: tuple[Fraction, Fraction], x: tuple[Fraction, Fraction]) -> Fraction | Interval:
    """The enclosure of the argument over a box, from the arguments of its corners."""
    corners = [_arg_bounds(b, a) for a in x for b in y]
    return _enclosure(min(lo for lo, _ in corners), max(hi for _, hi in corners))


def complex_log_value(real: Any, imag: Any) -> ComplexValue:
    """``log(real + imag i)``, Python's principal logarithm: ``log|z| + i atan2(imag, real)``."""
    real, imag = _real(real), _real(imag)
    if _is_zero(real) and _is_zero(imag):
        raise _undefined("log", ComplexValue(real, imag), "its argument is zero")
    if _on_the_cut(real, imag, zero=True):
        raise _undecided_cut("log", real, imag)
    if isinstance(real, Interval) or isinstance(imag, Interval):
        return _complex_log_of(real, imag)
    return _complex_log_exact(real, imag)


@functools.lru_cache(maxsize=4096)
def _complex_log_exact(real: Fraction, imag: Fraction) -> ComplexValue:
    """``log(real + imag i)`` at exact parts, one object per argument."""
    return _complex_log_of(real, imag)


def _complex_log_of(real: Fraction | Interval, imag: Fraction | Interval) -> ComplexValue:
    """``log|z| + i arg z``, for a ``z`` off the cut."""
    if _is_zero(imag):
        return ComplexValue(log_value(real), Fraction(0))
    return ComplexValue(log_value(real**2 + imag**2) / 2, atan2_value(imag, real))


def complex_sqrt_value(real: Any, imag: Any) -> ComplexValue:
    """``sqrt(real + imag i)``, Python's principal square root, exact where it is rational."""
    real, imag = _real(real), _real(imag)
    if _on_the_cut(real, imag, zero=False):
        raise _undecided_cut("sqrt", real, imag)
    if isinstance(real, Interval) or isinstance(imag, Interval):
        return _once("csqrt", (real, imag), lambda: _complex_sqrt_of(real, imag))
    return _complex_sqrt_exact(real, imag)


@functools.lru_cache(maxsize=4096)
def _complex_sqrt_exact(real: Fraction, imag: Fraction) -> ComplexValue:
    """``sqrt(real + imag i)`` at exact parts, one object per argument."""
    return _complex_sqrt_of(real, imag)


def _complex_sqrt_of(real: Fraction | Interval, imag: Fraction | Interval) -> ComplexValue:
    """The principal root of a ``z`` off the cut."""
    if _is_zero(imag):
        return ComplexValue(sqrt_value(real), Fraction(0))
    modulus = sqrt_value(real**2 + imag**2)
    lo, hi = _bounds(real)
    if lo + hi >= 0:
        a = sqrt_value((modulus + real) / 2)
        return ComplexValue(a, imag / (2 * a))
    b = sqrt_value((modulus - real) / 2)
    a = abs(imag) / (2 * b)
    return ComplexValue(a, b if _order(">", imag, 0) else -b)


# }}}


# {{{ certified Horner & Estrin floating-point rounding bounds


#: IEEE-754 binary64 (FP64) unit roundoff ``2**-53``.
IEEE754_FP64_U = Fraction(1, 1 << 53)

#: IEEE-754 binary32 (FP32) unit roundoff ``2**-24``.
IEEE754_FP32_U = Fraction(1, 1 << 24)


@dataclass(frozen=True)
class RoundingCertificate:
    """Certified uniform worst-case rounding bound for polynomial evaluation on ``[lo, hi]``.

    Computed with exact outward-rounded rational interval arithmetic under the IEEE-754
    standard rounding model (no underflow). Combines directly with an exact approximation
    bound (e.g. from :mod:`lanky.series_bounds` or :func:`lanky.known.rest_of_a_series`)
    via :meth:`total_error`.
    """

    scheme: str
    bound: Fraction
    domain: tuple[Fraction, Fraction]
    degree: int
    depth: int
    ulp: Fraction
    fma: bool
    step_eps: Fraction
    pieces: int

    def total_error(self, approx_bound: Any) -> Fraction:
        """Exact upper bound ``approx_bound + self.bound`` on total evaluation error."""
        approx = _rational(approx_bound)
        if approx is None or approx < 0:
            raise ValueError(f"approx_bound must be a nonnegative real, got {approx_bound!r}")
        return approx + self.bound


def _exact_fraction(value: Any, label: str) -> Fraction:
    q = _rational(value)
    if q is None:
        raise ValueError(f"{label} must be a finite real number, got {value!r}")
    return q


def _parse_domain(domain: tuple[Any, Any]) -> tuple[Fraction, Fraction]:
    if not isinstance(domain, tuple | list) or len(domain) != 2:
        raise ValueError(f"domain must be a pair (lo, hi), got {domain!r}")
    lo = _exact_fraction(domain[0], "domain[0]")
    hi = _exact_fraction(domain[1], "domain[1]")
    if lo > hi:
        raise ValueError(f"domain requires lo <= hi, got [{lo}, {hi}]")
    return lo, hi


def _parse_coeffs(coeffs: Sequence[Any]) -> tuple[Fraction, ...]:
    if not coeffs:
        raise ValueError("coeffs must contain at least the constant term")
    return tuple(_exact_fraction(c, f"coeffs[{i}]") for i, c in enumerate(coeffs))


def _step_eps(u: Fraction, fma: bool) -> Fraction:
    if u < 0:
        raise ValueError(f"unit roundoff u must be nonnegative, got {u!r}")
    return u if fma else (1 + u) * (1 + u) - 1


def _box_abs_max(box: tuple[Fraction, Fraction]) -> Fraction:
    lo, hi = box
    return max(-lo if lo < 0 else lo, -hi if hi < 0 else hi)


def _box_round_out(
    box: tuple[Fraction, Fraction], bits: int = PRECISION
) -> tuple[Fraction, Fraction]:
    return _round(box[0], False, bits), _round(box[1], True, bits)


def _box_square(box: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    lo, hi = box
    if lo >= 0:
        return _box_round_out((lo * lo, hi * hi))
    if hi <= 0:
        return _box_round_out((hi * hi, lo * lo))
    m = max(-lo, hi)
    return _F0, _round(m * m, True)


def _box_inflate(box: tuple[Fraction, Fraction], radius: Fraction) -> tuple[Fraction, Fraction]:
    return _box_round_out((box[0] - radius, box[1] + radius))


def _subintervals(lo: Fraction, hi: Fraction, pieces: int) -> list[tuple[Fraction, Fraction]]:
    if pieces < 1:
        raise ValueError(f"pieces must be >= 1, got {pieces}")
    if pieces == 1 or lo == hi:
        return [(lo, hi)]
    step = (hi - lo) / pieces
    return [
        (lo + i * step, hi if i == pieces - 1 else lo + (i + 1) * step)
        for i in range(pieces)
    ]


def _horner_piece_bound(
    coeffs: tuple[Fraction, ...],
    box: tuple[Fraction, Fraction],
    eps: Fraction,
) -> Fraction:
    n = len(coeffs) - 1
    if n == 0:
        return _F0
    h_box = (coeffs[n], coeffs[n])
    sizes: list[Fraction] = [_F0] * n
    for k in range(n - 1, -1, -1):
        prod_box = _box_round_out(_product(box, h_box))
        size_k = _round(abs(coeffs[k]) + _box_abs_max(prod_box), True)
        sizes[k] = size_k
        rad_k = _round(eps * size_k, True)
        sum_box = (coeffs[k] + prod_box[0], coeffs[k] + prod_box[1])
        h_box = _box_inflate(sum_box, rad_k)
    x_max = _box_abs_max(box)
    x_pow = _F1
    total = _F0
    for k in range(n):
        total = _round(total + _round(x_pow * sizes[k], True), True)
        if k + 1 < n:
            x_pow = _round(x_pow * x_max, True)
    return _round(eps * total, True)


def horner_rounding_bound(
    coeffs: Sequence[Any],
    domain: tuple[Any, Any],
    *,
    u: Any = IEEE754_FP64_U,
    fma: bool = False,
    pieces: int = 1,
) -> RoundingCertificate:
    """Certified uniform Horner rounding error bound over ``domain = (lo, hi)``.

    Uses exact outward-rounded interval arithmetic implementing the hypotheses of
    :func:`lanky.known.horner_rounding_bound`. ``coeffs`` is ordered from constant term
    ``a[0]`` to leading term ``a[n]``.
    """
    parsed_coeffs = _parse_coeffs(coeffs)
    lo, hi = _parse_domain(domain)
    ulp = _exact_fraction(u, "u")
    eps = _step_eps(ulp, fma)
    worst = max(
        _horner_piece_bound(parsed_coeffs, sub, eps)
        for sub in _subintervals(lo, hi, pieces)
    )
    return RoundingCertificate(
        scheme="horner",
        bound=worst,
        domain=(lo, hi),
        degree=len(parsed_coeffs) - 1,
        depth=len(parsed_coeffs) - 1,
        ulp=ulp,
        fma=fma,
        step_eps=eps,
        pieces=pieces,
    )


def _estrin_piece_bound(
    coeffs: tuple[Fraction, ...],
    box: tuple[Fraction, Fraction],
    ulp: Fraction,
    eps: Fraction,
) -> tuple[Fraction, int]:
    n_coeffs = len(coeffs)
    if n_coeffs <= 1:
        return _F0, 0
    depth = (n_coeffs - 1).bit_length()
    width = 1 << depth
    # Exact and rounded power enclosures X[l] = x^(2^l), Xhat[l], and error eta[l]
    exact_pows: list[tuple[Fraction, Fraction]] = [box]
    rounded_pows: list[tuple[Fraction, Fraction]] = [box]
    eta: list[Fraction] = [_F0]
    for level in range(depth - 1):
        x_prev = exact_pows[level]
        xh_prev = rounded_pows[level]
        x_next = _box_square(x_prev)
        xh_sq = _box_square(xh_prev)
        xh_max = _box_abs_max(xh_prev)
        x_max = _box_abs_max(x_prev)
        sq_rad = _round(ulp * _round(xh_max * xh_max, True), True)
        xh_next = _box_inflate(xh_sq, sq_rad)
        # |fl(xh^2) - x^2| <= u * |xh|^2 + |xh - x| * (|xh| + |x|)
        eta_next = _round(
            sq_rad + _round(eta[level] * _round(xh_max + x_max, True), True),
            True,
        )
        exact_pows.append(x_next)
        rounded_pows.append(xh_next)
        eta.append(eta_next)

    q_boxes: list[tuple[Fraction, Fraction]] = [
        (coeffs[i], coeffs[i]) if i < n_coeffs else (_F0, _F0) for i in range(width)
    ]
    e_bounds: list[Fraction] = [_F0] * width
    active: list[bool] = [i < n_coeffs for i in range(width)]

    for level in range(depth):
        half = len(q_boxes) >> 1
        x_abs = _box_abs_max(exact_pows[level])
        xh_box = rounded_pows[level]
        eta_l = eta[level]
        next_q: list[tuple[Fraction, Fraction]] = []
        next_e: list[Fraction] = []
        next_active: list[bool] = []
        for j in range(half):
            left_idx, right_idx = 2 * j, 2 * j + 1
            if not active[right_idx]:
                next_q.append(q_boxes[left_idx])
                next_e.append(e_bounds[left_idx])
                next_active.append(active[left_idx])
                continue
            q_left = q_boxes[left_idx]
            q_right = q_boxes[right_idx]
            prod_box = _box_round_out(_product(xh_box, q_right))
            size_lj = _round(_box_abs_max(q_left) + _box_abs_max(prod_box), True)
            step_err = _round(eps * size_lj, True)
            sum_box = (q_left[0] + prod_box[0], q_left[1] + prod_box[1])
            next_q.append(_box_inflate(sum_box, step_err))
            # Matches lanky.known.estrin_rounding_bound:
            # E[l+1, j] = eps*S[l,j] + E[l,2j] + |X[l]|*E[l,2j+1] + eta[l]*|Q[l,2j+1]|
            e_next = _round(
                step_err
                + e_bounds[left_idx]
                + _round(x_abs * e_bounds[right_idx], True)
                + _round(eta_l * _box_abs_max(q_right), True),
                True,
            )
            next_e.append(e_next)
            next_active.append(True)
        q_boxes, e_bounds, active = next_q, next_e, next_active

    return e_bounds[0], depth


def estrin_rounding_bound(
    coeffs: Sequence[Any],
    domain: tuple[Any, Any],
    *,
    u: Any = IEEE754_FP64_U,
    fma: bool = False,
    pieces: int = 1,
) -> RoundingCertificate:
    """Certified uniform Estrin binary-tree rounding error bound over ``domain = (lo, hi)``.

    Includes repeated-squaring rounding errors on ``x**(2**l)`` and implements the
    hypotheses of :func:`lanky.known.estrin_rounding_bound` with exact outward-rounded
    interval arithmetic.
    """
    parsed_coeffs = _parse_coeffs(coeffs)
    lo, hi = _parse_domain(domain)
    ulp = _exact_fraction(u, "u")
    eps = _step_eps(ulp, fma)
    worst = _F0
    depth = 0
    for sub in _subintervals(lo, hi, pieces):
        bound, depth = _estrin_piece_bound(parsed_coeffs, sub, ulp, eps)
        if bound > worst:
            worst = bound
    return RoundingCertificate(
        scheme="estrin",
        bound=worst,
        domain=(lo, hi),
        degree=len(parsed_coeffs) - 1,
        depth=depth,
        ulp=ulp,
        fma=fma,
        step_eps=eps,
        pieces=pieces,
    )


def certify_polynomial_approximation(
    coeffs: Sequence[Any],
    domain: tuple[Any, Any],
    approx_bound: Any,
    *,
    scheme: str = "estrin",
    u: Any = IEEE754_FP64_U,
    fma: bool = False,
    pieces: int = 1,
) -> tuple[RoundingCertificate, Fraction]:
    """Pair an exact approximation bound with a certified Horner or Estrin rounding bound."""
    if scheme == "horner":
        cert = horner_rounding_bound(coeffs, domain, u=u, fma=fma, pieces=pieces)
    elif scheme == "estrin":
        cert = estrin_rounding_bound(coeffs, domain, u=u, fma=fma, pieces=pieces)
    else:
        raise ValueError(f"scheme must be 'horner' or 'estrin', got {scheme!r}")
    return cert, cert.total_error(approx_bound)


# }}}
