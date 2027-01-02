"""Low-level outward-rounded rational arithmetic primitives for :mod:`lanky.intervals`."""

from __future__ import annotations

from fractions import Fraction

PRECISION = 128


AGREEMENT = 64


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
