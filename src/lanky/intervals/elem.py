"""Power and elementary-function enclosures (real and complex)."""

from __future__ import annotations

import functools
import math
import numbers
from fractions import Fraction
from typing import Any

from lanky.intervals.core import (
    _F0,
    _F1,
    _GUARD,
    EXP_LIMIT,
    PRECISION,
    ComplexValue,
    Interval,
    _bounds,
    _complex_operand,
    _dyadic,
    _enclosure,
    _int_frac,
    _integer,
    _is_zero,
    _once,
    _order,
    _product,
    _real,
    _round,
    describe,
)
from lanky.terms import Undecided, UndefinedValue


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


