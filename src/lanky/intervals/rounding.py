"""Certified IEEE-754 Horner and Estrin polynomial rounding error bounds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky.intervals.core import (
    _F0,
    _F1,
    PRECISION,
    _add_round,
    _mul_round,
    _product,
    _rational,
    _round,
    _sub_round,
)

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
    if lo._numerator >= 0:
        return _mul_round(lo, lo, False), _mul_round(hi, hi, True)
    if hi._numerator <= 0:
        return _mul_round(hi, hi, False), _mul_round(lo, lo, True)
    m = -lo if -lo > hi else hi
    return _F0, _mul_round(m, m, True)


def _box_inflate(box: tuple[Fraction, Fraction], radius: Fraction) -> tuple[Fraction, Fraction]:
    return _sub_round(box[0], radius, False), _add_round(box[1], radius, True)


def _box_mul_out(
    a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]
) -> tuple[Fraction, Fraction]:
    a0, a1 = a
    b0, b1 = b
    if a0._numerator >= 0 and b0._numerator >= 0:
        return _mul_round(a0, b0, False), _mul_round(a1, b1, True)
    if a1._numerator <= 0 and b1._numerator <= 0:
        return _mul_round(a1, b1, False), _mul_round(a0, b0, True)
    if a0._numerator >= 0 and b1._numerator <= 0:
        return _mul_round(a1, b0, False), _mul_round(a0, b1, True)
    if a1._numerator <= 0 and b0._numerator >= 0:
        return _mul_round(a0, b1, False), _mul_round(a1, b0, True)
    return _box_round_out(_product(a, b))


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
        ck = coeffs[k]
        prod_box = _box_mul_out(box, h_box)
        abs_ck = -ck if ck._numerator < 0 else ck
        size_k = _add_round(abs_ck, _box_abs_max(prod_box), True)
        sizes[k] = size_k
        rad_k = _mul_round(eps, size_k, True)
        sum_lo = _add_round(ck, prod_box[0], False)
        sum_hi = _add_round(ck, prod_box[1], True)
        h_box = (_sub_round(sum_lo, rad_k, False), _add_round(sum_hi, rad_k, True))
    x_max = _box_abs_max(box)
    x_pow = _F1
    total = _F0
    for k in range(n):
        total = _add_round(total, _mul_round(x_pow, sizes[k], True), True)
        if k + 1 < n:
            x_pow = _mul_round(x_pow, x_max, True)
    return _mul_round(eps, total, True)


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
        sq_rad = _mul_round(ulp, _mul_round(xh_max, xh_max, True), True)
        xh_next = _box_inflate(xh_sq, sq_rad)
        # |fl(xh^2) - x^2| <= u * |xh|^2 + |xh - x| * (|xh| + |x|)
        eta_next = _add_round(
            sq_rad,
            _mul_round(eta[level], _add_round(xh_max, x_max, True), True),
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
            prod_box = _box_mul_out(xh_box, q_right)
            size_lj = _add_round(_box_abs_max(q_left), _box_abs_max(prod_box), True)
            step_err = _mul_round(eps, size_lj, True)
            sum_lo = _add_round(q_left[0], prod_box[0], False)
            sum_hi = _add_round(q_left[1], prod_box[1], True)
            next_q.append((_sub_round(sum_lo, step_err, False), _add_round(sum_hi, step_err, True)))
            # Matches lanky.known.estrin_rounding_bound:
            # E[l+1, j] = eps*S[l,j] + E[l,2j] + |X[l]|*E[l,2j+1] + eta[l]*|Q[l,2j+1]|
            e_next = _add_round(
                _add_round(step_err, e_bounds[left_idx], True),
                _add_round(
                    _mul_round(x_abs, e_bounds[right_idx], True),
                    _mul_round(eta_l, _box_abs_max(q_right), True),
                    True,
                ),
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
