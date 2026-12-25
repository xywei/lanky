"""Polynomials with exact coefficients: what :mod:`lanky.oracles.polynomials` decides with.

A coefficient is a Gaussian rational, ``p/q + (r/s)*i``. A float is read as the binary
number it is, so ``0.5`` is one half and ``0.1`` is not a tenth. A :class:`Poly` is kept
expanded, with like terms added up, so two of them are equal exactly when they are the
same polynomial. Expanding can take long, so :func:`at_most` bounds it.
"""

from __future__ import annotations

import itertools
import math
import numbers
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import override

__all__ = [
    "ONE",
    "ZERO",
    "Gauss",
    "OutsideFragment",
    "Poly",
    "TooLong",
    "at_most",
    "ideal_basis",
    "joined",
    "reduce_modulo",
    "scalar",
    "spend",
]


class OutsideFragment(ValueError):
    """Something these rules do not accept; the message says which part and why."""


class TooLong(Exception):
    """Expanding took more steps than :func:`at_most` allows."""


#: The steps left, in a list of one, or ``None`` where nothing bounds them.
_LEFT: ContextVar[list[int] | None] = ContextVar("lanky_polynomial_steps", default=None)


def at_most(steps: int) -> Any:
    """Raise :class:`TooLong` in the ``with`` block after ``steps`` products of two terms."""
    return override(_LEFT, [steps])


def spend(steps: int) -> None:
    """Count ``steps``, before the work they stand for is done."""
    left = _LEFT.get()
    if left is not None:
        left[0] -= steps
        if left[0] < 0:
            raise TooLong


@dataclass(frozen=True)
class Gauss:
    """A Gaussian rational ``re + im*i``, exactly."""

    re: Fraction = Fraction(0)
    im: Fraction = Fraction(0)

    def __add__(self, other: Gauss) -> Gauss:
        return Gauss(self.re + other.re, self.im + other.im)

    def __neg__(self) -> Gauss:
        return Gauss(-self.re, -self.im)

    def __mul__(self, other: Gauss) -> Gauss:
        if not self.im and not other.im:
            return Gauss(self.re * other.re)
        return Gauss(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )

    def inverse(self) -> Gauss:
        """``1 / self``; ``ZeroDivisionError`` for zero."""
        norm = self.re * self.re + self.im * self.im
        if not norm:
            raise ZeroDivisionError("division by zero")
        return Gauss(self.re / norm, -self.im / norm)

    def conjugate(self) -> Gauss:
        return Gauss(self.re, -self.im)

    def digits(self) -> int:
        """The bits its longest integer takes."""
        parts = (self.re.numerator, self.re.denominator, self.im.numerator, self.im.denominator)
        return max(part.bit_length() for part in parts)

    def __bool__(self) -> bool:
        return bool(self.re) or bool(self.im)

    def __str__(self) -> str:
        """Python's notation, with fractions: ``-1/2``, ``1j``, ``1j/2``, ``(1 - 3j/2)``."""
        if not self.im:
            return _fraction_text(self.re)
        imaginary = _imaginary_text(self.im)
        if not self.re:
            return imaginary
        sign, magnitude = ("-", _imaginary_text(-self.im)) if self.im < 0 else ("+", imaginary)
        return f"({_fraction_text(self.re)} {sign} {magnitude})"


def _fraction_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _imaginary_text(value: Fraction) -> str:
    if value.denominator == 1:
        return f"{value.numerator}j"
    return f"{value.numerator}j/{value.denominator}"


#: A monomial: ``(name, power)`` pairs, sorted by name, powers positive.
Monomial = tuple[tuple[str, int], ...]

_ONE_GAUSS = Gauss(Fraction(1))


@dataclass(frozen=True)
class Poly:
    """A polynomial in named unknowns with Gaussian-rational coefficients.

    Kept canonical, with no zero coefficient and the terms sorted, so that ``==`` says
    whether two are the same polynomial.
    """

    terms: tuple[tuple[Monomial, Gauss], ...] = ()

    @staticmethod
    def of(items: Iterable[tuple[Monomial, Gauss]]) -> Poly:
        """The canonical polynomial of some terms, like ones added up."""
        total: dict[Monomial, Gauss] = {}
        for monomial, coefficient in items:
            total[monomial] = total.get(monomial, Gauss()) + coefficient
        return Poly(tuple(sorted(((m, c) for m, c in total.items() if c), key=lambda t: t[0])))

    @staticmethod
    def constant(value: Gauss) -> Poly:
        return Poly.of([((), value)])

    @staticmethod
    def variable(name: str) -> Poly:
        return Poly.of([(((name, 1),), _ONE_GAUSS)])

    @staticmethod
    def total(summands: Iterable[Poly]) -> Poly:
        """The sum of some polynomials, like terms added up once."""
        found = [summand.terms for summand in summands]
        spend(sum(map(len, found)))
        return Poly.of(itertools.chain.from_iterable(found))

    def __add__(self, other: Poly) -> Poly:
        return Poly.total((self, other))

    def __neg__(self) -> Poly:
        return Poly(tuple((m, -c) for m, c in self.terms))

    def __sub__(self, other: Poly) -> Poly:
        return self + (-other)

    def __mul__(self, other: Poly) -> Poly:
        if _LEFT.get() is not None:
            long = sum(max((c.digits() for _, c in p.terms), default=0) for p in (self, other))
            spend(1 + len(self.terms) * len(other.terms) * (1 + long // 1000))
        return Poly.of(
            (_times(left, right), a * b)
            for left, a in self.terms
            for right, b in other.terms
        )

    def __pow__(self, exponent: int) -> Poly:
        total = ONE
        for _ in range(exponent):
            total = total * self
        return total

    def conjugate(self) -> Poly:
        """The complex conjugate, where every unknown is a real number."""
        return Poly(tuple((m, c.conjugate()) for m, c in self.terms))

    def __bool__(self) -> bool:
        return bool(self.terms)

    def value(self) -> Gauss | None:
        """The constant this polynomial is, or ``None`` when it mentions an unknown."""
        if not self.terms:
            return Gauss()
        if len(self.terms) == 1 and self.terms[0][0] == ():
            return self.terms[0][1]
        return None

    def names(self) -> frozenset[str]:
        """The unknowns this polynomial mentions."""
        return frozenset(name for monomial, _ in self.terms for name, _power in monomial)

    def substitute(self, name: str, value: Gauss) -> Poly:
        """This polynomial with ``value`` for the unknown ``name``."""
        items = []
        for monomial, coefficient in self.terms:
            rest = tuple((n, p) for n, p in monomial if n != name)
            power = sum(p for n, p in monomial if n == name)
            spend(1 + power)
            for _ in range(power):
                coefficient = coefficient * value
            items.append((rest, coefficient))
        return Poly.of(items)

    def substitute_poly(self, name: str, replacement: Poly) -> Poly:
        """This polynomial with polynomial ``replacement`` for the unknown ``name``."""
        if name not in self.names():
            return self
        powers: dict[int, Poly] = {0: ONE}
        highest = max((dict(m).get(name, 0) for m, _ in self.terms), default=0)
        for p in range(1, highest + 1):
            powers[p] = powers[p - 1] * replacement
        pieces: list[Poly] = []
        for monomial, coefficient in self.terms:
            power = dict(monomial).get(name, 0)
            rest = tuple((n, p) for n, p in monomial if n != name)
            term = Poly.of([(rest, coefficient)])
            pieces.append(term if power == 0 else term * powers[power])
        return Poly.total(pieces)

    def substitute_many(self, replacements: Mapping[str, Poly]) -> Poly:
        """Substitute every ``name -> replacement`` in ``replacements`` simultaneously."""
        if not replacements or not (self.names() & replacements.keys()):
            return self
        power_cache: dict[tuple[str, int], Poly] = {}
        pieces: list[Poly] = []
        for monomial, coefficient in self.terms:
            kept: list[tuple[str, int]] = []
            factors: list[Poly] = []
            for n, p in monomial:
                rep = replacements.get(n)
                if rep is None:
                    kept.append((n, p))
                else:
                    cached = power_cache.get((n, p))
                    if cached is None:
                        cached = rep**p
                        power_cache[(n, p)] = cached
                    factors.append(cached)
            term = Poly.of([(tuple(kept), coefficient)])
            for factor in factors:
                term = term * factor
            pieces.append(term)
        return Poly.total(pieces)

    def diff(self, name: str, order: int = 1) -> Poly:
        """Exact formal partial derivative with respect to ``name``, ``order`` times."""
        if order < 0:
            raise ValueError(f"derivative order must be nonnegative, not {order}")
        current = self
        for _ in range(order):
            items: list[tuple[Monomial, Gauss]] = []
            for monomial, coefficient in current.terms:
                spend(1)
                power = dict(monomial).get(name, 0)
                if not power:
                    continue
                if power == 1:
                    rest = tuple((n, p) for n, p in monomial if n != name)
                else:
                    rest = tuple((n, p - 1 if n == name else p) for n, p in monomial)
                items.append((rest, coefficient * Gauss(Fraction(power))))
            current = Poly.of(items)
            if not current:
                break
        return current

    def real_part(self) -> Poly:
        """Real part assuming all unknowns are real."""
        return Poly(tuple((m, Gauss(c.re)) for m, c in self.terms if c.re))

    def imag_part(self) -> Poly:
        """Imaginary part assuming all unknowns are real."""
        return Poly(tuple((m, Gauss(c.im)) for m, c in self.terms if c.im))

    def to_expr(self, variables: Mapping[str, Any] | None = None) -> Any:
        """Convert back to a pymbolic/lanky expression (or exact numeric value)."""
        if not self.terms:
            return 0
        lookup = variables or {}
        summands: list[Any] = []
        for monomial, coeff in self.terms:
            if not coeff.im:
                c_val: Any = (
                    coeff.re.numerator if coeff.re.denominator == 1 else coeff.re
                )
            elif not coeff.re:
                c_val = (
                    complex(0, coeff.im.numerator)
                    if coeff.im.denominator == 1
                    else prim.Quotient(
                        prim.Product((complex(0, coeff.im.numerator),)), coeff.im.denominator
                    )
                )
            else:
                re_part: Any = (
                    coeff.re.numerator if coeff.re.denominator == 1 else coeff.re
                )
                im_part: Any = (
                    complex(0, coeff.im.numerator)
                    if coeff.im.denominator == 1
                    else prim.Quotient(complex(0, coeff.im.numerator), coeff.im.denominator)
                )
                c_val = re_part + im_part
            if not monomial:
                summands.append(c_val)
                continue
            factors: list[Any] = []
            if not (not coeff.im and coeff.re == 1):
                factors.append(c_val)
            for name, power in monomial:
                var = lookup[name] if name in lookup else prim.Variable(name)
                factors.append(var if power == 1 else var**power)
            term = factors[0]
            for factor in factors[1:]:
                term = term * factor
            summands.append(term)
        total = summands[0]
        for summand in summands[1:]:
            total = total + summand
        return total

    def reduce(self, basis: Iterable[Poly], *, order: tuple[str, ...] | None = None) -> Poly:
        """Full multivariate polynomial remainder modulo ``basis`` under grlex order."""
        generators = [g for g in basis if g and g.value() is None]
        if not self or not generators:
            return self
        if order is None:
            names = set(self.names())
            for g in generators:
                names |= g.names()
            order = tuple(sorted(names))
        leading = [_leading_term(g, order) for g in generators]
        return _reduce_with_leading(self, generators, leading, order)

    def __str__(self) -> str:
        """Python's notation, ``0`` for zero; see :func:`_term_text`."""
        if not self.terms:
            return "0"
        return joined([_term_text(c, m) for m, c in self.terms])


def _times(left: Monomial, right: Monomial) -> Monomial:
    powers: dict[str, int] = {}
    for name, power in (*left, *right):
        powers[name] = powers.get(name, 0) + power
    return tuple(sorted(powers.items()))


def _monomial_text(monomial: Monomial) -> str:
    return "*".join(name if power == 1 else f"{name}**{power}" for name, power in monomial)


def _term_text(coefficient: Gauss, monomial: Monomial) -> str:
    if not monomial:
        return str(coefficient)
    if coefficient == _ONE_GAUSS:
        return _monomial_text(monomial)
    if coefficient == -_ONE_GAUSS:
        return f"-{_monomial_text(monomial)}"
    return f"{coefficient}*{_monomial_text(monomial)}"


def joined(parts: list[str]) -> str:
    """Summands joined with ``+``, or ``-`` for one that starts with a minus sign."""
    out = parts[0]
    for part in parts[1:]:
        out += f" - {part[1:]}" if part.startswith("-") else f" + {part}"
    return out


ZERO = Poly()
ONE = Poly.constant(_ONE_GAUSS)


# {{{ multivariate ideal reduction (exact over Q(i)[X])


def _grlex_key(monomial: Monomial, index: Mapping[str, int], width: int) -> tuple[int, list[int]]:
    vec = [0] * width
    deg = 0
    for name, power in monomial:
        deg += power
        pos = index.get(name)
        if pos is not None:
            vec[pos] = power
    return deg, vec


def _leading_term(poly: Poly, order: tuple[str, ...]) -> tuple[Monomial, Gauss]:
    index = {name: i for i, name in enumerate(order)}
    width = len(order)
    best_m, best_c = poly.terms[0]
    best_k = _grlex_key(best_m, index, width)
    for m, c in poly.terms[1:]:
        k = _grlex_key(m, index, width)
        if k > best_k:
            best_m, best_c, best_k = m, c, k
    return best_m, best_c


def _monomial_div(dividend: Monomial, divisor: Monomial) -> Monomial | None:
    if not divisor:
        return dividend
    dd = dict(dividend)
    for name, power in divisor:
        have = dd.get(name, 0)
        if have < power:
            return None
        left = have - power
        if left:
            dd[name] = left
        else:
            dd.pop(name, None)
    return tuple(sorted(dd.items()))


def _monomial_lcm(a: Monomial, b: Monomial) -> Monomial:
    powers = dict(a)
    for name, power in b:
        if power > powers.get(name, 0):
            powers[name] = power
    return tuple(sorted(powers.items()))


def _monomial_coprime(a: Monomial, b: Monomial) -> bool:
    return not ({name for name, _ in a} & {name for name, _ in b})


def _monic(poly: Poly, order: tuple[str, ...]) -> Poly:
    if not poly:
        return poly
    _, lc = _leading_term(poly, order)
    if lc == _ONE_GAUSS:
        return poly
    return poly * Poly.constant(lc.inverse())


def _reduce_with_leading(
    poly: Poly,
    generators: list[Poly],
    leading: list[tuple[Monomial, Gauss]],
    order: tuple[str, ...],
) -> Poly:
    """Full grlex reduction of ``poly`` modulo ``generators``."""
    if not poly or not generators:
        return poly
    index = {name: i for i, name in enumerate(order)}
    width = len(order)
    current = poly
    remainder_terms: list[tuple[Monomial, Gauss]] = []
    while current:
        lm, lc = _leading_term(current, order)
        reduced = False
        for g, (glm, glc) in zip(generators, leading, strict=True):
            quot = _monomial_div(lm, glm)
            if quot is not None:
                factor = Poly.of([(quot, lc * glc.inverse())])
                current = current - factor * g
                reduced = True
                break
        if not reduced:
            remainder_terms.append((lm, lc))
            # Remove leading term without rescanning everything
            current = Poly(tuple((m, c) for m, c in current.terms if m != lm))
            spend(1)
            # Re-verify key consistency only when needed; loop terminates by well-ordering
            _ = index, width
    return Poly.of(remainder_terms)


def _linear_isolated(poly: Poly) -> tuple[str, Poly] | None:
    """If ``poly == c * v + R`` with ``v`` absent from ``R``, return ``(v, -R / c)``."""
    counts: dict[str, int] = {}
    max_power: dict[str, int] = {}
    linear_terms: dict[str, Gauss] = {}
    for monomial, coeff in poly.terms:
        if len(monomial) == 1 and monomial[0][1] == 1:
            linear_terms[monomial[0][0]] = coeff
        for name, power in monomial:
            counts[name] = counts.get(name, 0) + 1
            if power > max_power.get(name, 0):
                max_power[name] = power
    candidates = [
        name
        for name, coeff in linear_terms.items()
        if counts.get(name, 0) == 1 and max_power.get(name, 0) == 1 and coeff
    ]
    if not candidates:
        return None
    # Pick lexicographically largest name so lower names (e.g. x over y) stay canonical.
    chosen = max(candidates)
    coeff = linear_terms[chosen]
    rest = Poly(tuple((m, c) for m, c in poly.terms if m != ((chosen, 1),)))
    replacement = rest * Poly.constant((-coeff).inverse())
    return chosen, replacement


def ideal_basis(
    equations: Iterable[Poly],
    *,
    max_basis: int = 24,
) -> tuple[dict[str, Poly], tuple[Poly, ...], bool]:
    """Eliminate isolated linear variables and build a sound grlex reduction basis.

    Returns ``(substitutions, basis, inconsistent)``. Every substitution
    ``v -> R`` and every generator ``g in basis`` lies in the ideal generated by
    ``equations``, so any polynomial reducing to ``0`` is identically ``0``
    whenever all ``equations`` vanish. ``inconsistent`` is ``True`` if a nonzero
    constant lies in the ideal (vacuous hypotheses), in which case no constant
    generator is placed in ``basis``.
    """
    pending = [eq for eq in equations if eq]
    subs: dict[str, Poly] = {}
    inconsistent = False

    # Phase 1: isolated linear variable elimination
    changed = True
    while changed and pending:
        changed = False
        next_pending: list[Poly] = []
        for eq in pending:
            eq = eq.substitute_many(subs)
            if not eq:
                continue
            if eq.value() is not None:
                inconsistent = True
                continue
            found = _linear_isolated(eq)
            if found is not None:
                name, replacement = found
                # Back-substitute into all existing substitutions so subs are idempotent
                subs = {k: v.substitute_poly(name, replacement) for k, v in subs.items()}
                subs[name] = replacement
                changed = True
            else:
                next_pending.append(eq)
        pending = next_pending

    if not pending:
        return subs, (), inconsistent

    # Phase 2: bounded autoreduced Buchberger completion in grlex order
    names = sorted({n for eq in pending for n in eq.names()})
    order = tuple(names)
    basis: list[Poly] = []
    leading: list[tuple[Monomial, Gauss]] = []

    def add_generator(poly: Poly) -> bool:
        nonlocal inconsistent
        rem = _reduce_with_leading(poly, basis, leading, order)
        if not rem:
            return False
        if rem.value() is not None:
            inconsistent = True
            return False
        monic = _monic(rem, order)
        basis.append(monic)
        leading.append(_leading_term(monic, order))
        return True

    for eq in pending:
        if len(basis) >= max_basis:
            break
        add_generator(eq)

    # S-polynomial pairs (bounded to keep expansion fast and predictable)
    pairs = [(i, j) for i in range(len(basis)) for j in range(i + 1, len(basis))]
    cursor = 0
    while cursor < len(pairs) and len(basis) < max_basis:
        i, j = pairs[cursor]
        cursor += 1
        lm_i, lc_i = leading[i]
        lm_j, lc_j = leading[j]
        if _monomial_coprime(lm_i, lm_j):
            continue
        lcm = _monomial_lcm(lm_i, lm_j)
        qi = _monomial_div(lcm, lm_i)
        qj = _monomial_div(lcm, lm_j)
        assert qi is not None and qj is not None
        s_poly = (
            Poly.of([(qi, lc_i.inverse())]) * basis[i]
            - Poly.of([(qj, lc_j.inverse())]) * basis[j]
        )
        if s_poly and add_generator(s_poly):
            new_idx = len(basis) - 1
            for k in range(new_idx):
                pairs.append((k, new_idx))

    # Autoreduce the final basis for cleaner remainders
    reduced_basis: list[Poly] = []
    for idx, g in enumerate(basis):
        others = [h for j, h in enumerate(basis) if j != idx]
        others_lead = [leading[j] for j in range(len(basis)) if j != idx]
        r = _reduce_with_leading(g, others, others_lead, order)
        if r and r.value() is None:
            reduced_basis.append(_monic(r, order))

    return subs, tuple(reduced_basis), inconsistent


def reduce_modulo(
    poly: Poly,
    subs: Mapping[str, Poly],
    basis: Iterable[Poly],
) -> Poly:
    """Apply ``subs`` and reduce ``poly`` modulo ``basis``."""
    reduced = poly.substitute_many(subs)
    return reduced.reduce(basis)


# }}}


def scalar(value: Any, leaf: Callable[[Any], Poly | None] | None = None) -> Poly:
    """A Python number or a pymbolic expression as a :class:`Poly`.

    A pymbolic variable, a lanky ``Var`` among them, is an unknown. Sums,
    products, powers with a literal natural exponent, and quotients by a
    nonzero constant are what a polynomial is made of; anything else, a
    function call or a division by a parameter, is outside the fragment.
    ``leaf`` is asked first about every node and may answer for it.

    Raises:
        OutsideFragment: For anything that is not such a polynomial.
    """
    if leaf is not None:
        answer = leaf(value)
        if answer is not None:
            return answer
    if isinstance(value, Poly):
        return value
    if isinstance(value, bool):
        raise OutsideFragment(f"{value!r} is a truth value, not a coefficient")
    if isinstance(value, numbers.Integral):
        return Poly.constant(Gauss(Fraction(int(value))))
    if isinstance(value, numbers.Rational):
        return Poly.constant(Gauss(Fraction(int(value.numerator), int(value.denominator))))
    if isinstance(value, numbers.Real):
        return Poly.constant(Gauss(_exact(value)))
    if isinstance(value, numbers.Complex):
        return Poly.constant(Gauss(_exact(value.real), _exact(value.imag)))
    if isinstance(value, prim.Variable):
        return Poly.variable(value.name)
    if isinstance(value, prim.CommonSubexpression):
        return scalar(value.child, leaf)
    if isinstance(value, prim.Sum):
        return Poly.total([scalar(child, leaf) for child in value.children])
    if isinstance(value, prim.Product):
        total = ONE
        for child in value.children:
            total = total * scalar(child, leaf)
        return total
    if isinstance(value, prim.Quotient):
        denominator = scalar(value.denominator, leaf).value()
        if denominator is None or not denominator:
            raise OutsideFragment(
                f"{value} divides by {value.denominator}, which is not a nonzero constant"
            )
        return scalar(value.numerator, leaf) * Poly.constant(denominator.inverse())
    if isinstance(value, prim.Power):
        exponent = value.exponent
        if not isinstance(exponent, numbers.Integral) or isinstance(exponent, bool) or exponent < 0:
            raise OutsideFragment(f"{value} has an exponent that is not a literal natural")
        return scalar(value.base, leaf) ** int(exponent)
    raise OutsideFragment(f"{value!r} is not a polynomial in the parameters")


def _exact(value: Any) -> Fraction:
    number = float(value)
    if not math.isfinite(number):
        raise OutsideFragment(f"{number} is not a finite number")
    if number != value:
        raise OutsideFragment(f"{value} has more digits than a float holds")
    return Fraction(number)
