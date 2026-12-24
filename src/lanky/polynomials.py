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
from collections.abc import Callable, Iterable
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
    "joined",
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
