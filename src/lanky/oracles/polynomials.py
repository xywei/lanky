"""Decide an equation of polynomials by expanding both sides exactly.

Two polynomials are equal at every number exactly when their expanded forms are the same,
so this answer is as certain as the arithmetic, and it needs neither Lean nor SymPy.

What it takes: equations, and ``all`` and ``and`` over equations, whose sides are made of
numbers, ``+``, ``-``, ``*``, powers with an integer as exponent, division, entries of
families at fixed indices, sums over a fixed range, and ``real``, ``imag`` and ``conj``.
The variables are integers, real or complex numbers. Everything else is declined.

What it says is about exact numbers, as Lean's answer is, and never about a rounded
result. Assumptions are used for one thing only: to see that a divisor is not zero. If the
sides differ, the claim is false only with a point where Lanky's evaluator says so too.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine, unrefined
from lanky.ledger import Fact, Status
from lanky.polynomials import (
    Gauss,
    OutsideFragment,
    Poly,
    TooLong,
    at_most,
    ideal_basis,
    reduce_modulo,
    scalar,
    spend,
)
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.semantics import _walk as nodes
from lanky.terms import Elementary, Forall, Sum, conjuncts, evaluate, exact_reading, render

__all__ = ["STEPS", "PolynomialOracle"]

#: How many products of two terms one claim may take: a second or two.
STEPS = 200_000

#: How much of a difference a reason quotes.
_QUOTED = 160

_NUMBERS = ("Nat", "Int", "Real", "Complex")
_I = Poly.constant(Gauss(Fraction(0), Fraction(1)))
_HALF = Poly.constant(Gauss(Fraction(1, 2)))


class _Unsettled(OutsideFragment):
    """The claim is one this oracle reads, and it is not settled, for a reason worth saying."""


class PolynomialOracle:
    """Takes an equation of polynomials as decided when both sides expand to the same one."""

    name = "polynomials"

    def __init__(self, steps: int = STEPS) -> None:
        self.steps = steps

    def trust_class(self) -> str:
        """Every answer is right: the arithmetic is exact, and a refutation has a point."""
        return "decision-procedure"

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` claims equations and nothing else."""
        return isinstance(fact.term, prim.ExpressionNode) and _claims_equations(fact.term)

    def establish(self, fact: Fact, /) -> Fact | None:
        """``DECIDED``, ``REFUTED`` at a point, or why it is neither; ``None`` if unread."""
        term = fact.term
        split = any(isinstance(node, Elementary) for node in nodes(term))
        binders = term.binders if isinstance(term, Forall) else ()
        # an index of a fixed range is first an unknown like any other, then each of its values
        ways = (False, True) if any(_is_fin(domain) for _, domain in binders) else (True,)
        reason, too_long = "", False
        for walks in ways:
            reader = _Reader(split=split, walks=walks)
            too_long = False
            try:
                with at_most(self.steps):
                    count = 0
                    hyp_count = 0
                    for equation, here in _equations(term, reader):
                        count += 1
                        hyp_count = max(hyp_count, len(here.equations))
                        difference = here.difference(equation)
                        if not difference:
                            continue
                        if walks and not here.assumes:
                            return _refuted(fact, equation, here, difference)
                        raise _Unsettled(
                            f"the sides of {_quoted(render(equation))} differ by "
                            f"{_quoted(str(difference))}, and only an assumption could mend that"
                        )
                if count:
                    extra: dict[str, Any] = {"polynomial_equations": count}
                    if hyp_count:
                        extra["polynomial_hypotheses"] = hyp_count
                    return fact.with_status(Status.DECIDED, self.name, **extra)
                reason = "it claims no equation at any point"
            except _Unsettled as exc:
                reason = str(exc)
            except OutsideFragment:
                reason = ""
            except TooLong:
                too_long = True
                reason = f"not settled: expanding it takes more than {self.steps} steps"
            except RecursionError:
                reason = "it is nested too deeply"
        if not reason:
            return None
        marks = {"too_long": True} if too_long else {}
        return fact.with_status(fact.status, declined=f"{self.name}: {reason}", **marks)


def _quoted(text: str) -> str:
    return text if len(text) <= _QUOTED else text[: _QUOTED - 3] + "..."


def _is_fin(domain: Any) -> bool:
    return isinstance(unrefined(domain), FinType)


def _claims_equations(term: Any) -> bool:
    if isinstance(term, Forall):
        return _claims_equations(term.body)
    if isinstance(term, prim.LogicalAnd):
        return all(_claims_equations(child) for child in term.children)
    return isinstance(term, prim.Comparison) and term.operator == "=="


def _equations(term: Any, reader: _Reader) -> Iterator[tuple[Any, _Reader]]:
    """Each equation ``term`` claims, with what its variables are there."""
    if isinstance(term, Forall):
        for inner in reader.points(term.binders, term.guard):
            yield from _equations(term.body, inner)
    elif isinstance(term, prim.LogicalAnd):
        for child in term.children:
            yield from _equations(child, reader)
    else:
        yield term, reader


@dataclass(frozen=True)
class _Bound:
    """One variable: its sort, the name of its unknown, and its value where that is fixed."""

    sort: Any
    unknown: str
    value: int | None = None


@dataclass(frozen=True)
class _Reader:
    """Reads terms as polynomials, where some variables are bound and some things assumed."""

    #: Whether a complex unknown is two real ones, which ``real``, ``imag`` and ``conj`` need.
    split: bool
    #: Whether an index of a fixed range takes each of its values.
    walks: bool
    scope: dict[str, _Bound] = field(default_factory=dict)
    #: The names of unknowns taken so far: a variable that hides another gets one of its own.
    taken: frozenset[str] = frozenset()
    #: Whether the claim is made under an assumption, or for the points of a range not fixed.
    assumes: bool = False
    #: Polynomials that are not zero, and unknowns that are positive, or not negative.
    nonzero: tuple[Poly, ...] = ()
    #: Polynomials assumed equal to zero (from equational hypotheses).
    equations: tuple[Poly, ...] = ()
    positive: frozenset[str] = frozenset()
    natural: frozenset[str] = frozenset()
    #: What each unknown ``1/(q)`` is one over; an inner one comes before one built on it.
    inverses: dict[str, Poly] = field(default_factory=dict)
    #: Cached ``(subs, basis, inconsistent)`` for :attr:`equations`, keyed by count.
    _ideal_cache: dict[int, tuple[dict[str, Poly], tuple[Poly, ...], bool]] = field(
        default_factory=dict, repr=False, compare=False, hash=False
    )

    # {{{ variables, and the points of a quantifier or a sum

    def points(
        self, binders: Iterable[tuple[Any, Any]], guard: Any, fixed: bool = False
    ) -> Iterator[_Reader]:
        """What is known at each point of ``binders`` that ``guard`` lets through.

        ``fixed`` asks for the values of every variable, as a sum needs them.
        """
        if not binders:
            yield from self._given(conjuncts(guard), fixed)
            return
        (var, domain), *rest = binders
        props: list[Any] = []
        while isinstance(domain, Refined):
            props = [*itertools.chain.from_iterable(map(conjuncts, domain.props)), *props]
            domain = domain.base
        for bound in self._bind(var.name, domain, fixed):
            for here in bound._given(props, fixed):
                yield from here.points(rest, guard, fixed)

    def _bind(self, name: str, sort: Any, fixed: bool) -> Iterator[_Reader]:
        unknown = name
        while unknown in self.taken:
            unknown += "'"
        size = self._size(sort) if isinstance(sort, FinType) else None
        if size is not None and (fixed or self.walks):
            for value in range(size):
                spend(1)
                yield self._with(name, _Bound(sort, unknown, value))
            return
        if fixed:
            raise OutsideFragment(f"the sum over {name} in {sort} has no fixed range")
        here = self._with(name, _Bound(sort, unknown))
        if isinstance(sort, FinType):
            here = replace(here, assumes=True)
        if isinstance(sort, FinType) or (isinstance(sort, Sort) and sort.name == "Nat"):
            here = replace(here, natural=here.natural | {unknown})
        yield here

    def _with(self, name: str, bound: _Bound) -> _Reader:
        return replace(
            self, scope={**self.scope, name: bound}, taken=self.taken | {bound.unknown}
        )

    def _size(self, domain: FinType) -> int | None:
        """The number of points of a fixed range, and ``None`` for one that is not fixed."""
        size = self.read(domain.bound).value()
        if size is None:
            return None
        if size.im or size.re.denominator != 1:
            raise OutsideFragment(f"{domain} has a size that is no integer")
        return int(size.re)

    def _given(self, props: Iterable[Any], fixed: bool) -> Iterator[_Reader]:
        """This, with ``props`` assumed; nothing where one of them is false."""
        here = self
        for prop in props:
            try:
                if not here._truth(prop):
                    return
            except OutsideFragment:
                if fixed:
                    raise
                here = here._assuming(prop)
        yield here

    def _truth(self, prop: Any) -> bool:
        """The truth value of a condition on fixed numbers."""
        if isinstance(prop, bool):
            return prop
        if isinstance(prop, prim.LogicalAnd):
            return all(self._truth(child) for child in prop.children)
        if isinstance(prop, prim.LogicalOr):
            return any(self._truth(child) for child in prop.children)
        if isinstance(prop, prim.LogicalNot):
            return not self._truth(prop.child)
        if isinstance(prop, prim.Comparison):
            gap = (self.read(prop.left) - self.read(prop.right)).value()
            if gap is not None and prop.operator in ("==", "!="):
                return bool(gap) == (prop.operator == "!=")
            if gap is not None and not gap.im:
                return {
                    "<": gap.re < 0, "<=": gap.re <= 0, ">": gap.re > 0, ">=": gap.re >= 0
                }[prop.operator]
        raise OutsideFragment(f"{render(prop)} is no condition on fixed numbers")

    def _assuming(self, prop: Any) -> _Reader:
        """This, with what ``prop`` says of equational relations and nonzero quantities."""
        here = replace(self, assumes=True)
        if isinstance(prop, Forall) and _claims_equations(prop):
            return here._assuming_equations(prop)
        if not isinstance(prop, prim.Comparison):
            return here
        if prop.operator == "==":
            return here._add_equation(prop)
        try:
            gap = self.read(prop.left) - self.read(prop.right)
        except OutsideFragment:
            return here
        if prop.operator == "!=":
            return replace(here, nonzero=(*here.nonzero, gap))
        gap = -gap if prop.operator in ("<", "<=") else gap
        strict = prop.operator in ("<", ">")
        if strict:
            here = replace(here, nonzero=(*here.nonzero, gap))
        # ``gap >= 0`` reads ``varying >= least``
        constant = dict(gap.terms).get((), Gauss())
        varying, least = gap - Poly.constant(constant), -constant.re
        if constant.im or least < 0 or not varying:
            return here
        above = strict or least > 0
        if above:
            here = replace(here, nonzero=(*here.nonzero, varying))
        ((monomial, factor), *others) = varying.terms
        if not others and [power for _, power in monomial] == [1] and _is_positive(factor):
            name = monomial[0][0]
            here = replace(here, natural=here.natural | {name})
            if above:
                here = replace(here, positive=here.positive | {name})
        return here

    def _assuming_equations(self, prop: Forall) -> _Reader:
        """Collect equational hypotheses from a bounded universal ``all(... for i in Fin[k])``."""
        collected: list[Poly] = []
        try:
            for inner in self.points(prop.binders, prop.guard, fixed=True):
                for eq, at in _equations(prop.body, inner):
                    poly = at._raw_difference(eq)
                    collected.extend(at._split_equation(poly))
        except OutsideFragment:
            return self
        if not collected:
            return self
        return replace(self, equations=(*self.equations, *collected), _ideal_cache={})

    def _add_equation(self, prop: prim.Comparison) -> _Reader:
        """Record a single polynomial equation ``prop.left == prop.right`` as an assumption."""
        try:
            poly = self._raw_difference(prop)
        except OutsideFragment:
            return self
        parts = self._split_equation(poly)
        if not parts:
            return self
        return replace(self, equations=(*self.equations, *parts), _ideal_cache={})

    def _split_equation(self, poly: Poly) -> tuple[Poly, ...]:
        """Split a polynomial over real unknowns into real/imaginary equations when split."""
        if not poly:
            return ()
        if self.split and any(c.im for _, c in poly.terms):
            out = tuple(p for p in (poly.real_part(), poly.imag_part()) if p)
            return out
        return (poly,)

    def _ideal(self) -> tuple[dict[str, Poly], tuple[Poly, ...], bool]:
        """Cached linear substitutions and grlex reduction basis for :attr:`equations`."""
        key = len(self.equations)
        cached = self._ideal_cache.get(key)
        if cached is not None:
            return cached
        computed = ideal_basis(self.equations)
        self._ideal_cache[key] = computed
        return computed

    # }}}

    # {{{ terms

    def _raw_difference(self, equation: Any) -> Poly:
        """Expanded ``left - right`` with known nonzero denominators cleared."""
        found = self.read(equation.left) - self.read(equation.right)
        # no divisor is zero, so multiplying by one of them loses nothing
        for name, divisor in reversed(self.inverses.items()):
            powers = [dict(monomial).get(name, 0) for monomial, _ in found.terms]
            most = max(powers, default=0)
            if most:
                found = Poly.total(
                    Poly.of([(tuple(p for p in monomial if p[0] != name), coefficient)])
                    * divisor ** (most - power)
                    for (monomial, coefficient), power in zip(found.terms, powers, strict=True)
                )
        return found

    def difference(self, equation: Any) -> Poly:
        """Zero where the two sides of ``equation`` agree under the equational hypotheses."""
        found = self._raw_difference(equation)
        if found and self.equations:
            subs, basis, inconsistent = self._ideal()
            if not inconsistent:
                found = reduce_modulo(found, subs, basis)
        return found

    def read(self, expr: Any) -> Poly:
        """``expr`` as a polynomial, or :class:`OutsideFragment` saying what is none."""
        return scalar(expr, self._leaf)

    def _leaf(self, node: Any) -> Poly | None:
        if not isinstance(node, prim.ExpressionNode):
            return None
        spend(1)
        if isinstance(node, prim.Variable):
            bound = self._bound(node.name)
            if bound.value is not None:
                return scalar(bound.value)
            if isinstance(bound.sort, FinType):
                return Poly.variable(bound.unknown)
            return self._unknown(bound.unknown, bound.sort)
        spine = application_spine(node)
        if spine is not None:
            return self._entry(node, *spine)
        if isinstance(node, prim.FloorDiv | prim.Remainder):
            return self._rounded(node)
        if isinstance(node, prim.Quotient):
            return self.read(node.numerator) * self._inverse(node.denominator)
        if isinstance(node, prim.Power):
            exponent = self._integer(node.exponent)
            if exponent is None:
                raise OutsideFragment(f"the exponent of {render(node)} is not a fixed integer")
            if exponent < 0:
                return self._inverse(node.base) ** -exponent
            return self.read(node.base) ** exponent
        if isinstance(node, Sum):
            return Poly.total(
                [here.read(node.body) for here in self.points(node.binders, node.guard, True)]
            )
        if isinstance(node, Elementary) and node.function in ("real", "imag", "conj"):
            return self._part(node)
        if isinstance(node, prim.Sum | prim.Product | prim.CommonSubexpression):
            return None
        raise OutsideFragment(f"{_quoted(render(node))} is not a polynomial")

    def _bound(self, name: str) -> _Bound:
        if name not in self.scope:
            raise OutsideFragment(f"nothing says what {name} is")
        return self.scope[name]

    def _unknown(self, name: str, sort: Any) -> Poly:
        if not isinstance(sort, Sort) or sort.name not in _NUMBERS:
            raise OutsideFragment(f"{name} in {sort} is not a number")
        if self.split and sort.name == "Complex":
            return Poly.variable(f"real({name})") + _I * Poly.variable(f"imag({name})")
        return Poly.variable(name)

    def _integer(self, expr: Any) -> int | None:
        value = self.read(expr).value()
        if value is None or value.im or value.re.denominator != 1:
            return None
        return int(value.re)

    def _entry(self, node: Any, name: str, arguments: tuple[Any, ...]) -> Poly:
        """An entry of a family at fixed indices, which is an unknown of its own."""
        bound = self._bound(name)
        sort, indices = bound.sort, []
        for argument in arguments:
            index = self._integer(argument)
            if not isinstance(sort, FnType) or index is None:
                raise OutsideFragment(f"{render(node)} is not an entry at a fixed index")
            size = self._size(sort.domain) if isinstance(sort.domain, FinType) else None
            if size is None or not 0 <= index < size:
                raise OutsideFragment(f"{render(node)} is outside a range of fixed size")
            indices.append(index)
            sort = unrefined(sort.codomain)
        return self._unknown(f"{bound.unknown}[{', '.join(map(str, indices))}]", sort)

    def _rounded(self, node: Any) -> Poly:
        """``a // b`` or ``a % b`` of fixed integers, rounded down as Python does."""
        above, below = self._integer(node.numerator), self._integer(node.denominator)
        if above is None or not below:
            raise OutsideFragment(f"{render(node)} is not a division of fixed integers")
        return scalar(above // below if isinstance(node, prim.FloorDiv) else above % below)

    def _part(self, node: Any) -> Poly:
        value = self.read(node.argument)
        for name in value.names() & self.inverses.keys():
            if self.inverses[name] != self.inverses[name].conjugate():
                raise OutsideFragment(f"{render(node)} is a part of a quotient of complex numbers")
        other = value.conjugate()
        if node.function == "conj":
            return other
        if node.function == "real":
            return (value + other) * _HALF
        return (other - value) * _I * _HALF

    # }}}

    # {{{ divisors

    def _inverse(self, divisor: Any) -> Poly:
        """One over ``divisor``, which has no value unless ``divisor`` is known not to be zero."""
        value = self.read(divisor)
        fixed = value.value()
        if fixed:
            return Poly.constant(fixed.inverse())
        if not self._is_nonzero(divisor):
            raise _Unsettled(
                f"it divides by {_quoted(render(divisor))}, and nothing says that is not 0"
            )
        name = f"1/({value})"
        self.inverses.setdefault(name, value)
        return Poly.variable(name)

    def _is_nonzero(self, expr: Any) -> bool:
        if isinstance(expr, prim.Product):
            return all(self._is_nonzero(child) for child in expr.children)
        if isinstance(expr, prim.Power):
            return self._is_nonzero(expr.base)
        value = self.read(expr)
        if self._poly_is_nonzero(value):
            return True
        if self.equations:
            subs, basis, inconsistent = self._ideal()
            if not inconsistent:
                reduced = reduce_modulo(value, subs, basis)
                if reduced != value and self._poly_is_nonzero(reduced):
                    return True
        return False

    def _poly_is_nonzero(self, value: Poly) -> bool:
        if value.value() is not None:
            return bool(value)
        if len(value.terms) == 1:
            known = {name for one in self.nonzero if len(one.terms) == 1 for name in one.names()}
            return value.names() <= known | self.positive | self.inverses.keys()
        if any(value * _lead(one) == one * _lead(value) for one in self.nonzero if one):
            return True
        signed = self.natural | self.positive
        return (
            value.names() <= signed
            and all(_is_positive(factor) for _, factor in value.terms)
            and any({name for name, _ in monomial} <= self.positive for monomial, _ in value.terms)
        )

    # }}}


def _is_positive(factor: Gauss) -> bool:
    return not factor.im and factor.re > 0


def _lead(poly: Poly) -> Poly:
    return Poly.constant(poly.terms[0][1])


# {{{ a point where the sides differ


def _refuted(fact: Fact, equation: Any, reader: _Reader, difference: Poly) -> Fact:
    """``fact`` refuted at small integers where ``difference`` is not zero.

    A polynomial in one unknown has no more zeros than its degree, so one of the first few
    integers is a value for the first unknown at which the rest is not zero, and so on.
    """
    from lanky.testing import _describe

    values: dict[str, int] = {}
    for name in sorted(difference.names()):
        for value in itertools.count():
            left = difference.substitute(name, Gauss(Fraction(value)))
            if left:
                difference, values[name] = left, value
                break
    point = {name: _value(bound, values, reader) for name, bound in reader.scope.items()}
    with exact_reading():
        if evaluate(equation, dict(point)) is not False:
            raise OutsideFragment("the point where the sides differ could not be confirmed")
    return fact.with_status(
        Status.REFUTED,
        PolynomialOracle.name,
        counterexample={name: _describe(value) for name, value in point.items()},
        reason="the goal is false at this assignment",
    )


def _value(bound: _Bound, values: dict[str, int], reader: _Reader) -> Any:
    """What a variable is at the point ``values`` gives its unknowns, ``0`` where it is free."""
    from lanky.testing import Table

    if bound.value is not None:
        return bound.value

    def at(name: str, sort: Any) -> Any:
        if isinstance(sort, FnType):
            size = reader._size(sort.domain) if isinstance(sort.domain, FinType) else None
            if size is None:
                raise OutsideFragment(f"{name} has no fixed size")
            spend(size)
            prefix = f"{name[:-1]}, " if name.endswith("]") else f"{name}["
            entries = [at(f"{prefix}{index}]", sort.codomain) for index in range(size)]
            return Table(entries, name, sort.codomain)
        if not isinstance(sort, Sort) or sort.name not in _NUMBERS:
            raise OutsideFragment(f"no value is known for {name} in {sort}")
        if reader.split and sort.name == "Complex":
            real, imag = values.get(f"real({name})", 0), values.get(f"imag({name})", 0)
            return complex(real, imag) if imag else real
        return values.get(name, 0)

    return at(bound.unknown, bound.sort)


# }}}
