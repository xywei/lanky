"""The prelude: the sorts and index types an annotation may mention.

The design idea. An annotation is an expression, so the things it names must be
ordinary Python objects: ``Nat`` is a value, ``Fin[n]`` is a subscript on a
value, ``Fn[Fin[n], Nat]`` is a subscript with a tuple, and ``T & prop`` is
``__and__`` on a value. Nothing here is a typing construct and nothing is
inspected by a static checker; a hint is data that lanky reads at run time.

Two ideas earn their keep.

*Exactness.* Every scalar sort carries an exactness class, ``exact`` for the
discrete sorts and by default ``approx`` for ``Real`` and ``Complex``, with
``reassoc`` selectable. A claim that two runs agree means nothing without it, and a
reduction that a schedule reassociates has to say so.

*Index types.* ``Fin[n]`` is the domain ``{0, ..., n-1}``. When ``n`` is a
concrete integer it iterates as ``range(n)``, so the file runs under plain
``python``. When ``n`` is symbolic it yields exactly one generic point, a fresh
bound variable, which is how a generator expression becomes a quantifier or a
reduction over a domain rather than a loop over values. ``Fin[n] + Fin[m]`` is
their sum, the disjoint union of the two, which lanky carries and a plugin
gives a meaning (:class:`SumType`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

import pymbolic.primitives as prim

from lanky.terms import (
    Polarity,
    conjoin,
    current_trace,
    evaluate,
    literal_binders,
    render,
    rerunning,
    sort_points,
    structurally_equal,
    truth_value,
)

__all__ = [
    "Bool",
    "Complex",
    "Fin",
    "FinType",
    "Fn",
    "FnType",
    "Int",
    "LankyType",
    "Nat",
    "Prop",
    "Real",
    "Refined",
    "Sort",
    "SumType",
    "exactness_of",
]

#: The exactness classes, from strongest to weakest.
EXACTNESS_CLASSES = ("exact", "reassoc", "approx")

#: The sorts whose default exactness class is ``approx``: floating point is how
#: they are computed.
_APPROXIMATE = ("Real", "Complex")


class LankyType:
    """Anything an annotation may use as the type of a variable.

    The one operation every type has is refinement: ``T & prop`` is the subtype
    of ``T`` whose inhabitants satisfy ``prop``. It is written with ``&`` because
    that is the only spare binary operator that reads like conjunction.
    """

    def __and__(self, prop: Any) -> Refined:
        """Refine this type by a proposition."""
        return Refined(self, (prop,))


@dataclass(frozen=True)
class Sort(LankyType):
    """A scalar sort, such as ``Nat`` or ``Real``, with its exactness class."""

    name: str
    exactness: str = "exact"

    def __str__(self) -> str:
        """Print the sort, naming the exactness class when it is not the default."""
        default = "approx" if self.name in _APPROXIMATE else "exact"
        return self.name if self.exactness == default else f"{self.name}[{self.exactness}]"

    def __iter__(self) -> Any:
        """Yield the one generic point of the sort, inside binder tracing.

        A sort has no extent, so this only makes sense symbolically: it is what
        lets a statement quantify over all naturals. A property test samples
        such a binder rather than enumerating it. While an annotation is rerun
        at concrete values (:func:`lanky.terms.concrete_sorts`), the sort
        iterates the finite sample of it that the rerun was given.
        """
        points = sort_points(self)
        if points is not None:
            return iter(points)
        return _GenericPoint(self)

    def with_exactness(self, exactness: str) -> Sort:
        """This sort at another exactness class."""
        if exactness not in EXACTNESS_CLASSES:
            raise ValueError(f"unknown exactness class {exactness!r}")
        return replace(self, exactness=exactness)

    @property
    def exact(self) -> Sort:
        """This sort with exact arithmetic demanded (no reassociation, no atomics)."""
        return self.with_exactness("exact")

    @property
    def reassoc(self) -> Sort:
        """This sort allowing reassociation, which is what a reduction tree needs."""
        return self.with_exactness("reassoc")

    @property
    def approx(self) -> Sort:
        """This sort allowing any approximation within the target's contract."""
        return self.with_exactness("approx")


#: The natural numbers.
Nat = Sort("Nat", "exact")
#: The integers.
Int = Sort("Int", "exact")
#: The booleans.
Bool = Sort("Bool", "exact")
#: The reals. Approximate by default: floating point is the implementation.
Real = Sort("Real", "approx")
#: The complex numbers, approximate by default for the same reason.
Complex = Sort("Complex", "approx")
#: The sort of propositions, the marker for "this annotation is a statement".
Prop = Sort("Prop", "exact")


@dataclass(frozen=True, eq=False)
class FinType(LankyType):
    """``Fin[n]``: the index type with points ``0 <= i < n``.

    Iteration is the whole point. With a concrete bound it is ``range(n)``, so
    the same source runs natively; with a symbolic bound it yields one fresh
    variable and records the binder, so the enclosing generator expression
    becomes a quantifier, a reduction, or (in loopty) a loop nest.
    """

    bound: Any

    def __str__(self) -> str:
        """Print as ``Fin(n)`` in rendered statements (annotations write ``Fin[n]``)."""
        return f"Fin({render(self.bound)})"

    def __repr__(self) -> str:
        """Print as ``Fin(n)``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare bounds structurally; ``==`` on a bound would build a term."""
        return isinstance(other, FinType) and structurally_equal(self.bound, other.bound)

    def __hash__(self) -> int:
        """Hash the bound."""
        return hash(("FinType", self.bound))

    @property
    def is_concrete(self) -> bool:
        """Whether the bound is an integer, so the domain can be walked."""
        return isinstance(self.bound, Integral)

    def __iter__(self) -> Any:
        """Walk the points, or yield the one generic point of a symbolic domain.

        While an annotation is rerun at concrete values
        (:func:`lanky.terms.concrete_sorts`), a bound that is a number but not
        an integral value, such as a ``Fraction``, is walked as
        :meth:`points` walks it, to its integer part, which is how the
        evaluator reads the same domain. While an annotation that mixes a
        literal domain with a symbolic one is read
        (:func:`lanky.terms.literal_binders`), a literal domain binds a
        generic point too.
        """
        if self.is_concrete:
            if literal_binders():
                return _GenericPoint(self)
            return iter(range(self.bound))
        if rerunning() and not isinstance(self.bound, prim.ExpressionNode):
            return iter(range(int(self.bound)))
        return _GenericPoint(self)

    def __len__(self) -> int:
        """The number of points, when the bound is concrete."""
        if not self.is_concrete:
            raise TypeError(f"{self} has no length: its bound is symbolic")
        return self.bound

    def points(self, evaluate_expr: Any) -> range:
        """The concrete points, given a way to evaluate the bound.

        This is the hook the evaluator uses to enumerate a quantifier.
        """
        return range(int(evaluate_expr(self.bound)))

    def __add__(self, other: Any) -> SumType:
        """``Fin[n] + Fin[m]``: the sum of two index types; see :class:`SumType`."""
        if not isinstance(other, FinType | SumType):
            return NotImplemented
        return SumType.of(self, other)


class _GenericPoint:
    """The iterator of a symbolic index type: one fresh bound variable, lazily.

    Laziness is what makes the surface syntax work. Python evaluates the
    outermost iterable of a generator expression, and calls ``iter`` on it, when
    the generator object is built, which is before ``all`` or ``lanky.sum`` has
    had a chance to start tracing binders. Binding on the first ``next`` instead
    puts the binder inside the trace, where it belongs, and keeps the binders in
    outer-to-inner order.
    """

    def __init__(self, domain: Any) -> None:
        self.domain = domain
        self.done = False

    def __iter__(self) -> _GenericPoint:
        """Iterators are their own iterable."""
        return self

    def __next__(self) -> Any:
        """Yield the one generic point, once."""
        if self.done:
            raise StopIteration
        self.done = True
        trace = current_trace()
        if trace is None:
            raise TypeError(
                f"cannot iterate {self.domain} here: its bound is symbolic, so "
                "there is nothing to walk. Write it inside all(...), any(...) or "
                "lanky.sum(...), or give it a concrete bound"
            )
        return trace.bind(self.domain)


class _FinFamily:
    """The ``Fin`` name itself: ``Fin[n]`` builds a :class:`FinType`."""

    def __getitem__(self, bound: Any) -> FinType:
        """Build the index type with this bound."""
        return FinType(bound)

    def __repr__(self) -> str:
        """Print as ``Fin``."""
        return "Fin"


#: ``Fin[n]`` is the index type of ``n`` points.
Fin = _FinFamily()


@dataclass(frozen=True, eq=False)
class SumType(LankyType):
    """``A + B``: the sum of index types, their disjoint union.

    A point of ``Fin[n] + Fin[m]`` is a point of one of the pieces together
    with which piece it is: ``(0, i)`` with ``i`` in ``Fin[n]``, or ``(1, j)``
    with ``j`` in ``Fin[m]``. The pieces keep their order, because the position
    of a piece is part of every point of it. ``Fin`` is a semiring
    homomorphism, so ``Fin[n] + Fin[m]`` has as many points as ``Fin[n + m]``,
    but it is not that type: it remembers where one piece ends and the next
    begins, which is what a plugin that stores the pieces apart needs.

    Chaining is flat, as it is for :class:`Refined`: ``A + B + C`` has three
    pieces, whichever way it was bracketed. A piece may be any index type,
    including one a plugin defines (loopty's polyhedral domains); such a type
    builds the sum from its own ``__add__`` and ``__radd__`` with :meth:`of`.

    lanky itself only carries a sum. It is not a binder domain yet, so a
    quantifier cannot range over one, and a plugin gives it its meaning.
    """

    pieces: tuple[Any, ...]

    @classmethod
    def of(cls, *pieces: Any) -> SumType:
        """The sum of ``pieces``, with every sum among them flattened into it."""
        flat: list[Any] = []
        for piece in pieces:
            if isinstance(piece, SumType):
                flat.extend(piece.pieces)
            else:
                flat.append(piece)
        return cls(tuple(flat))

    def __add__(self, other: Any) -> SumType:
        """Add another piece, or the pieces of another sum, at the end."""
        if not isinstance(other, FinType | SumType):
            return NotImplemented
        return SumType.of(self, other)

    def __iter__(self) -> Any:
        """Refuse: a sum is not a binder domain yet."""
        raise TypeError(
            f"cannot iterate {self}: a sum of index types is not a binder domain "
            "yet; iterate one of its pieces"
        )

    def __str__(self) -> str:
        """Print as ``Fin(n) + Fin(m)``."""
        return " + ".join(str(piece) for piece in self.pieces)

    def __repr__(self) -> str:
        """Print as ``Fin(n) + Fin(m)``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare the pieces in order, structurally."""
        return isinstance(other, SumType) and structurally_equal(self.pieces, other.pieces)

    def __hash__(self) -> int:
        """Hash the pieces."""
        return hash(("SumType", self.pieces))


@dataclass(frozen=True, eq=False)
class FnType(LankyType):
    """``Fn[A, B]``: a family of ``B`` indexed by ``A``.

    A function used as a family is how a theorem talks about the data a kernel
    writes, without owning the array: ``off: Fn[Fin[n + 1], Nat]`` is applied as
    ``off(r)``, and a property test supplies a table.

    A family with several indices is a family of families, ``Fn[A, Fn[B, C]]``,
    which is written ``Fn[A, B, C]``: a matrix is ``Fn[Fin[n], Fin[m], Real]``.
    It is applied one index at a time, ``F(i)(j)``, or at all of them at once,
    as an engineer writes a matrix entry, ``F[i, j]`` or ``F(i, j)``; the three
    are one application to every reading, and Lean's is ``F i j``.
    """

    domain: Any
    codomain: Any

    @property
    def indices(self) -> tuple[Any, ...]:
        """The domain of each index in turn: ``(A, B)`` for ``Fn[A, B, C]``.

        A row that is refined, ``Fn[A, Fn[B, C] & p]``, is a family all the
        same, and its index counts: ``(A, B)``.
        """
        return self._chain(through_refinements=True)[0]

    @property
    def entries(self) -> Any:
        """What the family holds once every index is given: ``C`` for ``Fn[A, B, C]``."""
        return self._chain(through_refinements=True)[1]

    def _chain(self, *, through_refinements: bool) -> tuple[tuple[Any, ...], Any]:
        """The index domains in turn, and what the family holds once they are given."""
        found = [self.domain]
        codomain = self.codomain
        while True:
            inner = codomain
            while through_refinements and isinstance(inner, Refined):
                inner = inner.base
            if not isinstance(inner, FnType):
                return tuple(found), codomain
            found.append(inner.domain)
            codomain = inner.codomain

    def __str__(self) -> str:
        """Print as ``Fn[A, B]``, and a family of families as ``Fn[A, B, C]``.

        A refined row keeps its brackets, ``Fn[A, Fn[B, C] & (p)]``, so that
        the refinement is shown on what it refines.
        """
        indices, entries = self._chain(through_refinements=False)
        return f"Fn[{', '.join(str(index) for index in (*indices, entries))}]"

    def __repr__(self) -> str:
        """Print as ``Fn[A, B]``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare domain and codomain."""
        return (
            isinstance(other, FnType)
            and self.domain == other.domain
            and self.codomain == other.codomain
        )

    def __hash__(self) -> int:
        """Hash domain and codomain."""
        return hash(("FnType", self.domain, self.codomain))


class _FnFamily:
    """The ``Fn`` name itself: ``Fn[A, B]`` builds a :class:`FnType`."""

    def __getitem__(self, args: Any) -> FnType:
        """Build the family type from its index types and what it holds.

        ``Fn[A, B]`` is a family of ``B`` indexed by ``A``, and ``Fn[A, B, C]``
        one with two indices, the family of families ``Fn[A, Fn[B, C]]``; any
        number of indices is curried the same way.
        """
        if not isinstance(args, tuple) or len(args) < 2:
            raise TypeError(
                "Fn takes at least two arguments, its index types and then what it holds: "
                "Fn[domain, codomain], or Fn[A, B, C] for a family with two indices"
            )
        family = FnType(args[-2], args[-1])
        for domain in reversed(args[:-2]):
            family = FnType(domain, family)
        return family

    def __repr__(self) -> str:
        """Print as ``Fn``."""
        return "Fn"


#: ``Fn[A, B]`` is the type of families of ``B`` indexed by ``A``.
Fn = _FnFamily()


@dataclass(frozen=True, eq=False)
class Refined(LankyType):
    """``T & prop``: the inhabitants of ``T`` that satisfy every proposition.

    Chaining is flat: ``T & p & q`` carries both propositions, so a checker sees
    a conjunction and not a nest.

    The propositions talk about the variable being refined, which the type does
    not know: ``k: Nat & (k > 0)`` names it as a parameter, and a quantifier's
    binder names it as ``(k, Fin[n] & (k > 0))``. As a binder domain its points
    are the points of ``T`` at which every proposition holds, with the binder
    bound to each; :class:`lanky.terms.LankyEvaluationMapper` walks or samples
    ``T`` and keeps those, and the domain is enumerated exactly when ``T`` is.
    The generator syntax cannot write such a binder (a ``Refined`` is not
    iterable, and the refinement would be read before its binder exists), so it
    comes from a plugin that builds its terms directly.
    """

    base: Any
    props: tuple[Any, ...]

    def __and__(self, prop: Any) -> Refined:
        """Add another proposition to the refinement."""
        return Refined(self.base, (*self.props, prop))

    def __str__(self) -> str:
        """Print as ``T & (p) & (q)``."""
        return " & ".join([str(self.base), *(f"({render(p)})" for p in self.props)])

    def __repr__(self) -> str:
        """Print as ``T & (p) & (q)``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare base and propositions structurally."""
        return (
            isinstance(other, Refined)
            and self.base == other.base
            and structurally_equal(self.props, other.props)
        )

    def __hash__(self) -> int:
        """Hash the base only; the propositions are terms."""
        return hash(("Refined", self.base, len(self.props)))

    def holds(self, context: dict[str, Any], sampler: Any = None) -> bool:
        """Whether every refining proposition holds at these values.

        A refining proposition is a proposition like any other, so what it
        evaluates to has to be a truth value (:func:`lanky.terms.truth_value`):
        ``Nat & (k + 1)`` refines by nothing, and truthiness used to read it as
        ``k != -1``.

        A refinement restricts what it refines, so it is read as the
        hypothesis it is, standing ``NEGATIVE`` (:class:`lanky.terms.Polarity`),
        and a quantifier over a sampled domain in it is answered from
        ``sampler``'s draws: a draw that breaks a universal makes the
        refinement false, and a universal that held at every draw is
        :class:`~lanky.terms.Undecided`, since that is not a certain ``True``.
        Without a sampler such a quantifier cannot be answered at all, and
        :exc:`ValueError` says so. The propositions are one conjunction, read
        three-valued (:func:`lanky.terms.conjoin`).

        Raises:
            Undecided: If no proposition is false and one has no answer from
                the draws.
            ValueError: If a proposition quantifies over a domain that is not
                enumerated and no sampler was given.
        """
        return conjoin(
            lambda p=p: truth_value(evaluate(p, context, sampler, Polarity.NEGATIVE), p)
            for p in self.props
        )


def exactness_of(obj: Any) -> str:
    """The exactness class of a type, defaulting to ``exact`` for index types."""
    if isinstance(obj, Sort):
        return obj.exactness
    if isinstance(obj, Refined):
        return exactness_of(obj.base)
    if isinstance(obj, FnType):
        return exactness_of(obj.codomain)
    return "exact"
