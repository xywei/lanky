"""The prelude: the sorts and index types an annotation may mention."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from numbers import Integral
from typing import Any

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
    """Anything an annotation may use as the type of a variable."""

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
        """Yield the one generic point of the sort, inside binder tracing."""
        from lanky.terms import sort_points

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
    """Finite index domain ``Fin[n]`` representing integers ``0 <= i < n``.

    When to use / Gotchas:
        * **Concrete bound** (e.g. ``Fin[4]``): ``is_concrete`` is ``True``;
          iterable like ``range(4)`` and supports ``len()`` and ``reversed()``.
        * **Symbolic bound** (e.g. ``Fin[n]`` where ``n: Nat``): ``is_concrete``
          is ``False``; yields one fresh bound variable inside ``all(...)``,
          ``any(...)``, or ``lanky.sum(...)``. Calling ``len()``, ``reversed()``,
          or bare ``list(Fin[n])`` outside a trace raises ``TypeError``.
        * Emits explicit ``0 <= i < n`` domain guards into :class:`Obligation`
          and Lean theorem headers (never silently dropped).

    Example:
        >>> from lanky.prelude import Fin
        >>> list(Fin[4]), len(Fin[4])
        ([0, 1, 2, 3], 4)

    Trust / Evidence:
        Type/domain annotation only; claims over ``Fin[n]`` are labeled
        ``lean-proved`` when Lean discharges them or ``numerically-tested``
        under property testing.
    """

    bound: Any

    def __str__(self) -> str:
        """Print as ``Fin(n)`` in rendered statements (annotations write ``Fin[n]``)."""
        if isinstance(self.bound, Integral) and not isinstance(self.bound, bool):
            return f"Fin({self.bound})"
        from lanky.terms import render

        return f"Fin({render(self.bound)})"

    def __repr__(self) -> str:
        """Print as ``Fin(n)``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare bounds structurally; ``==`` on a bound would build a term."""
        if not isinstance(other, FinType):
            return False
        if (
            isinstance(self.bound, Integral)
            and not isinstance(self.bound, bool)
            and isinstance(other.bound, Integral)
            and not isinstance(other.bound, bool)
        ):
            return self.bound == other.bound
        from lanky.terms import structurally_equal

        return structurally_equal(self.bound, other.bound)

    def __hash__(self) -> int:
        """Hash the bound."""
        return hash(("FinType", self.bound))

    @property
    def is_concrete(self) -> bool:
        """Whether the bound is an integer, so the domain can be walked."""
        return isinstance(self.bound, Integral)

    def __iter__(self) -> Any:
        """Walk the points, or yield the one generic point of a symbolic domain."""
        if self.is_concrete:
            terms = sys.modules.get("lanky.terms")
            if terms is not None and terms.literal_binders():
                return _GenericPoint(self)
            return iter(range(self.bound))
        from lanky.terms import Term, rerunning

        if rerunning() and not isinstance(self.bound, Term):
            return iter(range(int(self.bound)))
        return _GenericPoint(self)

    def __reversed__(self) -> Any:
        """Walk the points of a concrete domain from the last to the first."""
        if not self.is_concrete:
            raise TypeError(f"{self} has no last point to start from: its bound is symbolic")
        return reversed(range(self.bound))

    def __len__(self) -> int:
        """The number of points, when the bound is concrete."""
        if not self.is_concrete:
            raise TypeError(f"{self} has no length: its bound is symbolic")
        return self.bound

    def points(self, evaluate_expr: Any) -> range:
        """The concrete points, given a way to evaluate the bound."""
        return range(int(evaluate_expr(self.bound)))

    def __add__(self, other: Any) -> SumType:
        """``Fin[n] + Fin[m]``: the sum of two index types; see :class:`SumType`."""
        if not isinstance(other, FinType | SumType):
            return NotImplemented
        return SumType.of(self, other)


class _GenericPoint:
    """The iterator of a symbolic index type: one fresh bound variable, lazily."""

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
        from lanky.terms import current_trace

        trace = current_trace()
        if trace is None:
            raise TypeError(
                f"cannot iterate {self.domain} here: its bound is symbolic, so "
                "there is nothing to walk. Write it inside all(...), any(...) or "
                "lanky.sum(...), or give it a concrete bound"
            )
        return trace.bind(self.domain)


class _FinFamily:
    """Subscriptable factory ``Fin[n]`` producing a :class:`FinType` for ``0 <= i < n``.

    When to use / Gotchas:
        Pass an ``int`` (``Fin[4]``) for a walkable concrete domain or a
        symbolic ``Nat`` parameter (``Fin[n]``) inside ``@claim`` annotations,
        ``all(...)``, ``any(...)``, or ``lanky.sum(...)``. Symbolic ``Fin[n]``
        has no ``len()`` or concrete iteration outside binder tracing.

    Example:
        >>> from lanky.prelude import Fin
        >>> Fin[3].is_concrete, list(Fin[3])
        (True, [0, 1, 2])

    Trust / Evidence:
        Domain constructor only (no runtime simplification); domain guards
        ``0 <= i < n`` flow intact into ``lean-proved`` or ``numerically-tested``
        checks.
    """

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
    """``A + B``: the sum of index types, their disjoint union."""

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
        if not isinstance(other, SumType):
            return False
        from lanky.terms import structurally_equal

        return structurally_equal(self.pieces, other.pieces)

    def __hash__(self) -> int:
        """Hash the pieces."""
        return hash(("SumType", self.pieces))


@dataclass(frozen=True, eq=False)
class FnType(LankyType):
    """``Fn[A, B]``: a family of ``B`` indexed by ``A``."""

    domain: Any
    codomain: Any

    @property
    def indices(self) -> tuple[Any, ...]:
        """The domain of each index in turn: ``(A, B)`` for ``Fn[A, B, C]``."""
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
        """Print as ``Fn[A, B]``, and a family of families as ``Fn[A, B, C]``."""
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
        """Build the family type from its index types and what it holds."""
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
    """``T & prop``: the inhabitants of ``T`` that satisfy every proposition."""

    base: Any
    props: tuple[Any, ...]

    def __and__(self, prop: Any) -> Refined:
        """Add another proposition to the refinement."""
        return Refined(self.base, (*self.props, prop))

    def __str__(self) -> str:
        """Print as ``T & (p) & (q)``."""
        from lanky.terms import render

        return " & ".join([str(self.base), *(f"({render(p)})" for p in self.props)])

    def __repr__(self) -> str:
        """Print as ``T & (p) & (q)``."""
        return str(self)

    def __eq__(self, other: Any) -> bool:
        """Compare base and propositions structurally."""
        if not (isinstance(other, Refined) and self.base == other.base):
            return False
        from lanky.terms import structurally_equal

        return structurally_equal(self.props, other.props)

    def __hash__(self) -> int:
        """Hash the base only; the propositions are terms."""
        return hash(("Refined", self.base, len(self.props)))

    def holds(self, context: dict[str, Any], sampler: Any = None) -> bool:
        """Whether every refining proposition holds at these values."""
        from lanky.terms import Polarity, conjoin, evaluate, truth_value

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
