"""Sort sampling, finite family tables, membership checks, and sampling order."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from lanky.intervals import ComplexValue, Interval
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    _POINT_COUNTER,
    Undecided,
    UndefinedValue,
    Var,
    counted_points,
    evaluate,
    free_variables,
    is_totalized,
)

#: Largest natural number drawn. Small on purpose: quantifiers are enumerated.
MAX_NAT = 5

#: Target combinations for size-dependent nested binders at an ordinary draw.
SIZE_COMBINATIONS = 256

#: How many values a quantifier over an unbounded sort draws.
SORT_SAMPLE_POINTS = 4

#: The sorts of :mod:`lanky.prelude` the tester draws values of.
SAMPLED_SORTS = ("Nat", "Int", "Bool", "Prop", "Real", "Complex")

#: How many draws per requested sample before giving up on the hypotheses.
REJECTION_FACTOR = 20

#: The fewest distinct assignments the valid draws of a pass may take before the
#: pass is called thin, unless the draws that reached the statement took fewer
#: (see :func:`thin_pass_reason`).
DISTINCT_FLOOR = 3

#: How many of a thin pass's distinct valid assignments its reason names.
_NAMED_ASSIGNMENTS = 3

#: What evaluation raises where the sampled reading has no answer and Lean's
#: total one does: a division by zero, and an elementary function outside its
#: Python domain. A draw that raises one decides nothing.
_GAPS = (ZeroDivisionError, UndefinedValue)


class OpenStatement(TypeError):
    """A statement mentions a name nothing in it binds, so no draw gives it a value (#67)."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)
        listing = (
            self.names[0]
            if len(self.names) == 1
            else f"{', '.join(self.names[:-1])} and {self.names[-1]}"
        )
        them = "it" if len(self.names) == 1 else "them"
        super().__init__(
            f"the statement mentions {listing}, which no parameter or binder of it "
            f"binds, so no draw gives {them} a value and the statement cannot be "
            "tested; a name misspelt, not imported, or meant as a parameter is the "
            "usual cause"
        )


class SkipSample(Exception):
    """This draw cannot be completed (an empty domain, say); take another."""


class Unsampleable(SkipSample):
    """No draw of this sort can be completed here, because the tester has no sampler for it."""


class Unevaluable(SkipSample):
    """A refinement has no answer at this draw, as ``Nat & (10 // n > 1)`` at ``n = 0``."""


def apply_at(first: Any, indices: tuple[Any, ...], name: str = "a family") -> Any:
    """A family applied at ``indices`` in turn, ``first`` being its application at one index."""
    if not indices:
        raise TypeError(f"{name} is applied at no index: write {name}[i], or {name}[i, j]")
    value = first(indices[0])
    for given, index in enumerate(indices[1:], start=1):
        if isinstance(value, str) or not callable(getattr(value, "__getitem__", None)):
            raise TypeError(
                f"{name} is applied at {len(indices)} indices and has {given}: "
                f"at {given} {'index' if given == 1 else 'indices'} it holds "
                f"{_shown(value)}, which is not a family"
            )
        value = value[index]
    return value


def _shown(value: Any) -> str:
    """A value as a message shows it: ``4/3`` for ``Fraction(4, 3)``, a table as its values."""
    described = _describe(value)
    if isinstance(described, Fraction):
        return str(described)
    return repr(described)


def totalized_value(codomain: Any) -> Any:
    """What a family over ``codomain`` is outside its domain inside
    :func:`lanky.terms.totalized`.
    """
    while isinstance(codomain, Refined):
        codomain = codomain.base
    if isinstance(codomain, FnType):
        return _TotalizedFamily(codomain.codomain)
    if isinstance(codomain, Sort) and codomain.name in ("Bool", "Prop"):
        return False
    return 0


class _TotalizedFamily:
    """A family that is :func:`totalized_value` of its codomain at every point."""

    def __init__(self, codomain: Any) -> None:
        self.codomain = codomain

    def _at(self, index: Any) -> Any:
        """:func:`totalized_value` of the codomain, wherever it is applied."""
        return totalized_value(self.codomain)

    def __call__(self, *indices: Any) -> Any:
        """:func:`totalized_value` of the codomain, at one index or several."""
        return apply_at(self._at, indices)

    def __getitem__(self, index: Any) -> Any:
        """The same as a call: ``f[i, j]`` is ``f(i, j)``."""
        return apply_at(self._at, index if isinstance(index, tuple) else (index,))

    def __repr__(self) -> str:
        """Print as what it is everywhere."""
        return f"TotalizedFamily({totalized_value(self.codomain)!r})"


class Table:
    """A finite family: what a property test supplies for an ``Fn[A, B]``."""

    def __init__(self, values: Any, name: str = "a family", codomain: Any = None) -> None:
        self.values = list(values)
        self.name = name
        #: What the family's values are, if known: it says what the family is
        #: outside its domain inside :func:`lanky.terms.totalized`.
        self.codomain = codomain

    def _position(self, index: Any) -> int:
        """The index as a point of the domain, or decline to answer there."""
        position = int(index)
        if not 0 <= position < len(self.values):
            extent = f"0 .. {len(self.values) - 1}" if self.values else "no points"
            raise Undecided(
                f"{self.name} is applied at {position}, which is outside the "
                f"domain it declares ({extent}), so this draw decides nothing"
            )
        return position

    def __call__(self, *indices: Any) -> Any:
        """The value at ``indices``: ``f(i)``, or ``f(i, j)`` for ``f(i)(j)``."""
        return apply_at(self._at, indices, self.name)

    def __getitem__(self, index: Any) -> Any:
        """The value at ``index``: ``f[i]``, or ``f[i, j]`` for ``f[i][j]`` (:func:`apply_at`)."""
        it = type(index)
        if it is int:
            if 0 <= index < len(self.values):
                return self.values[index]
            return self._at(index)
        if it is tuple:
            n = len(index)
            if n == 2:
                i0, i1 = index
                if type(i0) is int and type(i1) is int and i0 >= 0 and i1 >= 0:
                    try:
                        row = self.values[i0]
                        if type(row) is Table:
                            return row.values[i1]
                    except IndexError:
                        pass
            elif n == 3:
                i0, i1, i2 = index
                if (
                    type(i0) is int
                    and type(i1) is int
                    and type(i2) is int
                    and i0 >= 0
                    and i1 >= 0
                    and i2 >= 0
                ):
                    try:
                        r0 = self.values[i0]
                        if type(r0) is Table:
                            r1 = r0.values[i1]
                            if type(r1) is Table:
                                return r1.values[i2]
                    except IndexError:
                        pass
            cur: Any = self
            for idx in index:
                if type(cur) is Table and type(idx) is int and 0 <= idx < len(cur.values):
                    cur = cur.values[idx]
                else:
                    return apply_at(self._at, index, self.name)
            return cur
        return self._at(index)

    def _at(self, index: Any) -> Any:
        """The value at one index."""
        try:
            position = self._position(index)
        except Undecided:
            if is_totalized():
                return totalized_value(self.codomain)
            raise
        return self.values[position]

    def __setitem__(self, index: Any, value: Any) -> None:
        """Set the value at ``index``."""
        self.values[self._position(index)] = value

    def __len__(self) -> int:
        """The size of the domain."""
        return len(self.values)

    def __iter__(self) -> Any:
        """Iterate the values."""
        return iter(self.values)

    def __eq__(self, other: Any) -> bool:
        """Compare two families by their values, which is what equality of families is."""
        if not isinstance(other, Table):
            return NotImplemented
        return self.values == other.values

    def __repr__(self) -> str:
        """Print as the list of values."""
        return f"Table({self.values!r})"


class PointFamily:
    """A function sampled once at each argument its consumer reaches."""

    def __init__(
        self, domain: Any, codomain: Any, name: str,
        contains: Callable[[Any], bool], draw: Callable[[], Any],
    ) -> None:
        self.domain = domain
        self.codomain = codomain
        self.name = name
        self.contains = contains
        self.draw = draw
        self.values: dict[Any, Any] = {}

    def __call__(self, *points: Any) -> Any:
        return apply_at(self._at, points, self.name)

    def __getitem__(self, point: Any) -> Any:
        return apply_at(self._at, point if isinstance(point, tuple) else (point,), self.name)

    def _at(self, point: Any) -> Any:
        if not self.contains(point):
            if is_totalized():
                return totalized_value(self.codomain)
            raise Undecided(
                f"{self.name} is applied at {point!r}, which is outside the domain "
                f"{self.domain} it declares, so this draw decides nothing"
            )
        key = _point_key(point)
        if key not in self.values:
            self.values[key] = self.draw()
        return self.values[key]


def _point_key(point: Any) -> Any:
    """Name an exact argument of a sampled function using numerical equality."""
    if isinstance(point, Interval):
        if point.lo != point.hi:
            raise Undecided(f"the enclosure {point} does not identify an exact family argument")
        return point.lo
    if isinstance(point, ComplexValue | complex):
        real, imag = _point_key(point.real), _point_key(point.imag)
        return real if imag == 0 else (real, imag)
    return point


#: Pre-built rational grid for ``_fraction(rng)`` (exact same RNG calls, zero Fraction/GCD allocs).
_FRAC_TABLE: tuple[tuple[Fraction, ...], ...] = tuple(
    tuple(Fraction(num, den) for den in range(1, 5)) for num in range(-8, 9)
)


def _sample_scalar_sort(name: str, rng: random.Random, largest_integer: int) -> Any:
    if name == "Real":
        return _FRAC_TABLE[rng.randrange(-8, 9) + 8][rng.randrange(1, 5) - 1]
    if name == "Nat":
        return rng.randrange(largest_integer + 1)
    if name == "Int":
        return rng.randrange(-largest_integer, largest_integer + 1)
    if name in ("Bool", "Prop"):
        return rng.random() < 0.5
    if name == "Complex":
        rr = rng.randrange
        return ComplexValue(
            _FRAC_TABLE[rr(-8, 9) + 8][rr(1, 5) - 1],
            _FRAC_TABLE[rr(-8, 9) + 8][rr(1, 5) - 1],
        )
    raise Unsampleable(f"no sampler for {name!r}")


def _sample_table(
    sort: FnType,
    rng: random.Random,
    context: dict[str, Any],
    name: str,
    *,
    checked: bool = False,
) -> Any:
    if not checked:
        missing = no_sampler(sort)
        if missing is not None:
            raise Unsampleable(missing)
    domain = sort.domain
    if not isinstance(domain, FinType):
        captured = dict(context)
        codomain = _entry_sort(sort.codomain, captured, rng)
        first = [sample_value(codomain, rng, captured)]

        def draw_entry() -> Any:
            return first.pop() if first else sample_value(codomain, rng, captured)

        return PointFamily(
            domain, codomain, name,
            lambda point: in_sort(point, domain, captured), draw_entry,
        )
    bound_expr = domain.bound
    bt = type(bound_expr)
    if bt is int:
        bound = bound_expr
    elif bt is Var:
        bound = int(context[bound_expr.name])
    else:
        bound = int(evaluate(bound_expr, context))
    if bound < 0:
        raise SkipSample(f"{domain} has a negative size")
    if not bound:
        return Table([], name=name)
    codomain = _entry_sort(sort.codomain, context, rng)
    counter = _POINT_COUNTER.get()
    if type(codomain) is Sort and codomain.name in SAMPLED_SORTS:
        cname = codomain.name
        if counter is not None:
            for _ in range(bound):
                counter()
        if cname == "Real":
            if type(rng) is random.Random:
                rb = rng._randbelow
                vals: list[Any] = [_FRAC_TABLE[rb(17)][rb(4)] for _ in range(bound)]
            else:
                rr = rng.randrange
                vals = [_FRAC_TABLE[rr(-8, 9) + 8][rr(1, 5) - 1] for _ in range(bound)]
        elif cname == "Nat":
            rr = rng.randrange
            hi = MAX_NAT + 1
            vals = [rr(hi) for _ in range(bound)]
        elif cname == "Int":
            rr = rng.randrange
            vals = [rr(-MAX_NAT, MAX_NAT + 1) for _ in range(bound)]
        elif cname in ("Bool", "Prop"):
            rnd = rng.random
            vals = [rnd() < 0.5 for _ in range(bound)]
        else:
            rr = rng.randrange
            vals = [
                ComplexValue(
                    _FRAC_TABLE[rr(-8, 9) + 8][rr(1, 5) - 1],
                    _FRAC_TABLE[rr(-8, 9) + 8][rr(1, 5) - 1],
                )
                for _ in range(bound)
            ]
        t = Table.__new__(Table)
        t.values = vals
        t.name = name
        t.codomain = None
        return t
    if type(codomain) is FnType:
        rows = []
        for _ in range(bound):
            if counter is not None:
                counter()
            rows.append(_sample_table(codomain, rng, context, "a family", checked=True))
        t = Table.__new__(Table)
        t.values = rows
        t.name = name
        t.codomain = None
        return t
    return Table(
        [sample_value(codomain, rng, context) for _ in counted_points(range(bound))],
        name=name,
    )


def sample_value(
    sort: Any,
    rng: random.Random,
    context: dict[str, Any],
    name: str | None = None,
    *, largest_integer: int = MAX_NAT,
) -> Any:
    """Draw one value of ``sort``, using ``context`` for any symbolic size."""
    cls = type(sort)
    if cls is Sort:
        if sort.name in SAMPLED_SORTS:
            return _sample_scalar_sort(sort.name, rng, largest_integer)
        raise Unsampleable(f"no sampler for {sort!r}")
    if cls is FinType:
        bound_expr = sort.bound
        bound = bound_expr if type(bound_expr) is int else int(evaluate(bound_expr, context))
        if bound <= 0:
            raise SkipSample(f"{sort} is empty")
        return rng.randrange(bound)
    if cls is FnType:
        return _sample_table(sort, rng, context, name or "a family")
    if isinstance(sort, Refined):
        if name is None:
            return sample_value(_entry_sort(sort, context, rng), rng, context)
        for _ in range(64):
            value = sample_value(sort.base, rng, context, name, largest_integer=largest_integer)
            if _refinement_holds(sort, {**context, name: value}, rng):
                return value
        raise SkipSample(f"no draw of {sort} satisfied its refinement")
    if isinstance(sort, FinType):
        bound = int(evaluate(sort.bound, context))
        if bound <= 0:
            raise SkipSample(f"{sort} is empty")
        return rng.randrange(bound)
    if isinstance(sort, FnType):
        return _sample_table(sort, rng, context, name or "a family")
    if isinstance(sort, Sort) and sort.name in SAMPLED_SORTS:
        return _sample_scalar_sort(sort.name, rng, largest_integer)
    if sort is int:
        return rng.randrange(-MAX_NAT, MAX_NAT + 1)
    if sort is float:
        return rng.uniform(-1.0, 1.0)
    if sort is bool:
        return rng.random() < 0.5
    raise Unsampleable(f"no sampler for {sort!r}")


def no_sampler(sort: Any) -> str | None:
    """Why no value of ``sort`` can be drawn at any size, or ``None`` when one can."""
    if isinstance(sort, Refined):
        return no_sampler(sort.base)
    if isinstance(sort, FinType):
        return None
    if isinstance(sort, FnType):
        if not isinstance(sort.domain, FinType) and not (
            isinstance(sort.domain, Sort) and sort.domain.name in SAMPLED_SORTS
        ):
            return f"cannot tabulate a family over {sort.domain}"
        missing = no_sampler(sort.codomain)
        if missing is None:
            return None
        return f"cannot draw the values of {sort}: {missing}"
    if isinstance(sort, Sort) and sort.name in SAMPLED_SORTS:
        return None
    if sort is int or sort is float or sort is bool:
        return None
    return f"no sampler for {sort!r}"


def _fraction(rng: random.Random) -> Fraction:
    return _FRAC_TABLE[rng.randrange(-8, 9) + 8][rng.randrange(1, 5) - 1]


def _entry_sort(codomain: Any, context: dict[str, Any], rng: random.Random) -> Any:
    """The sort a family's entries are drawn from, with its refinement settled."""
    if not isinstance(codomain, Refined):
        return codomain
    unbound = sorted(free_variables(codomain.props) - set(context))
    if unbound:
        raise Unsampleable(
            f"cannot draw an unnamed value of {codomain}, such as a family's "
            f"entry: its refinement names {', '.join(unbound)}, which nothing "
            "drawn so far binds"
        )
    if not _refinement_holds(codomain, context, rng):
        raise SkipSample(
            f"{codomain} is empty at this draw, so it has no value to draw and "
            "no family into it has a point in its domain"
        )
    return codomain.base


def _refinement_holds(sort: Refined, context: dict[str, Any], rng: random.Random) -> bool:
    """Whether the refinement of ``sort`` holds here; skip a draw it cannot judge."""
    try:
        return sort.holds(context, sort_sampler(rng, context))
    except (Undecided, *_GAPS) as exc:
        raise Unevaluable(
            f"the refinement of {sort} cannot be evaluated at this draw: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def in_sort(value: Any, sort: Any, context: dict[str, Any]) -> bool:
    """Whether ``value`` is an inhabitant of ``sort`` at the sizes in ``context``."""
    if isinstance(sort, Refined):
        return in_sort(value, sort.base, context)
    if isinstance(sort, FinType):
        if not isinstance(value, int) or isinstance(value, bool):
            return False
        try:
            bound = int(evaluate(sort.bound, context))
        except Exception:  # noqa: BLE001 - an unevaluable bound cannot exclude a value
            return True
        return 0 <= value < bound
    if isinstance(sort, Sort):
        if sort.name == "Nat":
            return isinstance(value, int) and not isinstance(value, bool) and value >= 0
        if sort.name == "Int":
            return isinstance(value, int) and not isinstance(value, bool)
        if sort.name in ("Bool", "Prop"):
            return isinstance(value, bool)
        if sort.name == "Real":
            return isinstance(value, int | float | Fraction | Interval) and not isinstance(
                value, bool
            )
        if sort.name == "Complex":
            return isinstance(
                value, int | float | Fraction | complex | Interval | ComplexValue
            ) and not isinstance(value, bool)
    if sort is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if sort is float:
        return isinstance(value, int | float) and not isinstance(value, bool)
    if sort is bool:
        return isinstance(value, bool)
    return True


def sort_names(sort: Any) -> frozenset[str]:
    """The variable names a sort's own expressions mention."""
    if isinstance(sort, Refined):
        names = sort_names(sort.base)
        for prop in getattr(sort, "props", ()):
            names |= free_variables(prop)
        return names
    if isinstance(sort, FinType):
        return free_variables(sort.bound)
    if isinstance(sort, FnType):
        return sort_names(sort.domain) | sort_names(sort.codomain)
    return frozenset()


def sampling_order(variables: Any) -> list[tuple[str, Any]]:
    """The variables reordered so that a size is drawn before what it sizes."""
    remaining = list(variables)
    names = {name for name, _ in remaining}
    ordered: list[tuple[str, Any]] = []
    drawn: set[str] = set()
    while remaining:
        for index, (name, sort) in enumerate(remaining):
            if not (sort_names(sort) & names) - drawn - {name}:
                ordered.append(remaining.pop(index))
                drawn.add(name)
                break
        else:  # a cycle: keep what is left in the order it was written
            ordered.extend(remaining)
            break
    return ordered


def sort_sampler(rng: random.Random, context: dict[str, Any]) -> Any:
    """A sampler for quantifier domains that are sorts rather than index types."""

    def sample(domain: Any) -> list[Any]:
        return [
            sample_value(domain, rng, context) for _ in range(SORT_SAMPLE_POINTS)
        ]

    return sample


def _describe(value: Any) -> Any:
    """Render a sampled value for a counterexample report: a table as the list of its values."""
    if isinstance(value, Table):
        return [_describe(item) for item in value.values]
    if isinstance(value, PointFamily):
        return {
            point if type(point) is int else str(point): _describe(entry)
            for point, entry in value.values.items()
        }
    return value
