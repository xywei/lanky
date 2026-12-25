"""The property tester: a statement is a predicate, so run it."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine as _applied
from lanky.intervals import ComplexValue, Interval
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.terms import (
    _OPEN,
    _POINT_COUNTER,
    _UNSET,
    Exists,
    Forall,
    LankyEvaluationMapper,
    Polarity,
    Undecided,
    UndefinedValue,
    Var,
    binder_assignments,
    compile_eval,
    conjoin,
    count_walk_points,
    counted_points,
    evaluate,
    exact_reading,
    free_names,
    free_variables,
    is_totalized,
    render,
    sort_free_names,
    truth_value,
)
from lanky.terms import Sum as SumTerm
from lanky.visitor import TermFolder

__all__ = [
    "OpenStatement",
    "SkipSample",
    "Table",
    "TestReport",
    "Unevaluable",
    "Unsampleable",
    "apply_at",
    "check",
    "goal_unreached_reason",
    "in_sort",
    "no_sampler",
    "sample_value",
    "sampling_order",
    "statement_free_names",
    "thin_pass_reason",
    "totalized_value",
    "truth_value",
    "valid_draws",
]

#: Largest natural number drawn. Small on purpose: quantifiers are enumerated.
MAX_NAT = 5

#: Target combinations for size-dependent nested binders at an ordinary draw.
SIZE_COMBINATIONS = 256
#: Hard limit including actual binder points and finite-family entries.
DRAW_POINTS = 8192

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


# {{{ satisfying definitional hypotheses


def _definition(prop: Any) -> tuple[Any, Any] | None:
    """Read ``f(i) == e`` as the pair ``(f(i), e)``, or answer ``None``."""
    if not isinstance(prop, prim.Comparison) or prop.operator != "==":
        return None
    for left, right in ((prop.left, prop.right), (prop.right, prop.left)):
        if _applied(left) is not None:
            return left, right
    return None


#: The sorts whose variables a definitional hypothesis may assign whole: a
#: number of a field, which no index argument enumerates.
_ASSIGNED_WHOLE = ("Real", "Complex")


def _scalar_definition(prop: Any, sorts: dict[str, Any]) -> tuple[str, Any] | None:
    """Read ``x == e`` as the pair ``(x, e)`` when ``x`` is a real or complex variable."""
    if not isinstance(prop, prim.Comparison) or prop.operator != "==":
        return None
    left = prop.left
    if not isinstance(left, prim.Variable) or left.name not in sorts:
        return None
    sort = sorts[left.name]
    if not isinstance(sort, Sort) or sort.name not in _ASSIGNED_WHOLE:
        return None
    if left.name in free_names(prop.right):
        return None
    return left.name, prop.right


def _conjuncts_of(hypotheses: Any) -> list[Any]:
    """The hypotheses with each conjunction taken apart, in the order written."""
    found: list[Any] = []
    stack = list(reversed(list(hypotheses)))
    while stack:
        prop = stack.pop()
        if isinstance(prop, prim.LogicalAnd):
            stack.extend(reversed(prop.children))
        else:
            found.append(prop)
    return found


def _family_sort(sort: Any) -> Any:
    """``sort`` with the refinements of a family taken off: the family they refine."""
    inner = sort
    while isinstance(inner, Refined):
        inner = inner.base
    return inner if isinstance(inner, FnType) else sort


def _row_sort(sort: Any) -> Any:
    """What a family of ``sort`` holds at one index; ``None`` when ``sort`` is not a family."""
    family = _family_sort(sort)
    return family.codomain if isinstance(family, FnType) else None


def satisfy_hypotheses(
    hypotheses: Any,
    context: dict[str, Any],
    sorts: Any = None,
    sampler: Any = None,
) -> None:
    """Satisfy definitional hypotheses by construction where possible."""
    from lanky.terms import _EXACT

    sorts_map = dict(sorts or {})
    plan = _compile_definitions(hypotheses, sorts_map, exact=_EXACT.get())
    if plan:
        _run_definitions(plan, context, sorts_map, sampler)


# }}}


@dataclass
class TestReport:
    """What a property test found."""

    ok: bool
    counterexample: dict[str, Any] | None = None
    samples: int = 0
    valid: int = 0
    undecided: int = 0
    unsampleable: int = 0
    reason: str = ""
    skipped: list[str] = field(default_factory=list)
    goal_reached: int | None = None
    size_limits: dict[str, int] = field(default_factory=dict)
    sampled_sizes: dict[str, list[int]] = field(default_factory=dict)


class _Reach:
    """Whether the walk of a goal's quantifier got through to a point, at one draw."""

    def __init__(self) -> None:
        self.reached = False


def check(
    variables: Any,
    hypotheses: Any,
    goal: Any,
    samples: int = 200,
    seed: int = 0,
) -> TestReport:
    """Test ``goal`` under ``hypotheses`` by drawing values for ``variables``."""
    if goal is None:
        goal = True
    if not variables and not hypotheses and not isinstance(goal, prim.ExpressionNode):
        return _constant_report(goal)
    free = statement_free_names(variables, hypotheses, goal)
    if free:
        raise OpenStatement(free)
    with exact_reading():
        return _sample(variables, hypotheses, goal, samples, seed)


def statement_free_names(variables: Any, hypotheses: Any, goal: Any) -> list[str]:
    """The names a statement mentions that are not its variables and that nothing binds, sorted."""
    found: set[str] = set()
    for name, sort in variables:
        found |= sort_free_names(sort, name)
    for prop in (*hypotheses, goal):
        found |= free_names(prop)
    return sorted(found - {name for name, _ in variables})


def valid_draws(
    variables: Any, hypotheses: Any, samples: int = 200, seed: int = 0
) -> Iterator[dict[str, Any]]:
    """The draws the hypotheses admit, made as :func:`check` makes them, one context at a time."""
    rng = random.Random(seed)
    variables = sampling_order(variables)
    sorts = dict(variables)
    found = 0
    for _ in range(samples * REJECTION_FACTOR):
        if found >= samples:
            return
        context: dict[str, Any] = {}
        sampler = sort_sampler(rng, context)
        try:
            for name, sort in variables:
                context[name] = sample_value(sort, rng, context, name)
            satisfy_hypotheses(hypotheses, context, sorts, sampler)
            if not _hypotheses_hold(hypotheses, context, sampler):
                continue
        except (SkipSample, Undecided, *_GAPS):
            continue
        found += 1
        yield context


class _WalkShapeFolder(TermFolder[int]):
    """Collect free size names and maximum domain-nesting depth in a statement."""

    def __init__(self) -> None:
        self.sizes: set[str] = set()

    def combine(self, node: Any, child_results: tuple[int, ...]) -> int:
        return max(child_results, default=0)

    def visit_FinType(self, node: FinType) -> int:
        names = sort_free_names(node)
        self.sizes.update(names)
        return 1 if names else 0

    def visit_FnType(self, node: FnType) -> int:
        return self.visit(node.domain) + self.visit(node.codomain)

    def visit_Refined(self, node: Refined) -> int:
        return max(self.visit(node.base), *(self.visit(prop) for prop in node.props))

    def visit_SumType(self, node: SumType) -> int:
        return max((self.visit(piece) for piece in node.pieces), default=0)

    def _visit_binder(self, node: Forall | Exists | SumTerm) -> int:
        for _var, domain in node.binders:
            self.visit(domain)
        return len(node.binders) + max(self.visit(node.body), self.visit(node.guard))

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def _visit_seq(self, node: tuple[Any, ...] | list[Any]) -> int:
        return max((self.visit(item) for item in node), default=0)

    visit_tuple = _visit_seq
    visit_list = _visit_seq


def walk_shape(variables: Any, hypotheses: Any, goal: Any) -> tuple[set[str], int]:
    """The free size names and the nesting depth of domains in a statement."""
    folder = _WalkShapeFolder()
    depth = max(
        [
            *(folder.visit(sort) for _, sort in variables),
            *(folder.visit(prop) for prop in hypotheses),
            folder.visit(goal),
        ],
        default=0,
    )
    return folder.sizes, depth


class _WalkLimit(Exception):
    """An unfinished property draw has consumed its visit budget."""


class _PointBudget:
    def __init__(self) -> None:
        self.remaining = DRAW_POINTS

    def step(self) -> None:
        if self.remaining == 0:
            raise _WalkLimit(
                f"the property draw exceeded {DRAW_POINTS} binder points or table entries"
            )
        self.remaining -= 1


def _sample(
    variables: Any, hypotheses: Any, goal: Any, samples: int, seed: int
) -> TestReport:
    """The draws :func:`check` describes, made and evaluated one by one."""
    budget = _PointBudget()
    with count_walk_points(budget.step):
        return _sample_draws(variables, hypotheses, goal, samples, seed, budget)


def _compile_definitions(
    hypotheses: Any, sorts: dict[str, Any], *, exact: bool = True
) -> list[tuple[Any, ...]]:
    """Pre-compile definitional hypotheses once per test run."""
    plan: list[tuple[Any, ...]] = []
    for prop in _conjuncts_of(hypotheses):
        definition = _definition(prop)
        if definition is not None:
            call, value_expr = definition
            applied = _applied(call)
            if applied is not None:
                name, idx_exprs = applied
                plan.append((
                    "def",
                    name,
                    tuple(compile_eval(e, exact=exact, polarity=Polarity.MIXED) for e in idx_exprs),
                    compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED),
                    call,
                    value_expr,
                ))
            continue
        whole = _scalar_definition(prop, sorts)
        if whole is not None:
            name, value_expr = whole
            vfn = compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED)
            plan.append(("scalar", name, vfn))
            continue
        if isinstance(prop, Forall) and prop.guard is None:
            definition = _definition(prop.body)
            if definition is None:
                continue
            if not all(LankyEvaluationMapper.is_exhaustive(d) for _v, d in prop.binders):
                continue
            call, value_expr = definition
            applied = _applied(call)
            if applied is None:
                continue
            name, idx_exprs = applied
            idx_fns = tuple(
                compile_eval(e, exact=exact, polarity=Polarity.MIXED) for e in idx_exprs
            )
            val_fn = compile_eval(value_expr, exact=exact, polarity=Polarity.MIXED)
            plain_fin = all(type(d) is FinType for _v, d in prop.binders)
            bfns = (
                tuple(
                    (v.name, compile_eval(d.bound, exact=exact, polarity=Polarity.MIXED))
                    for v, d in prop.binders
                )
                if plain_fin
                else None
            )
            plan.append(("forall", prop.binders, bfns, name, idx_fns, val_fn, call, value_expr))
    return plan


def _assign_compiled_def(
    name: str,
    idx_fns: tuple[Callable[[dict[str, Any], Any], Any], ...],
    val_fn: Callable[[dict[str, Any], Any], Any],
    call: Any,
    value_expr: Any,
    context: dict[str, Any],
    sorts: dict[str, Any],
) -> None:
    table = context.get(name)
    codomain = sorts.get(name)
    indices: list[int] = []
    n_idx = len(idx_fns)
    for k, ifn in enumerate(idx_fns):
        if not isinstance(table, Table):
            return
        index = int(ifn(context, None))
        if not 0 <= index < len(table):
            return
        indices.append(index)
        if k + 1 < n_idx:
            table = table.values[index]
        codomain = _row_sort(codomain)
    if isinstance(_family_sort(codomain), FnType):
        return
    value = val_fn(context, None)
    if codomain is not None and not in_sort(value, codomain, context):
        at = ", ".join(map(str, indices))
        raise SkipSample(
            f"{name}({at}) = {value!r} is outside {codomain}, so no draw "
            f"satisfies {render(call)} == {render(value_expr)} at this sort"
        )
    table[indices[-1]] = value


_DEF_IGNORED = (TypeError, ValueError, KeyError, IndexError, *_GAPS, Undecided)


def _run_forall_fin_def(
    bfns: tuple[tuple[str, Callable[[dict[str, Any], Any], Any]], ...],
    name: str,
    idx_fns: tuple[Callable[[dict[str, Any], Any], Any], ...],
    val_fn: Callable[[dict[str, Any], Any], Any],
    call: Any,
    value_expr: Any,
    context: dict[str, Any],
    sorts: dict[str, Any],
    sampler: Any,
) -> None:
    counter = _POINT_COUNTER.get()
    last = len(bfns) - 1

    def _loop(level: int) -> None:
        vname, bfn = bfns[level]
        saved = context.get(vname, _UNSET)
        try:
            n = int(bfn(context, sampler))
            for pt in range(n):
                if counter is not None:
                    counter()
                context[vname] = pt
                if level == last:
                    try:
                        _assign_compiled_def(
                            name, idx_fns, val_fn, call, value_expr, context, sorts
                        )
                    except _DEF_IGNORED:
                        pass
                else:
                    _loop(level + 1)
        finally:
            if saved is _UNSET:
                context.pop(vname, None)
            else:
                context[vname] = saved

    _loop(0)


def _run_definitions(
    plan: list[tuple[Any, ...]],
    context: dict[str, Any],
    sorts: dict[str, Any],
    sampler: Any,
) -> None:
    for step in plan:
        kind = step[0]
        if kind == "def":
            _, name, idx_fns, val_fn, call, value_expr = step
            try:
                _assign_compiled_def(name, idx_fns, val_fn, call, value_expr, context, sorts)
            except _DEF_IGNORED:
                pass
        elif kind == "scalar":
            _, name, val_fn = step
            try:
                value = val_fn(context, None)
                if not in_sort(value, sorts[name], context):
                    raise SkipSample(f"{name} = {value!r} is outside {sorts[name]}")
                context[name] = value
            except _DEF_IGNORED:
                pass
        else:
            _, binders, bfns, name, idx_fns, val_fn, call, value_expr = step
            if bfns is not None:
                try:
                    _run_forall_fin_def(
                        bfns, name, idx_fns, val_fn, call, value_expr, context, sorts, sampler
                    )
                except (Undecided, *_GAPS, TypeError):
                    continue
            else:
                try:
                    for _ in binder_assignments(binders, context, sampler):
                        try:
                            _assign_compiled_def(
                                name, idx_fns, val_fn, call, value_expr, context, sorts
                            )
                        except _DEF_IGNORED:
                            pass
                except (Undecided, *_GAPS, TypeError):
                    continue


def _hypotheses_hold_compiled(
    compiled: tuple[tuple[Any, Callable[[dict[str, Any], Any], Any]], ...],
    context: dict[str, Any],
    sampler: Any,
) -> bool:
    pending: Exception | None = None
    for h, fn in compiled:
        try:
            val = fn(context, sampler)
            if type(val) is not bool:
                val = truth_value(val, h)
            if not val:
                return False
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return True


def _make_goal_checker(
    goal: Any,
) -> Callable[[dict[str, Any], Any, _Reach], tuple[bool, dict[str, Any], Any]]:
    """Pre-compile fast passing-draw checker for ``goal``; falls back to ``_falsify`` on failure."""
    if isinstance(goal, Forall):
        if all(type(d) is FinType for _v, d in goal.binders):
            bound_fns = tuple(
                (v.name, compile_eval(d.bound, exact=True, polarity=Polarity.MIXED))
                for v, d in goal.binders
            )
            guard_node = goal.guard
            guard_fn = (
                None
                if guard_node is None
                else compile_eval(guard_node, exact=True, polarity=Polarity.NEGATIVE)
            )
            body_node = goal.body
            body_fn = compile_eval(body_node, exact=True, polarity=Polarity.POSITIVE)
            if not bound_fns:
                def _check0(
                    context: dict[str, Any], sampler: Any, reach: _Reach
                ) -> tuple[bool, dict[str, Any], Any]:
                    admitted: bool | Exception = True
                    if guard_fn is not None:
                        try:
                            g = guard_fn(context, sampler)
                            if type(g) is not bool:
                                g = truth_value(g, guard_node)
                            if not g:
                                return True, {}, None
                        except _OPEN as exc:
                            admitted = exc
                    if admitted is True:
                        reach.reached = True
                    b = body_fn(context, sampler)
                    if type(b) is not bool:
                        b = truth_value(b, body_node)
                    if b:
                        return True, {}, None
                    if admitted is not True:
                        raise admitted  # type: ignore[misc]
                    return _falsify(body_node, context, sampler)

                return _check0

            last = len(bound_fns) - 1

            def _check_fin(
                context: dict[str, Any], sampler: Any, reach: _Reach
            ) -> tuple[bool, dict[str, Any], Any]:
                counter = _POINT_COUNTER.get()
                pending: Exception | None = None

                def _loop(level: int) -> tuple[bool, dict[str, Any], Any] | None:
                    nonlocal pending
                    vname, bfn = bound_fns[level]
                    saved = context.get(vname, _UNSET)
                    try:
                        try:
                            n = int(bfn(context, sampler))
                        except _OPEN as exc:
                            if pending is None:
                                pending = exc
                            return None
                        for pt in range(n):
                            if counter is not None:
                                counter()
                            context[vname] = pt
                            if level == last:
                                admitted: bool | Exception = True
                                if guard_fn is not None:
                                    try:
                                        g = guard_fn(context, sampler)
                                        if type(g) is not bool:
                                            g = truth_value(g, guard_node)
                                        if not g:
                                            continue
                                    except _OPEN as exc:
                                        admitted = exc
                                if admitted is True:
                                    reach.reached = True
                                try:
                                    b = body_fn(context, sampler)
                                    if type(b) is not bool:
                                        b = truth_value(b, body_node)
                                except _OPEN as exc:
                                    if pending is None:
                                        pending = exc
                                    continue
                                if b:
                                    continue
                                if admitted is not True:
                                    if pending is None:
                                        pending = admitted  # type: ignore[assignment]
                                    continue
                                _, witness, failing = _falsify(body_node, context, sampler)
                                point = {var.name: context[var.name] for var, _ in goal.binders}
                                point.update((k, v) for k, v in witness.items() if k not in point)
                                return False, point, failing
                            else:
                                res = _loop(level + 1)
                                if res is not None:
                                    return res
                    finally:
                        if saved is _UNSET:
                            context.pop(vname, None)
                        else:
                            context[vname] = saved
                    return None

                res = _loop(0)
                if res is not None:
                    return res
                if pending is not None:
                    raise pending
                return True, {}, None

            return _check_fin
        return lambda context, sampler, reach: _falsify_universal(goal, context, sampler, reach)

    goal_fn = compile_eval(goal, exact=True, polarity=Polarity.POSITIVE)

    def _check_plain(
        context: dict[str, Any], sampler: Any, _reach: _Reach
    ) -> tuple[bool, dict[str, Any], Any]:
        val = goal_fn(context, sampler)
        holds = val if type(val) is bool else truth_value(val, goal)
        if holds:
            return True, {}, None
        return _falsify(goal, context, sampler)

    return _check_plain


def _stated_intervals(variables: Any, hypotheses: Any) -> dict[str, tuple[Fraction, Fraction]]:
    """The interval each real variable is kept in, where the hypotheses name both its ends."""
    from lanky.series_bounds import interval

    found = {}
    for name, sort in variables:
        if isinstance(sort, Sort) and sort.name == "Real":
            ends = interval(name, hypotheses)
            if ends is not None:
                found[name] = ends
    return found


def _hard_points(variables: Any, hypotheses: Any, goal: Any) -> list[Fraction]:
    """Where a bound on ``exp``, ``cos`` or ``sin`` is closest to breaking; often empty."""
    from lanky.series_bounds import hard_points, read

    if len(variables) != 1 or getattr(variables[0][1], "name", "") != "Real":
        return []
    problem = read(variables[0][0], hypotheses, goal)
    return [] if problem is None else hard_points(problem)


def _sample_draws(
    variables: Any, hypotheses: Any, goal: Any, samples: int, seed: int, budget: _PointBudget
) -> TestReport:
    rng = random.Random(seed)
    variables = sampling_order(variables)
    sorts = dict(variables)
    report = TestReport(ok=True, goal_reached=0 if isinstance(goal, Forall) else None)
    sizes, depth = walk_shape(variables, hypotheses, goal)
    maximum = int(SIZE_COMBINATIONS ** (1 / depth)) if depth else MAX_NAT
    limited = {
        name for name, sort in variables
        if name in sizes and getattr(sort.base if isinstance(sort, Refined) else sort, "name", "")
        in ("Int", "Nat") and maximum < MAX_NAT
    }
    report.size_limits = {name: maximum for name in sorted(limited)}
    reached_sizes: dict[str, set[int]] = {name: set() for name in limited}

    def exhausted(exc: _WalkLimit) -> TestReport:
        report.undecided += 1
        report.reason = str(exc) + f" after {report.valid} completed draws"
        report.skipped.append(str(exc))
        return report

    def_plan = _compile_definitions(hypotheses, sorts)
    compiled_hyps = tuple(
        (h, compile_eval(h, exact=True, polarity=Polarity.NEGATIVE)) for h in hypotheses
    )
    check_goal = _make_goal_checker(goal)
    var_specs = tuple(
        (name, sort, maximum if name in limited else MAX_NAT) for name, sort in variables
    )
    intervals = _stated_intervals(variables, hypotheses)
    hard = _hard_points(variables, hypotheses, goal)

    def draws() -> Iterator[dict[str, Any]]:
        """For each draw, the variables that are not drawn from their whole sort.

        The draws every claim gets come in full, whole numbers and simple fractions among
        them. Points between two stated ends are drawn after them, not in their place.
        """
        for point in hard:
            yield {variables[0][0]: point}
        for ends in ({}, intervals) if intervals else ({},):
            wanted = report.valid + samples
            for _ in range(samples * REJECTION_FACTOR):
                if report.valid >= wanted:
                    break
                yield {
                    name: low + (high - low) * Fraction(rng.randrange(65), 64)
                    for name, (low, high) in ends.items()
                }

    undecided_reason = ""
    unsampleable_reason = ""
    decided: dict[str, dict[str, Any]] = {}
    reached: set[str] = set()
    track_distinct = True
    for chosen in draws():
        report.samples += 1
        budget.remaining = DRAW_POINTS
        context: dict[str, Any] = {}
        sampler = sort_sampler(rng, context)
        try:
            for name, sort, max_int in var_specs:
                if name in chosen:
                    context[name] = chosen[name]
                else:
                    context[name] = sample_value(sort, rng, context, name, largest_integer=max_int)
            if def_plan:
                _run_definitions(def_plan, context, sorts, sampler)
        except _WalkLimit as exc:
            return exhausted(exc)
        except SkipSample as exc:
            if isinstance(exc, Unsampleable):
                report.unsampleable += 1
                unsampleable_reason = unsampleable_reason or str(exc)
            elif isinstance(exc, Unevaluable):
                report.undecided += 1
                undecided_reason = undecided_reason or str(exc)
            if len(report.skipped) < 3:
                report.skipped.append(str(exc))
            continue
        reach = _Reach()
        try:
            if compiled_hyps and not _hypotheses_hold_compiled(compiled_hyps, context, sampler):
                continue
            satisfied, witness, failing = check_goal(context, sampler, reach)
        except _WalkLimit as exc:
            return exhausted(exc)
        except (Undecided, *_GAPS) as exc:
            _count_reach(report, reach)
            report.undecided += 1
            if track_distinct:
                reached.add(repr({name: _describe(context[name]) for name, _ in variables}))
            undecided_reason = undecided_reason or _undecided_reason(exc)
            if len(report.skipped) < 3:
                report.skipped.append(_undecided_reason(exc))
            continue
        _count_reach(report, reach)
        report.valid += 1
        for name in limited:
            reached_sizes[name].add(context[name])
            report.sampled_sizes[name] = sorted(reached_sizes[name])
        if track_distinct:
            assignment = {name: _describe(context[name]) for name, _ in variables}
            key = repr(assignment)
            reached.add(key)
            decided.setdefault(key, assignment)
            if len(decided) > DISTINCT_FLOOR:
                track_distinct = False
        if not satisfied:
            report.ok = False
            found = {**context, **{k: v for k, v in witness.items() if k not in context}}
            report.counterexample = {k: _describe(v) for k, v in found.items()}
            report.reason = _refutation_reason(failing)
            return report
    if report.valid == 0:
        if report.undecided:
            report.reason = f"no draw could decide the statement: {undecided_reason}"
        elif report.unsampleable:
            report.reason = f"no draw could be completed: {unsampleable_reason}"
        else:
            report.reason = (
                "no draw satisfied the hypotheses, so nothing was tested"
                if hypotheses
                else "no draw could be completed"
            )
    elif report.goal_reached == 0:
        report.reason = goal_unreached_reason(goal, report.valid)
    else:
        report.reason = thin_pass_reason(
            report.valid,
            report.undecided,
            list(decided.values()),
            len(reached),
            undecided_reason,
        )
    if report.valid == 0 and limited:
        restricted = ", ".join(f"|{name}| <= {maximum}" for name in sorted(limited))
        report.reason += f" within the sampled size range {restricted}"
    return report


def thin_pass_reason(
    valid: int,
    undecided: int,
    decided: list[dict[str, Any]],
    reached: int,
    undecided_reason: str = "",
) -> str:
    """Why a pass rests on thin evidence, or ``""`` when it does not (#55)."""
    few = len(decided) < min(DISTINCT_FLOOR, reached)
    if undecided <= valid and not few:
        return ""
    named = [assignment for assignment in decided if assignment]
    where = ""
    if named and len(named) <= _NAMED_ASSIGNMENTS:
        where = ", ".join(repr(assignment) for assignment in named)
        where = where if len(named) == 1 else f"one of {where}"
    if undecided > valid:
        head = f"{undecided} draws decided nothing, more than the {valid} valid ones"
        if where:
            head += f", which are all at {where}"
    else:
        head = (
            f"its {valid} valid draws take {len(decided)} of the {reached} distinct "
            "assignments the draws that reached the statement took"
        )
        if where:
            head += f", and are all at {where}"
    lines = [f"the pass rests on thin evidence: {head}"]
    if undecided and undecided_reason:
        lines.append(f"a draw that decided nothing: {undecided_reason}")
    return "\n".join(lines)


def goal_unreached_reason(goal: Forall, valid: int) -> str:
    """Why a pass of a universal goal whose quantifier reached no point says nothing."""
    if goal.guard is not None:
        what = f"the goal's guard {render(goal.guard)} never held"
    else:
        what = "the goal's quantifier reached no point of its domain"
    return f"{what} in {valid} valid draws"


def _hypotheses_hold(hypotheses: Any, context: dict[str, Any], sampler: Any) -> bool:
    """Whether a draw satisfies the hypotheses, for certain."""
    return conjoin(
        lambda h=h: truth_value(evaluate(h, context, sampler, Polarity.NEGATIVE), h)
        for h in hypotheses
    )


def _count_reach(report: TestReport, reach: _Reach) -> None:
    """Count a draw at which the goal's quantifier got through to a point."""
    if reach.reached and report.goal_reached is not None:
        report.goal_reached += 1


def _falsify(
    goal: Any,
    context: dict[str, Any],
    sampler: Any,
    reach: _Reach | None = None,
) -> tuple[bool, dict[str, Any], Any]:
    """Evaluate ``goal``, and when it is false say at which quantified point."""
    if isinstance(goal, Forall):
        return _falsify_universal(goal, context, sampler, reach)
    if isinstance(goal, prim.LogicalAnd):
        pending: Exception | None = None
        for child in goal.children:
            try:
                holds, witness, failing = _falsify(child, context, sampler)
            except (Undecided, *_GAPS) as exc:
                if pending is None:
                    pending = exc
                continue
            if not holds:
                return False, witness, failing
        if pending is not None:
            raise pending
        return True, {}, None
    holds = truth_value(evaluate(goal, context, sampler), goal)
    return holds, {}, None if holds else goal


def _falsify_universal(
    goal: Forall,
    context: dict[str, Any],
    sampler: Any,
    reach: _Reach | None,
) -> tuple[bool, dict[str, Any], Any]:
    """:func:`_falsify` of a universal: its points one by one, read three-valued."""
    scope = dict(context)
    mapper = LankyEvaluationMapper(scope, sampler, Polarity.POSITIVE)
    pending: Exception | None = None
    try:
        with closing(mapper.guarded_assignments(goal)) as walk:
            for unsure in walk:
                if unsure is not None and not unsure.bound:
                    pending = pending or unsure.reason
                    continue
                if unsure is None and reach is not None:
                    reach.reached = True
                try:
                    holds, witness, failing = _falsify(goal.body, scope, sampler)
                except (Undecided, *_GAPS) as exc:
                    pending = pending or exc
                    continue
                if holds:
                    continue
                if unsure is not None:
                    pending = pending or unsure.reason
                    continue
                point = {var.name: scope[var.name] for var, _ in goal.binders}
                point.update((k, v) for k, v in witness.items() if k not in point)
                return False, point, failing
    except Undecided:
        if pending is None:
            raise
    if pending is not None:
        raise pending
    return True, {}, None


def _refutation_reason(failing: Any) -> str:
    """Why the goal is false at the counterexample, as a line for a report."""
    if isinstance(failing, Exists) and failing.binders:
        domains = ", ".join(f"{var.name} in {domain}" for var, domain in failing.binders)
        guard = "" if failing.guard is None else f" where {render(failing.guard)}"
        if all(LankyEvaluationMapper.is_exhaustive(domain) for _, domain in failing.binders):
            why = "because the domain is enumerated"
        else:
            why = "because the enumerated binders before the first sampled one have no point"
        return (
            f"the goal is false at this assignment: no point of {domains}{guard} "
            f"is a witness to {render(failing.body)}, and every point was tried, "
            f"{why}"
        )
    return "the goal is false at this assignment"


def _constant_report(goal: Any) -> TestReport:
    """The report for a statement that is already a concrete value."""
    if truth_value(goal, goal):
        return TestReport(ok=True, samples=1, valid=1)
    return TestReport(
        ok=False,
        counterexample={},
        samples=1,
        valid=1,
        reason=(
            "the statement is the constant False: it binds no variable and "
            "assumes nothing, so there is no assignment to blame and nothing "
            "that could make it true"
        ),
    )


def _undecided_reason(exc: Exception) -> str:
    """Why a draw decided nothing, as a line for a report."""
    if isinstance(exc, ZeroDivisionError):
        return (
            "the statement divides by zero at this draw, which Python raises on "
            "and Lean's total integer division does not, so the two readings "
            "differ here rather than the statement being false"
        )
    if isinstance(exc, UndefinedValue):
        return f"{exc}, so the two readings differ here rather than the statement being false"
    return str(exc)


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
