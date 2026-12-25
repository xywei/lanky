"""Term evaluation in Python reading mode and corner/sample draw generation."""

from __future__ import annotations

import builtins
import itertools
import math
import numbers
import random
import time
import types
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import unrefined as _unrefined
from lanky.faithful.runner import (
    _ABSENT,
    _FLOORDIV,
    _LSHIFT,
    _MOD,
    _POW,
    _SMALL,
    _STATE,
    _TRUEDIV,
    ATTEMPTS,
    CORNERS,
    SAMPLES,
    SEED,
    SIZE_POINTS,
    SORT_POINTS,
    WALK_POINTS,
    WRITTEN,
    WRITTEN_MAX,
    _faithful_attr,
    _is_truth,
    _kleene,
    _on_time,
    _step,
    _step_state,
    _truth,
)
from lanky.intervals import ComplexValue
from lanky.prelude import FinType, FnType, LankyType, Refined, Sort, SumType
from lanky.terms import (
    Exists,
    Forall,
    HasSum,
    LankyEvaluationMapper,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    Polarity,
    Undecided,
    Var,
    _canonical_expr_type,
    _compile_expr_body,
    evaluate,
)
from lanky.terms import Sum as SumTerm
from lanky.testing import (
    MAX_NAT,
    SAMPLED_SORTS,
    PointFamily,
    SkipSample,
    Table,
    Unsampleable,
    in_sort,
    sample_value,
    sampling_order,
    satisfy_hypotheses,
    walk_shape,
)

__all__ = [
    "DrawnFamily",
]


# {{{ the term, at a draw


class _Unbound:
    """A point of the term's walk where a binder's domain had no points to give, and why."""

    def __init__(self, reason: Exception) -> None:
        self.reason = reason


class _Reading(LankyEvaluationMapper):
    """lanky's evaluator in the Python reading, its quantifiers and connectives read as the
    rerun's.
    """

    def __init__(self, context: dict[str, Any], samples: _Samples) -> None:
        super().__init__(context, samples, Polarity.POSITIVE)
        self.exact = False
        #: What each sum that had no value came to at each of its points.
        self.unsummed: list[list[tuple[str, Any]]] = []
        self.visited_body = False

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """Evaluate ``expr``, giving the draw up past its time (:func:`_on_time`)."""
        state = _STATE.get()
        if state is not None:
            state.ticks += 1
            if not (state.ticks & 63) and time.monotonic() > state.deadline:
                _on_time()
        return LankyEvaluationMapper.rec(self, expr, *args, **kwargs)

    __call__ = rec

    def map_quotient(self, expr: prim.Quotient) -> Any:
        """True division, as the rerun's ``/`` divides (:func:`_arithmetic`)."""
        return _TRUEDIV(self.rec(expr.numerator), self.rec(expr.denominator))

    def map_floor_div(self, expr: prim.FloorDiv) -> Any:
        """Floor division, as the rerun's ``//`` divides (:func:`_arithmetic`)."""
        return _FLOORDIV(self.rec(expr.numerator), self.rec(expr.denominator))

    def map_remainder(self, expr: prim.Remainder) -> Any:
        """The remainder, as the rerun's ``%`` takes it (:func:`_arithmetic`)."""
        return _MOD(self.rec(expr.numerator), self.rec(expr.denominator))

    def map_power(self, expr: prim.Power) -> Any:
        """A power, as the rerun's ``**`` takes it (:func:`_arithmetic`)."""
        return _POW(self.rec(expr.base), self.rec(expr.exponent))

    def map_left_shift(self, expr: prim.LeftShift) -> Any:
        """A left shift, as the rerun's ``<<`` takes it (:func:`_arithmetic`)."""
        return _LSHIFT(self.rec(expr.shiftee), self.rec(expr.shift))

    @staticmethod
    def is_exhaustive(domain: Any) -> bool:
        """Every domain is walked whole: a sort's sample is its domain here."""
        return True

    def map_logical_and(self, expr: prim.LogicalAnd) -> bool:
        """The conjunction, read three-valued as the rerun reads ``&`` (:func:`_kleene`)."""
        return _kleene(False, (lambda child=child: self._truth(child) for child in expr.children))

    def map_logical_or(self, expr: prim.LogicalOr) -> bool:
        """The disjunction, read three-valued as the rerun reads ``|`` (:func:`_kleene`)."""
        return _kleene(True, (lambda child=child: self._truth(child) for child in expr.children))

    def _every(
        self, binders: Sequence[tuple[Var, Any]], polarity: Polarity, unsure: Any = None
    ) -> Iterator[Any]:
        """Bind the binders at each point in turn, as the rerun's ``for`` clauses walk them."""
        if not binders:
            yield unsure
            return
        (var, domain), rest = binders[0], binders[1:]
        saved = self.context.get(var.name, _ABSENT)
        try:
            try:
                points = iter(self._points(domain))
            except Exception as exc:  # noqa: BLE001 - a domain with no points here
                yield _Unbound(exc)
                return
            while True:
                try:
                    point = next(points)
                except StopIteration:
                    break
                except Exception as exc:  # noqa: BLE001 - a domain that stopped giving points
                    yield _Unbound(exc)
                    break
                _step()
                self.context[var.name] = point
                here = unsure
                try:
                    if not self._admits(domain, polarity):
                        continue
                except Exception as exc:  # noqa: BLE001 - a refinement with no answer here
                    here = here or exc
                yield from self._every(rest, polarity, here)
        finally:
            if saved is _ABSENT:
                self.context.pop(var.name, None)
            else:
                self.context[var.name] = saved

    def _quantify(self, expr: Forall | Exists) -> bool:
        """A quantifier read as the rerun reads the generator it was written as
        (:func:`_quantify`).
        """
        settles = isinstance(expr, Exists)
        antecedent = self.polarity if settles else self.polarity.flipped()
        pending: Exception | None = None
        with closing(self._every(list(expr.binders), antecedent)) as points:
            for point in points:
                if isinstance(point, _Unbound):
                    pending = pending or point.reason
                    continue
                admitted: bool | Exception = True if point is None else point
                try:
                    if not self._holds(expr.guard, antecedent):
                        continue
                except Exception as exc:  # noqa: BLE001 - a guard with no answer here
                    admitted = admitted if admitted is not True else exc
                try:
                    self.visited_body = True
                    body = self._truth(expr.body)
                except Exception as exc:  # noqa: BLE001 - a body with no answer here
                    pending = pending or exc
                    continue
                if body != settles:
                    continue
                if admitted is True:
                    return settles
                pending = pending or admitted
        if pending is not None:
            raise pending
        return not settles

    def map_mixed_partial(self, expr: MixedPartial) -> Any:
        for argument in (expr.point, expr.x_order, expr.y_order):
            self.rec(argument)
        raise Undecided("mixed derivatives require a derivative certificate")

    def map_has_sum(self, expr: HasSum) -> Any:
        # Python reads both arguments before the convergence operation declines.
        self.rec(expr.series)
        self.rec(expr.limit)
        raise Undecided("a finite sample cannot determine convergence of a series")

    def map_lanky_sum(self, expr: SumTerm) -> Any:
        """Add the body over the guarded domain with Python's ``sum``, as :func:`_add` adds."""
        outcomes: list[tuple[str, Any]] | None = None
        values: list[Any] = []
        pending: Exception | None = None

        def record_err(tag: str, exc: Exception) -> None:
            nonlocal pending, outcomes
            pending = pending or exc
            if outcomes is None:
                outcomes = [("value", v) for v in values]
            outcomes.append((tag, type(exc).__name__))

        with closing(self._every(list(expr.binders), self.polarity)) as points:
            for point in points:
                if isinstance(point, _Unbound):
                    record_err("no points", point.reason)
                    continue
                try:
                    if point is not None:
                        raise point
                    admitted = self._holds(expr.guard, self.polarity)
                except Exception as exc:  # noqa: BLE001 - a guard with no answer here
                    record_err("no guard", exc)
                    continue
                if not admitted:
                    continue
                try:
                    self.visited_body = True
                    value = self.rec(expr.body)
                except Exception as exc:  # noqa: BLE001 - a body with no answer here
                    record_err("no value", exc)
                    continue
                if outcomes is not None:
                    outcomes.append(("value", value))
                values.append(value)
        if pending is not None:
            self.unsummed.append(outcomes if outcomes is not None else [])
            raise pending
        return builtins.sum(values)


def _compile_reading_quant(
    expr: Forall | Exists,
) -> Callable[[dict[str, Any], _Reading], bool]:
    settles = isinstance(expr, Exists)
    if not all(type(domain) is FinType for _var, domain in expr.binders):
        return lambda _ctx, reading, _e=expr: reading._quantify(_e)
    bound_fns = tuple((var.name, _compile_reading(dom.bound)) for var, dom in expr.binders)
    guard_fn = None if expr.guard is None else _compile_reading(expr.guard)
    body_fn = _compile_reading(expr.body)
    last = len(bound_fns) - 1

    def eval_quant(ctx: dict[str, Any], reading: _Reading) -> bool:
        state = _STATE.get()
        pending: Exception | None = None

        def loop(level: int) -> bool | None:
            nonlocal pending
            if level > last:
                admitted: bool | Exception = True
                if guard_fn is not None:
                    try:
                        if not _truth(guard_fn(ctx, reading)):
                            return None
                    except Exception as exc:  # noqa: BLE001
                        admitted = exc
                try:
                    reading.visited_body = True
                    bval = _truth(body_fn(ctx, reading))
                except Exception as exc:  # noqa: BLE001
                    pending = pending or exc
                    return None
                if bval != settles:
                    return None
                if admitted is True:
                    return settles
                pending = pending or admitted  # type: ignore[assignment]
                return None
            name, bfn = bound_fns[level]
            saved = ctx.get(name, _ABSENT)
            try:
                try:
                    n = int(bfn(ctx, reading))
                except Exception as exc:  # noqa: BLE001
                    pending = pending or exc
                    return None
                for pt in range(n):
                    if state is not None:
                        _step_state(state)
                    ctx[name] = pt
                    res = loop(level + 1)
                    if res is not None:
                        return res
            finally:
                if saved is _ABSENT:
                    ctx.pop(name, None)
                else:
                    ctx[name] = saved
            return None

        res = loop(0)
        if res is not None:
            return res
        if pending is not None:
            raise pending
        return not settles

    return eval_quant


def _compile_reading_sum(expr: SumTerm) -> Callable[[dict[str, Any], _Reading], Any]:
    if not all(type(domain) is FinType for _var, domain in expr.binders):
        return lambda _ctx, reading, _e=expr: reading.map_lanky_sum(_e)
    bound_fns = tuple((var.name, _compile_reading(dom.bound)) for var, dom in expr.binders)
    guard_fn = None if expr.guard is None else _compile_reading(expr.guard)
    body_fn = _compile_reading(expr.body)
    if len(bound_fns) == 1 and guard_fn is None:
        name0, bfn0 = bound_fns[0]

        def eval_sum1(ctx: dict[str, Any], reading: _Reading) -> Any:
            state = _STATE.get()
            values: list[Any] = []
            outcomes: list[tuple[str, Any]] | None = None
            pending: Exception | None = None
            saved = ctx.get(name0, _ABSENT)
            try:
                try:
                    n0 = int(bfn0(ctx, reading))
                except Exception as exc:  # noqa: BLE001
                    reading.unsummed.append([("no points", type(exc).__name__)])
                    raise
                for pt in range(n0):
                    if state is not None:
                        _step_state(state)
                    ctx[name0] = pt
                    try:
                        reading.visited_body = True
                        val = body_fn(ctx, reading)
                    except Exception as exc:  # noqa: BLE001
                        pending = pending or exc
                        if outcomes is None:
                            outcomes = [("value", v) for v in values]
                        outcomes.append(("no value", type(exc).__name__))
                        continue
                    if outcomes is not None:
                        outcomes.append(("value", val))
                    values.append(val)
            finally:
                if saved is _ABSENT:
                    ctx.pop(name0, None)
                else:
                    ctx[name0] = saved
            if pending is not None:
                reading.unsummed.append(outcomes if outcomes is not None else [])
                raise pending
            return builtins.sum(values)

        return eval_sum1

    last = len(bound_fns) - 1

    def eval_sum(ctx: dict[str, Any], reading: _Reading) -> Any:
        state = _STATE.get()
        values: list[Any] = []
        outcomes: list[tuple[str, Any]] | None = None
        pending: Exception | None = None

        def record_err(tag: str, exc: Exception) -> None:
            nonlocal pending, outcomes
            pending = pending or exc
            if outcomes is None:
                outcomes = [("value", v) for v in values]
            outcomes.append((tag, type(exc).__name__))

        def loop(level: int) -> None:
            if level > last:
                if guard_fn is not None:
                    try:
                        if not _truth(guard_fn(ctx, reading)):
                            return
                    except Exception as exc:  # noqa: BLE001
                        record_err("no guard", exc)
                        return
                try:
                    reading.visited_body = True
                    val = body_fn(ctx, reading)
                except Exception as exc:  # noqa: BLE001
                    record_err("no value", exc)
                    return
                if outcomes is not None:
                    outcomes.append(("value", val))
                values.append(val)
                return
            name, bfn = bound_fns[level]
            saved = ctx.get(name, _ABSENT)
            try:
                try:
                    n = int(bfn(ctx, reading))
                except Exception as exc:  # noqa: BLE001
                    record_err("no points", exc)
                    return
                for pt in range(n):
                    if state is not None:
                        _step_state(state)
                    ctx[name] = pt
                    loop(level + 1)
            finally:
                if saved is _ABSENT:
                    ctx.pop(name, None)
                else:
                    ctx[name] = saved

        loop(0)
        if pending is not None:
            reading.unsummed.append(outcomes if outcomes is not None else [])
            raise pending
        return builtins.sum(values)

    return eval_sum


_FAITHFUL_ARITH_OPS = {
    "tdiv": "_tdiv",
    "fdiv": "_fdiv",
    "mod": "_mod",
    "pow": "_pow",
    "lsh": "_lsh",
}
_FAITHFUL_ARITH_ENV = {
    "_tdiv": _TRUEDIV,
    "_fdiv": _FLOORDIV,
    "_mod": _MOD,
    "_pow": _POW,
    "_lsh": _LSHIFT,
}


def _compile_reading(expr: Any) -> Callable[[dict[str, Any], _Reading], Any]:
    """Compile a term for fast faithful Python-reading evaluation."""
    if not isinstance(expr, prim.ExpressionNode):
        return lambda _ctx, _reading, _v=expr: _v
    cls = _canonical_expr_type(expr)
    if cls is Forall or cls is Exists:
        return _compile_reading_quant(expr)
    if cls is SumTerm:
        return _compile_reading_sum(expr)
    if cls is LogicalAnd or cls is prim.LogicalAnd:
        subs = tuple(_compile_reading(c) for c in expr.children)
        return lambda ctx, r, _s=subs: _kleene(False, (lambda f=f: f(ctx, r) for f in _s))
    if cls is LogicalOr or cls is prim.LogicalOr:
        subs = tuple(_compile_reading(c) for c in expr.children)
        return lambda ctx, r, _s=subs: _kleene(True, (lambda f=f: f(ctx, r) for f in _s))
    if cls is LogicalNot or cls is prim.LogicalNot:
        sub = _compile_reading(expr.child)
        return lambda ctx, r, _f=sub: not _truth(_f(ctx, r))
    if cls is MixedPartial or cls is HasSum:
        return lambda _ctx, reading, _e=expr: reading.rec(_e)
    return _compile_expr_body(
        expr,
        exact=False,
        polarity=Polarity.POSITIVE,
        arg2="reading",
        sub_compiler=lambda node, _pol: _compile_reading(node),
        fallback_emit=lambda node, _pol, bind: f"reading.rec({bind(node, '_n')})",
        arith_ops=_FAITHFUL_ARITH_OPS,
        extra_env=_FAITHFUL_ARITH_ENV,
    )


def _sort_at(sort: Any, reading: _Reading) -> Any:
    """``sort`` as it is at the draw ``reading`` holds: its bounds and refinements evaluated."""
    if isinstance(sort, FinType):
        return FinType(reading.rec(sort.bound))
    if isinstance(sort, FnType):
        return FnType(_sort_at(sort.domain, reading), _sort_at(sort.codomain, reading))
    if isinstance(sort, Refined):
        return Refined(
            _sort_at(sort.base, reading), tuple(reading.rec(prop) for prop in sort.props)
        )
    if isinstance(sort, SumType):
        return SumType(tuple(_sort_at(piece, reading) for piece in sort.pieces))
    if isinstance(sort, prim.ExpressionNode):
        return reading.rec(sort)
    return sort


def _value_at(value: Any, reading: _Reading) -> Any:
    """A term or a type read at the draw; anything else as it is."""
    if isinstance(value, LankyType):
        return _sort_at(value, reading)
    if isinstance(value, prim.ExpressionNode):
        return reading.rec(value)
    return value


def _holds_term(value: Any) -> bool:
    """Whether ``value`` is a term, or a type or container that holds one."""
    if isinstance(value, prim.ExpressionNode):
        return True
    if isinstance(value, FinType):
        return _holds_term(value.bound)
    if isinstance(value, FnType):
        return _holds_term(value.domain) or _holds_term(value.codomain)
    if isinstance(value, Refined):
        return _holds_term(value.base) or any(_holds_term(prop) for prop in value.props)
    if isinstance(value, SumType):
        return any(_holds_term(piece) for piece in value.pieces)
    if isinstance(value, tuple | list | set | frozenset):
        return any(_holds_term(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_term(item) for item in (*value.keys(), *value.values()))
    return False


# }}}


# {{{ the draws


@dataclass(frozen=True)
class _Extent:
    """The integers a claim's draws take besides the corners, and how large a size may be."""

    written: tuple[int, ...] = ()
    sizes: frozenset[str] = frozenset()
    largest: int = SIZE_POINTS


class _Samples:
    """The finite sample each sort iterates at one draw, the same for both readings."""

    def __init__(self, rng: random.Random, extent: _Extent | None = None) -> None:
        self.rng = rng
        self.extent = extent or _Extent()
        self.drawn: list[tuple[Any, list[Any]]] = []

    def __call__(self, sort: Any) -> list[Any]:
        """The sample of ``sort``, or of what it refines."""
        while isinstance(sort, Refined):
            sort = sort.base
        for seen, points in self.drawn:
            if seen is sort or (isinstance(seen, Sort) and seen == sort):
                return points
        if not isinstance(sort, Sort) or sort.name not in SAMPLED_SORTS:
            raise Unsampleable(f"no sampler for {sort!r}")
        points = list(_SMALL[sort.name])
        if sort.name not in ("Bool", "Prop"):
            drawn = [_python(sample_value(sort, self.rng, {})) for _ in range(SORT_POINTS)]
            written = [
                _at(value, sort.name)
                for value in self.extent.written
                if sort.name in ("Real", "Complex") or abs(value) <= self.extent.largest
            ]
            for point in (*drawn, *written):
                if point is None:
                    continue
                if not any(type(point) is type(seen) and point == seen for seen in points):
                    points.append(point)
        self.drawn.append((sort, points))
        return points

    def described(self) -> dict[str, list[Any]]:
        """The samples drawn, by sort, as a reason shows them."""
        return {str(sort): list(points) for sort, points in self.drawn}


def _at(value: int, sort: str) -> Any:
    """The written integer ``value`` as a value of the sort named ``sort``, or ``None``."""
    if sort == "Nat":
        return abs(value)
    if sort == "Int":
        return value
    if sort == "Real":
        return Fraction(value)
    if sort == "Complex":
        return complex(value)
    return None


class _Corners(random.Random):
    """A stand-in for the tester's random source that gives small values and domain ends."""

    def __init__(self, k: int) -> None:
        super().__init__(k)
        self.k = k

    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:  # type: ignore[override]
        """The ``k``-th value of the range in the order the class docstring gives."""
        if stop is None:
            start, stop = 0, start
        size = stop - start
        if size <= 0:
            raise ValueError(f"empty range for randrange({start}, {stop})")
        wanted = self.k % size
        seen: list[int] = []
        order = itertools.chain(
            (0, 1, -1, stop - 1, start),
            itertools.chain.from_iterable((m, -m) for m in itertools.count(2)),
        )
        for value in order:
            if start <= value < stop and value not in seen:
                seen.append(value)
                if len(seen) > wanted:
                    return value
        raise AssertionError("unreachable: the order reaches every integer")

    def random(self) -> float:
        """``0`` at an even ``k`` and ``0.75`` at an odd one."""
        return 0.0 if self.k % 2 == 0 else 0.75


class _Pinned(random.Random):
    """A stand-in for the tester's random source that draws every value at one written integer."""

    def __init__(self, value: int, extent: _Extent) -> None:
        super().__init__(value)
        self.value = value
        self.extent = extent

    def at(self, sort: Sort, size: bool) -> Any:
        """The value of ``sort``, a sort the tester samples, for a variable or an entry."""
        if sort.name in ("Bool", "Prop"):
            return self.value % 2 == 1
        value = self.value
        if size:
            value = max(-self.extent.largest, min(value, self.extent.largest))
        return _at(value, sort.name)

    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:  # type: ignore[override]
        """The value of the range nearest to the written integer."""
        if stop is None:
            start, stop = 0, start
        if stop <= start:
            raise ValueError(f"empty range for randrange({start}, {stop})")
        return max(start, min(self.value, stop - 1))

    def random(self) -> float:
        """``0``, whatever the value."""
        return 0.0


class DrawnFamily(PointFamily):
    """A family drawn point by point for both readings of an annotation."""

    def __init__(
        self,
        domain: Any,
        codomain: Any,
        source: random.Random,
        context: dict[str, Any],
        name: str,
        size: bool = False,
    ) -> None:
        super().__init__(
            domain, codomain, name,
            lambda point: (
                not _is_truth(point) and isinstance(point, numbers.Number)
                and in_sort(point, domain, context)
            ),
            lambda: _draw(codomain, source, context, size=size),
        )

    def __repr__(self) -> str:
        """Print as the values drawn so far, by point."""
        return f"DrawnFamily({_described(self.values)!r})"


def _python(value: Any) -> Any:
    """A drawn value as Python computes with it."""
    if isinstance(value, ComplexValue):
        return complex(float(value.real), float(value.imag))
    return value


def _draw(
    sort: Any,
    source: random.Random,
    context: dict[str, Any],
    name: str | None = None,
    size: bool = False,
) -> Any:
    """One value of ``sort`` for the comparison, drawn as the tester draws it where it can."""
    if isinstance(sort, FnType):
        codomain = _unrefined(sort.codomain)
        domain = _unrefined(sort.domain)
        if isinstance(domain, FinType):
            bound = int(evaluate(domain.bound, context))
            if bound < 0:
                raise SkipSample(f"{domain} has a negative size")
            if isinstance(source, _Pinned) and bound > WALK_POINTS:
                raise SkipSample(f"{domain} has {bound} points, too many to draw a family over")
            return Table(
                [_draw(codomain, source, context, size=size) for _ in range(bound)],
                name=name or "a family",
                codomain=codomain,
            )
        return DrawnFamily(domain, codomain, source, dict(context), name or "a family", size)
    if isinstance(source, _Pinned):
        base = _unrefined(sort)
        if isinstance(base, Sort) and base.name in SAMPLED_SORTS:
            return source.at(base, size)
        return _python(sample_value(base, source, context))
    if isinstance(sort, Refined):
        if name is not None:
            try:
                return _python(sample_value(sort, source, context, name))
            except SkipSample:
                pass
        return _draw(sort.base, source, context, name)
    return _python(sample_value(sort, source, context, name))


def _described(value: Any) -> Any:
    """A drawn value as a counterexample shows it: a family as its values."""
    if isinstance(value, Table):
        return [_described(item) for item in value.values]
    if isinstance(value, DrawnFamily):
        return {_key(point): _described(item) for point, item in value.values.items()}
    return value


def _key(point: Any) -> Any:
    """A point of a drawn family as a counterexample's key: an ``int`` as it is, else its text."""
    return point if isinstance(point, int) and not _is_truth(point) else str(point)


@dataclass
class _Draw:
    """One draw: its label, the values of the variables, and the samples of the sorts."""

    label: str
    context: dict[str, Any]
    samples: _Samples
    counted: bool = False


def _draws(
    variables: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any],
    extent: _Extent | None = None,
) -> Iterator[Any]:
    """The draws to compare at, corner draws first; for one that could not be made, why not."""
    extent = extent or _Extent()
    ordered = sampling_order(variables)
    sorts = dict(ordered)
    rng = random.Random(SEED)
    sources: list[tuple[str, random.Random]] = [
        (f"corner {k}", _Corners(k))
        for k in range(_faithful_attr("CORNERS", CORNERS) if ordered else 1)
    ]
    if ordered:
        sources += [(f"written {value}", _Pinned(value, extent)) for value in extent.written]
    made = 0
    attempt = 0
    samples_limit = _faithful_attr("SAMPLES", SAMPLES)
    while sources or (ordered and made < samples_limit and attempt < samples_limit * ATTEMPTS):
        if sources:
            label, source = sources.pop(0)
        else:
            label, source = f"draw {attempt}", rng
            attempt += 1
        samples = _Samples(random.Random(f"{SEED}:{label}"), extent)
        context: dict[str, Any] = {}
        try:
            for name, sort in ordered:
                context[name] = _draw(sort, source, context, name, size=name in extent.sizes)
            satisfy_hypotheses(hypotheses, context, sorts, samples)
        except Exception as exc:  # noqa: BLE001 - a draw that cannot be made is skipped
            yield str(exc) or type(exc).__name__
            continue
        if label.startswith("draw"):
            made += 1
        # a written integer reaches the samples of the sorts at every draw
        yield _Draw(label, context, samples, counted=bool(extent.written))


#: How deep the functions an annotation calls are read for the integers they hold.
_CALL_DEPTH = 3

#: How many items of a module-level container are read for the integers they hold.
_CONTAINER_ITEMS = 256


def _written(codes: Sequence[Any], namespace: dict[str, Any]) -> tuple[int, ...]:
    """The integers written in a claim and next to them, to draw at, nearest to zero first."""
    found: set[int] = set()
    seen: set[int] = set()

    def take(value: Any) -> None:
        if isinstance(value, bool):
            return
        if isinstance(value, int):
            found.add(value)
        elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
            found.add(int(value))
        elif isinstance(value, Fraction) and value.denominator == 1:
            found.add(int(value))

    def read_code(code: types.CodeType, globals_: dict[str, Any], depth: int) -> None:
        if id(code) in seen:
            return
        seen.add(id(code))
        for constant in code.co_consts:
            if isinstance(constant, types.CodeType):
                read_code(constant, globals_, depth)
            elif isinstance(constant, tuple | frozenset):
                for item in constant:
                    take(item)
            else:
                take(constant)
        for name in code.co_names:
            read_object(globals_.get(name), depth)

    def read_object(value: Any, depth: int) -> None:
        if value is None or isinstance(value, bool) or id(value) in seen:
            return
        if isinstance(value, int | float | Fraction):
            take(value)
            return
        seen.add(id(value))
        function = getattr(value, "__wrapped__", value)
        if isinstance(function, types.FunctionType):
            # lanky's own functions, such as lanky.sum, hold no value of the claim's;
            # a checked file's module is named lanky_checked_..., which is not one
            if depth >= _CALL_DEPTH or str(function.__module__).split(".")[0] == "lanky":
                return
            read_code(function.__code__, function.__globals__, depth + 1)
            for default in function.__defaults__ or ():
                take(default)
            for cell in function.__closure__ or ():
                try:
                    read_object(cell.cell_contents, depth + 1)
                except ValueError:  # an empty cell
                    pass
        elif isinstance(value, dict) and len(value) <= _CONTAINER_ITEMS:
            for key, item in value.items():
                take(key)
                take(item)
        elif isinstance(value, list | tuple | set | frozenset) and len(value) <= _CONTAINER_ITEMS:
            for item in value:
                take(item)

    for code in codes:
        read_code(code, namespace, 0)
    near = {c + step for c in found for step in (-1, 0, 1)}
    kept = sorted(
        (v for v in near if (v > MAX_NAT or v < -1) and abs(v) <= WRITTEN_MAX),
        key=lambda v: (abs(v), v < 0),
    )
    return tuple(kept[:WRITTEN])


def _extent(theorem: Any, codes: Sequence[Any], namespace: dict[str, Any]) -> _Extent:
    """What the claim's draws take besides the corners (see :class:`_Extent`)."""
    sizes, depth = walk_shape(
        theorem.variables, (prop for _, prop in theorem.hypotheses), theorem.goal
    )
    largest = max(MAX_NAT + 1, int(SIZE_POINTS ** (1 / depth))) if depth else SIZE_POINTS
    return _Extent(_written(codes, namespace), frozenset(sizes), largest)


# }}}
