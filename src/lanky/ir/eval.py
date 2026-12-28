"""Concrete, exact-interval, and compiled evaluation for IR terms."""

from __future__ import annotations

import builtins
import dataclasses
import operator
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

from lanky._term_ops import override
from lanky.ir.errors import (
    _EXACT,
    _OPEN,
    Polarity,
    Undecided,
    UnknownVariableError,
    UnorderedComplex,
    UnsupportedExpressionError,
    _base_domain,
    _intervals,
    _prelude_types,
    _refined_type,
    conjoin,
    disjoin,
)
from lanky.ir.nodes import (
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Term,
    Var,
    _canonical_expr_type,
)
from lanky.ir.pretty import render
from lanky.ir.trace import elementary_value

__all__ = [
    "LankyEvaluationMapper",
    "OpenPoint",
    "UnknownVariableError",
    "binder_assignments",
    "compile_eval",
    "count_walk_points",
    "counted_points",
    "evaluate",
    "truth_value",
]


# {{{ evaluation at concrete values


def truth_value(value: Any, prop: Any) -> bool:
    """Return ``value`` as a ``bool`` (accepting ``numpy.bool_``), or raise ``TypeError``."""
    if type(value) is bool:
        return value
    if isinstance(value, bool):
        return value
    import numpy

    if isinstance(value, numpy.bool_):
        return bool(value)
    raise TypeError(
        f"{render(prop)} is not a proposition: it evaluates to {value!r}, which "
        f"is a {type(value).__name__} and not a truth value"
    )



class _Walk:
    """What one walk over a quantifier's binders met."""

    def __init__(self) -> None:
        self.sampled: list[Any] = []
        self.visited = 0
        self.reached = 0
        self.unsure = 0

    def drew(self, domain: Any) -> None:
        """Record that points were drawn from ``domain``."""
        if not any(seen is domain for seen in self.sampled):
            self.sampled.append(domain)

    def names(self) -> str:
        """The sampled domains, as a reason names them."""
        return ", ".join(str(domain) for domain in self.sampled)


@dataclasses.dataclass(frozen=True, eq=False)
class OpenPoint:
    """A point of a quantifier's walk that the values in hand put neither in its domain nor out."""

    reason: Exception
    bound: bool = True


#: The nodes that say where their operands stand (see :class:`Polarity`). Every
#: other node uses the values below it as values.
_POLAR = (LogicalAnd, LogicalOr, LogicalNot, Forall, Exists)

#: A comparison's operator, as the function Python applies for it.
_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


def _where(polarity: Polarity) -> str:
    """Where a proposition that does not stand ``POSITIVE`` stands, for a reason."""
    if polarity is Polarity.NEGATIVE:
        return (
            "the statement assumes or denies it (a hypothesis, a guard or a "
            "refinement, or under a negation)"
        )
    return (
        "its truth value is used as a value (inside a sum, a comparison or "
        "an arithmetic operation)"
    )


_MAP_METHOD_NAMES: dict[type, str] = {
    Var: "map_variable",
    Add: "map_sum",
    Product: "map_product",
    Quotient: "map_quotient",
    FloorDiv: "map_floor_div",
    Remainder: "map_remainder",
    Power: "map_power",
    BitwiseXor: "map_bitwise_xor",
    LeftShift: "map_left_shift",
    RightShift: "map_right_shift",
    Call: "map_call",
    Subscript: "map_subscript",
    Comparison: "map_comparison",
    LogicalAnd: "map_logical_and",
    LogicalOr: "map_logical_or",
    LogicalNot: "map_logical_not",
    Forall: "map_forall",
    Exists: "map_exists",
    Sum: "map_lanky_sum",
    MixedPartial: "map_mixed_partial",
    HasSum: "map_has_sum",
    Abs: "map_abs",
    Extremum: "map_extremum",
    Elementary: "map_elementary",
    OpaqueCall: "map_opaque_call",
    tuple: "map_tuple",
}


class LankyEvaluationMapper:
    """Native direct-dispatch evaluator for Lanky IR terms at concrete values."""

    def __init__(
        self,
        context: dict[str, Any],
        sampler: Callable[[Any], Iterable[Any]] | None = None,
        polarity: Polarity = Polarity.POSITIVE,
    ) -> None:
        self.context: dict[str, Any] = context
        self.sampler = sampler
        #: Where the node being evaluated stands in the statement.
        self.polarity = polarity
        #: Whether numbers are read exactly (see :func:`exact_reading`).
        self.exact = _EXACT.get()

    def _dispatch(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        cls = _canonical_expr_type(expr)
        method_name = _MAP_METHOD_NAMES.get(cls)
        if method_name is not None:
            return getattr(self, method_name)(expr, *args, **kwargs)
        if not isinstance(expr, Term):
            return self.map_constant(expr)
        return self.map_foreign(expr, *args, **kwargs)

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """Evaluate ``expr`` at ``self.polarity`` (``MIXED`` below value nodes)."""
        if not args and not kwargs and type(self) is LankyEvaluationMapper:
            if not isinstance(expr, Term):
                return _intervals().exact(expr) if self.exact else expr
            return _eval_cached(expr, self.context, self.sampler, self.polarity, self.exact)
        if (
            self.polarity is Polarity.MIXED
            or isinstance(expr, _POLAR)
            or isinstance(expr, Comparison)
            or not isinstance(expr, Term)
        ):
            return self._dispatch(expr, *args, **kwargs)
        return self._at(Polarity.MIXED, expr)

    __call__ = rec

    def _at(self, polarity: Polarity, expr: Any) -> Any:
        """Evaluate ``expr`` standing at ``polarity``."""
        saved, self.polarity = self.polarity, polarity
        try:
            return self.rec(expr)
        finally:
            self.polarity = saved

    @staticmethod
    def is_exhaustive(domain: Any) -> bool:
        """Whether walking this domain visits every one of its points."""
        return getattr(_base_domain(domain), "points", None) is not None

    def _points(self, domain: Any) -> Iterable[Any]:
        """The concrete points of one binder domain, before any refinement."""
        base = _base_domain(domain)
        points = getattr(base, "points", None)
        if points is not None:
            return points(self.rec)
        if self.sampler is not None:
            return self.sampler(base)
        raise ValueError(
            f"this speaks of infinitely many values of {domain}, so Python cannot compute it; "
            "lanky check says what is known about it"
        )

    def _admits(self, domain: Any, polarity: Polarity) -> bool:
        """Whether the point just bound is a point of ``domain``."""
        if not isinstance(domain, _refined_type()):
            return True
        # One conjunction, read three-valued (conjoin): a proposition that
        # rejects the point settles it, whatever an earlier one could not answer.
        return conjoin(
            [
                lambda: self._admits(domain.base, polarity),
                *(lambda p=p: self._truth_at(polarity, p) for p in domain.props),
            ]
        )

    def assignments(
        self,
        binder_list: Sequence[tuple[Var, Any]],
        refinements: Polarity | None = None,
    ) -> Iterator[None]:
        """Bind every binder in turn, yielding once per assignment."""
        if refinements is None:
            refinements = self.polarity.flipped()
        return self._walk(list(binder_list), refinements, _Walk())

    def _walk(
        self,
        binder_list: Sequence[tuple[Var, Any]],
        refinements: Polarity,
        walk: _Walk,
        keep_open: bool = False,
        unsure: Exception | None = None,
    ) -> Iterator[OpenPoint | None]:
        """The walk :meth:`assignments` describes, recording what it drew in ``walk``."""
        if not binder_list:
            yield None if unsure is None else OpenPoint(unsure)
            return
        (var, domain), rest = binder_list[0], binder_list[1:]
        saved = self.context.get(var.name, _UNSET)
        try:
            try:
                points = self._points(domain)
            except _OPEN as exc:
                if not keep_open:
                    raise
                yield OpenPoint(unsure or exc, bound=False)
                return
            if not self.is_exhaustive(domain):
                walk.drew(domain)
            for point in counted_points(points):
                self.context[var.name] = point
                here = unsure
                try:
                    if not self._admits(domain, refinements):
                        continue
                except _OPEN as exc:
                    if not keep_open:
                        raise
                    here = here or exc
                yield from self._walk(rest, refinements, walk, keep_open, here)
        finally:
            if saved is _UNSET:
                self.context.pop(var.name, None)
            else:
                self.context[var.name] = saved

    def guarded_assignments(self, expr: Forall | Exists) -> Iterator[OpenPoint | None]:
        """Bind a quantifier's binders at each point of its guarded domain."""
        universal = isinstance(expr, Forall)
        antecedent = self.polarity.flipped() if universal else self.polarity
        walk = _Walk()
        with closing(
            self._walk(list(expr.binders), antecedent, walk, keep_open=True)
        ) as points:
            for unsure in points:
                if unsure is not None and not unsure.bound:
                    walk.unsure += 1
                    yield unsure
                    continue
                if unsure is None:
                    walk.visited += 1
                try:
                    if not self._holds(expr.guard, antecedent):
                        continue
                except _OPEN as exc:
                    unsure = unsure or OpenPoint(exc)
                if unsure is None:
                    walk.reached += 1
                else:
                    walk.unsure += 1
                yield unsure
        if not walk.sampled:
            return
        if universal:
            _decline_sampled_pass(expr, walk, self.polarity)
            return
        raise Undecided(
            f"no witness was drawn for {render(expr)}, and {walk.names()} is "
            "sampled rather than enumerated, so the statement is undecided "
            "here rather than false"
        )

    def _holds(self, expr: Any, polarity: Polarity) -> bool:
        """Whether a guard holds under the current assignment, standing at ``polarity``."""
        return expr is None or self._truth_at(polarity, expr)

    def _truth(self, expr: Any) -> bool:
        """Evaluate a proposition, refusing a value that is not a truth value."""
        return truth_value(self.rec(expr), expr)

    def _truth_at(self, polarity: Polarity, expr: Any) -> bool:
        """Evaluate a proposition standing at ``polarity``, as :meth:`_truth` does."""
        return truth_value(self._at(polarity, expr), expr)

    def map_variable(self, expr: Var) -> Any:
        try:
            return self.context[expr.name]
        except KeyError:
            raise UnknownVariableError(expr.name) from None

    def map_sum(self, expr: Add) -> Any:
        if not expr.children:
            return 0
        acc = self.rec(expr.children[0])
        for child in expr.children[1:]:
            acc = acc + self.rec(child)
        return acc

    def map_product(self, expr: Product) -> Any:
        if not expr.children:
            return 1
        acc = self.rec(expr.children[0])
        for child in expr.children[1:]:
            acc = acc * self.rec(child)
        return acc

    def map_floor_div(self, expr: FloorDiv) -> Any:
        return self.rec(expr.numerator) // self.rec(expr.denominator)

    def map_remainder(self, expr: Remainder) -> Any:
        return self.rec(expr.numerator) % self.rec(expr.denominator)

    def map_bitwise_xor(self, expr: BitwiseXor) -> Any:
        acc = self.rec(expr.children[0])
        for child in expr.children[1:]:
            acc = acc ^ self.rec(child)
        return acc

    def map_left_shift(self, expr: LeftShift) -> Any:
        return self.rec(expr.shiftee) << self.rec(expr.shift)

    def map_right_shift(self, expr: RightShift) -> Any:
        return self.rec(expr.shiftee) >> self.rec(expr.shift)

    def map_call(self, expr: Call) -> Any:
        return self.rec(expr.function)(*(self.rec(p) for p in expr.parameters))

    def map_subscript(self, expr: Subscript) -> Any:
        return self.rec(expr.aggregate)[self.rec(expr.index)]

    def map_tuple(self, expr: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(self.rec(item) for item in expr)

    def map_logical_and(self, expr: LogicalAnd) -> bool:
        """Every operand, left to right, stopping at the first false one."""
        return conjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_or(self, expr: LogicalOr) -> bool:
        """Some operand, left to right, stopping at the first true one."""
        return disjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_not(self, expr: LogicalNot) -> bool:
        """The negation of the operand, which stands opposite to it."""
        return not self._truth_at(self.polarity.flipped(), expr.child)

    def map_forall(self, expr: Forall) -> Any:
        """True when the body holds at every point of the guarded domain."""
        return self._quantify(expr)

    def map_exists(self, expr: Exists) -> Any:
        """True when the body holds somewhere in the guarded domain."""
        return self._quantify(expr)

    def _quantify(self, expr: Forall | Exists) -> bool:
        """Read a quantifier's points as one conjunction or one disjunction, three-valued."""
        settles = isinstance(expr, Exists)
        pending: Exception | None = None
        try:
            with closing(self.guarded_assignments(expr)) as points:
                for unsure in points:
                    if unsure is not None and not unsure.bound:
                        pending = pending or unsure.reason
                        continue
                    try:
                        body = self._truth(expr.body)
                    except _OPEN as exc:
                        pending = pending or exc
                        continue
                    if body != settles:
                        continue
                    if unsure is None:
                        return settles
                    pending = pending or unsure.reason
        except Undecided:
            if pending is None:
                raise
        if pending is not None:
            raise pending
        return not settles

    def map_mixed_partial(self, expr: MixedPartial) -> Any:
        raise Undecided("mixed derivatives require a derivative certificate")

    def map_has_sum(self, expr: HasSum) -> Any:
        raise Undecided("a finite sample cannot determine convergence of a series")

    def map_lanky_sum(self, expr: Sum) -> Any:
        """Add the body over the guarded domain."""
        total: Any = 0
        walk = _Walk()
        with closing(self._walk(list(expr.binders), self.polarity, walk)) as points:
            for _ in points:
                _decline_sampled_sum(expr, walk)
                if self._holds(expr.guard, self.polarity):
                    total = total + self.rec(expr.body)
        _decline_sampled_sum(expr, walk)
        return total

    def map_abs(self, expr: Abs) -> Any:
        """Absolute value of the operand."""
        return builtins.abs(self.rec(expr.operand))

    def map_extremum(self, expr: Extremum) -> Any:
        """The larger or the smaller of the arguments' values, as Python's ``max`` or ``min``."""
        values = [self.rec(argument) for argument in expr.arguments]
        return getattr(builtins, expr.function)(values)

    def map_opaque_call(self, expr: OpaqueCall) -> Any:
        return expr.symbol.value(tuple(self.rec(arg) for arg in expr.arguments), exact=self.exact)

    def map_elementary(self, expr: Elementary) -> Any:
        """The function at the value of its argument, as :func:`elementary_value` has it."""
        value = self.rec(expr.argument)
        if self.exact:
            return _intervals().elementary(expr.function, value)
        return elementary_value(expr.function, value)

    def map_constant(self, expr: Any) -> Any:
        """A number is its own value; in the exact reading a float is the rational it holds."""
        if self.exact:
            return _intervals().exact(expr)
        return expr

    def map_quotient(self, expr: Quotient) -> Any:
        """True division; in the exact reading, two integers divide to a fraction."""
        numerator, denominator = self.rec(expr.numerator), self.rec(expr.denominator)
        if self.exact:
            return _intervals().quotient(numerator, denominator)
        return numerator / denominator

    def map_power(self, expr: Power) -> Any:
        """A power; in the exact reading, as :func:`lanky.intervals.power` takes it."""
        base, exponent = self.rec(expr.base), self.rec(expr.exponent)
        if self.exact:
            return _intervals().power(base, exponent)
        return base**exponent

    def map_comparison(self, expr: Comparison) -> Any:
        """Compare the two sides, which are values and stand ``MIXED``."""
        left = self._at(Polarity.MIXED, expr.left)
        right = self._at(Polarity.MIXED, expr.right)
        if self.exact:
            intervals = _intervals()
            if isinstance(left, intervals.NUMBER_TYPES) or isinstance(
                right, intervals.NUMBER_TYPES
            ):
                answer = intervals.compare(expr.operator, left, right)
                if answer is not NotImplemented:
                    return self._settle(expr, answer, left, right)
        try:
            return _COMPARISONS[expr.operator](left, right)
        except TypeError as exc:
            if expr.operator not in ("==", "!=") and (
                isinstance(left, complex) or isinstance(right, complex)
            ):
                raise UnorderedComplex(str(exc)) from exc
            raise

    def _settle(self, expr: Comparison, answer: bool | None, left: Any, right: Any) -> bool:
        """Resolve an interval comparison answer at ``self.polarity``."""
        return _settle_exact(expr, self.polarity, answer, left, right)

    def map_foreign(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """Handle non-builtin values or raise :class:`UnsupportedExpressionError`."""
        if isinstance(expr, Fraction):
            return expr
        if not isinstance(expr, Term):
            return _intervals().exact(expr) if self.exact else expr
        raise UnsupportedExpressionError(f"cannot handle expression of type {type(expr).__name__}")


class _Unset:
    """Sentinel for "this name had no value before the binder bound it"."""


_UNSET = _Unset()


def _decline_sampled_pass(expr: Forall, walk: _Walk, polarity: Polarity) -> None:
    """Decline a universal that met no counterexample among draws, where that is no answer."""
    names = walk.names()
    if not walk.reached:
        if walk.visited:
            missed = f"passed the guard {render(expr.guard)}"
        elif any(isinstance(domain, _refined_type()) for domain in walk.sampled):
            missed = "satisfied its refinement"
        else:
            missed = "reached a point of its domain"
        if walk.unsure:
            # the body was read at a draw the guard or a refinement had no
            # answer at, which is no point of the guarded domain for certain
            missed, looked = f"{missed} for certain", "held at no point known to be in its domain"
        else:
            looked = "was evaluated at no point"
        raise Undecided(
            f"no draw of {names} {missed}, so {render(expr)} {looked}, which is "
            "not evidence that it holds"
        )
    if polarity is Polarity.POSITIVE:
        return
    raise Undecided(
        f"{render(expr)} held at every draw of {names}, which is evidence that "
        f"it holds and not proof, and it stands where {_where(polarity)}, which "
        "needs a certain answer, so the statement is undecided here"
    )


def _decline_sampled_sum(expr: Sum, walk: _Walk) -> None:
    """Decline a sum whose walk drew from a sampled domain."""
    if walk.sampled:
        raise Undecided(
            f"{render(expr)} adds up over {walk.names()}, which is sampled "
            "rather than enumerated, and a sum over draws is not the sum over "
            "the domain, so the statement is undecided here"
        )


# A property draw counts actual binder visits and table entries. Other readers
# use the same domains without changing their evaluation semantics.
_POINT_COUNTER: ContextVar[Callable[[], None] | None] = ContextVar(
    "lanky_point_counter", default=None
)


def count_walk_points(counter: Callable[[], None]) -> Any:
    return override(_POINT_COUNTER, counter)


def counted_points(points: Iterable[Any]) -> Iterable[Any]:
    counter = _POINT_COUNTER.get()
    if counter is None:
        return points

    def walk() -> Iterator[Any]:
        for point in points:
            counter()
            yield point

    return walk()


def binder_assignments(
    binder_list: Sequence[tuple[Var, Any]],
    context: dict[str, Any],
    sampler: Callable[[Any], Iterable[Any]] | None = None,
) -> Iterator[None]:
    """Yield once per assignment of ``binder_list``, binding them in ``context``."""
    yield from LankyEvaluationMapper(context, sampler).assignments(list(binder_list))


def _settle_exact(
    expr: Comparison, polarity: Polarity, answer: bool | None, left: Any, right: Any
) -> bool:
    """Resolve an interval comparison answer at ``polarity``."""
    if answer is not None:
        return answer
    intervals = _intervals()
    sides = f"{intervals.describe(left)} and {intervals.describe(right)}"
    if expr.operator != "==":
        raise Undecided(
            f"the two sides of {render(expr)} are enclosed at this draw in {sides}, "
            "which overlap, so the enclosures neither prove it nor refute it, and "
            "the statement is undecided here"
        )
    if polarity is not Polarity.POSITIVE:
        raise Undecided(
            f"the two sides of {render(expr)} agree to within their enclosures at "
            f"this draw, {sides}, which is evidence that they are equal and not "
            f"proof, and the equality stands where {_where(polarity)}, which "
            "needs a certain answer, so the statement is undecided here"
        )
    if not intervals.agree(left, right):
        raise Undecided(
            f"the two sides of {render(expr)} are enclosed at this draw in {sides}, "
            f"which overlap but are wider than {intervals.AGREEMENT} bits of their "
            "size, too wide for the agreement to be evidence, so the statement is "
            "undecided here"
        )
    return True


def _exact_quot(numerator: Any, denominator: Any) -> Any:
    if type(numerator) is int and type(denominator) is int:
        return Fraction(numerator, denominator)
    return _intervals().quotient(numerator, denominator)


def _exact_pow(base: Any, exponent: Any) -> Any:
    if type(exponent) is int and (type(base) is int or type(base) is Fraction):
        if type(base) is int and exponent < 0:
            return Fraction(base) ** exponent
        return base**exponent
    return _intervals().power(base, exponent)


def _exact_cmp(
    op_fn: Callable[[Any, Any], Any],
    op_str: str,
    expr: Comparison,
    polarity: Polarity,
    left: Any,
    right: Any,
) -> Any:
    tl, tr = type(left), type(right)
    if (tl is int or tl is Fraction) and (tr is int or tr is Fraction):
        return op_fn(left, right)
    intervals = _intervals()
    if isinstance(left, intervals.NUMBER_TYPES) or isinstance(right, intervals.NUMBER_TYPES):
        answer = intervals.compare(op_str, left, right)
        if answer is not NotImplemented:
            return _settle_exact(expr, polarity, answer, left, right)
    try:
        return op_fn(left, right)
    except TypeError as exc:
        if op_str not in ("==", "!=") and (
            isinstance(left, complex) or isinstance(right, complex)
        ):
            raise UnorderedComplex(str(exc)) from exc
        raise


def _ord_cmp(op_fn: Callable[[Any, Any], Any], left: Any, right: Any) -> Any:
    try:
        return op_fn(left, right)
    except TypeError as exc:
        if isinstance(left, complex) or isinstance(right, complex):
            raise UnorderedComplex(str(exc)) from exc
        raise


def _eval_direct(
    expr: Any, context: dict[str, Any], sampler: Any, polarity: Polarity, exact: bool
) -> Any:
    """Native direct ``type(node)`` dispatch evaluator."""
    cls = _canonical_expr_type(expr)
    if cls is int or cls is bool or cls is Fraction:
        return expr
    if cls is Var:
        try:
            return context[expr.name]
        except KeyError:
            raise UnknownVariableError(expr.name) from None
    if cls is float or cls is complex:
        return _intervals().exact(expr) if exact else expr
    if cls is Add:
        children = expr.children
        if not children:
            return 0
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc + _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if cls is Product:
        children = expr.children
        if not children:
            return 1
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc * _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if cls is Comparison:
        left = _eval_direct(expr.left, context, sampler, Polarity.MIXED, exact)
        right = _eval_direct(expr.right, context, sampler, Polarity.MIXED, exact)
        op_fn = _COMPARISONS[expr.operator]
        if exact:
            return _exact_cmp(op_fn, expr.operator, expr, polarity, left, right)
        if expr.operator in ("==", "!="):
            return op_fn(left, right)
        return _ord_cmp(op_fn, left, right)
    if cls is Subscript:
        agg = _eval_direct(expr.aggregate, context, sampler, Polarity.MIXED, exact)
        idx = _eval_direct(expr.index, context, sampler, Polarity.MIXED, exact)
        return agg[idx]
    if cls is Call:
        fn = _eval_direct(expr.function, context, sampler, Polarity.MIXED, exact)
        params = expr.parameters
        if len(params) == 1:
            return fn(_eval_direct(params[0], context, sampler, Polarity.MIXED, exact))
        return fn(*(_eval_direct(p, context, sampler, Polarity.MIXED, exact) for p in params))
    if cls is FloorDiv:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return num // den
    if cls is Remainder:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return num % den
    if cls is Quotient:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return _exact_quot(num, den) if exact else num / den
    if cls is Power:
        base = _eval_direct(expr.base, context, sampler, Polarity.MIXED, exact)
        exp_val = _eval_direct(expr.exponent, context, sampler, Polarity.MIXED, exact)
        return _exact_pow(base, exp_val) if exact else base**exp_val
    if cls is LogicalAnd:
        pending: Exception | None = None
        for child in expr.children:
            try:
                val = _eval_direct(child, context, sampler, polarity, exact)
                if type(val) is not bool:
                    val = truth_value(val, child)
                if not val:
                    return False
            except _OPEN as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending
        return True
    if cls is LogicalOr:
        pending = None
        for child in expr.children:
            try:
                val = _eval_direct(child, context, sampler, polarity, exact)
                if type(val) is not bool:
                    val = truth_value(val, child)
                if val:
                    return True
            except _OPEN as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending
        return False
    if cls is LogicalNot:
        val = _eval_direct(expr.child, context, sampler, polarity.flipped(), exact)
        return not (val if type(val) is bool else truth_value(val, expr.child))
    if cls is Abs:
        return builtins.abs(_eval_direct(expr.operand, context, sampler, Polarity.MIXED, exact))
    if cls is Elementary:
        arg = _eval_direct(expr.argument, context, sampler, Polarity.MIXED, exact)
        return _intervals().elementary(expr.function, arg) if exact else elementary_value(
            expr.function, arg
        )
    if cls is Extremum:
        return getattr(builtins, expr.function)(
            [_eval_direct(a, context, sampler, Polarity.MIXED, exact) for a in expr.arguments]
        )
    if cls is OpaqueCall:
        return expr.symbol.value(
            tuple(_eval_direct(a, context, sampler, Polarity.MIXED, exact) for a in expr.arguments),
            exact=exact,
        )
    if cls is tuple:
        return tuple(_eval_direct(item, context, sampler, Polarity.MIXED, exact) for item in expr)
    if cls is Forall or cls is Exists:
        fin_type = _prelude_types()[0]
        if all(type(domain) is fin_type for _v, domain in expr.binders):
            settles = cls is Exists
            antecedent = polarity if settles else polarity.flipped()
            counter = _POINT_COUNTER.get()
            binders = expr.binders
            guard_node = expr.guard
            body_node = expr.body
            last = len(binders) - 1
            pending = None

            def _qloop(level: int) -> bool | None:
                nonlocal pending
                if level > last:
                    admitted: bool | Exception = True
                    if guard_node is not None:
                        try:
                            g = _eval_direct(guard_node, context, sampler, antecedent, exact)
                            if type(g) is not bool:
                                g = truth_value(g, guard_node)
                            if not g:
                                return None
                        except _OPEN as exc:
                            admitted = exc
                    try:
                        b = _eval_direct(body_node, context, sampler, polarity, exact)
                        if type(b) is not bool:
                            b = truth_value(b, body_node)
                    except _OPEN as exc:
                        if pending is None:
                            pending = exc
                        return None
                    if b != settles:
                        return None
                    if admitted is True:
                        return settles
                    if pending is None:
                        pending = admitted  # type: ignore[assignment]
                    return None
                var, dom = binders[level]
                name = var.name
                saved = context.get(name, _UNSET)
                try:
                    try:
                        n = int(_eval_direct(dom.bound, context, sampler, Polarity.MIXED, exact))
                    except _OPEN as exc:
                        if pending is None:
                            pending = exc
                        return None
                    for pt in range(n):
                        if counter is not None:
                            counter()
                        context[name] = pt
                        res = _qloop(level + 1)
                        if res is not None:
                            return res
                finally:
                    if saved is _UNSET:
                        context.pop(name, None)
                    else:
                        context[name] = saved
                return None

            res = _qloop(0)
            if res is not None:
                return res
            if pending is not None:
                raise pending
            return not settles
        mapper = LankyEvaluationMapper(context, sampler, polarity)
        mapper.exact = exact
        return mapper._quantify(expr)
    if cls is Sum:
        mapper = LankyEvaluationMapper(context, sampler, Polarity.MIXED)
        mapper.exact = exact
        return mapper.map_lanky_sum(expr)
    if cls is MixedPartial:
        raise Undecided("mixed derivatives require a derivative certificate")
    if cls is HasSum:
        raise Undecided("a finite sample cannot determine convergence of a series")
    if cls is LeftShift:
        return _eval_direct(expr.shiftee, context, sampler, Polarity.MIXED, exact) << _eval_direct(
            expr.shift, context, sampler, Polarity.MIXED, exact
        )
    if cls is RightShift:
        return _eval_direct(expr.shiftee, context, sampler, Polarity.MIXED, exact) >> _eval_direct(
            expr.shift, context, sampler, Polarity.MIXED, exact
        )
    if cls is BitwiseXor:
        children = expr.children
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc ^ _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if not isinstance(expr, Term):
        return _intervals().exact(expr) if exact else expr
    raise UnsupportedExpressionError(f"cannot handle expression of type {type(expr).__name__}")


_SEEN_EVAL: set[tuple[int, bool, int]] = set()
_EXACT_COMPILED_CACHE: dict[tuple[int, bool, int], Callable[[dict[str, Any], Any], Any]] = {}


def _cache_finalize(cache: dict[Any, Any], key: Any, expr: Any) -> None:
    try:
        weakref.finalize(expr, cache.pop, key, None)
    except TypeError:
        if len(cache) > 4096:
            cache.clear()


def _eval_cached(
    expr: Any, context: dict[str, Any], sampler: Any, polarity: Polarity, exact: bool
) -> Any:
    """Evaluate via direct dispatch on first call and compiled bytecode on repeat calls."""
    key = (id(expr), exact, polarity.value)
    fn = _EXACT_COMPILED_CACHE.get(key)
    if fn is not None:
        return fn(context, sampler)
    if key not in _SEEN_EVAL:
        if len(_SEEN_EVAL) > 8192:
            _SEEN_EVAL.clear()
        _SEEN_EVAL.add(key)
        return _eval_direct(expr, context, sampler, polarity, exact)
    fn = compile_eval(expr, exact=exact, polarity=polarity)
    return fn(context, sampler)


def _compile_logical(
    children: tuple[Any, ...], settles: bool, exact: bool, polarity: Polarity
) -> Callable[[dict[str, Any], Any], bool]:
    compiled = tuple(
        (child, compile_eval(child, exact=exact, polarity=polarity)) for child in children
    )

    def _eval_logic(ctx: dict[str, Any], sampler: Any) -> bool:
        pending: Exception | None = None
        for node, fn in compiled:
            try:
                val = fn(ctx, sampler)
                if type(val) is not bool:
                    val = truth_value(val, node)
                if val == settles:
                    return settles
            except _OPEN as exc:
                if pending is None:
                    pending = exc
        if pending is not None:
            raise pending
        return not settles

    return _eval_logic


def _compile_sum(expr: Sum, exact: bool) -> Callable[[dict[str, Any], Any], Any]:
    fin_type = _prelude_types()[0]
    body_fn = compile_eval(expr.body, exact=exact, polarity=Polarity.MIXED)
    guard_node = expr.guard
    guard_fn = (
        None
        if guard_node is None
        else compile_eval(guard_node, exact=exact, polarity=Polarity.MIXED)
    )
    if all(type(domain) is fin_type for _var, domain in expr.binders):
        bound_fns = tuple(
            (var.name, compile_eval(domain.bound, exact=exact, polarity=Polarity.MIXED))
            for var, domain in expr.binders
        )
        if len(bound_fns) == 1 and guard_fn is None:
            v0, b0 = bound_fns[0]

            def _sum1(ctx: dict[str, Any], sampler: Any) -> Any:
                saved = ctx.get(v0, _UNSET)
                counter = _POINT_COUNTER.get()
                total: Any = 0
                try:
                    n0 = int(b0(ctx, sampler))
                    if counter is None:
                        for p0 in range(n0):
                            ctx[v0] = p0
                            total = total + body_fn(ctx, sampler)
                    else:
                        for p0 in range(n0):
                            counter()
                            ctx[v0] = p0
                            total = total + body_fn(ctx, sampler)
                finally:
                    if saved is _UNSET:
                        ctx.pop(v0, None)
                    else:
                        ctx[v0] = saved
                return total

            return _sum1

        last = len(bound_fns) - 1

        def _sum_fin(ctx: dict[str, Any], sampler: Any) -> Any:
            counter = _POINT_COUNTER.get()
            total: Any = 0

            def _loop(level: int) -> None:
                nonlocal total
                name, bfn = bound_fns[level]
                saved = ctx.get(name, _UNSET)
                try:
                    n = int(bfn(ctx, sampler))
                    for pt in range(n):
                        if counter is not None:
                            counter()
                        ctx[name] = pt
                        if level == last:
                            if guard_fn is not None:
                                g = guard_fn(ctx, sampler)
                                if type(g) is not bool:
                                    g = truth_value(g, guard_node)
                                if not g:
                                    continue
                            total = total + body_fn(ctx, sampler)
                        else:
                            _loop(level + 1)
                finally:
                    if saved is _UNSET:
                        ctx.pop(name, None)
                    else:
                        ctx[name] = saved

            _loop(0)
            return total

        return _sum_fin

    def _sum_general(ctx: dict[str, Any], sampler: Any) -> Any:
        mapper = LankyEvaluationMapper(ctx, sampler, Polarity.MIXED)
        mapper.exact = exact
        return mapper.map_lanky_sum(expr)

    return _sum_general


def _compile_quantifier(
    expr: Forall | Exists, exact: bool, polarity: Polarity
) -> Callable[[dict[str, Any], Any], bool]:
    fin_type = _prelude_types()[0]
    settles = isinstance(expr, Exists)
    antecedent = polarity if settles else polarity.flipped()
    body_node = expr.body
    guard_node = expr.guard
    body_fn = compile_eval(body_node, exact=exact, polarity=polarity)
    guard_fn = (
        None if guard_node is None else compile_eval(guard_node, exact=exact, polarity=antecedent)
    )
    if all(type(domain) is fin_type for _var, domain in expr.binders):
        bound_fns = tuple(
            (var.name, compile_eval(domain.bound, exact=exact, polarity=Polarity.MIXED))
            for var, domain in expr.binders
        )
        if not bound_fns:
            def _quant0(ctx: dict[str, Any], sampler: Any) -> bool:
                admitted: bool | Exception = True
                if guard_fn is not None:
                    try:
                        g = guard_fn(ctx, sampler)
                        if type(g) is not bool:
                            g = truth_value(g, guard_node)
                        if not g:
                            return not settles
                    except _OPEN as exc:
                        admitted = exc
                try:
                    b = body_fn(ctx, sampler)
                    if type(b) is not bool:
                        b = truth_value(b, body_node)
                except _OPEN:
                    raise
                if b != settles:
                    return not settles
                if admitted is True:
                    return settles
                raise admitted  # type: ignore[misc]

            return _quant0

        last = len(bound_fns) - 1

        def _quant_fin(ctx: dict[str, Any], sampler: Any) -> bool:
            counter = _POINT_COUNTER.get()
            pending: Exception | None = None

            def _loop(level: int) -> bool | None:
                nonlocal pending
                name, bfn = bound_fns[level]
                saved = ctx.get(name, _UNSET)
                try:
                    try:
                        n = int(bfn(ctx, sampler))
                    except _OPEN as exc:
                        if pending is None:
                            pending = exc
                        return None
                    for pt in range(n):
                        if counter is not None:
                            counter()
                        ctx[name] = pt
                        if level == last:
                            admitted: bool | Exception = True
                            if guard_fn is not None:
                                try:
                                    g = guard_fn(ctx, sampler)
                                    if type(g) is not bool:
                                        g = truth_value(g, guard_node)
                                    if not g:
                                        continue
                                except _OPEN as exc:
                                    admitted = exc
                            try:
                                b = body_fn(ctx, sampler)
                                if type(b) is not bool:
                                    b = truth_value(b, body_node)
                            except _OPEN as exc:
                                if pending is None:
                                    pending = exc
                                continue
                            if b != settles:
                                continue
                            if admitted is True:
                                return settles
                            if pending is None:
                                pending = admitted  # type: ignore[assignment]
                        else:
                            res = _loop(level + 1)
                            if res is not None:
                                return res
                finally:
                    if saved is _UNSET:
                        ctx.pop(name, None)
                    else:
                        ctx[name] = saved
                return None

            res = _loop(0)
            if res is not None:
                return res
            if pending is not None:
                raise pending
            return not settles

        return _quant_fin

    def _quant_general(ctx: dict[str, Any], sampler: Any) -> bool:
        mapper = LankyEvaluationMapper(ctx, sampler, polarity)
        mapper.exact = exact
        return mapper._quantify(expr)

    return _quant_general


_SUB_NODES = (
    Forall, Exists, Sum, LogicalAnd, LogicalOr, LogicalNot, MixedPartial, HasSum,
)


def _compile_expr_body(
    expr: Any,
    *,
    exact: bool,
    polarity: Polarity,
    arg2: str,
    sub_compiler: Callable[[Any, Polarity], Callable[[dict[str, Any], Any], Any]],
    fallback_emit: Callable[[Any, Polarity, Callable[[Any, str], str]], str],
    arith_ops: dict[str, str] | None = None,
    extra_env: dict[str, Any] | None = None,
) -> Callable[[dict[str, Any], Any], Any]:
    """Compile an expression node to a flat ``(ctx, arg2) -> value`` Python callable."""
    env: dict[str, Any] = {
        "_abs": builtins.abs,
        "_max": builtins.max,
        "_min": builtins.min,
        "_truth": truth_value,
        "_ord_cmp": _ord_cmp,
    }
    if exact:
        env["_quot"] = _exact_quot
        env["_pow"] = _exact_pow
        env["_ecmp"] = _exact_cmp
        env["_elem"] = _intervals().elementary
    else:
        env["_elem"] = elementary_value
    if extra_env:
        env.update(extra_env)
    ops = arith_ops or {}
    var_names: set[str] = set()
    counter = [0]

    def bind(val: Any, prefix: str = "_c") -> str:
        idx = counter[0]
        counter[0] = idx + 1
        name = f"{prefix}{idx}"
        env[name] = val
        return name

    def emit(node: Any, pol: Polarity) -> str:
        nc = _canonical_expr_type(node)
        if nc is int:
            return repr(node) if -10**9 < node < 10**9 else bind(node)
        if nc is bool:
            return "True" if node else "False"
        if nc is Var:
            var_names.add(node.name)
            return f"ctx[{node.name!r}]"
        if nc is Fraction:
            return bind(node)
        if nc is float or nc is complex:
            return bind(_intervals().exact(node) if exact else node)
        if nc is Add:
            if not node.children:
                return "0"
            return "(" + " + ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Product:
            if not node.children:
                return "1"
            return "(" + " * ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is FloorDiv:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['fdiv']}({a}, {b})" if "fdiv" in ops else f"({a} // {b})"
        if nc is Remainder:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['mod']}({a}, {b})" if "mod" in ops else f"({a} % {b})"
        if nc is Quotient:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            if "tdiv" in ops:
                return f"{ops['tdiv']}({a}, {b})"
            return f"_quot({a}, {b})" if exact else f"({a} / {b})"
        if nc is Power:
            a, b = emit(node.base, Polarity.MIXED), emit(node.exponent, Polarity.MIXED)
            if "pow" in ops:
                return f"{ops['pow']}({a}, {b})"
            return f"_pow({a}, {b})" if exact else f"({a} ** {b})"
        if nc is LeftShift:
            a, b = emit(node.shiftee, Polarity.MIXED), emit(node.shift, Polarity.MIXED)
            return f"{ops['lsh']}({a}, {b})" if "lsh" in ops else f"({a} << {b})"
        if nc is RightShift:
            return f"({emit(node.shiftee, Polarity.MIXED)} >> {emit(node.shift, Polarity.MIXED)})"
        if nc is BitwiseXor:
            return "(" + " ^ ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Subscript:
            return f"{emit(node.aggregate, Polarity.MIXED)}[{emit(node.index, Polarity.MIXED)}]"
        if nc is Call:
            args = ", ".join(emit(p, Polarity.MIXED) for p in node.parameters)
            return f"{emit(node.function, Polarity.MIXED)}({args})"
        if nc is Comparison:
            left = emit(node.left, Polarity.MIXED)
            right = emit(node.right, Polarity.MIXED)
            op_str = node.operator
            op_fn = _COMPARISONS[op_str]
            if exact:
                op_n, node_n, pol_n = bind(op_fn, "_op"), bind(node, "_n"), bind(pol, "_p")
                return f"_ecmp({op_n}, {op_str!r}, {node_n}, {pol_n}, {left}, {right})"
            if op_str in ("==", "!="):
                return f"({left} {op_str} {right})"
            return f"_ord_cmp({bind(op_fn, '_op')}, {left}, {right})"
        if nc is Abs:
            return f"_abs({emit(node.operand, Polarity.MIXED)})"
        if nc is Elementary:
            return f"_elem({node.function!r}, {emit(node.argument, Polarity.MIXED)})"
        if nc is Extremum:
            args = ", ".join(emit(a, Polarity.MIXED) for a in node.arguments)
            return f"_{node.function}([{args}])"
        if nc is OpaqueCall:
            args = ", ".join(emit(a, Polarity.MIXED) for a in node.arguments)
            tup = f"({args},)" if len(node.arguments) == 1 else f"({args})"
            return f"{bind(node.symbol, '_s')}.value({tup}, exact={exact!r})"
        if nc is tuple:
            items = ", ".join(emit(item, Polarity.MIXED) for item in node)
            return f"({items},)" if len(node) == 1 else f"({items})"
        if nc in _SUB_NODES:
            return f"{bind(sub_compiler(node, pol), '_f')}(ctx, {arg2})"
        if not isinstance(node, Term):
            return bind(_intervals().exact(node) if exact else node)
        return fallback_emit(node, pol, bind)

    raw = eval(f"lambda ctx, {arg2}: {emit(expr, polarity)}", env)  # noqa: S307 - generated from AST
    if not var_names:
        return raw
    raw_code = raw.__code__

    def fn(ctx: dict[str, Any], arg: Any) -> Any:
        try:
            return raw(ctx, arg)
        except KeyError as exc:
            tb = exc.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            if (
                tb is not None
                and tb.tb_frame.f_code is raw_code
                and exc.args
                and type(exc.args[0]) is str
                and exc.args[0] in var_names
                and exc.args[0] not in ctx
            ):
                raise UnknownVariableError(exc.args[0]) from None
            raise

    return fn


def compile_eval(
    expr: Any, *, exact: bool = False, polarity: Polarity = Polarity.POSITIVE
) -> Callable[[dict[str, Any], Any], Any]:
    """Compile ``expr`` into a fast ``(context, sampler) -> value`` callable."""
    if not isinstance(expr, Term):
        val = _intervals().exact(expr) if exact else expr
        return lambda _ctx, _s, _v=val: _v

    key = (id(expr), exact, polarity.value)
    cached = _EXACT_COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    cls = _canonical_expr_type(expr)
    if cls is LogicalAnd:
        fn = _compile_logical(expr.children, False, exact, polarity)
    elif cls is LogicalOr:
        fn = _compile_logical(expr.children, True, exact, polarity)
    elif cls is LogicalNot:
        child = expr.child
        child_fn = compile_eval(child, exact=exact, polarity=polarity.flipped())

        def fn(ctx: dict[str, Any], sampler: Any) -> bool:
            v = child_fn(ctx, sampler)
            return not (v if type(v) is bool else truth_value(v, child))
    elif cls is Sum:
        fn = _compile_sum(expr, exact)
    elif cls is Forall or cls is Exists:
        fn = _compile_quantifier(expr, exact, polarity)
    elif cls is MixedPartial:
        def fn(_ctx: dict[str, Any], _sampler: Any) -> Any:
            raise Undecided("mixed derivatives require a derivative certificate")
    elif cls is HasSum:
        def fn(_ctx: dict[str, Any], _sampler: Any) -> Any:
            raise Undecided("a finite sample cannot determine convergence of a series")
    else:
        def _fb_emit(node: Any, pol: Polarity, bind: Callable[[Any, str], str]) -> str:
            def _fallback(
                ctx: dict[str, Any], sampler: Any, _e: Any = node, _p: Polarity = pol
            ) -> Any:
                mapper = LankyEvaluationMapper(ctx, sampler, _p)
                mapper.exact = exact
                return mapper._dispatch(_e)

            return f"{bind(_fallback, '_fb')}(ctx, sampler)"

        fn = _compile_expr_body(
            expr,
            exact=exact,
            polarity=polarity,
            arg2="sampler",
            sub_compiler=lambda n, p: compile_eval(n, exact=exact, polarity=p),
            fallback_emit=_fb_emit,
        )

    _EXACT_COMPILED_CACHE[key] = fn
    _cache_finalize(_EXACT_COMPILED_CACHE, key, expr)
    return fn


def evaluate(
    expr: Any,
    context: dict[str, Any] | None = None,
    sampler: Callable[[Any], Iterable[Any]] | None = None,
    polarity: Polarity = Polarity.POSITIVE,
) -> Any:
    """Evaluate ``expr`` at ``context`` (with ``sampler`` for unbounded sorts and ``polarity``)."""
    exact = _EXACT.get()
    if not isinstance(expr, Term):
        return _intervals().exact(expr) if exact else expr
    ctx = {} if context is None else (context if type(context) is dict else dict(context))
    return _eval_cached(expr, ctx, sampler, polarity, exact)


# }}}
