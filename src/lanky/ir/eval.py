"""Concrete, exact-interval, and compiled evaluation for IR terms."""

from __future__ import annotations

import builtins
import dataclasses
import operator
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

from lanky._term_ops import override
from lanky.ir._eval_compile import (  # noqa: F401
    _SUB_NODES,
    _compile_expr_body,
    _compile_logical,
    _compile_quantifier,
    _compile_sum,
    _eval_cached,
    compile_eval,
    evaluate,
)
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


# }}}
