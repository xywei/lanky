"""Native execution of written proofs as plain Python at exact drawn values."""

from __future__ import annotations

import ast
import builtins
import itertools
import operator
import sys
import types as pytypes
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from fractions import Fraction
from typing import Any

from lanky._term_ops import unrefined
from lanky.proofs.trace import (
    _assert_at_line,
    _own_codes,
    body_arguments,
    is_generator,
    namespace,
    running,
)

__all__ = [
    "NATIVE_DRAWS",
    "ExactInt",
    "PointFalse",
    "native_failure",
    "native_run",
    "run_by_hand",
]

NATIVE_DRAWS = 50
POINT_LIMIT = 200
CANDIDATE_LIMIT = 20_000

_COMPARE_OPS = {
    ast.Eq: ("==", operator.eq),
    ast.NotEq: ("!=", operator.ne),
    ast.Lt: ("<", operator.lt),
    ast.LtE: ("<=", operator.le),
    ast.Gt: (">", operator.gt),
    ast.GtE: (">=", operator.ge),
}


class _Spent(Exception):  # noqa: N818 - internal walk control signal
    """Raised when a domain walk exhausts its candidate budget."""


class _Budget:
    """Candidate budget for a domain walk; sets ``partial`` when exhausted or approximate."""

    def __init__(self, left: int = CANDIDATE_LIMIT) -> None:
        self.left = left
        self.partial = False

    def spend(self) -> None:
        self.left -= 1
        if self.left < 0:
            self.partial = True
            raise _Spent


class PointFalse(AssertionError):
    """The conclusion is false at a point reached by a native run."""


class ExactInt(int):
    """Integer whose true division produces a ``Fraction`` so comparisons stay exact."""

    @staticmethod
    def _wrap(value: Any) -> Any:
        return ExactInt(value) if isinstance(value, int) and not isinstance(value, bool) else value

    def __truediv__(self, other: Any) -> Any:
        if isinstance(other, int) and not isinstance(other, bool):
            return Fraction(int(self), int(other))
        return NotImplemented if isinstance(other, float) else Fraction(int(self)) / other

    def __rtruediv__(self, other: Any) -> Any:
        if isinstance(other, int) and not isinstance(other, bool):
            return Fraction(int(other), int(self))
        return NotImplemented if isinstance(other, float) else other / Fraction(int(self))

    def __add__(self, other: Any) -> Any:
        return self._wrap(int.__add__(self, other))

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        return self._wrap(int.__sub__(self, other))

    def __rsub__(self, other: Any) -> Any:
        return self._wrap(int.__rsub__(self, other))

    def __mul__(self, other: Any) -> Any:
        return self._wrap(int.__mul__(self, other))

    __rmul__ = __mul__

    def __pow__(self, other: Any, modulo: Any = None) -> Any:
        if isinstance(other, int) and other < 0 and modulo is None:
            return Fraction(int(self)) ** int(other)
        return self._wrap(int.__pow__(self, other, modulo))

    def __neg__(self) -> Any:
        return ExactInt(-int(self))

    def __floordiv__(self, other: Any) -> Any:
        return self._wrap(int.__floordiv__(self, other))

    def __mod__(self, other: Any) -> Any:
        return self._wrap(int.__mod__(self, other))

    def __repr__(self) -> str:
        return repr(int(self))

    __str__ = __repr__


def exact(value: Any) -> Any:
    """Wrap plain integers as :class:`ExactInt` for native execution."""
    if isinstance(value, int) and not isinstance(value, bool | ExactInt):
        return ExactInt(value)
    return value


def _domain_range(
    domain: Any,
    scope: Mapping[str, Any],
    nat_stop: int,
    int_lo: int,
    int_hi: int,
    *,
    ordered_int: bool = False,
) -> tuple[Any, tuple[Any, ...], Any]:
    """Unwrap refinements on ``domain`` and return ``(base, props, values)`` or ``TypeError``."""
    from lanky.prelude import FinType, Refined, Sort
    from lanky.terms import evaluate

    props: tuple[Any, ...] = ()
    base = domain
    while isinstance(base, Refined):
        props += base.props
        base = base.base
    if isinstance(base, FinType):
        from lanky.terms import Term

        size = base.bound
        if isinstance(size, Term):
            size = evaluate(size, dict(scope))
        return base, props, range(int(size))
    if isinstance(base, Sort) and base.name == "Nat":
        return base, props, range(nat_stop)
    if isinstance(base, Sort) and base.name == "Int":
        values: Any = range(int_lo, int_hi)
        if ordered_int:
            values = sorted(values, key=lambda v: (abs(v), v < 0))
        return base, props, values
    raise TypeError(f"the native run does not walk {base}")


class _Fact:
    """Inert citation placeholder during native execution."""

    def __init__(self, text: str) -> None:
        self.text_ = text

    def text(self) -> str:
        return self.text_

    def __getitem__(self, point: Any) -> _Fact:
        values = point if isinstance(point, tuple) else (point,)
        return _Fact(f"{self.text_}[{', '.join(_number(v) for v in values)}]")

    def __call__(self, *values: Any, **named: Any) -> _Fact:
        from lanky.surface import FormError

        shown = [_number(v) for v in values]
        raise FormError(
            f"brackets give a point of a condition's domain, not {self.text_}({', '.join(shown)})",
            f"{self.text_}[{', '.join(shown)}]",
        )

    def __bool__(self) -> bool:
        raise TypeError(f"{self.text_} is a fact, and a fact has no truth value to ask for")

    def __repr__(self) -> str:
        return self.text_


class _Called(_Fact):
    """Inert placeholder for another claim called for inputs during a native run."""

    @property
    def conclusion(self) -> Any:
        return _Fact(f"{self.text_}.conclusion")


class _Point:
    def __init__(self) -> None:
        self.values: dict[str, Any] | None = None
        self.depth = 0
        self.line: int | None = None
        self.checked = True


class _Run:
    """State for one native run of a proof body at one draw."""

    def __init__(self, theorem: Any, context: Mapping[str, Any], bound: int) -> None:
        from lanky.surface import levels

        self.theorem = theorem
        self.context = dict(context)
        self.bound = bound
        self.levels = levels(theorem.goal)
        self.point = _Point()
        self.loop_line: int | None = None
        self.spent = False

    @property
    def name(self) -> str:
        return getattr(self.theorem, "qualname", None) or self.theorem.__name__

    def statement_at(self, depth: int) -> Any:
        node = self.theorem.goal
        for _ in range(depth):
            node = node.body
        return node

    def loop(self, conclusion: Any, reverse: bool, frame: Any) -> Iterator[Any]:
        level = len(conclusion.point)
        outer: dict[str, Any] = {}
        for index, values in enumerate(conclusion.point):
            names = [var.name for var, _ in self.levels[index][0]]
            outer.update(zip(names, values, strict=False))
        if self.loop_line is None:
            self.loop_line = getattr(frame, "f_lineno", None)
        return self._walk(level, outer, reverse)

    def _walk(self, level: int, outer: dict[str, Any], reverse: bool) -> Iterator[Any]:
        if level and self.point.depth == level:
            self.point.checked = True
        binders, guard = self.levels[level]
        names = [var.name for var, _ in binders]
        budget = _Budget()
        scope = {**self.context, **outer}
        for count, values in enumerate(
            _points(list(binders), guard, scope, self.bound, reverse, budget)
        ):
            if count >= POINT_LIMIT:
                break
            self.check_point()
            self.point.values = {**outer, **dict(zip(names, values, strict=True))}
            self.point.depth = level + 1
            self.point.line = None
            self.point.checked = False
            yield values[0] if len(values) == 1 else tuple(values)
        if budget.partial:
            self.spent = True
        self.check_point()

    def check_point(self) -> None:
        point = self.point
        if point.checked or point.values is None:
            return
        point.checked = True
        from lanky.terms import evaluate

        try:
            holds = evaluate(self.statement_at(point.depth), {**self.context, **point.values})
        except Exception:  # noqa: BLE001 - unreadable point is no counterexample
            return
        if holds is False:
            raise PointFalse(point)

    def check_goal(self, line: int | None) -> None:
        if self.loop_line is not None or self.point.values is not None:
            return
        from lanky.terms import evaluate

        try:
            holds = evaluate(self.theorem.goal, dict(self.context))
        except Exception:  # noqa: BLE001 - unreadable goal is no counterexample
            return
        if holds is False:
            self.point.line = line
            raise PointFalse(self.point)

    def condition(self, claim: Any, name: str, frame: Any) -> _Fact:
        if claim is not self.theorem:
            from lanky.surface import FormError

            raise FormError(f"{name} is a condition of {claim.__name__}, which its proof assumes")
        return _Fact(name)

    def cite_theorem(
        self, theorem: Any, values: tuple, named: Mapping[str, Any], frame: Any
    ) -> Any:
        if theorem is self.theorem:
            from lanky.surface import FormError

            raise FormError(f"{self.name} calls itself in its own proof")
        shown = [_number(v) for v in values] + [f"{k}={_number(v)}" for k, v in named.items()]
        return _Called(f"{theorem.__name__}({', '.join(shown)})")

    def __repr__(self) -> str:
        return f"<the proof of {self.name}, run at drawn values>"


def _points(
    binders: list[tuple[Any, Any]],
    guard: Any,
    context: Mapping[str, Any],
    bound: int,
    reverse: bool = False,
    budget: _Budget | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Yield domain points in loop order where ``guard`` holds, bounded by ``budget``."""
    from lanky.terms import conjuncts, evaluate

    budget = _Budget() if budget is None else budget
    bounds = conjuncts(guard) if guard is not None else ()

    def walk(index: int, scope: dict[str, Any]) -> Iterator[tuple[Any, ...]]:
        if index == len(binders):
            budget.spend()
            if guard is not None:
                try:
                    if evaluate(guard, scope) is not True:
                        return
                except Exception:  # noqa: BLE001 - unreadable guard skips point
                    return
            yield tuple(scope[var.name] for var, _ in binders)
            return
        var, domain = binders[index]
        top = (
            _guard_top(var, domain, bounds, scope, binders[index + 1 :], budget)
            if reverse
            else None
        )
        for value in _domain_values(domain, var, scope, bound, reverse, top, budget):
            yield from walk(index + 1, {**scope, var.name: value})

    try:
        yield from walk(0, dict(context))
    except _Spent:
        return


def _guard_top(
    var: Any,
    domain: Any,
    bounds: tuple[Any, ...],
    scope: Mapping[str, Any],
    later: Sequence[tuple[Any, Any]] = (),
    budget: _Budget | None = None,
) -> int | None:
    from lanky.prelude import Sort

    base = unrefined(domain)
    if not (isinstance(base, Sort) and base.name in ("Nat", "Int")):
        return None
    domains = {var.name: domain, **{other.name: other_dom for other, other_dom in later}}
    return _resolve_top(var.name, domains, bounds, scope, frozenset(), budget)


def _resolve_top(
    name: str,
    domains: Mapping[str, Any],
    bounds: tuple[Any, ...],
    scope: Mapping[str, Any],
    seen: frozenset[str],
    budget: _Budget | None = None,
) -> int | None:
    from lanky.terms import free_names

    if name not in domains or name in seen:
        return None
    seen = seen | {name}
    tops: list[int] = []
    for condition in bounds:
        top = _bound_of(name, domains[name], condition)
        if top is None:
            continue
        values = dict(scope)
        unread = [inner for inner in free_names(top) if inner not in values]
        if unread and budget is not None:
            budget.partial = True
        for inner in unread:
            found = _resolve_top(inner, domains, bounds, values, seen)
            if found is None:
                break
            values[inner] = ExactInt(found)
        else:
            value = _evaluated(top, values)
            if value is not None:
                tops.append(value)
    return min(tops) if tops else None


def _bound_of(name: str, domain: Any, condition: Any) -> Any:
    from lanky.proofs.compile import _upper_bound

    return _upper_bound(name, unrefined(domain), (condition,))


def _evaluated(term: Any, values: Mapping[str, Any]) -> int | None:
    from lanky.terms import evaluate

    try:
        value = evaluate(term, dict(values))
    except Exception:  # noqa: BLE001 - unreadable bound gives none
        return None
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def _domain_values(
    domain: Any,
    var: Any,
    scope: Mapping[str, Any],
    bound: int,
    reverse: bool = False,
    top: int | None = None,
    budget: _Budget | None = None,
) -> Iterator[Any]:
    from lanky.prelude import Sort
    from lanky.terms import evaluate

    base, props, values = _domain_range(
        domain, scope, bound + 1, -bound, bound + 1, ordered_int=True
    )
    if reverse and top is not None and isinstance(base, Sort):
        values = range(top, -1, -1) if base.name == "Nat" else itertools.count(top, -1)
    elif reverse:
        values = reversed(values)
    for value in values:
        if budget is not None:
            budget.spend()
        exact_value = ExactInt(value)
        if props:
            point = {**scope, var.name: exact_value}
            try:
                if not all(evaluate(prop, point) is True for prop in props):
                    continue
            except Exception:  # noqa: BLE001 - unreadable refinement skips value
                continue
        yield exact_value


def native_namespace(theorem: Any) -> dict[str, Any]:
    """Trace globals with Python's built-in ``all``, ``any``, ``sum``, ``abs``, ``max``, ``min``."""
    out = namespace(theorem)
    for name in ("all", "any", "sum", "abs", "max", "min"):
        out[name] = getattr(builtins, name)
    return out


def _run(theorem: Any, values: Mapping[str, Any], run: _Run) -> None:
    from lanky.terms import closed_truth, concrete_sorts, exact_reading

    fn = theorem.fn
    arguments: dict[str, Any] = {
        name: exact(values[name]) for name, _ in theorem.variables if name in values
    }
    arguments.update((name, _Fact(name)) for name, _ in theorem.hypotheses)
    positional, named, outer = body_arguments(fn, arguments)
    globals_ = {**native_namespace(theorem), **outer}
    body = pytypes.FunctionType(fn.__code__, globals_, fn.__name__, fn.__defaults__, fn.__closure__)
    body.__kwdefaults__ = fn.__kwdefaults__

    def points(sort: Any) -> list[Any]:
        from lanky.prelude import Sort

        if isinstance(sort, Sort) and sort.name == "Nat":
            return [ExactInt(v) for v in range(run.bound + 1)]
        if isinstance(sort, Sort) and sort.name == "Int":
            return [ExactInt(v) for v in range(-run.bound, run.bound + 1)]
        raise TypeError(f"the native run does not walk {sort}")

    with ExitStack() as stack:
        stack.enter_context(running(run))
        stack.enter_context(exact_reading())
        stack.enter_context(closed_truth())
        stack.enter_context(concrete_sorts(points))
        returned: list[int] = []
        if is_generator(fn):
            generator = body(*positional, **named)
            for _value in generator:
                frame = generator.gi_frame
                if run.point.values is not None and run.point.line is None:
                    run.point.line = frame.f_lineno if frame is not None else None
        else:
            previous = sys.getprofile()

            def watch(frame: Any, event: str, arg: Any) -> None:
                if event == "return" and frame.f_code is fn.__code__:
                    returned.append(frame.f_lineno)
                if previous is not None:
                    previous(frame, event, arg)

            sys.setprofile(watch)
            try:
                body(*positional, **named)
            finally:
                sys.setprofile(previous)
        run.check_point()
        run.check_goal(returned[-1] if returned else None)


def native_failure(theorem: Any, samples: int = NATIVE_DRAWS, seed: int = 0) -> Any:
    """First step or point a native run finds false, as a ``Failure``, or ``None``."""
    return native_run(theorem, samples, seed)[0]


def native_run(theorem: Any, samples: int = NATIVE_DRAWS, seed: int = 0) -> tuple[Any, int]:
    """Return ``(failure, draws_completed)`` from running ``theorem``'s proof natively."""
    from lanky.proofs.filled import FILLED_DRAWS, filled_draws, over_the_naturals
    from lanky.terms import exact_reading
    from lanky.testing import MAX_NAT, valid_draws

    hypotheses = [prop for _name, prop in theorem.hypotheses]
    codes = _own_codes(theorem.fn.__code__)
    if any(over_the_naturals(sort) for _name, sort in theorem.variables):
        draws = filled_draws(theorem, min(samples, FILLED_DRAWS), seed)
    else:
        try:
            with exact_reading():
                draws = list(valid_draws(theorem.variables, hypotheses, samples, seed))
        except Exception:  # noqa: BLE001 - undrawable statement runs no proof
            return None, 0
    ran = 0
    for context in draws:
        run = _Run(theorem, context, MAX_NAT)
        try:
            _run(theorem, context, run)
        except PointFalse:
            return _point_failure(theorem, run), ran
        except AssertionError as exc:
            found = _step_failure(theorem, run, exc, codes)
            if found is not None:
                return found, ran
            continue
        except Exception:  # noqa: BLE001 - draw where body cannot run says nothing
            continue
        if not run.spent:
            ran += 1
    return None, ran


def run_by_hand(theorem: Any, **values: Any) -> None:
    """Run ``theorem``'s proof as plain Python at caller-supplied ``values``."""
    from lanky.testing import MAX_NAT
    from lanky.theory import _as_family

    sorts = dict(theorem.variables)
    missing = [name for name in sorts if name not in values]
    if missing:
        raise TypeError(f"{theorem.__name__}'s proof needs values for {', '.join(missing)}")
    context = {name: _as_family(value, sorts.get(name), name) for name, value in values.items()}
    _run(theorem, context, _Run(theorem, context, MAX_NAT))


# {{{ the report


def _number(value: Any) -> str:
    from lanky.intervals import ComplexValue

    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, Fraction):
        return str(value.numerator) if value.denominator == 1 else str(value)
    if isinstance(value, ComplexValue):
        real, imag = value.real, value.imag
        if isinstance(real, Fraction | int) and isinstance(imag, Fraction | int):
            if imag == 0:
                return _number(Fraction(real))
            magnitude = _number(Fraction(abs(imag)))
            imaginary = f"{'' if magnitude == '1' else magnitude}j"
            if real == 0:
                return f"-{imaginary}" if imag < 0 else imaginary
            return f"{_number(Fraction(real))} {'-' if imag < 0 else '+'} {imaginary}"
    from lanky.terms import Term, render

    if isinstance(value, Term):
        return render(value)
    return repr(value)


def _exact_number(value: Any) -> bool:
    from lanky.intervals import ComplexValue

    if isinstance(value, bool):
        return False
    if isinstance(value, int | Fraction):
        return True
    if isinstance(value, ComplexValue):
        return all(isinstance(part, int | Fraction) for part in (value.real, value.imag))
    return False


def _assignment(theorem: Any, run: _Run) -> str:
    pairs: list[tuple[str, Any]] = list((run.point.values or {}).items())
    pairs += [
        (name, run.context[name])
        for name, _sort in theorem.variables
        if name in run.context and _exact_number(run.context[name])
    ]
    return ", ".join(f"{name} = {_number(val)}" for name, val in pairs if _exact_number(val))


def _step_failure(theorem: Any, run: _Run, exc: AssertionError, codes: Any) -> Any:
    from lanky.proofs.report import Failure

    trace, frame, line = exc.__traceback__, None, None
    while trace is not None:
        if trace.tb_frame.f_code in codes:
            frame, line = trace.tb_frame, trace.tb_lineno
        trace = trace.tb_next
    if frame is None or line is None:
        return None
    node = _assert_at_line(frame.f_code, line)
    if node is not None:
        line = node.lineno
    sides = _sides(node, frame) if node is not None else None
    if sides is None:
        return None
    left, right, op = sides
    at = _assignment(theorem, run)
    where = f"At {at}: " if at else ""
    relation = "" if op == "==" else f" (it needs {op})"
    return Failure(
        "false",
        line,
        "a step of its proof is false",
        (f"{where}the left side is {_number(left)}, the right side {_number(right)}{relation}.",),
        None,
    )


def _sides(node: ast.Assert, frame: Any) -> tuple[Any, Any, str] | None:
    test = node.test
    if not isinstance(test, ast.Compare):
        return None
    scope = {**frame.f_globals, **frame.f_locals}
    path = frame.f_code.co_filename

    def evaluate_expr(expression: ast.expr) -> Any:
        from lanky.terms import Term, evaluate, exact_reading, free_names

        code = compile(ast.Expression(expression), path, "eval")
        found = eval(code, scope)  # noqa: S307 - user's own failing step re-evaluated
        if isinstance(found, Term) and not free_names(found):
            with exact_reading():
                found = evaluate(found, {})
        return found

    try:
        left = evaluate_expr(test.left)
        for op, comparator in zip(test.ops, test.comparators, strict=True):
            right = evaluate_expr(comparator)
            said, compare = _COMPARE_OPS.get(type(op), (None, None))
            if compare is None:
                return None
            if compare(left, right) is not True:
                if not (_exact_number(left) and _exact_number(right)):
                    return None
                return left, right, said
            left = right
    except Exception:  # noqa: BLE001 - unreadable side leaves no report
        return None
    return None


def _point_failure(theorem: Any, run: _Run) -> Any:
    from lanky.proofs.report import Failure
    from lanky.terms import render

    at = _assignment(theorem, run)
    line = run.point.line or run.loop_line
    said = render(run.statement_at(run.point.depth))
    if run.point.values is None:
        cells = [
            f"{name}[{', '.join(_number(idx) for idx in key)}] = {_number(val)}"
            for name, _sort in theorem.variables
            for key, val in sorted(getattr(run.context.get(name), "cells", {}).items())[:5]
            if 0 < len(getattr(run.context.get(name), "cells", {})) <= 4 and _exact_number(val)
        ]
        shown = ", ".join(part for part in (at, ", ".join(cells)) if part)
        where = f"At {shown}" if shown else "At a draw of its variables"
        return Failure(
            "false",
            line,
            "its conclusion is false where its proof ends",
            (f"{where}: the conclusion, {said}, is false.",),
            None,
        )
    return Failure(
        "false",
        line,
        "its conclusion is false at a point its proof reaches",
        (f"At {at}: the conclusion there, {said}, is false.",),
        None,
    )


# }}}
