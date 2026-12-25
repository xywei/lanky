"""Faithfulness configuration constants, Kleene three-valued logic, and AST rerun engine."""

from __future__ import annotations

import ast
import builtins
import operator
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy
import pymbolic.primitives as prim

from lanky.ledger import FAITHFUL
from lanky.terms import (
    BUILTIN_OVERRIDES,
    Undecided,
    is_totalized,
    render,
)
from lanky.testing import MAX_NAT, Table

__all__ = [
    "ATTEMPTS",
    "CORNERS",
    "DECIDED_BY",
    "DRAW_SECONDS",
    "KIND",
    "POWER_BITS",
    "SAMPLES",
    "SEED",
    "SIZE_POINTS",
    "SLOW_DRAWS",
    "SORT_POINTS",
    "STATEMENT",
    "WALK_POINTS",
    "WRITTEN",
    "WRITTEN_MAX",
]


def _faithful_attr(name: str, default: Any) -> Any:
    """Read a configurable attribute or hook from ``lanky.faithful`` when loaded."""
    mod = sys.modules.get("lanky.faithful")
    return default if mod is None else getattr(mod, name, default)


#: The kind of the fact, as the ledger and its JSON name it.
KIND = FAITHFUL

#: What the statement of the fact says, for every claim.
STATEMENT = "the term computes what the annotations compute"

#: Who the fact names as its decider when the comparison was made.
DECIDED_BY = "python"

#: How many draws of small values and domain ends come first: enough that a
#: single natural takes every value the tester draws, ``0`` to ``MAX_NAT``.
CORNERS = MAX_NAT + 1

#: How many of the property tester's draws follow them.
SAMPLES = 32

#: How many times as many draws are attempted, for those that cannot be
#: completed (an empty ``Fin``, a definition outside its codomain).
ATTEMPTS = 4

#: The seed of the draws, the property tester's.
SEED = 0

#: How many drawn points a sort's sample holds besides its small values.
SORT_POINTS = 2

#: How many integers written in a claim, or next to one, are drawn at, the
#: nearest to zero first (see :func:`_written`).
WRITTEN = 12

#: The largest integer written in a claim that is drawn at, in magnitude: an
#: annotation computes at the values it is drawn at, and ``2 ** n`` at a
#: written ``2 ** 63`` would not end.
WRITTEN_MAX = 4096

#: About how many points a walk over the claim's domains may take at a draw
#: at a written value: a variable that sizes a domain, the ``n`` of
#: ``Fin[n]``, takes a written value only up to the size at which the domains
#: nested in the claim, each that large, hold this many points.
SIZE_POINTS = 1024

#: How many points one reading of one annotation may walk at a draw of a
#: claim that writes an integer the draws take, before the draw is given up as
#: too large to walk: a size kept to :data:`SIZE_POINTS` can still size a
#: domain of ``2 ** n`` points.
WALK_POINTS = 1 << 15

#: How many seconds the readings of a claim's annotations may take at one
#: draw, both readings of every annotation together and the draw's second
#: reading with them (#99), before the draw is given up as too slow (#101): a
#: helper that takes time exponential in its argument, at a value the claim
#: writes.
DRAW_SECONDS = 5.0

#: How many draws of one claim may be given up as too slow: at one more the
#: check draws no more, and the reading is declined (#113). Each such draw
#: costs :data:`DRAW_SECONDS`, and a helper slow at the small values the
#: corners and the tester draw made one claim cost a minute and more.
SLOW_DRAWS = 4

#: How many bits a power or a left shift may have that an annotation, or its
#: term, computes at a draw, an integer's or a fraction's: one past it, ``2 **
#: 2 ** n`` at a written ``99``, gives the draw up as too slow, since Python
#: computes it in one native step.
POWER_BITS = 1 << 20

#: The small values each sort's sample starts with.
_SMALL: dict[str, tuple[Any, ...]] = {
    "Nat": (0, 1, 2),
    "Int": (0, -1, 1),
    "Real": (Fraction(0), Fraction(1), Fraction(-1, 2)),
    "Complex": (0j, 1 + 0j, 1j),
    "Bool": (False, True),
    "Prop": (False, True),
}

#: What Python raises where it stops with no answer at a point: a family
#: applied outside its domain, a division by zero, an elementary function
#: outside its domain (:class:`lanky.terms.UndefinedValue`), an overflow. Two
#: readings that raise one of these, of one type, agree that there is no value
#: there.
_OPEN = (Undecided, ArithmeticError)

# {{{ the rerun


def _is_truth(value: Any) -> bool:
    """Whether ``value`` is a truth value, Python's or numpy's."""
    return isinstance(value, bool | numpy.bool_)


def _kleene(settles: bool, operands: Iterable[Callable[[], Any]]) -> bool:
    """A conjunction (``settles`` false) or a disjunction of truth values, read three-valued."""
    pending: Exception | None = None
    for operand in operands:
        try:
            value = _truth(operand())
        except Exception as exc:  # noqa: BLE001 - an operand with no answer is passed over
            if pending is None:
                pending = exc
            continue
        if value == settles:
            return settles
    if pending is not None:
        raise pending
    return not settles


def _truth(value: Any) -> bool:
    """``value`` as a truth value, or :exc:`TypeError` where it is none, as lanky reads it."""
    if _is_truth(value):
        return bool(value)
    raise TypeError(f"{_shown(value)} is not a truth value")


def _not(value: Any) -> Any:
    """``~value`` as lanky means it: ``not`` of a truth value, Python's ``~`` of anything else."""
    if _is_truth(value):
        return not value
    return ~value


#: Stands for an operand that had no answer.
_MISSING = object()


def _connective(settles: bool) -> Callable[[Callable[[], Any], Callable[[], Any]], Any]:
    """``&`` (``settles`` false) or ``|`` (true) as lanky reads them, of two operands not yet
    run.
    """
    python = operator.or_ if settles else operator.and_

    def apply(left: Callable[[], Any], right: Callable[[], Any]) -> Any:
        pending: Exception | None = None
        try:
            first = left()
        except Exception as exc:  # noqa: BLE001 - an operand with no answer is passed over
            pending, first = exc, _MISSING
        if first is not _MISSING and not _is_truth(first):
            return python(first, right())
        if first is not _MISSING and bool(first) == settles:
            return settles
        try:
            second = right()
        except Exception:
            if pending is not None:
                raise pending from None
            raise
        if not _is_truth(second):
            if pending is not None:
                raise pending
            return python(first, second)
        if bool(second) == settles:
            return settles
        if pending is not None:
            raise pending
        return not settles

    return apply


def _both(*operands: Callable[[], Any]) -> bool:
    """``and`` in a generator's ``if`` clause, read three-valued as one conjunction of guards."""
    return _kleene(False, (lambda op=op: _truthy(op()) for op in operands))


def _truthy(value: Any) -> bool:
    """A truth value as it is, and anything else by its truthiness, as ``and`` reads it."""
    return bool(value) if not _is_truth(value) else value


class _GivenUp(BaseException):  # noqa: N818 - not an error, a draw given up
    """A draw given up: it is no ``Exception``, so neither reading passes over it."""

    verdict = "given up"


class _TooLarge(_GivenUp):
    """A reading at a counted draw walked more than :data:`WALK_POINTS` points (:class:`_Draw`)."""

    verdict = "unwalked"


class _TooSlow(_GivenUp):
    """The readings at a draw ran past :data:`DRAW_SECONDS`, or a power past :data:`POWER_BITS`."""

    verdict = "slow"


class _ReadState:
    __slots__ = ("budget", "deadline", "given_up", "ticks")

    def __init__(self, budget: int | None, deadline: float) -> None:
        self.budget = budget
        self.deadline = deadline
        self.given_up: list[_GivenUp] = []
        self.ticks = 0


_STATE: ContextVar[_ReadState | None] = ContextVar("lanky_faithful_state", default=None)


def _giving_up(exc: _GivenUp) -> _GivenUp:
    state = _STATE.get()
    if state is not None:
        state.given_up.append(exc)
    return exc


def _kept() -> None:
    state = _STATE.get()
    if state is None:
        return
    if state.given_up:
        raise state.given_up[0]
    if time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )


def _on_time() -> None:
    state = _STATE.get()
    if state is not None and time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )


def _step_state(state: _ReadState) -> None:
    state.ticks += 1
    if not (state.ticks & 63) and time.monotonic() > state.deadline:
        raise _giving_up(
            _TooSlow(
                f"the readings at this draw took more than "
                f"{_faithful_attr('DRAW_SECONDS', DRAW_SECONDS):g} seconds"
            )
        )
    if state.budget is not None:
        state.budget -= 1
        if state.budget < 0:
            raise _giving_up(_TooLarge(f"the walk took more than {WALK_POINTS} points"))


def _step() -> None:
    state = _STATE.get()
    if state is not None:
        _step_state(state)


def _bits(value: Any) -> int | None:
    """How many bits an exact number has, an integer's, or a fraction's larger part's."""
    if isinstance(value, bool):
        return 1
    if isinstance(value, int):
        return value.bit_length()
    if isinstance(value, Fraction):
        return max(value.numerator.bit_length(), value.denominator.bit_length())
    return None


def _computable(name: str, left: Any, right: Any) -> None:
    """Give the draw up where a power or a left shift would have more than :data:`POWER_BITS`
    bits.
    """
    if name == "lshift":
        if isinstance(left, int) and isinstance(right, int) and left and right > POWER_BITS:
            raise _giving_up(
                _TooSlow(f"a left shift by {right} has more than {POWER_BITS} bits")
            )
        return
    if isinstance(right, Fraction) and right.denominator == 1:
        right = right.numerator
    if not isinstance(right, int) or isinstance(right, bool):
        return
    bits = _bits(left)
    if bits is None or bits < 2 or (right < 0 and isinstance(left, int)):
        return
    if abs(right) * bits > POWER_BITS:
        raise _giving_up(
            _TooSlow(
                f"a power of a number of {bits} bits to the {right} has more than "
                f"{POWER_BITS} bits"
            )
        )


def _lean_total(name: str, left: Any, right: Any) -> Any:
    """Lean's value where Python's operation raised ``ZeroDivisionError``; else ``_MISSING``."""
    try:
        zero = left == 0 and right < 0 if name == "pow" else right == 0
    except Exception:  # noqa: BLE001 - operands that cannot say are not a division by zero
        return _MISSING
    if not _is_truth(zero) or not zero:
        return _MISSING
    return left if name == "mod" else 0


def _arithmetic(name: str) -> Callable[[Any, Any], Any]:
    """Python's operator ``name``, as both readings compute it at a draw."""
    python = getattr(operator, name)

    def apply(left: Any, right: Any) -> Any:
        if name in ("pow", "lshift"):
            _computable(name, left, right)
        try:
            return python(left, right)
        except ZeroDivisionError:
            if not is_totalized():
                raise
            total = _lean_total(name, left, right)
            if total is _MISSING:
                raise
            return total

    apply.__name__ = apply.__qualname__ = f"lanky_{name}"
    return apply


_TRUEDIV = _arithmetic("truediv")
_FLOORDIV = _arithmetic("floordiv")
_MOD = _arithmetic("mod")
_POW = _arithmetic("pow")
_LSHIFT = _arithmetic("lshift")

#: The name the rerun calls each of the annotation's operators by, that
#: :func:`_arithmetic` reads (see :meth:`_Rerun.visit_BinOp`).
_ARITHMETIC: dict[type, str] = {
    ast.Div: ".lanky.truediv",
    ast.FloorDiv: ".lanky.floordiv",
    ast.Mod: ".lanky.mod",
    ast.Pow: ".lanky.pow",
    ast.LShift: ".lanky.lshift",
}


def _domain(opened: list[Exception], thunk: Callable[[], Any]) -> Iterator[Any]:
    """Yield points of one quantifier/sum clause, recording domain errors in ``opened``."""
    try:
        dom = thunk()
        points = iter(dom)
    except Exception as exc:  # noqa: BLE001 - a domain with no points here
        opened.append(exc)
        return
    state = _STATE.get()
    if type(dom) is range or type(dom) is list or type(dom) is tuple:
        for point in dom:
            if state is not None:
                _step_state(state)
            yield point
        return
    while True:
        try:
            point = next(points)
        except StopIteration:
            return
        except Exception as exc:  # noqa: BLE001 - a domain that stopped giving points
            opened.append(exc)
            return
        if state is not None:
            _step_state(state)
        yield point


def _quantify(settles: bool, make: Callable[[list[Exception]], Iterable[Any]]) -> bool:
    """Three-valued ``all`` (``settles=False``) or ``any`` over a rewritten generator."""
    opened: list[Exception] = []
    pending: Exception | None = None
    seen = 0

    def note_opened() -> None:
        nonlocal pending, seen
        while seen < len(opened):
            pending = pending or opened[seen]
            seen += 1

    points = make(opened)
    try:
        for guards, body in points:
            if seen < len(opened):
                note_opened()
            admitted: bool | Exception = True
            if guards:
                try:
                    admitted = _kleene(False, guards)
                except Exception as exc:  # noqa: BLE001 - a guard with no answer here
                    admitted = exc
                if admitted is False:
                    continue
            try:
                value = _truth(body())
            except Exception as exc:  # noqa: BLE001 - a body with no answer here
                pending = pending or exc
                continue
            if value != settles:
                continue
            if admitted is True:
                return settles
            pending = pending or admitted
    finally:
        close = getattr(points, "close", None)
        if close is not None:
            close()
    note_opened()
    if pending is not None:
        raise pending
    return not settles


def _add(log: list[list[tuple[str, Any]]], make: Callable[[list[Exception]], Any]) -> Any:
    """Sum over a rewritten generator, logging point outcomes lazily if any point fails."""
    opened: list[Exception] = []
    outcomes: list[tuple[str, Any]] | None = None
    values: list[Any] = []
    pending: Exception | None = None
    seen = 0

    def note_opened() -> None:
        nonlocal pending, seen, outcomes
        while seen < len(opened):
            pending = pending or opened[seen]
            if outcomes is None:
                outcomes = [("value", v) for v in values]
            outcomes.append(("no points", type(opened[seen]).__name__))
            seen += 1

    points = make(opened)
    try:
        for guards, body in points:
            if seen < len(opened):
                note_opened()
            if guards:
                try:
                    admitted = _kleene(False, guards)
                except Exception as exc:  # noqa: BLE001 - a guard with no answer here
                    pending = pending or exc
                    if outcomes is None:
                        outcomes = [("value", v) for v in values]
                    outcomes.append(("no guard", type(exc).__name__))
                    continue
                if not admitted:
                    continue
            try:
                value = body()
            except Exception as exc:  # noqa: BLE001 - a body with no answer here
                pending = pending or exc
                if outcomes is None:
                    outcomes = [("value", v) for v in values]
                outcomes.append(("no value", type(exc).__name__))
                continue
            if outcomes is not None:
                outcomes.append(("value", value))
            values.append(value)
    finally:
        close = getattr(points, "close", None)
        if close is not None:
            close()
    if seen < len(opened):
        note_opened()
    if pending is not None:
        log.append(outcomes if outcomes is not None else [])
        raise pending
    return builtins.sum(values)


def _iter_points(dom: Any) -> tuple[bool, Any]:
    """Return ``(safe_fast, iterable)`` for a clause domain."""
    dt = type(dom)
    if dt is range or dt is list or dt is tuple:
        return True, dom
    return False, iter(dom)


def _quant_fast(
    settles: bool,
    domain_fns: tuple[Callable[..., Any], ...],
    body_fn: Callable[..., Any],
    guard_fns: tuple[Callable[..., Any], ...] | None,
) -> bool:
    """Fast zero-closure three-valued quantifier for simple-target comprehensions."""
    state = _STATE.get()
    pending: Exception | None = None
    last = len(domain_fns) - 1

    def check_leaf(args: tuple[Any, ...]) -> bool | None:
        nonlocal pending
        admitted: bool | Exception = True
        if guard_fns is not None:
            g_pending: Exception | None = None
            for gf in guard_fns:
                try:
                    gv = _truth(gf(*args))
                except Exception as exc:  # noqa: BLE001
                    if g_pending is None:
                        g_pending = exc
                    continue
                if not gv:
                    return None
            if g_pending is not None:
                admitted = g_pending
        try:
            val = _truth(body_fn(*args))
        except Exception as exc:  # noqa: BLE001
            pending = pending or exc
            return None
        if val != settles:
            return None
        if admitted is True:
            return settles
        pending = pending or admitted  # type: ignore[assignment]
        return None

    def walk(level: int, args: tuple[Any, ...]) -> bool | None:
        nonlocal pending
        try:
            fast, pts = _iter_points(domain_fns[level](*args))
        except Exception as exc:  # noqa: BLE001
            pending = pending or exc
            return None
        if fast:
            for pt in pts:
                if state is not None:
                    _step_state(state)
                nxt = (*args, pt)
                res = check_leaf(nxt) if level == last else walk(level + 1, nxt)
                if res is not None:
                    return res
            return None
        while True:
            try:
                pt = next(pts)
            except StopIteration:
                return None
            except Exception as exc:  # noqa: BLE001
                pending = pending or exc
                return None
            if state is not None:
                _step_state(state)
            nxt = (*args, pt)
            res = check_leaf(nxt) if level == last else walk(level + 1, nxt)
            if res is not None:
                return res

    res = walk(0, ())
    if res is not None:
        return res
    if pending is not None:
        raise pending
    return not settles


def _sum_fast(
    log: list[list[tuple[str, Any]]],
    domain_fns: tuple[Callable[..., Any], ...],
    body_fn: Callable[..., Any],
    guard_fns: tuple[Callable[..., Any], ...] | None,
) -> Any:
    """Fast zero-closure sum for simple-target comprehensions with lazy error logging."""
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

    if len(domain_fns) == 1 and guard_fns is None:
        try:
            fast, pts = _iter_points(domain_fns[0]())
        except Exception as exc:  # noqa: BLE001
            log.append([("no points", type(exc).__name__)])
            raise
        if fast:
            for pt in pts:
                if state is not None:
                    _step_state(state)
                try:
                    val = body_fn(pt)
                except Exception as exc:  # noqa: BLE001
                    record_err("no value", exc)
                    continue
                if outcomes is not None:
                    outcomes.append(("value", val))
                values.append(val)
        else:
            while True:
                try:
                    pt = next(pts)
                except StopIteration:
                    break
                except Exception as exc:  # noqa: BLE001
                    record_err("no points", exc)
                    break
                if state is not None:
                    _step_state(state)
                try:
                    val = body_fn(pt)
                except Exception as exc:  # noqa: BLE001
                    record_err("no value", exc)
                    continue
                if outcomes is not None:
                    outcomes.append(("value", val))
                values.append(val)
        if pending is not None:
            log.append(outcomes if outcomes is not None else [])
            raise pending
        return builtins.sum(values)

    last = len(domain_fns) - 1

    def eval_leaf(args: tuple[Any, ...]) -> None:
        if guard_fns is not None:
            g_pending: Exception | None = None
            for gf in guard_fns:
                try:
                    gv = _truth(gf(*args))
                except Exception as exc:  # noqa: BLE001
                    if g_pending is None:
                        g_pending = exc
                    continue
                if not gv:
                    return
            if g_pending is not None:
                record_err("no guard", g_pending)
                return
        try:
            val = body_fn(*args)
        except Exception as exc:  # noqa: BLE001
            record_err("no value", exc)
            return
        if outcomes is not None:
            outcomes.append(("value", val))
        values.append(val)

    def walk(level: int, args: tuple[Any, ...]) -> None:
        try:
            fast, pts = _iter_points(domain_fns[level](*args))
        except Exception as exc:  # noqa: BLE001
            record_err("no points", exc)
            return
        if fast:
            for pt in pts:
                if state is not None:
                    _step_state(state)
                nxt = (*args, pt)
                if level == last:
                    eval_leaf(nxt)
                else:
                    walk(level + 1, nxt)
            return
        while True:
            try:
                pt = next(pts)
            except StopIteration:
                return
            except Exception as exc:  # noqa: BLE001
                record_err("no points", exc)
                return
            if state is not None:
                _step_state(state)
            nxt = (*args, pt)
            if level == last:
                eval_leaf(nxt)
            else:
                walk(level + 1, nxt)

    walk(0, ())
    if pending is not None:
        log.append(outcomes if outcomes is not None else [])
        raise pending
    return builtins.sum(values)


def _bind(scope: dict[str, Any], variable: Callable[[], Any], name: str, value: Any) -> Any:
    """``name := value``, bound in the scope Python binds it in (see :class:`_Rerun`)."""
    cells = variable.__closure__
    if cells:
        cells[0].cell_contents = value
    else:
        scope[name] = value
    return value


#: These names appear only in the compiled AST. The dots cannot occur in a
#: Python identifier, so a parameter, comprehension, or module variable can
#: never shadow an injected helper; the AST still loads each as a single name.
_RERUN_NAMES: dict[str, Any] = {
    ".lanky.not": _not,
    ".lanky.and": _connective(False),
    ".lanky.or": _connective(True),
    ".lanky.both": _both,
    ".lanky.domain": _domain,
    ".lanky.quantify": _quantify,
    ".lanky.quant_fast": _quant_fast,
    ".lanky.live": True,
    ".lanky.truediv": _TRUEDIV,
    ".lanky.floordiv": _FLOORDIV,
    ".lanky.mod": _MOD,
    ".lanky.pow": _POW,
    ".lanky.lshift": _LSHIFT,
}

#: Stands for a binder that had no value before the walk bound it.
_ABSENT = object()


def _reduction_names(namespace: dict[str, Any], parameters: Iterable[str] = ()) -> dict[str, str]:
    """The names an annotation quantifies and sums by: ``"all"``, ``"any"`` or ``"sum"`` for
    each.
    """
    names = {name: name for name in ("all", "any", "sum")}
    ours = {id(BUILTIN_OVERRIDES[name]): name for name in ("all", "any", "sum")}
    for name, value in namespace.items():
        if id(value) in ours:
            names[name] = ours[id(value)]
    for name in parameters:
        names.pop(name, None)
    return names


def _scope(namespace: dict[str, Any]) -> dict[str, Any]:
    """The globals the rerun evaluates an annotation in: the module's, and the rerun's own names."""
    scope = dict(namespace)
    scope.update(_RERUN_NAMES)
    for name in BUILTIN_OVERRIDES:
        scope[name] = getattr(builtins, name)
    return scope


def _thunk(node: ast.expr) -> ast.Lambda:
    return _lambda((), node)


def _lambda(names: Sequence[str], body: ast.expr) -> ast.Lambda:
    arguments = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(n) for n in names],
        kwonlyargs=[],
        kw_defaults=[],
        defaults=[],
    )
    return ast.Lambda(arguments, body)


def _is_simple_comp(generator: ast.GeneratorExp | ast.ListComp) -> list[str] | None:
    names: list[str] = []
    for clause in generator.generators:
        if not isinstance(clause.target, ast.Name):
            return None
        names.append(clause.target.id)
    if len(set(names)) != len(names):
        return None
    if any(isinstance(n, ast.NamedExpr) for n in ast.walk(generator)):
        return None
    return names


def _call(name: str, *args: ast.expr) -> ast.Call:
    """``name(*args)``."""
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


class _Rerun(ast.NodeTransformer):
    """Rewrite an annotation's source so that its connectives and quantifiers are lanky's."""

    def __init__(self, names: dict[str, str]) -> None:
        self.names = names
        #: The names ``:=`` binds in each lambda of the annotation's around
        #: the node visited, the innermost last.
        self.lambdas: list[dict[str, None]] = []

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        """``~operand`` as ``__lanky_not__(operand)``; any other operator as it is."""
        self.generic_visit(node)
        if not isinstance(node.op, ast.Invert):
            return node
        return ast.copy_location(_call(".lanky.not", node.operand), node)

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        """``&`` and ``|`` as calls on thunks, ``/``, ``//``, ``%``, ``**`` and ``<<`` as calls."""
        self.generic_visit(node)
        name = {ast.BitAnd: ".lanky.and", ast.BitOr: ".lanky.or"}.get(type(node.op))
        if name is not None:
            return ast.copy_location(_call(name, _thunk(node.left), _thunk(node.right)), node)
        name = _ARITHMETIC.get(type(node.op))
        if name is not None:
            return ast.copy_location(_call(name, node.left, node.right), node)
        return node

    def visit_Lambda(self, node: ast.Lambda) -> Any:
        """A lambda the annotation writes, a scope of its own for the ``:=`` in its body."""
        node.args = self.visit(node.args)
        self.lambdas.append({})
        try:
            node.body = self.visit(node.body)
        finally:
            bound = self.lambdas.pop()
        if bound:
            never = ast.Tuple(
                [ast.NamedExpr(ast.Name(name, ast.Store()), ast.Constant(None)) for name in bound],
                ast.Load(),
            )
            node.body = ast.IfExp(ast.Name(".lanky.live", ast.Load()), node.body, never)
        return node

    def visit_NamedExpr(self, node: ast.NamedExpr) -> Any:
        """``name := value`` as ``__lanky_walrus__(lambda: name, "name", value)``
        (:func:`_bind`).
        """
        self.generic_visit(node)
        name = node.target.id
        if self.lambdas:
            self.lambdas[-1][name] = None
        variable = _thunk(ast.Name(name, ast.Load()))
        call = _call(".lanky.walrus", variable, ast.Constant(name), node.value)
        return ast.copy_location(call, node)

    def visit_Call(self, node: ast.Call) -> Any:
        """Rewrite quantifiers and sums over generators/comprehensions."""
        self.generic_visit(node)
        kind = self.names.get(node.func.id) if isinstance(node.func, ast.Name) else None
        if kind is None or len(node.args) != 1 or node.keywords:
            return node
        (generator,) = node.args
        readable = ast.GeneratorExp if kind == "sum" else ast.GeneratorExp | ast.ListComp
        if not isinstance(generator, readable) or any(
            clause.is_async for clause in generator.generators
        ):
            return node
        guards = [_guard(test) for clause in generator.generators for test in clause.ifs]
        simple_names = _is_simple_comp(generator)
        if simple_names is not None:
            domain_fns = ast.Tuple(
                [
                    _lambda(simple_names[:idx], clause.iter)
                    for idx, clause in enumerate(generator.generators)
                ],
                ast.Load(),
            )
            body_fn = _lambda(simple_names, generator.elt)
            guard_node: ast.expr = (
                ast.Tuple([_lambda(simple_names, g) for g in guards], ast.Load())
                if guards
                else ast.Constant(None)
            )
            if kind == "sum":
                return ast.copy_location(
                    _call(".lanky.sum_fast", domain_fns, body_fn, guard_node), node
                )
            return ast.copy_location(
                _call(
                    ".lanky.quant_fast",
                    ast.Constant(kind == "any"),
                    domain_fns,
                    body_fn,
                    guard_node,
                ),
                node,
            )
        clauses = [
            ast.comprehension(
                target=clause.target,
                iter=_call(
                    ".lanky.domain",
                    ast.Name(".lanky.opened", ast.Load()),
                    _thunk(clause.iter),
                ),
                ifs=[],
                is_async=0,
            )
            for clause in generator.generators
        ]
        point = ast.Tuple(
            [ast.Tuple([_thunk(guard) for guard in guards], ast.Load()), _thunk(generator.elt)],
            ast.Load(),
        )
        make = _lambda([".lanky.opened"], ast.GeneratorExp(point, clauses))
        if kind == "sum":
            return ast.copy_location(_call(".lanky.sum", make), node)
        settles = ast.Constant(kind == "any")
        return ast.copy_location(_call(".lanky.quantify", settles, make), node)


def _guard(test: ast.expr) -> ast.expr:
    """An ``if`` clause's test, an ``and`` at its top read three-valued (:func:`_both`)."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return _call(".lanky.both", *(_thunk(_guard(value)) for value in test.values))
    return test


def _compiled(source: str, names: dict[str, str]) -> Any:
    """An annotation's source compiled for the rerun, its connectives, quantifiers and sums
    lanky's.
    """
    with warnings.catch_warnings():
        # Python warned about the source when lanky read it, ``is not`` with
        # a literal say, and saying it twice says nothing more.
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(source.lstrip(" \t"), "<string>", "eval")
        tree = ast.fix_missing_locations(_Rerun(names).visit(tree))
        return compile(tree, "<string>", "eval")


@dataclass(frozen=True)
class _Outcome:
    """What one reading of one annotation came to at one draw: a value, or what it raised."""

    value: Any = None
    error: Exception | None = None
    #: What a sum with no value came to at its points, where that is the difference.
    sums: str = ""
    #: A quantified annotation reached its answer without visiting a body.
    empty_domain: bool = False

    def text(self) -> str:
        """The outcome as a reason says it."""
        if self.error is not None:
            said = f"raises {type(self.error).__name__}: {self.error}"
        else:
            said = f"computes {_shown(self.value)}"
        if self.sums:
            said += f", its sums with no value coming to {self.sums} at their points"
        return said


def _shown(value: Any) -> str:
    """A value as a reason shows it: a term rendered, a family as its values, short."""
    if isinstance(value, prim.ExpressionNode):
        text = render(value)
    elif isinstance(value, Table):
        text = repr(value.values)
    else:
        text = repr(value)
    return text if len(text) <= 120 else text[:117] + "..."


# }}}
