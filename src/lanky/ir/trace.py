"""Binder tracing, quantifier/sum constructors, and elementary function wrappers."""

from __future__ import annotations

import builtins
import cmath
import dis
import functools
import inspect
import itertools
import math
import numbers
import sys
from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import override
from lanky.ir.errors import (
    _TOTALIZED,
    MixedDomains,
    NamedNumber,
    SymbolicBoolError,
    Undecided,
    UndefinedValue,
    as_term,
)
from lanky.ir.nodes import (
    _PARTS,
    ELEMENTARY_FUNCTIONS,
    Abs,
    Elementary,
    Exists,
    Extremum,
    Forall,
    HasSum,
    LogicalAnd,
    LogicalOr,
    MixedPartial,
    Sum,
    Var,
    init_args,
)
from lanky.ir.ops import (
    _ANNOTATION_CODE,
    _PROOF_QUESTIONS,
    _asked_by_annotation,
    _asking_context,
)
from lanky.ir.pretty import conjuncts, render

__all__ = [
    "BUILTIN_OVERRIDES",
    "abs_",
    "asked_by_if_clause",
    "binders",
    "concrete_sorts",
    "conj",
    "current_trace",
    "elementary_value",
    "exists",
    "exp",
    "forall",
    "has_sum",
    "imag",
    "literal_binders",
    "log",
    "max_",
    "min_",
    "mixed_partial",
    "reading_annotation",
    "real",
    "rerunning",
    "sort_points",
    "sqrt",
    "sum_",
]


# {{{ binder tracing


_FRESH = itertools.count()


class _Trace:
    """One binder-tracing context: the binders and guards of one generator."""

    def __init__(self, names: Sequence[str] = (), code: Any = None) -> None:
        self.names = list(names)
        #: The code object being traced, so that a truth value asked for from
        #: another frame can be told from the generator's own ``if`` clause.
        self.code = code
        self.binders: list[tuple[Var, Any]] = []
        self.guards: list[Any] = []

    def bind(self, domain: Any) -> Var:
        """Invent the bound variable for ``domain`` and record the binder."""
        if len(self.binders) < len(self.names):
            name = self.names[len(self.binders)]
        else:
            name = f"_i{next(_FRESH)}"
        var = Var(name)
        self.binders.append((var, domain))
        return var

    def add_guard(self, prop: Any) -> None:
        """Record a generator ``if`` clause."""
        self.guards.append(prop)

    def guard(self) -> Any:
        """Combine the recorded guards into one proposition, or ``None``."""
        if not self.guards:
            return None
        if len(self.guards) == 1:
            return self.guards[0]
        return LogicalAnd(tuple(self.guards))


#: The generators being read here, outermost first. Each thread and each task has its
#: own, so that a ``for`` clause binds in the generator it stands in.
_READING: ContextVar[tuple[_Trace, ...]] = ContextVar("lanky_reading", default=())


def current_trace() -> _Trace | None:
    """The innermost binder trace, or ``None`` outside tracing."""
    reading = _READING.get()
    return reading[-1] if reading else None


def asked_by_if_clause(frame: Any, prop: Any) -> bool:
    """Whether a truth value asked for now is the ``if`` clause of the generator being traced."""
    trace = current_trace()
    if trace is None:
        return False
    return _asking_context(frame, trace.code, prop) == "guard"


#: What an unbounded sort iterates while an annotation is rerun at concrete
#: values (see :func:`concrete_sorts`), or ``None`` outside such a rerun.
_SORT_POINTS: ContextVar[Callable[[Any], Sequence[Any]] | None] = ContextVar(
    "lanky_sort_points", default=None
)


def concrete_sorts(points: Callable[[Any], Sequence[Any]]) -> Any:
    """Iterate every sort concretely via ``points(sort)`` while the block runs."""
    return override(_SORT_POINTS, points)


def sort_points(sort: Any) -> Sequence[Any] | None:
    """The points ``sort`` iterates in a rerun at concrete values, or ``None`` outside one."""
    points = _SORT_POINTS.get()
    return None if points is None else points(sort)


def rerunning() -> bool:
    """Whether an annotation is being rerun at concrete values (see :func:`concrete_sorts`)."""
    return _SORT_POINTS.get() is not None


#: Whether a domain with a literal bound binds a generic point, as one with a
#: symbolic bound does (see :func:`literal_binders`).
_LITERAL_BINDERS: ContextVar[bool] = ContextVar("lanky_literal_binders", default=False)


def literal_binders() -> bool:
    """Whether ``Fin[3]`` is a binder over ``Fin(3)`` here, and not walked."""
    return _LITERAL_BINDERS.get()


def _binding_literals() -> Any:
    """Make every literal domain a binder while the block runs."""
    return override(_LITERAL_BINDERS, True)


class _Driven:
    """The outcome of running a generator once under binder tracing."""

    def __init__(self, trace: _Trace, values: list[Any]) -> None:
        self.binders = tuple(trace.binders)
        self.guard = trace.guard()
        self.values = values

    @property
    def body(self) -> Any:
        """The single symbolic value the generator yielded."""
        if not self.values and self.guard is not None:
            # The generic point was filtered out, and the only way that can
            # happen is a guard whose sense was inverted after lanky answered
            # it: capturing a guard answers ``True``, so ``not`` turns the one
            # point into none. The connective, not Python's keyword, is the fix.
            raise SymbolicBoolError(
                "the guard of this generator was written with Python's ``not``, "
                "which inverts the answer lanky gives while capturing the guard "
                "and leaves the quantifier empty; write ``~(...)`` instead "
                f"(the guard captured was {render(self.guard)!r})"
            )
        if len(self.values) != 1:
            raise MixedDomains(
                "a generator over a symbolic index type must yield exactly one "
                f"generic point, got {len(self.values)}: the comprehension walks a "
                "domain with a literal bound, Fin[3], beside one with a symbolic "
                "bound, Fin[n]. In an annotation each is a binder; elsewhere, nest "
                "the walk over the literal domain outside the comprehension"
            )
        return self.values[0]


def _binder_names(gen: Any) -> Sequence[str]:
    """Read the loop-target names off a generator expression's code object."""
    code = getattr(gen, "gi_code", None)
    if code is None:
        return ()
    return _code_binder_names(code)


@functools.lru_cache(maxsize=1024)
def _code_binder_names(code: Any) -> tuple[str, ...]:
    """:func:`_binder_names` of a generator with this code object."""
    names: list[str] = []
    storing = False
    for instruction in dis.get_instructions(code):
        if instruction.opname == "FOR_ITER":
            storing = True
        elif storing:
            if instruction.opname.startswith(("STORE_FAST", "STORE_DEREF", "STORE_NAME")):
                # CPython fuses a store with the next load or store into one
                # superinstruction, whose argument is then a tuple; the target
                # of the loop is the first of them.
                argument = instruction.argval
                names.append(str(argument[0] if isinstance(argument, tuple) else argument))
            storing = False
    if names:
        return tuple(names)
    return tuple(n for n in code.co_varnames[1:] if not n.startswith("."))


def _drive(gen: Iterable[Any]) -> _Driven:
    """Run ``gen`` to exhaustion once with binder tracing active."""
    trace = _Trace(_binder_names(gen), getattr(gen, "gi_code", None))
    with override(_READING, (*_READING.get(), trace)):
        values = list(gen)
    return _Driven(trace, values)


def binders(gen: Iterable[Any]) -> tuple[tuple[Var, Any], ...]:
    """Return the ``(variable, index type)`` pairs bound by ``gen``."""
    return _drive(gen).binders


#: Where a condition that does not mention the loop variable can go instead,
#: per builtin. A sum has no such place: its value would depend on the condition.
_OUTSIDE = {
    "all": "~(condition) | all(body for ...)",
    "any": "(condition) & any(body for ...)",
}


def _refuse_a_dropped_guard(driven: _Driven, word: str) -> None:
    """Raise if a generator over a concrete domain captured a symbolic guard."""
    if driven.binders or driven.guard is None:
        return
    # The trace pools what every point recorded, so a guard that does not
    # mention the loop variable comes back once per point; it is named once.
    captured = " and ".join(dict.fromkeys(render(g) for g in conjuncts(driven.guard)))
    # No point got through. Python's `not` does that, since it inverts the
    # answer lanky gives while capturing the guard, but so does a concrete
    # condition joined with `and` that holds at no point, so the hint is
    # conditional.
    inverted = (
        ""
        if driven.values
        else " (no point got through it: if it was written with Python's `not`, "
        "which inverts the answer lanky gives while capturing it, write `~(...)`)"
    )
    outside = _OUTSIDE.get(word)
    moved = (
        f"a condition that does not mention the loop variable can stand outside "
        f"the quantifier, as in {outside}; otherwise "
        if outside
        else ""
    )
    raise SymbolicBoolError(
        f"this {word}(...) walks a concrete domain point by point, and its guard "
        f"{captured!r} is symbolic, with no truth value at a point, so lanky "
        f"would have to drop it, which changes the statement{inverted}; {moved}"
        "give the domain a symbolic bound (a variable m with the hypothesis "
        "m == 3, say), so that the quantifier is a term that keeps its guard"
    )


def _over_points(values: Sequence[Any], word: str) -> Any:
    """``all`` or ``any`` (``word``) of what a generator over a concrete domain yielded."""
    terms = tuple(value for value in values if isinstance(value, prim.ExpressionNode))
    concrete = [value for value in values if not isinstance(value, prim.ExpressionNode)]
    if word == "all":
        if not terms or not builtins.all(concrete):
            return builtins.all(concrete)
        return terms[0] if len(terms) == 1 else LogicalAnd(terms)
    if not terms or builtins.any(concrete):
        return builtins.any(concrete)
    return terms[0] if len(terms) == 1 else LogicalOr(terms)


def forall(gen: Iterable[Any]) -> Any:
    """Universal quantification; the replacement for the builtin ``all``."""
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "all")
        return _over_points(driven.values, "all")
    return Forall(driven.binders, driven.body, driven.guard)


def exists(gen: Iterable[Any]) -> Any:
    """Existential quantification; the replacement for the builtin ``any``."""
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "any")
        return _over_points(driven.values, "any")
    return Exists(driven.binders, driven.body, driven.guard)


def sum_(gen: Iterable[Any]) -> Any:
    """Reduction; the replacement for the builtin ``sum``, exported as ``lanky.sum``."""
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "sum")
        return builtins.sum(driven.values)
    return Sum(driven.binders, as_term(driven.body), driven.guard)


def mixed_partial(function: Any, point: Any, x_order: Any, y_order: Any) -> MixedPartial:
    """Read the real mixed derivative of a scalar field on the plane at a symbolic order."""
    if not any(isinstance(arg, prim.ExpressionNode) for arg in (point, x_order, y_order)) and not (
        _ANNOTATION_CODE.get() and _asked_by_annotation(sys._getframe(1))
    ):
        raise Undecided("mixed derivatives require a derivative certificate")
    signature = inspect.signature(function)
    if len(signature.parameters) != 1:
        raise ValueError("mixed_partial expects a scalar field of one complex variable")
    variable = Var(next(iter(signature.parameters)))
    body = function(variable)

    def shadowed(node: Any) -> bool:
        if isinstance(node, prim.Variable):
            return node is not variable and node.name == variable.name
        if isinstance(node, prim.ExpressionNode):
            return shadowed(init_args(node))
        return isinstance(node, tuple | list) and any(shadowed(item) for item in node)

    if shadowed(body):
        raise ValueError(f"{variable.name} also names a captured value; rename the field argument")
    return MixedPartial(variable, body, point, x_order, y_order)


def has_sum(series: Any, limit: Any) -> HasSum:
    """State that an infinite sum indexed by Nat converges to the given limit."""
    from lanky.prelude import Nat

    if not isinstance(series, Sum):
        raise Undecided("a finite sample cannot determine convergence of a series")
    if len(series.binders) != 1 or series.binders[0][1] is not Nat or series.guard is not None:
        raise ValueError("has_sum expects an unguarded series over Nat")
    return HasSum(series, limit)


def abs_(value: Any) -> Any:
    """Absolute value; the replacement for the builtin ``abs``."""
    if isinstance(value, prim.ExpressionNode):
        return Abs(value)
    return builtins.abs(value)


def _extremum(function: str, values: tuple[Any, ...], given: dict[str, Any]) -> Any:
    """``max`` or ``min`` of two or more terms as an :class:`Extremum`; else Python's own."""
    if reading_annotation():
        values = tuple(map(as_term, values))
    if len(values) >= 2 and not given and any(
        isinstance(value, prim.ExpressionNode) for value in values
    ):
        return Extremum(function, tuple(values))
    from lanky.ir.scope import BuiltinName

    return BuiltinName(function)(*values, **given)


def max_(*values: Any, **given: Any) -> Any:
    """The larger of its arguments; the replacement for the builtin ``max`` (:class:`Extremum`)."""
    return _extremum("max", values, given)


def min_(*values: Any, **given: Any) -> Any:
    """The smaller of its arguments; the replacement for the builtin ``min`` (:class:`Extremum`)."""
    return _extremum("min", values, given)


def elementary_value(function: str, value: Any) -> Any:
    """The value of an elementary function at a number, as Python computes it."""
    if function not in ELEMENTARY_FUNCTIONS:
        raise ValueError(f"unknown elementary function {function!r}")
    if isinstance(value, bool) or not isinstance(value, numbers.Complex):
        raise TypeError(f"{function} takes a number, not {value!r}")
    if function in _PARTS:
        # a part of a number, which every number has
        return _PARTS[function](value)
    module = math if isinstance(value, numbers.Real) else cmath
    try:
        return getattr(module, function)(value)
    except ValueError as exc:
        if _TOTALIZED.get():
            # as Mathlib has it: Real.log 0 and Complex.log 0 are 0, Real.log
            # (-x) is Real.log x, and the square root of a negative number is 0
            if function == "log" and value != 0:
                return math.log(abs(value))
            if function in ("log", "sqrt"):
                return 0.0 if module is math else 0j
        raise UndefinedValue(
            f"{function}({value!r}) has no value in Python ({exc}), while "
            "Mathlib's function is total"
        ) from exc
    except OverflowError as exc:
        raise UndefinedValue(
            f"{function}({value!r}) has no value in Python ({exc}), while "
            "Mathlib's function is total"
        ) from exc


def _elementary(function: str) -> Callable[[Any], Any]:
    """The function a statement calls to apply one elementary function."""

    def apply(value: Any) -> Any:
        if isinstance(value, NamedNumber):
            value = value.term if reading_annotation() else float(value)  # type: ignore[arg-type]
        if isinstance(value, prim.ExpressionNode):
            return Elementary(function, value)
        if (
            _ANNOTATION_CODE.get()
            and isinstance(value, numbers.Complex)
            and not isinstance(value, bool)
            and _asked_by_annotation(sys._getframe(1))
        ):
            return Elementary(function, value)
        return elementary_value(function, value)

    apply.__name__ = apply.__qualname__ = function
    apply.__doc__ = (
        f"``{function}`` of a term, as an :class:`Elementary` node, of a number in an "
        "annotation being read, as one too, and of a number anywhere else, as Python "
        "computes it (see :func:`elementary_value`)."
    )
    return apply


#: The exponential, ``Real.exp`` or ``Complex.exp`` in Lean.
exp = _elementary("exp")
#: The natural logarithm, ``Real.log`` in Lean, and ``Complex.log`` for a complex
#: argument, which Lean has to keep off the branch cut (see :mod:`lanky.lean`).
log = _elementary("log")
#: The square root, ``Real.sqrt`` in Lean, and ``Complex.sqrt`` for a complex
#: argument, which Lean has to keep off the branch cut (see :mod:`lanky.lean`).
sqrt = _elementary("sqrt")
#: The real part, ``numpy.real``: ``Complex.re`` in Lean, and of a real number
#: the number itself.
real = _elementary("real")
#: The imaginary part, ``numpy.imag``: ``Complex.im`` in Lean, and ``0`` of a
#: real number.
imag = _elementary("imag")
#: The complex conjugate, ``numpy.conj``: Mathlib's ``starRingEnd ℂ``, and of a
#: real number the number itself.
conj = _elementary("conj")


def reading_annotation() -> bool:
    """Whether a statement is being read in this context: an annotation, or a written proof."""
    return bool(_ANNOTATION_CODE.get()) or _PROOF_QUESTIONS.get() is not None


#: The builtins that mean something else inside an annotation.
BUILTIN_OVERRIDES: dict[str, Any] = {
    "all": forall,
    "any": exists,
    "sum": sum_,
    "abs": abs_,
    "max": max_,
    "min": min_,
}


# }}}
