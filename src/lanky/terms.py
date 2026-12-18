"""Symbolic terms: pymbolic expressions that can also be propositions.

The design idea. lanky never parses Python. Annotations are Python expressions,
so lanky *evaluates* them in a scope whose unknown names become symbolic
variables (:class:`Scope`), and lets Python's own operator overloading build the
term. pymbolic is the shared expression language, so the terms lanky builds are
pymbolic expressions and a plugin such as loopty can lower them to loopy without
any translation step.

pymbolic on its own is not quite enough for propositions. ``a == b`` on a
pymbolic node is structural equality and answers a ``bool``, so an annotation
like ``off(0) == 0`` would collapse to ``False`` before lanky ever saw it. The
fix is small: every node lanky builds is an ordinary pymbolic node *subclass*
that overrides the comparison operators to build
:class:`pymbolic.primitives.Comparison` and the bitwise operators to build the
logical connectives. Mapper dispatch is inherited (a lanky :class:`Add` still
answers ``map_sum``), so every pymbolic mapper keeps working.

Five node types have no pymbolic counterpart and are added here:
:class:`Forall`, :class:`Exists`, :class:`Sum` (a reduction over a generator,
not addition), :class:`Abs` and :class:`Elementary`, a function of one argument
every reader knows applied to it: ``exp``, ``log`` or ``sqrt``, or a part of a
complex number, ``real``, ``imag`` or ``conj``.

Binders come from generators. ``all(p(r) for r in Fin[n])`` is an ordinary
generator expression; the builtin ``all`` is replaced by :func:`forall` while an
annotation is being evaluated, the index type's ``__iter__`` yields exactly one
fresh variable when its bound is symbolic, and the name of that variable is read
off the generator's code object so that the printed statement says ``r`` and not
``_i3``. A ``if`` clause in the generator records a guard: the truth value of a
symbolic proposition is undefined, so :meth:`PropositionMixin.__bool__` uses the
request as the signal that a guard was written, and raises outside binder
tracing. A concrete domain (``Fin[3]``) binds no binder: it is walked, and
the builtin answers over what the generator yielded, so a symbolic guard there
has nowhere to go and is refused rather than dropped.

A host that traces code of its own, as loopty traces a kernel's body, may
answer the other truth values that code asks for, in a generator's term too:
a conditional expression ``a if c else b``, ``not``, ``min(a, b)``. It reads
the innermost trace with :func:`current_trace`, and :func:`asked_by_if_clause`
tells it which question is the generator's ``if`` clause, which lanky keeps
answering. With no host answering, lanky refuses every truth value but the
``if`` clause's.
"""

from __future__ import annotations

import builtins
import cmath
import dataclasses
import dis
import enum
import functools
import inspect
import itertools
import keyword
import math
import numbers
import operator
import os
import sys
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from fractions import Fraction
from typing import Any, ClassVar

import pymbolic.primitives as prim
from pymbolic import expr_dataclass
from pymbolic.mapper import UnsupportedExpressionError
from pymbolic.mapper.evaluator import EvaluationMapper as _PymbolicEvaluationMapper

__all__ = [
    "Abs",
    "Add",
    "BUILTIN_OVERRIDES",
    "BuiltinName",
    "Call",
    "CodeReads",
    "Comparison",
    "Dim",
    "ELEMENTARY_FUNCTIONS",
    "EVALUATED_BUILTINS",
    "Elementary",
    "Exists",
    "Extremum",
    "Forall",
    "HasSum",
    "MixedPartial",
    "LogicalAnd",
    "LogicalNot",
    "LogicalOr",
    "MixedDomains",
    "OpaqueCall",
    "OpaqueFunction",
    "OpenPoint",
    "Polarity",
    "Scope",
    "Subscript",
    "Sum",
    "SymbolicBoolError",
    "Undecided",
    "UndefinedValue",
    "UnorderedComplex",
    "Var",
    "asked_by_if_clause",
    "asking_proof_questions",
    "binder_assignments",
    "binders",
    "code_reads",
    "concrete_sorts",
    "conj",
    "conjoin",
    "conjuncts",
    "current_trace",
    "dims",
    "disjoin",
    "elementary_value",
    "evaluate",
    "opaque",
    "evaluate_annotations",
    "closed_truth",
    "exact_reading",
    "exists",
    "exp",
    "forall",
    "has_sum",
    "mixed_partial",
    "free_names",
    "free_variables",
    "imag",
    "init_args",
    "is_totalized",
    "literal_binders",
    "log",
    "reading_annotation",
    "real",
    "render",
    "rerunning",
    "sort_free_names",
    "sort_points",
    "sqrt",
    "structurally_equal",
    "sum_",
    "totalized",
    "truth_value",
]


class SymbolicBoolError(TypeError):
    """Raised when Python asks for the truth value of a symbolic proposition.

    A proposition is a term, not a ``bool``. It becomes a ``bool`` only when it
    is evaluated at concrete values (:func:`evaluate`). The one place where
    Python may ask is the ``if`` clause of a generator expression being traced
    for binders, where the question is answered by recording a guard.
    """


class MixedDomains(ValueError):
    """Raised when one comprehension walks a literal domain and binds a symbolic one.

    ``all(... for x in Fin[3] for e in Fin[ne])``: the literal domain is walked
    point by point, and the symbolic one binds a generic point at each of
    them. :func:`evaluate_annotations` reads such an annotation again with
    every literal domain a binder (:func:`literal_binders`).
    """


class Undecided(Exception):
    """Raised when evaluation cannot answer a term from the points it was given.

    The case that matters is an existential over a sampled domain. ``Fin[n]``
    is enumerated, so ``any(...)`` over it is decided either way; ``Nat`` is
    *sampled*, so a handful of draws that produce no witness say nothing at all
    about whether one exists. Answering ``False`` there would turn a true
    statement into a counterexample, so evaluation declines instead, and the
    property tester drops the draw rather than counting it as evidence.

    A universal over a sampled domain is the mirror image. A draw that breaks
    it is a real counterexample, but a pass over a handful of draws is only
    evidence that it holds. That is what ``TESTED`` means where the statement
    asserts the universal, and nothing anywhere else: under a negation, in a
    hypothesis or the guard of a universal, or inside a sum, a ``True`` would
    be used as a certainty, so evaluation declines there (see
    :class:`Polarity`), and it declines as well when no draw reached the
    universal's guarded domain at all. A sum over a sampled domain declines
    wherever it stands, because the draws are not the domain.
    """


class UndefinedValue(ArithmeticError):
    """Raised when an elementary function is evaluated where Python gives it no value.

    ``math.log(0)`` and ``math.sqrt(-1)`` raise ``ValueError``, and
    ``math.exp(1000)`` overflows a float. Mathlib's ``Real.log``,
    ``Real.sqrt`` and ``Real.exp`` are total (``Real.log 0`` is ``0`` and the
    square root of a negative number is ``0``), so this is the same kind of gap
    as a division by zero: the sampled reading has no answer at the draw where
    the Lean reading has one. The property tester drops such a draw rather
    than count it as a counterexample, and :mod:`lanky.semantics` notes the
    gap on the fact. The tester's exact reading (:func:`exact_reading`) raises
    it for a logarithm or a square root outside its domain; its exponential
    never overflows.
    """


class UnorderedComplex(TypeError):
    """An ordering comparison that has no truth value at a complex operand."""


class Polarity(enum.Enum):
    """Where a proposition stands in the statement being evaluated.

    What a sampled answer is worth depends on where it is read. A universal
    over a sampled domain that breaks at a draw is false, wherever it stands;
    one that holds at every draw has only been seen to hold, and that is
    evidence, which is what ``TESTED`` means, only where the statement asserts
    it.

    ``POSITIVE`` is where the statement asserts the proposition: the goal, an
    operand of a conjunction or a disjunction that stands there, the body of a
    quantifier that does, and the guard and the refinements of an existential
    that does, which are conjuncts of what it claims. ``NEGATIVE`` is where
    the statement assumes or denies it: a hypothesis, the operand of a
    negation, and the guard and the refinements of a universal, which are the
    antecedent of what it claims. A ``True`` there counts against the
    statement, or lets a draw into the test, so it has to be certain.
    ``MIXED`` is both at once: a proposition whose truth value is used as a
    value, as an operand of a comparison (``p == q`` between propositions
    reads both ways), an arithmetic operation, a call or a sum.
    """

    POSITIVE = 1
    NEGATIVE = -1
    MIXED = 0

    def flipped(self) -> Polarity:
        """Where the operand of a negation that stands here stands."""
        return Polarity(-self.value)


#: What an operand with no answer at the values in hand raises: a quantifier the
#: draws leave open (:class:`Undecided`), a division by zero, which Python
#: raises where Lean's integer division is total, and an elementary function
#: outside its Python domain (:class:`UndefinedValue`), where Mathlib's is
#: total. None of them is a truth value, and none is an error in the statement.
_OPEN = (Undecided, ZeroDivisionError, UndefinedValue, UnorderedComplex)


#: Whether evaluation reads numbers exactly, as the property tester does (see
#: :func:`exact_reading`).
_EXACT: ContextVar[bool] = ContextVar("lanky_exact_reading", default=False)


@contextmanager
def exact_reading() -> Iterator[None]:
    """Evaluate with exact numbers while the block runs: the property tester's reading.

    Python computes a real number in floating point, and a statement read that
    way is refuted by rounding: ``(x + 0.1) - 0.1 == x`` is false at most
    floats ``x``, and Lean proves it (#33). Inside this block every evaluation
    reads the reals exactly (see :mod:`lanky.intervals`): a float literal is
    the rational number it holds, a complex literal is a
    :class:`~lanky.intervals.ComplexValue` of its parts, ``n / 2`` and ``2 **
    -1`` of integers are fractions, ``exp``, ``log`` and ``sqrt`` are exact
    where the value is rational and enclosed where it is not, and a comparison
    the enclosures cannot settle is :class:`Undecided`, unless it is an
    equality the statement asserts and the enclosures agree to
    (:meth:`LankyEvaluationMapper.map_comparison`). The values the evaluation
    is given are whatever they are: the tester draws fractions for ``Real``.

    Outside it evaluation is Python's, which is what running the file computes,
    and what :meth:`lanky.theory.Theorem.__call__` reports.
    """
    token = _EXACT.set(True)
    try:
        yield
    finally:
        _EXACT.reset(token)


#: Whether a proposition with no variable in it answers for its truth (see
#: :func:`closed_truth`).
_CLOSED_TRUTH: ContextVar[bool] = ContextVar("lanky_closed_truth", default=False)


@contextmanager
def closed_truth() -> Iterator[None]:
    """Answer the truth of a proposition with no variable in it, while the block runs.

    A written proof's native run (:mod:`lanky.proofs.native`) runs its body
    at numbers, where a helper a step calls can still hand back a term:
    ``from_sympy`` of sympy's Laplacian at ``x = 1``, ``y = 2`` is a term of
    numbers alone. An ``assert`` asks for its truth, which a proposition
    refuses where a variable could still change it; one with none is
    evaluated instead, in the block's reading.
    """
    token = _CLOSED_TRUTH.set(True)
    try:
        yield
    finally:
        _CLOSED_TRUTH.reset(token)


#: Whether what Python has no value for is read as Lean has it (see :func:`totalized`).
_TOTALIZED: ContextVar[bool] = ContextVar("lanky_totalized", default=False)


@contextmanager
def totalized() -> Iterator[None]:
    """Read what Python has no value for as Lean has it, while the block runs (#99).

    Lean's arithmetic is total where Python's raises: ``x / 0`` and ``x // 0``
    are ``0``, ``x % 0`` is ``x``, ``0 ** -1`` is ``0``, ``Real.log 0`` is
    ``0``, ``Real.log (-x)`` is ``Real.log x``, the square root of a negative
    number is ``0`` and ``Complex.log 0`` is ``0`` (see :mod:`lanky.semantics`).
    Inside this block :func:`elementary_value` answers so where Python
    raises, and so do the operators of :mod:`lanky.faithful`'s second reading;
    a family applied outside its domain, which Lean's statement never does
    (:func:`lanky.lean.check_applications`), is ``0``
    (:class:`lanky.testing.Table`). An exponential that overflows a float
    still has no value.

    Nothing reads a statement this way to decide it: the faithfulness check
    reads both an annotation and its term so where both have no value, so
    that what follows the operation that had none is compared on both sides
    (:mod:`lanky.faithful`).
    """
    token = _TOTALIZED.set(True)
    try:
        yield
    finally:
        _TOTALIZED.reset(token)


def is_totalized() -> bool:
    """Whether the block of :func:`totalized` is running."""
    return _TOTALIZED.get()


@functools.cache
def _intervals() -> Any:
    """:mod:`lanky.intervals`, imported when first asked for, since it imports this module."""
    from lanky import intervals

    return intervals


def conjoin(operands: Iterable[Callable[[], bool]]) -> bool:
    """The conjunction of ``operands``, read three-valued, as Kleene's strong ``and``.

    Each operand is a thunk that answers a truth value, and they are asked in
    order. The first ``False`` answers the conjunction, whatever an operand
    before it could not answer: a conjunction with a false conjunct is false
    however the others come out. An operand with no answer here (see
    :data:`_OPEN`) is passed over and the walk goes on, and when nothing
    settles the conjunction the first such answer is raised again at the end.
    So ``p & q`` and ``q & p`` agree, where a walk that stopped at its first
    undecided operand gave up on a conjunction a later operand refutes.

    That is sound wherever the conjunction stands. One operand's certain
    ``False`` settles it, whatever the undecided operand would have been, and
    a ``True`` counts for as much as it did before.

    The walk still stops at the first ``False``, so an operand after it is
    never asked: ``(k > 0) & (10 // k > 1)`` does not divide by zero at
    ``k = 0``. An operand after an undecided one is asked now, and anything it
    raises that is not an open answer (a ``TypeError`` for a value that is not
    a truth value, say) is raised; the undecided operand used to keep it from
    being asked at all.

    Raises:
        Undecided: If no operand is ``False`` and one of them was undecided,
            or the ``ZeroDivisionError`` or :class:`UndefinedValue` that one
            raised.
    """
    pending: Exception | None = None
    for operand in operands:
        try:
            if not operand():
                return False
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return True


def disjoin(operands: Iterable[Callable[[], bool]]) -> bool:
    """The disjunction of ``operands``, read three-valued; the mirror of :func:`conjoin`.

    The first ``True`` answers the disjunction, whatever an operand before it
    could not answer, and when no operand is ``True`` the first open answer is
    raised again.

    Raises:
        Undecided: If no operand is ``True`` and one of them was undecided,
            or the ``ZeroDivisionError`` or :class:`UndefinedValue` that one
            raised.
    """
    pending: Exception | None = None
    for operand in operands:
        try:
            if operand():
                return True
        except _OPEN as exc:
            if pending is None:
                pending = exc
    if pending is not None:
        raise pending
    return False


# {{{ operator-overloading mixins


#: What each arithmetic operator builds, as pymbolic's operators build it, from
#: the term it is called on and the other operand. It is for an operand
#: pymbolic's own operators refuse, a ``Fraction`` (see :func:`_make_binary`).
_BUILDS: dict[str, Callable[[Any, Any], Any]] = {
    "add": lambda term, other: prim.Sum((term, other)),
    "radd": lambda term, other: prim.Sum((other, term)),
    "sub": lambda term, other: prim.Sum((term, -other)),
    "rsub": lambda term, other: prim.Sum((other, -term)),
    "mul": lambda term, other: prim.Product((term, other)),
    "rmul": lambda term, other: prim.Product((other, term)),
    "truediv": lambda term, other: prim.Quotient(term, other),
    "rtruediv": lambda term, other: prim.Quotient(other, term),
    "floordiv": lambda term, other: prim.FloorDiv(term, other),
    "rfloordiv": lambda term, other: prim.FloorDiv(other, term),
    "mod": lambda term, other: prim.Remainder(term, other),
    "rmod": lambda term, other: prim.Remainder(other, term),
    "pow": lambda term, other: prim.Power(term, other),
    "rpow": lambda term, other: prim.Power(other, term),
}


def _make_binary(name: str) -> Callable[..., Any]:
    """Wrap one pymbolic arithmetic operator so that it answers a lanky node.

    A ``Fraction`` is an operand like an ``int`` or a ``float`` (#76).
    pymbolic's operators take no ``Fraction``, so Python fell back on the
    ``Fraction``'s own: ``x ** Fraction(1, 3)`` became ``x **
    0.3333333333333333``, a float every oracle reads as the rational it holds
    and not as a cube root, and ``Fraction(1, 3) * x`` raised. The node is
    built here instead, as pymbolic builds it for a number. A base the
    ``Fraction`` made a float of is taken back (see :func:`_fraction_base`).
    """
    base = getattr(prim.ExpressionNode, f"__{name}__")
    build = _BUILDS[name]

    def operation(self: Any, other: Any) -> Any:
        if name == "rpow" and isinstance(other, float):
            other = _fraction_base(other, sys._getframe(1))
        result = build(self, other) if isinstance(other, Fraction) else base(self, other)
        if result is NotImplemented:
            return NotImplemented
        return lift(result)

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the lanky counterpart of pymbolic's ``__{name}__``."
    return operation


def _fraction_base(value: float, frame: Any) -> Any:
    """The ``Fraction`` that ``Fraction.__pow__`` made ``value`` of, or ``value``.

    For ``Fraction(1, 3) ** x`` Python asks the ``Fraction`` first, and
    before CPython 3.12.5 its ``__pow__`` made itself a float for an exponent
    it did not know and raised that to the term (CPython gh-119189), so the
    term's ``__rpow__`` was handed ``0.3333333333333333``. ``frame``, the
    frame that asked, is then that ``__pow__``, whose first argument is the
    ``Fraction``, and the base is taken from there. A float written as one
    is no ``Fraction``'s and is kept.
    """
    if frame is None or frame.f_code is not Fraction.__pow__.__code__:
        return value
    given = frame.f_locals.get(frame.f_code.co_varnames[0])
    if isinstance(given, Fraction) and float(given) == value:
        return given
    return value


def _make_unary(name: str) -> Callable[..., Any]:
    """Wrap one pymbolic unary operator so that it answers a lanky node."""
    base = getattr(prim.ExpressionNode, f"__{name}__")

    def operation(self: Any) -> Any:
        return lift(base(self))

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the lanky counterpart of pymbolic's ``__{name}__``."
    return operation


def _make_bitwise(name: str) -> Callable[..., Any]:
    """Wrap one of pymbolic's ``^``, ``<<`` and ``>>`` so that it answers a lanky node.

    They are integer arithmetic, and only an integer is an operand of one, so
    nothing but pymbolic's own operator builds the node.
    """
    base = getattr(prim.ExpressionNode, f"__{name}__")

    def operation(self: Any, other: Any) -> Any:
        result = base(self, other)
        if result is NotImplemented:
            return NotImplemented
        return lift(result)

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the lanky counterpart of pymbolic's ``__{name}__``."
    return operation


class SymbolicMixin:
    """Operator overloading shared by every lanky term.

    Arithmetic is pymbolic's, with the result re-tagged as the lanky subclass so
    that the next operator applied to it is lanky's again. Comparisons build
    :class:`Comparison` instead of answering ``bool``; ``&``, ``|`` and ``~``
    build the logical connectives rather than bitwise ones, because lanky terms
    are mathematics and not bit patterns. ``^``, ``<<`` and ``>>`` are integer
    arithmetic, and re-tagged as the rest is: left as pymbolic's own nodes,
    ``(k ^ 1) == 0`` compared them structurally and answered ``False``, and
    ``(k << 2) > 5`` raised, where a program means the proposition. Python's
    ``abs`` of a term is lanky's :class:`Abs`, as an annotation's is.
    """

    def __hash__(self) -> int:
        """Hash as the underlying pymbolic node does, but not for an annotation's own code.

        Raises:
            TypeError: If the hash is asked for by the code of an annotation
                being evaluated, as a dict or a set lookup or display there
                asks for it (see :func:`_refuse_hashing`).
        """
        if _ANNOTATION_CODE.get():
            _refuse_hashing(self, sys._getframe(1))
        return super().__hash__()  # type: ignore[misc]

    def __format__(self, spec: str) -> str:
        """Format as any object is, but not for an annotation's own code.

        Raises:
            TypeError: If the text is asked for by the code of an annotation
                being evaluated, as an f-string or ``str.format`` there asks
                for it (see :func:`_refuse_text`).
        """
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__format__(spec)

    def __str__(self) -> str:
        """Print as the underlying pymbolic node does, but not for an annotation's own code.

        Raises:
            TypeError: If the text is asked for by the code of an annotation
                being evaluated, as a ``%`` format or an f-string's ``!s``
                there asks for it (see :func:`_refuse_text`).
        """
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__str__()

    def __repr__(self) -> str:
        """Represent as the underlying pymbolic node does, but not for an annotation's own code.

        Raises:
            TypeError: If the text is asked for by the code of an annotation
                being evaluated, as an f-string's ``!r`` there asks for it
                (see :func:`_refuse_text`).
        """
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__repr__()

    def __bool__(self) -> bool:
        """Answer as the underlying pymbolic node does, but not for an annotation's own code.

        A proposition answers for itself (:class:`PropositionMixin`); this is
        the truth value of a number, which Python reads as ``x != 0``.
        pymbolic answers it from the structure, ``True`` for ``i`` and
        ``False`` for ``i*0``, and asks it so itself, to flatten a sum or a
        product.

        Raises:
            SymbolicBoolError: If the truth value is asked for by the code of an
                annotation being evaluated, as ``and``, ``or``, ``not``, a
                conditional expression or an ``if`` clause there asks for it
                (see :func:`_refuse_truth`).
        """
        if _ANNOTATION_CODE.get():
            _refuse_truth(self, sys._getframe(1))
        asker = _PROOF_QUESTIONS.get()
        if asker is not None:
            asker.number(self, sys._getframe(1))
        answer = getattr(super(), "__bool__", None)
        return True if answer is None else answer()

    def __float__(self) -> float:
        """Python's float of a term with no variable in it, as ``math.floor(exp(2))`` asks for one.

        pymbolic's float evaluates the term with an evaluator of its own,
        which knows none of lanky's nodes. An annotation's ``exp(2)`` is a
        term since #81, so ``math.floor`` and ``math.isclose`` of it, which
        ask for its float, raised pymbolic's ``UnsupportedExpressionError``,
        where they computed with Python's float before. A term with no
        variable in it is read as Python reads it (:func:`evaluate`), which is
        what the file run as a program computes, and the faithfulness check's
        rerun; a term with a variable has no value until it is evaluated, and
        raises as pymbolic does, except to an annotation's own code, which is
        told what to write instead (:func:`_refuse_a_number`, #112).

        Raises:
            TypeError: If the term has a variable in it and the float is
                asked for by the code of an annotation being evaluated, as
                ``math.sqrt`` or ``math.isclose`` there asks for it.
        """
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1))
        try:
            return super().__float__()  # type: ignore[misc]
        except UnsupportedExpressionError:
            if free_variables(self):
                raise
            return float(evaluate(self, {}))

    def __floor__(self) -> int:
        """``math.floor`` of a term with no variable in it, which is the floor of its float.

        Python asks a value for ``__floor__`` before it asks for its float, so
        this is where ``math.floor`` of a term is named as the call it is
        (#112): a term with a variable has no floor until it is evaluated, and
        the code of an annotation being evaluated is told to write ``x // 1``,
        which is the floor as a term.

        Raises:
            TypeError: If the term has a variable in it and ``math.floor`` is
                called on it by the code of an annotation being evaluated.
        """
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1), "math.floor")
        return math.floor(self.__float__())

    def __ceil__(self) -> int:
        """``math.ceil`` of a term with no variable in it, which is the ceiling of its float.

        As :meth:`__floor__`, with ``-(-x // 1)`` the ceiling as a term.

        Raises:
            TypeError: If the term has a variable in it and ``math.ceil`` is
                called on it by the code of an annotation being evaluated.
        """
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1), "math.ceil")
        return math.ceil(self.__float__())

    # {{{ comparisons build propositions

    def __eq__(self, other: Any) -> Comparison:  # type: ignore[override]
        """Build the proposition ``self == other``."""
        return Comparison(self, "==", other)

    def __ne__(self, other: Any) -> Comparison:  # type: ignore[override]
        """Build the proposition ``self != other``."""
        return Comparison(self, "!=", other)

    def __lt__(self, other: Any) -> Comparison:
        """Build the proposition ``self < other``."""
        return Comparison(self, "<", other)

    def __le__(self, other: Any) -> Comparison:
        """Build the proposition ``self <= other``."""
        return Comparison(self, "<=", other)

    def __gt__(self, other: Any) -> Comparison:
        """Build the proposition ``self > other``."""
        return Comparison(self, ">", other)

    def __ge__(self, other: Any) -> Comparison:
        """Build the proposition ``self >= other``."""
        return Comparison(self, ">=", other)

    # }}}

    # {{{ logical connectives

    def __and__(self, other: Any) -> LogicalAnd:
        """Build the conjunction ``self and other``."""
        return LogicalAnd((self, other))

    def __rand__(self, other: Any) -> LogicalAnd:
        """Build the conjunction ``other and self``."""
        return LogicalAnd((other, self))

    def __or__(self, other: Any) -> LogicalOr:
        """Build the disjunction ``self or other``."""
        return LogicalOr((self, other))

    def __ror__(self, other: Any) -> LogicalOr:
        """Build the disjunction ``other or self``."""
        return LogicalOr((other, self))

    def __invert__(self) -> LogicalNot:
        """Build the negation ``not self``."""
        return LogicalNot(self)

    # }}}

    def __abs__(self) -> Abs:
        """Build the absolute value ``abs(self)``, as lanky's :class:`Abs` (#94).

        Python's ``abs`` of a term used to fall through to pymbolic's
        ``__abs__``, which builds a plain ``Call`` of a variable named
        ``abs``: an ordering of it raised ``expressions don't have an
        order``, and ``==`` and ``!=`` of it were pymbolic's structural
        equality, a ``bool`` while the term was built, so ``(127 ==
        abs(c[i])) * 1`` held ``0`` where the body compares. It is the node
        an annotation's ``abs`` builds (:func:`abs_`), which the evaluator,
        the Lean printer and the CAS bridge read, and a plugin lowers.
        """
        return Abs(self)

    def __call__(self, *args: Any) -> Call:
        """Build an application ``self(...)``, the way a family is indexed."""
        return Call(self, tuple(args))

    def __getitem__(self, index: Any) -> Subscript:
        """Build a subscript ``self[...]``."""
        return Subscript(self, index)

    # {{{ lanky 0.5's words of a chain, refused with the assert to write (lanky.chains)

    def equals(self, term: Any, *, by: Any = None) -> Any:
        """Refused: lanky 0.5's link, ``x.equals(y, by=f)``; write ``assert x == y, by(f)``."""
        from lanky.chains import refuse_word

        return refuse_word(self, "==", term, by, sys._getframe(1))

    def at_most(self, term: Any, *, by: Any = None) -> Any:
        """Refused: write ``assert x <= y, by(f)``."""
        from lanky.chains import refuse_word

        return refuse_word(self, "<=", term, by, sys._getframe(1))

    def less_than(self, term: Any, *, by: Any = None) -> Any:
        """Refused: write ``assert x < y, by(f)``."""
        from lanky.chains import refuse_word

        return refuse_word(self, "<", term, by, sys._getframe(1))

    def at_least(self, term: Any, *, by: Any = None) -> Any:
        """Refused: write ``assert x >= y, by(f)``."""
        from lanky.chains import refuse_word

        return refuse_word(self, ">=", term, by, sys._getframe(1))

    def more_than(self, term: Any, *, by: Any = None) -> Any:
        """Refused: write ``assert x > y, by(f)``."""
        from lanky.chains import refuse_word

        return refuse_word(self, ">", term, by, sys._getframe(1))

    # }}}


for _name in (
    "add", "radd", "sub", "rsub", "mul", "rmul",
    "truediv", "rtruediv", "floordiv", "rfloordiv",
    "mod", "rmod", "pow", "rpow",
):
    setattr(SymbolicMixin, f"__{_name}__", _make_binary(_name))

for _name in ("xor", "rxor", "lshift", "rlshift", "rshift", "rrshift"):
    setattr(SymbolicMixin, f"__{_name}__", _make_bitwise(_name))

for _name in ("neg", "pos"):
    setattr(SymbolicMixin, f"__{_name}__", _make_unary(_name))

del _name


# {{{ where a truth value was asked for


#: What to say about each way of asking for the truth value of a proposition.
_MISUSE = {
    "boolop": (
        "the proposition {prop!r} was used as an operand of Python's ``and``, "
        "``or`` or ``not``, which short-circuits on a truth value and would "
        "silently drop part of what you wrote; build the connective instead: "
        "``&`` for and, ``|`` for or, ``~`` for not (mind the precedence: "
        "``(a < b) & (b < c)``)"
    ),
    "foreign": (
        "the truth value of {prop!r} was asked for outside the ``if`` clause of "
        "the generator being traced, most likely by an ``if`` or a ``while`` "
        "statement inside a function the annotation calls; a proposition becomes "
        "a bool only when it is evaluated at concrete values"
    ),
    "call": (
        "the truth value of {prop!r} was asked for by a function the generator "
        "being traced calls, or by an ``in`` test, and not by its ``if`` clause: "
        "Python's ``min``, ``max`` and ``sorted`` compare their arguments, and "
        "``x in range(3)`` compares ``x`` with each number in turn, so reading "
        "the answer as a guard would keep one comparison of many and say "
        "something else; a proposition becomes a bool only when it is evaluated "
        "at concrete values"
    ),
    "value": (
        "the truth value of {prop!r} was asked for by the generator being "
        "traced, and not by its ``if`` clause: a conditional expression ``a if "
        "c else b`` picks one branch by it, Python's ``not`` negates it, and a "
        "comparison of two tuples or lists compares their items one by one, "
        "so reading the answer as a guard would keep one branch or one "
        "comparison and say something else; write the condition with the "
        "connectives ``&``, ``|`` and ``~``, in the generator's ``if`` clause "
        "where it is one, and compare items rather than tuples"
    ),
}

#: The instructions that run code of the interpreter's own, which can ask a
#: value for its truth without a frame of its own: a call of a builtin, an
#: ``in`` test, which compares its operand with each member, and the step of
#: a loop over an iterator a builtin made, such as ``filter``'s.
_CALLING = ("CALL", "CALL_KW", "CALL_FUNCTION_EX", "CONTAINS_OP", "FOR_ITER")

#: What a comparison instruction is when its operands are swapped, which is
#: how Python answers ``0 < i``: ``int`` declines, and the term's ``__gt__``
#: builds ``i > 0``.
_REFLECTED = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}

#: Instructions the compiler puts between a conditional jump and what comes
#: after it that do nothing (3.14 marks the branch not taken).
_INERT = ("NOT_TAKEN", "NOP")


@functools.lru_cache(maxsize=64)
def _instructions(code: Any) -> tuple[tuple[Any, ...], dict[int, int]]:
    """The instructions of a code object, and an offset-to-index table."""
    listing = tuple(dis.get_instructions(code))
    return listing, {instruction.offset: index for index, instruction in enumerate(listing)}


def _asking_context(frame: Any, code: Any, prop: Any = None) -> str:
    """Classify the bytecode that asked for a truth value: guard, or a mistake.

    The one place Python may ask for the truth value of a proposition is the
    ``if`` clause of the generator expression being traced, and the answer is to
    record a guard. Every other way of getting there is a mistake, and worth
    catching because it is silent. ``prop`` is the proposition asked about.

    ``and`` and ``or`` short-circuit. ``if a and b`` happens to survive, because
    CPython compiles a conjunction in a comprehension filter into two successive
    tests and both are recorded; ``if a or b`` does not, because answering the
    first test truthfully skips the second operand entirely and the disjunction
    is quietly narrowed to its left half. Used as a value rather than as a
    filter, as in a body ``a and b``, the left operand becomes a guard and only
    the right one is the body. The bytecode tells the cases apart: a boolean
    operator used as a value copies its operand before testing it (``COPY``),
    and the arms of a short-circuiting ``or`` jump to one shared target. Both
    shapes were read off CPython 3.12 and 3.13.

    An ``if`` or a ``while`` inside a function the annotation calls asks from
    another frame entirely, and whatever it records would be attached to the
    wrong generator. A builtin the generator calls asks from no frame of its
    own, so the frame is the generator's, stopped at the call: ``min(i, j)``
    in a body asks for ``j < i``, and recording that as a guard turned
    ``all(min(i, j) <= i for ...)`` into a statement about the points where
    ``j < i`` (#63). So does an ``in`` test, ``if i in range(3)``, which asks
    for ``i == 0`` and stops. Either is a call (:data:`_CALLING`).

    What is left is told apart by what an ``if`` clause does with a point it
    rejects: it goes back to the loop for the next one (:func:`_filters`).
    Python asks for a truth value in the generator's own frame in other
    places too, and the answer recorded as a guard said something else. A
    conditional expression ``a if c else b`` picks a branch by ``c``, so
    ``all((f(i) if i < 3 else -1) >= 0 for ...)`` became a statement about
    the points below ``3``, which Lean proved and which is false wherever
    ``n > 3``. ``not c`` in a body became the guard ``c`` and the body
    ``False``. And a comparison of two tuples or lists compares their items
    with ``==`` until two differ, so ``all((i, 0) == (k, 0) for ...)`` became
    ``True`` wherever ``i == k``. Each of them is refused (``value``).

    A comparison in an ``if`` clause asks about its own value (on 3.13 and
    later the comparison answers the bool itself) only when the proposition
    is that comparison, with its operator or the reflected one
    (:func:`_compares`). The items of two tuples compared with ``<`` are
    compared with ``==``, which is refused; compared with ``==`` they are the
    clause's own question asked item by item, and the conjunction of the
    guards recorded is what the equality of two tuples means.

    A layout the check does not recognize as an ``if`` clause is refused. It
    used to be read as a guard, so that the check would never invent a
    mistake on an interpreter it did not know; but that is how the
    conditional expression, ``not`` and the comparison of tuples got through,
    and a statement refused costs a proof at worst.
    """
    if frame is None:
        return "guard"
    if code is not None and frame.f_code is not code:
        return "foreign"
    listing, index_of = _instructions(frame.f_code)
    position = index_of.get(frame.f_lasti)
    if position is None:
        return "value"
    current = listing[position]
    if current.opname in _CALLING:
        return "call"
    previous = listing[position - 1] if position else None
    if current.opname.startswith("POP_JUMP_IF"):
        # 3.12: the jump itself converts the value it pops.
        jump_at = position
    elif current.opname == "TO_BOOL" or (
        current.opname == "COMPARE_OP" and _compares(current, prop)
    ):
        # 3.13 and later: TO_BOOL, or a comparison the compiler told to answer
        # a bool, and the jump is the instruction after it.
        jump_at = position + 1
        if jump_at >= len(listing) or not listing[jump_at].opname.startswith("POP_JUMP_IF"):
            return "value"
    else:
        return "value"
    if previous is not None and previous.opname == "COPY":
        return "boolop"
    jump = listing[jump_at]
    for other_at in range(jump_at + 1, len(listing)):
        other = listing[other_at]
        if (
            other.opname == jump.opname
            and other.argval == jump.argval
            and _tests_a_value(listing, other_at)
        ):
            return "boolop"
    if not _filters(listing, index_of, jump_at):
        return "value"
    return "guard"


def _compares(instruction: Any, prop: Any) -> bool:
    """Whether ``prop`` is the comparison ``instruction`` makes, not one of its items'.

    Python answers ``0 < i`` with the term's ``__gt__``, so the reflected
    operator counts as the same comparison. The instruction names its
    operator as ``<`` on 3.12 and as ``bool(<)`` on 3.13 and later, where it
    answers a bool itself.
    """
    if not isinstance(prop, prim.Comparison):
        return False
    operator = instruction.argrepr
    if operator.startswith("bool(") and operator.endswith(")"):
        operator = operator[len("bool(") : -1]
    return operator in _REFLECTED and prop.operator in (operator, _REFLECTED[operator])


def _past_inert(listing: tuple[Any, ...], position: int) -> int:
    """The first instruction at ``position`` or after it that does something."""
    while position < len(listing) and listing[position].opname in _INERT:
        position += 1
    return position


def _filters(listing: tuple[Any, ...], index_of: dict[int, int], jump_at: int) -> bool:
    """Whether the conditional jump at ``jump_at`` is a generator's ``if`` clause.

    A clause sends the point it rejects back to its loop, to the ``FOR_ITER``
    that draws the next one. CPython 3.12 to 3.14 compile it as a jump over a
    ``JUMP_BACKWARD`` to the loop, taken for a point the clause keeps, and a
    jump straight to such a ``JUMP_BACKWARD`` would be the same clause written
    the other way round. A conditional expression jumps to its other branch,
    and ``and`` or ``or`` used as a value to the end of the operator, so
    neither is a clause.
    """
    loops = {instruction.offset for instruction in listing if instruction.opname == "FOR_ITER"}

    def backward(position: int) -> bool:
        return (
            position < len(listing)
            and listing[position].opname == "JUMP_BACKWARD"
            and listing[position].argval in loops
        )

    target = index_of.get(listing[jump_at].argval)
    if target is None:
        return False
    step = _past_inert(listing, jump_at + 1)
    if backward(step):
        return step < target <= _past_inert(listing, step + 1)
    return backward(_past_inert(listing, target))


def _tests_a_value(listing: tuple[Any, ...], position: int) -> bool:
    """Whether the jump at ``position`` consumes a truth value of its own.

    Two jumps to one target are the arms of a short-circuiting ``or`` only when
    both of them are testing something; a jump the compiler emitted for control
    flow, such as the one that ends a loop body, is not.
    """
    if position == 0:
        return False
    return listing[position - 1].opname in (
        "TO_BOOL",
        "COMPARE_OP",
        "CONTAINS_OP",
        "IS_OP",
        "CALL",
        "LOAD_FAST",
        "LOAD_GLOBAL",
        "LOAD_DEREF",
    )


# }}}


# {{{ where a term was hashed or made into text


#: The code of each annotation being evaluated, outermost first, by the ``id``
#: of each code object, which the mapping keeps alive: the annotation compiled,
#: and every generator expression and lambda in it (see
#: :func:`evaluate_annotations`). It is a context's own, so a thread that
#: finishes reading an annotation unmarks its own and not another thread's.
_ANNOTATION_CODE: ContextVar[tuple[dict[int, Any], ...]] = ContextVar(
    "lanky_annotation_code", default=()
)


def _nested_code(code: Any) -> dict[int, Any]:
    """``code`` and every code object compiled inside it, by ``id``.

    A generator expression and a lambda are code objects of their own, among
    the constants of the code they are written in; a comprehension of 3.12
    and later runs in the code around it.
    """
    found = {id(code): code}
    pending = [code]
    while pending:
        for constant in pending.pop().co_consts:
            if isinstance(constant, type(code)) and id(constant) not in found:
                found[id(constant)] = constant
                pending.append(constant)
    return found


#: The builtins whose call reads a module's globals by a name the code does not
#: spell: code that calls one can read any name of its module.
_DYNAMIC_READS = frozenset({"globals", "vars", "eval", "exec"})


@dataclasses.dataclass(frozen=True)
class CodeReads:
    """What a code object, and the code compiled inside it, reads by name.

    Attributes:
        names: The names it reads, writes or deletes in its globals, in the
            order the code first names them.
        bare: Those of them it reads as a value, and not only to read an
            attribute off it: ``helpers`` of ``f(helpers)``, not of
            ``helpers.TABLE``.
        chains: A global it reads and then the attributes it reads off it,
            ``("helpers", "TABLE", "get")`` for ``helpers.TABLE.get(i)``.
        free_chains: The same, rooted at a variable it closes over.
        free_bare: The variables it closes over that it reads as a value.
        dynamic: Whether it calls ``globals``, ``vars``, ``eval`` or
            ``exec``, and so can read any name of its globals.
        imports: The names it imports as it runs, a module or a name in
            one: ``helpers`` of ``import helpers`` and of ``from . import
            helpers``.
    """

    names: tuple[str, ...]
    bare: frozenset[str]
    chains: tuple[tuple[str, ...], ...]
    free_chains: tuple[tuple[str, ...], ...]
    free_bare: frozenset[str]
    dynamic: bool
    imports: tuple[str, ...] = ()


#: The instructions that read a name in a code object's globals.
_GLOBAL_LOADS = frozenset({"LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"})

#: The instructions that bind or unbind a name in a code object's globals.
_GLOBAL_STORES = frozenset({"STORE_GLOBAL", "DELETE_GLOBAL", "STORE_NAME", "DELETE_NAME"})

#: The instructions that read a variable a code object closes over.
_FREE_LOADS = frozenset({"LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"})

#: The instructions that read an attribute off what the instruction before left.
_ATTRIBUTE_LOADS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})

#: Instructions that leave what the instruction before them left as it is.
_PASSING = frozenset({"CACHE", "EXTENDED_ARG", "NOP", "NOT_TAKEN"})


@functools.lru_cache(maxsize=4096)
def code_reads(code: Any) -> CodeReads:
    """What ``code`` and the code compiled inside it read by name (see :class:`CodeReads`).

    It is read off the instructions, so a name the code only reads as an
    attribute, ``sum`` of ``np.sum``, is no global it reads.
    """
    names: dict[str, None] = {}
    imports: dict[str, None] = {}
    # a chain is a name read, global or free, and the attributes read off it
    # since, as (free, [name, attribute, ...])
    read: dict[bool, tuple[set[str], dict[tuple[str, ...], None]]] = {
        False: (set(), {}),
        True: (set(), {}),
    }
    for nested in _nested_code(code).values():
        chain: tuple[bool, list[str]] | None = None
        for instruction in (*dis.get_instructions(nested), None):
            opname = instruction.opname if instruction is not None else ""
            if opname in _PASSING:
                continue
            if opname in _ATTRIBUTE_LOADS and chain is not None:
                chain[1].append(instruction.argval)
                continue
            if chain is not None:
                free, path = chain
                single, longer = read[free]
                if len(path) == 1:
                    single.add(path[0])
                else:
                    longer[tuple(path)] = None
            chain = None
            if opname in _GLOBAL_LOADS:
                names[instruction.argval] = None
                chain = (False, [instruction.argval])
            elif opname in _GLOBAL_STORES:
                names[instruction.argval] = None
            elif opname in _FREE_LOADS:
                chain = (True, [instruction.argval])
            elif opname in ("IMPORT_NAME", "IMPORT_FROM"):
                imports[instruction.argval] = None
    bare, chains = read[False]
    free_bare, free_chains = read[True]
    return CodeReads(
        names=tuple(names),
        bare=frozenset(bare),
        chains=tuple(chains),
        free_chains=tuple(free_chains),
        free_bare=frozenset(free_bare),
        dynamic=not _DYNAMIC_READS.isdisjoint(names),
        imports=tuple(imports),
    )


@contextmanager
def _reading(code: Any) -> Iterator[None]:
    """Mark ``code``, an annotation compiled, as the annotation being evaluated."""
    token = _ANNOTATION_CODE.set((*_ANNOTATION_CODE.get(), _nested_code(code)))
    try:
        yield
    finally:
        _ANNOTATION_CODE.reset(token)


def _refuse_hashing(term: Any, frame: Any) -> None:
    """Refuse a term's hash to the code of an annotation being evaluated (#73).

    An annotation is Python run on terms, and a dict or a set finds a key by
    its hash before it compares anything. A term's hash is its structure's,
    so a term used as a key matches no concrete key, and the lookup answers
    as if the key were absent without asking the term for a truth value,
    which is where a misuse is otherwise caught (:func:`_asking_context`):
    ``{0: 1}.get(i, 0)`` was ``0`` while the annotation was read, so ``all(f(i)
    * 0 == {0: 1}.get(i, 0) for i in Fin[n])`` became ``f(i)*0 == 0``, which
    Lean proved and which is false at ``i = 0``. ``i in {0, 1}`` was
    ``False`` the same way.

    So a term is unhashable to the annotation's own code, as a list is: the
    hash a dict or a set lookup, a dict or set display, or a cache asks for
    there is refused, naming the fix. ``frame`` is the frame that asked for
    the hash. A builtin such as ``dict.get`` has no frame of its own, so it
    is the annotation's. One the annotation calls by name runs in lanky's
    :meth:`BuiltinName.__call__`, which stands in for the annotation's frame
    here: ``set(i for k in range(1))``, and the key function of ``max([0,
    1], key=functools.partial({0: 5}.get, i))``, hashed ``i`` in that frame
    and answered as if ``i`` were never ``0``. lanky and pymbolic hash terms
    in their own code, as a type's hash hashes its bound, and their frames
    are not the annotation's. Neither is a function the annotation calls.

    Raises:
        TypeError: If ``frame`` runs the code of an annotation being
            evaluated, or calls a builtin for it.
    """
    if not _asked_by_annotation(frame):
        return
    raise TypeError(
        f"{render(term)} was hashed by the annotation, as a dict or a set lookup "
        "or display there hashes its keys: a dict or a set finds a key by its "
        "hash before it compares anything, and a term's hash is its structure's, "
        "so a term matches no concrete key and the lookup would answer as if it "
        "were absent, which says something else than what was written. A term is "
        "no key of a dict and no member of a set in an annotation: write a table "
        "indexed by a term as a family, a parameter Fn[...] with hypotheses that "
        "give its values, and a membership test as comparisons joined with |, as "
        "in (i == 0) | (i == 1)"
    )


def _refuse_text(term: Any, frame: Any) -> None:
    """Refuse a term's text to the code of an annotation being evaluated.

    A term's text is what it is written as, whatever value it takes, as its
    hash is its structure's (:func:`_refuse_hashing`): ``f"{i}"`` was ``"i"``
    while the annotation was read, so ``{"0": 1}.get(f"{i}", 0)`` was ``0``
    and ``len(f"{i}")`` was ``1``, and Lean proved the statements built on
    them, false at ``i = 0`` and at ``i = 10``. Nothing asked the term for a
    truth value lanky could refuse. ``str(i)`` and ``repr(i)`` are refused
    already, as builtins applied to a term (:class:`BuiltinName`); an
    f-string, ``str.format`` and a ``%`` format ask for the text without a
    builtin, and are refused here, in the frames :func:`_refuse_hashing`
    refuses a hash to. lanky's own messages print terms in its own frames.

    Raises:
        TypeError: If ``frame`` runs the code of an annotation being
            evaluated, or calls a builtin for it.
    """
    if not _asked_by_annotation(frame):
        return
    raise TypeError(
        f"{render(term)} was made into text by the annotation, as an f-string, "
        "str.format or a % format there makes it: a term's text is what it is "
        "written as, the same whatever value it takes, so a string made of it, "
        "and whatever is read off that string, says something else than what was "
        "written. A term is no string in an annotation: compare the term itself, "
        "as in (i == 0) | (i == 1)"
    )


def _refuse_truth(term: Any, frame: Any) -> None:
    """Refuse the truth value of a term that is a number to an annotation's own code.

    Python reads a number as true where it is not zero, and a term is no
    number until it is evaluated, so its truth value was pymbolic's, the same
    at every value it takes: ``i`` was true and ``i*0`` false. ``1 if i else
    0`` was ``1``, ``i and True`` was ``True``, ``not i`` was ``False``, and
    ``(i - i) or 5`` was ``i - i``, and Lean proved the statements built on
    them, false at ``i = 0``. A proposition's truth value is refused there
    already (:class:`PropositionMixin`), and a number's is refused the same
    way, in the frames :func:`_refuse_hashing` refuses a hash to, the ``if``
    clause of a generator included. pymbolic asks for it in its own frames.

    Raises:
        SymbolicBoolError: If ``frame`` runs the code of an annotation being
            evaluated, or calls a builtin for it.
    """
    if not _asked_by_annotation(frame):
        return
    raise SymbolicBoolError(
        f"the truth value of {render(term)} was asked for by the annotation, as "
        "Python's and, or and not, a conditional expression a if c else b, or an "
        "if clause ask for it: Python reads a number as true where it is not zero, "
        "and a term is no number until it is evaluated, so the answer would be "
        "the same at every value it takes and say something else than what was "
        f"written. Compare it instead, as in {render(term)} != 0, and join "
        "propositions with &, | and ~"
    )


def _refuse_a_number(term: Any, frame: Any, call: str | None = None) -> None:
    """Refuse to make a term with a variable a Python number for an annotation's own code (#112).

    ``math.floor``, ``math.sqrt``, ``math.isclose`` and the other functions
    of Python's ``math`` module compute on numbers, and ask their argument
    for one: ``math.floor`` for its floor, the others for its float. A term
    with no variable in it gives the number Python computes
    (:meth:`SymbolicMixin.__float__`); one with a variable has none until it
    is evaluated, and the annotation ``math.floor(x) >= x - 1`` raised
    pymbolic's ``UnknownVariableError: x``, which names neither the call nor
    what to write instead. It is refused here with both, in the frames
    :func:`_refuse_hashing` refuses a hash to: ``call`` names the function
    when it is known, ``math.floor`` and ``math.ceil``, which have terms to
    write in their place, and otherwise the message names the functions that
    ask for a float. Code that is not an annotation's, a kernel's body that
    loopty traces among it, gets pymbolic's error as before.

    Raises:
        TypeError: If ``term`` has a variable in it and ``frame`` runs the
            code of an annotation being evaluated, or calls a builtin for it.
    """
    if not _asked_by_annotation(frame) or not free_variables(term):
        return
    shown = render(term)
    operand = (
        shown if isinstance(term, prim.Variable | prim.Subscript | prim.Call | Elementary)
        else f"({shown})"
    )
    instead = {"math.floor": f"{operand} // 1", "math.ceil": f"-(-{operand} // 1)"}
    if call in instead:
        what = "floor" if call == "math.floor" else "ceiling"
        raise TypeError(
            f"{call}({shown}) applies Python's {call} to a symbolic value, which "
            f"lanky has no term for: {call} computes on a number, and {shown} is "
            f"no number until it is evaluated. Write {instead[call]}, which is the "
            f"{what} of {shown} as a term"
        )
    raise TypeError(
        f"{shown} was made a Python number by the annotation, as math.sqrt, "
        "math.isclose and the other functions of Python's math module make their "
        f"arguments: they compute on numbers, and {shown} is no number until it is "
        "evaluated, so lanky has no term for them. Write what is meant with terms: "
        "lanky.exp, lanky.log and lanky.sqrt are terms, and so is "
        f"{operand} // 1, the floor of {shown}"
    )


def _asked_by_annotation(frame: Any) -> bool:
    """Whether ``frame`` runs the code of an annotation being evaluated, or a builtin it calls.

    A builtin called from Python code has no frame of its own, so what it
    asks for is asked by the frame that called it. One the annotation calls
    by name runs in :meth:`BuiltinName.__call__`, which stands in for the
    annotation's frame, and so do :func:`max_` and :func:`min_`, which hand
    what is no term to it.
    """
    standing_in = (
        BuiltinName.__call__.__code__,
        _extremum.__code__,
        max_.__code__,
        min_.__code__,
    )
    while frame is not None and frame.f_code in standing_in:
        frame = frame.f_back
    code = frame.f_code if frame is not None else None
    return any(id(code) in reading for reading in _ANNOTATION_CODE.get())


def _hashed_unless_annotation(cls: type) -> type:
    """Give ``cls`` the hash pymbolic generated for it, refused as :func:`_refuse_hashing` says.

    :func:`pymbolic.expr_dataclass` puts a hash of its own on the class it
    decorates, which takes the place of the one :class:`SymbolicMixin` has.
    """
    generated = cls.__hash__

    def __hash__(self: Any) -> int:
        if _ANNOTATION_CODE.get():
            _refuse_hashing(self, sys._getframe(1))
        return generated(self)

    __hash__.__qualname__ = f"{cls.__qualname__}.__hash__"
    __hash__.__doc__ = SymbolicMixin.__hash__.__doc__
    cls.__hash__ = __hash__  # type: ignore[method-assign]
    return cls


# }}}


#: What answers the truth value of a proposition while a written proof is
#: traced (see :func:`asking_proof_questions`), or ``None`` outside one.
_PROOF_QUESTIONS: ContextVar[Any] = ContextVar("lanky_proof_questions", default=None)


@contextmanager
def asking_proof_questions(asker: Any) -> Iterator[None]:
    """Have ``asker`` answer the truth values a written proof's own ``if`` asks for.

    A theorem's body is a proof, and its ``if`` is a case split
    (:mod:`lanky.proofs`): the body is run once per path, and each
    proposition its own code asks the truth value of is answered by the
    tracer, which schedules the answers, ``asker.ask(prop, frame)``. A
    number's truth value asked for by the body's own code is refused there,
    ``asker.number(term, frame)``, as an annotation's is. Binder tracing
    comes first: a generator inside the body records its ``if`` clause as
    a guard, as anywhere else.
    """
    token = _PROOF_QUESTIONS.set(asker)
    try:
        yield
    finally:
        _PROOF_QUESTIONS.reset(token)


class PropositionMixin(SymbolicMixin):
    """A term whose value is a truth value.

    Asking for ``bool`` of one is an error, except inside binder tracing, where
    the question can only come from the ``if`` clause of a generator expression
    and is answered by recording the proposition as a guard, and inside the
    trace of a written proof, where the proof's own ``if`` is a case split
    whose answer the tracer schedules (:func:`asking_proof_questions`).
    """

    def __bool__(self) -> bool:
        """Record a guard while tracing binders; answer a proof's case split; otherwise refuse."""
        trace = current_trace()
        if trace is None:
            asker = _PROOF_QUESTIONS.get()
            if asker is not None:
                return asker.ask(self, sys._getframe(1))
            if _CLOSED_TRUTH.get() and not free_names(self):
                answer = evaluate(self, {})
                if isinstance(answer, bool):
                    return answer
            raise SymbolicBoolError(
                f"the truth value of the symbolic proposition {render(self)!r} is "
                "undefined; evaluate the @claim at concrete values (claim(...), "
                "claim.test()) or keep it symbolic"
            )
        context = _asking_context(sys._getframe(1), trace.code, self)
        if context != "guard":
            raise SymbolicBoolError(_MISUSE[context].format(prop=render(self)))
        trace.add_guard(self)
        return True


# }}}


# {{{ node types


class Var(SymbolicMixin, prim.Variable):
    """A symbolic variable: a :class:`pymbolic.primitives.Variable` that compares."""


class Dim(Var):
    """A symbolic dimension token for naming extents in annotations.

    Declaring ``n = Dim("n")`` (or ``n, m = dims("n m")``) binds symbolic
    dimension names in Python so that dependent index annotations such as
    ``Fn[Fin[n + 1], Real]`` work both under ``from __future__ import
    annotations`` (with no ``F821`` undefined-name lint errors) and under eager
    annotation evaluation. A function or claim parameter of the same name
    shadows a module-level ``Dim`` during both symbolic reading and concrete
    reruns.

    A ``Dim`` represents an integer extent inside an index type or arithmetic
    expression (``Fin[n]``, ``Fin[n + 1]``, ``2 * n``), not a sort: annotating
    a parameter directly with a ``Dim`` (``x: n``) is refused.
    """

    def __init__(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"Dim name must be a string, got {type(name).__name__}")
        if not name or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                f"Dim name must be a valid non-empty Python identifier, got {name!r}"
            )
        super().__init__(name)


def dims(names: str | Sequence[str]) -> tuple[Dim, ...]:
    """Create a tuple of :class:`Dim` tokens from a name string or sequence.

    A string may separate names by whitespace and/or commas::

        n, m, n_q = dims("n m n_q")
        n, m, n_q = dims("n, m, n_q")

    Always returns a ``tuple[Dim, ...]`` so tuple unpacking has a precise static
    type; use ``Dim("n")`` directly for a single dimension token.

    Raises:
        TypeError: If ``names`` is neither a string nor a sequence of strings.
        ValueError: If no names are given, any name is not a valid Python
            identifier, or a name is repeated.
    """
    if isinstance(names, str):
        parts = names.replace(",", " ").split()
    elif isinstance(names, Sequence) and not isinstance(names, bytes | bytearray):
        parts = list(names)
    else:
        raise TypeError(
            f"dims() expects a string or sequence of strings, got {type(names).__name__}"
        )
    if not parts:
        raise ValueError("dims() requires at least one dimension name")
    result = tuple(Dim(part) for part in parts)
    seen: set[str] = set()
    for dim in result:
        if dim.name in seen:
            raise ValueError(f"duplicate dimension name {dim.name!r} in dims()")
        seen.add(dim.name)
    return result


class Add(SymbolicMixin, prim.Sum):
    """Addition. Named ``Add`` because :class:`Sum` here is the reduction."""


class Product(SymbolicMixin, prim.Product):
    """Multiplication."""


class Quotient(SymbolicMixin, prim.Quotient):
    """True division."""


class FloorDiv(SymbolicMixin, prim.FloorDiv):
    """Floor division."""


class Remainder(SymbolicMixin, prim.Remainder):
    """Remainder."""


class Power(SymbolicMixin, prim.Power):
    """Exponentiation."""


class BitwiseXor(SymbolicMixin, prim.BitwiseXor):
    """Exclusive or, of integers bit by bit, as in ``k ^ 1``."""


class LeftShift(SymbolicMixin, prim.LeftShift):
    """Left shift of an integer, as in ``k << 2``."""


class RightShift(SymbolicMixin, prim.RightShift):
    """Right shift of an integer, as in ``k >> 1``."""


class Call(SymbolicMixin, prim.Call):
    """Application of a family to arguments, as in ``off(r)``."""


class Subscript(SymbolicMixin, prim.Subscript):
    """Subscript of an array-like term, as in ``x[i]``."""


class Comparison(PropositionMixin, prim.Comparison):
    """A comparison proposition, as in ``off(0) == 0``."""


class LogicalAnd(PropositionMixin, prim.LogicalAnd):
    """Conjunction."""


class LogicalOr(PropositionMixin, prim.LogicalOr):
    """Disjunction."""


class LogicalNot(PropositionMixin, prim.LogicalNot):
    """Negation."""


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Forall(PropositionMixin, prim.ExpressionNode):
    """Universal quantification over index-type binders.

    ``binders`` are ``(variable, domain)`` pairs, outermost first, exactly as
    written in the generator expression. ``guard`` is the generator's ``if``
    clause when there is one, and restricts the domain rather than weakening the
    body, which is what a decision procedure wants to see.
    """

    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None



@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Exists(PropositionMixin, prim.ExpressionNode):
    """Existential quantification, with the same shape as :class:`Forall`."""

    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None



@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Sum(SymbolicMixin, prim.ExpressionNode):
    """A reduction over binders: the value of ``lanky.sum(body for i in dom)``.

    This is not pymbolic's ``Sum`` (which is addition, and is :class:`Add`
    here). A plugin lowers this node through ``registry.term_lowerings``; that
    is how loopty turns it into a loopy reduction.
    """

    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None

    mapper_method: ClassVar[str] = "map_lanky_sum"


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class MixedPartial(SymbolicMixin, prim.ExpressionNode):
    """A real mixed partial of a scalar field on the complex plane, along 1 and i."""

    variable: Var
    body: Any
    point: Any
    x_order: Any
    y_order: Any


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class HasSum(PropositionMixin, prim.ExpressionNode):
    """Convergence of a numeric series indexed by the naturals to its specified limit."""

    series: Sum
    limit: Any


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Abs(SymbolicMixin, prim.ExpressionNode):
    """Absolute value."""

    operand: Any


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Extremum(SymbolicMixin, prim.ExpressionNode):
    """The larger or the smaller of its arguments: ``max(a, b)`` or ``min(a, b)``.

    An annotation's ``max`` and ``min`` of terms (:func:`max_`, :func:`min_`),
    as Python's of numbers: ``abs(u0 - nu * (u0 - u1)) <= max(abs(u0),
    abs(u1))`` says a step stays within the larger of the two values it
    mixes. Lean's is ``max a b``, core Lean's for the integers and Mathlib's
    for the reals; complex numbers have no order, as in Python.

    Attributes:
        function: ``"max"`` or ``"min"``.
        arguments: What it is the largest or the smallest of, two or more.
    """

    function: str
    arguments: tuple[Any, ...]


#: The elementary functions a statement can apply, by the name it spells them:
#: ``exp``, ``log`` and ``sqrt``, and the parts of a complex number, its real
#: part, its imaginary part and its conjugate, by numpy's names.
ELEMENTARY_FUNCTIONS = ("exp", "log", "sqrt", "real", "imag", "conj")

#: The parts of a complex number among :data:`ELEMENTARY_FUNCTIONS`, each as
#: Python computes it of a number: of a real number, the number itself, ``0``
#: and the number.
_PARTS: dict[str, Callable[[Any], Any]] = {
    "real": lambda value: value.real,
    "imag": lambda value: value.imag,
    "conj": lambda value: value.conjugate(),
}


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class Elementary(SymbolicMixin, prim.ExpressionNode):
    """A function of one argument: ``exp(x)``, ``log(x)``, ``sqrt(x)``, ``real(z)``, ``conj(z)``.

    A node of its own rather than a :class:`Call` of a variable named ``exp``,
    because a call is how a family is applied, and a family is a parameter the
    statement binds: a statement that binds a family called ``exp`` means that
    family, and one that writes ``lanky.exp`` means the function every reader
    knows. At concrete values it is ``math``'s function for a real argument and
    ``cmath``'s for a complex one (:func:`elementary_value`); the Lean printer
    writes it as ``Real.exp`` or ``Complex.exp``, which is Mathlib. Its mapper
    method is ``map_elementary``. Its argument can be a number: an
    annotation's ``exp(1)`` is ``e`` to every oracle, and not the float
    nearest it (#81).

    The parts of a complex number are nodes of this kind too, by numpy's
    names: ``real(z)``, ``imag(z)`` and ``conj(z)``, which Python computes as
    ``z.real``, ``z.imag`` and ``z.conjugate()``, so that of a real number
    they are the number, ``0`` and the number. The Lean printer writes
    ``Complex.re z``, ``Complex.im z`` and ``(starRingEnd ℂ) z``, Mathlib's
    conjugate. ``-beta * conj(alpha) / real(alpha * conj(alpha))`` is
    ``-beta / alpha`` divided out by the conjugate, one real division, as a
    kernel computes it.
    """

    function: str
    argument: Any



@dataclasses.dataclass(frozen=True, eq=False)
class OpaqueFunction:
    """A mathematical function declared by its signature, with an optional numerical reader.

    Optional CAS metadata:

    - ``sympy_name``: name of the corresponding callable on ``sympy`` (for
      example ``"hankel1"`` or ``"besselj"``) when the CAS bridge should
      translate applications of this declaration to and from SymPy.
    - ``expand_func``: whether :func:`lanky.cas.simplify_difference` should
      follow ``sympy.simplify`` with ``sympy.expand_func`` for identities
      involving this declaration (useful for special-function order recurrences).
    """

    name: str
    signature: Any
    evaluator: Callable[..., Any] | None
    sympy_name: str | None = None
    expand_func: bool = False

    def _with_frozen_evaluator(self, evaluator: Callable[..., Any]) -> OpaqueFunction:
        """Preserve this declaration's metadata when its callback is snapshotted."""
        return dataclasses.replace(self, evaluator=evaluator)

    def __call__(self, *arguments: Any) -> Any:
        if len(arguments) != len(self.signature.indices):
            raise TypeError(f"{self.name} takes {len(self.signature.indices)} arguments")
        if any(isinstance(arg, prim.ExpressionNode) for arg in arguments) or (
            _ANNOTATION_CODE.get() and _asked_by_annotation(sys._getframe(1))
        ):
            return OpaqueCall(self, arguments)
        return self.value(arguments)

    def value(self, arguments: tuple[Any, ...], *, exact: bool = False) -> Any:
        """Read a point numerically; an approximate answer cannot refute an exact claim."""
        if self.evaluator is None:
            raise Undecided(f"{self.name} has no numerical evaluator")
        if exact and self.sympy_name:
            raise Undecided(f"{self.name} has no certified numerical enclosure")
        try:
            result = self.evaluator(*arguments)
        except (ArithmeticError, TypeError, ValueError) as exc:
            raise Undecided(f"{self.name} is undefined at these arguments: {exc}") from exc
        if exact and not isinstance(
            result, (numbers.Rational, _intervals().Interval, _intervals().ComplexValue)
        ):
            raise Undecided(f"{self.name} returned an approximation without an enclosure")
        kind = self.signature.entries.name
        values = {
            "Int": numbers.Integral, "Nat": numbers.Integral,
            "Real": (numbers.Real, _intervals().Interval),
            "Complex": (numbers.Complex, _intervals().Interval, _intervals().ComplexValue),
        }
        if (isinstance(result, bool) or not isinstance(result, values[kind])
                or (kind == "Nat" and result < 0)):
            raise Undecided(f"{self.name} returned a value outside its declared sort {kind}")
        return result


@_hashed_unless_annotation
@expr_dataclass(eq=False)
class OpaqueCall(SymbolicMixin, prim.ExpressionNode):
    """An application of one declared symbol; distinct declarations can share a spelling."""

    symbol: OpaqueFunction
    arguments: tuple[Any, ...]


def opaque(
    name: str,
    arity: int,
    *,
    evaluate: Callable[..., Any] | None = None,
    signature: Any = None,
    sympy_name: str | None = None,
    expand_func: bool = False,
) -> OpaqueFunction:
    """Declare a function of complex arguments and values, or give its scalar ``Fn`` signature.

    Lean quantifies the function and can use only its declared hypotheses. Python calls
    ``evaluate`` on concrete arguments. The exact tester accepts rationals and validated
    interval enclosures. Pass ``sympy_name`` to connect the declaration to a SymPy
    function in the CAS bridge, and ``expand_func=True`` when simplifying differences
    involving it should apply ``sympy.expand_func``.
    """
    from lanky.prelude import Complex, Fn, FnType, Sort

    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError("an opaque function needs a Python identifier")
    if type(arity) is not int or arity < 1:
        raise ValueError("an opaque function needs a positive integer arity")
    if evaluate is not None and not callable(evaluate):
        raise TypeError("evaluate must be callable")
    if sympy_name is not None and (
        not isinstance(sympy_name, str) or not sympy_name.isidentifier()
    ):
        raise ValueError("sympy_name must be a Python identifier")
    if not isinstance(expand_func, bool):
        raise TypeError("expand_func must be a bool")
    if signature is None:
        signature = Fn[(Complex,) * (arity + 1)]
    if not isinstance(signature, FnType) or len(signature.indices) != arity:
        raise TypeError(f"{name} needs an Fn signature with {arity} arguments")
    if not all(
        isinstance(sort, Sort) and sort.name in ("Nat", "Int", "Real", "Complex")
        for sort in (*signature.indices, signature.entries)
    ):
        raise TypeError(f"{name} needs scalar argument and value sorts")
    return OpaqueFunction(
        name, signature, evaluate, sympy_name=sympy_name, expand_func=expand_func
    )


#: Plain pymbolic node types and the lanky subclass that replaces them.
_COUNTERPART: dict[type, type] = {
    prim.Variable: Var,
    prim.Sum: Add,
    prim.Product: Product,
    prim.Quotient: Quotient,
    prim.FloorDiv: FloorDiv,
    prim.Remainder: Remainder,
    prim.Power: Power,
    prim.BitwiseXor: BitwiseXor,
    prim.LeftShift: LeftShift,
    prim.RightShift: RightShift,
    prim.Call: Call,
    prim.Subscript: Subscript,
    prim.Comparison: Comparison,
    prim.LogicalAnd: LogicalAnd,
    prim.LogicalOr: LogicalOr,
    prim.LogicalNot: LogicalNot,
}


def init_args(expr: Any) -> tuple[Any, ...]:
    """The constructor arguments of a pymbolic node, in order.

    Every node is a dataclass, so its fields are its constructor arguments.
    """
    if dataclasses.is_dataclass(expr):
        return tuple(getattr(expr, field.name) for field in dataclasses.fields(expr))
    return tuple(expr.__getinitargs__())


def lift(expr: Any) -> Any:
    """Re-tag a plain pymbolic node as its lanky counterpart, shallowly.

    Children are left alone: they were built by lanky operators already, or they
    are constants.
    """
    counterpart = _COUNTERPART.get(type(expr))
    if counterpart is None:
        return expr
    return counterpart(*init_args(expr))


# }}}


# {{{ binder tracing


_FRESH = itertools.count()


class _Trace:
    """One binder-tracing context: the binders and guards of one generator.

    :func:`current_trace` hands the innermost one to a domain being iterated
    and to a host that traces code of its own. These parts are public:

    - ``binders``: the ``(variable, domain)`` pairs bound so far, outermost
      first, one per ``for`` clause the generator has reached.
    - ``names``: the names the generator's ``for`` clauses give their
      targets, read off its code, in order. The next binder is named after
      the next of them, so a host may give a binder another name by
      replacing its entry before the binder is bound.
    - :meth:`bind`, which binds the next binder over a domain.

    The guards are lanky's: only the generator's ``if`` clause records one
    (:func:`asked_by_if_clause`).
    """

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


_TRACE_STACK: list[_Trace] = []


def current_trace() -> _Trace | None:
    """The innermost binder trace, or ``None`` outside tracing.

    Index types call this from ``__iter__`` to decide whether to yield one
    generic point or to enumerate concretely. It is public, as are the
    trace's ``binders`` and ``names`` and its ``bind`` (:class:`_Trace`): a
    host that traces code of its own, such as loopty, binds its domains'
    points with them.
    """
    return _TRACE_STACK[-1] if _TRACE_STACK else None


def asked_by_if_clause(frame: Any, prop: Any) -> bool:
    """Whether a truth value asked for now is the ``if`` clause of the generator being traced.

    Inside a generator that lanky traces for binders, as the one of
    ``lanky.sum(t for k in Fin[n] if c)``, lanky answers one truth question
    itself: the ``if`` clause's, which it records as the guard. It refuses
    every other (:class:`SymbolicBoolError`), since a guard recorded there
    would say something else than what was written: a conditional expression
    in the term, Python's ``not``, a comparison of two tuples, ``min`` of two
    terms, an ``if`` in a function the term calls.

    A host that traces code of its own, such as loopty, can answer those by
    following each branch. It asks this first::

        frame = sys._getframe(1)
        if asked_by_if_clause(frame, prop):
            ...  # the generator's if clause: lanky answers, and records the guard
        else:
            ...  # anything else: a branch the host follows both ways

    ``frame`` is the frame that asked, ``sys._getframe(1)`` in a
    ``__bool__``, and ``prop`` the proposition asked about. The question is
    about the innermost binder trace (:func:`current_trace`); outside one
    the answer is ``False``. Asking records nothing.

    ``if a and b`` asks two questions, and both are the clause's. ``if a or
    b`` asks about ``a`` in a way lanky refuses, since its answer would drop
    ``b``, and that question is not the clause's: a host that answers it
    changes which points the clause keeps, so a host compares the guards its
    runs record as well as their terms.
    """
    trace = current_trace()
    if trace is None:
        return False
    return _asking_context(frame, trace.code, prop) == "guard"


#: What an unbounded sort iterates while an annotation is rerun at concrete
#: values (see :func:`concrete_sorts`), or ``None`` outside such a rerun.
_SORT_POINTS: ContextVar[Callable[[Any], Sequence[Any]] | None] = ContextVar(
    "lanky_sort_points", default=None
)


@contextmanager
def concrete_sorts(points: Callable[[Any], Sequence[Any]]) -> Iterator[None]:
    """Iterate every sort concretely while the block runs: an annotation rerun at a point.

    An annotation is read once on terms, where ``for k in Nat`` binds one
    generic point. The faithfulness check (:mod:`lanky.faithful`) runs the
    same annotation again at concrete values of its parameters, and there a
    sort is a domain to walk like any other: ``Nat``, which has no end,
    iterates ``points(Nat)``, a finite sample of it, which the check then
    evaluates the term over too, and a ``Fin`` whose bound is a number that
    is not an ``int`` is walked as the evaluator walks it, to the bound's
    integer part.
    """
    token = _SORT_POINTS.set(points)
    try:
        yield
    finally:
        _SORT_POINTS.reset(token)


def sort_points(sort: Any) -> Sequence[Any] | None:
    """The points ``sort`` iterates in a rerun at concrete values, or ``None`` outside one.

    See :func:`concrete_sorts`.
    """
    points = _SORT_POINTS.get()
    return None if points is None else points(sort)


def rerunning() -> bool:
    """Whether an annotation is being rerun at concrete values (see :func:`concrete_sorts`)."""
    return _SORT_POINTS.get() is not None


#: Whether a domain with a literal bound binds a generic point, as one with a
#: symbolic bound does (see :func:`literal_binders`).
_LITERAL_BINDERS: ContextVar[bool] = ContextVar("lanky_literal_binders", default=False)


def literal_binders() -> bool:
    """Whether ``Fin[3]`` is a binder over ``Fin(3)`` here, and not walked.

    It is while :func:`evaluate_annotations` reads an annotation again whose
    first reading mixed a literal domain with a symbolic one in one
    comprehension (:class:`MixedDomains`): ``all(grad[x, e] == ... for x in
    Fin[3] for e in Fin[ne])`` is then a universal over ``x in Fin(3), e in
    Fin(ne)``, and ``sum(... for d in Fin[3] for c in Fin[n])`` a sum over
    both. Everywhere else a literal domain is walked, so that ``sum(c[t] for
    t in Fin[2])`` is ``c[0] + c[1]`` and runs under plain ``python``.
    """
    return _LITERAL_BINDERS.get()


@contextmanager
def _binding_literals() -> Iterator[None]:
    """Make every literal domain a binder while the block runs (:func:`literal_binders`)."""
    token = _LITERAL_BINDERS.set(True)
    try:
        yield
    finally:
        _LITERAL_BINDERS.reset(token)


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
    """Read the loop-target names off a generator expression's code object.

    The names are what makes a printed statement readable: ``forall r in
    Fin(n)`` rather than ``forall _i7 in Fin(n)``. They are taken from the
    bytecode, in the order the targets are stored, because the obvious source
    is wrong in a case that matters: a target a nested comprehension closes
    over is a cell variable rather than a local, so ``co_varnames`` has only
    ``.0`` in it for the outer generator of ``all(all(p(i, j) for j in ...) for
    i in ...)``. Reading the stores keeps that ``i``, and keeps the order.

    An unrecognized shape (a tuple target, say) gives no name, and the binder
    falls back to a fresh one, which is correct and merely less readable.

    The names are read once per code object (:func:`_code_binder_names`). A
    kernel's body runs the same comprehension once per instance when it is
    run natively, and disassembling it each time was most of what a sum
    cost: about 15 of the 45 seconds of a check of a file whose faithful
    checks run sum-factorized kernels (lanky #125).
    """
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
    _TRACE_STACK.append(trace)
    try:
        values = list(gen)
    finally:
        _TRACE_STACK.pop()
    return _Driven(trace, values)


def binders(gen: Iterable[Any]) -> tuple[tuple[Var, Any], ...]:
    """Return the ``(variable, index type)`` pairs bound by ``gen``.

    The generator is consumed. In symbolic mode each index type yields exactly
    one fresh variable, so one pair per ``for`` clause comes back.
    """
    return _drive(gen).binders


#: Where a condition that does not mention the loop variable can go instead,
#: per builtin. A sum has no such place: its value would depend on the condition.
_OUTSIDE = {
    "all": "~(condition) | all(body for ...)",
    "any": "(condition) & any(body for ...)",
}


def _refuse_a_dropped_guard(driven: _Driven, word: str) -> None:
    """Raise if a generator over a concrete domain captured a symbolic guard.

    A concrete domain (``Fin[3]``) is walked point by point, so the generator
    binds no binder and the quantifier is answered by the builtin, over the
    values it yielded. A guard that mentions a variable of the statement
    (``if n > 100``) has no truth value at a point. Asking for one while the
    generator is traced records it and answers ``True``, so every point was
    yielded and the guard was dropped: ``sum(1 for i in Fin[3] if n > 100)``
    became ``3`` before any sampling happened, and the statement around it a
    constant, refuted at draws where it is true. ``all`` and ``any`` dropped
    the guard the same way whenever the body was a concrete value.

    Keeping the guard point by point would need it recorded against each value
    rather than pooled in the trace, so it is refused instead, naming the ways
    to write the condition that do keep it: outside the quantifier, for a
    condition that does not mention the loop variable, or over a domain with a
    symbolic bound, where the quantifier is a term that carries its guard. The
    body can carry it too, as ``~(n > 100) | (i >= 0)``: a symbolic body over
    a concrete domain is the conjunction of its values at the points
    (:func:`_over_points`).

    Raises:
        SymbolicBoolError: If the trace bound no binder and recorded a guard.
    """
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
    """``all`` or ``any`` (``word``) of what a generator over a concrete domain yielded.

    Concrete values are answered as the builtin answers them. A value that is a
    term is no truth value until it is evaluated, so the answer is the
    conjunction, or the disjunction, of the terms, unless a concrete value
    settles it: ``all(exp(k) >= 1 + k for k in range(3))`` is ``exp(0) >= 1 &
    exp(1) >= 2 & exp(2) >= 3``, since ``exp`` of a number in an annotation is
    a term (#81), where the builtin asked each of them for a truth value and
    the annotation could not be read; ``all(f(k) for k in range(3))``, of a
    family ``f``, was ``True``, the builtin's answer from the terms'
    structure. A term that is a number and no proposition is held as it is, as
    the body of a :class:`Forall` is, and each oracle refuses it there.
    """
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
    """Universal quantification; the replacement for the builtin ``all``.

    Symbolic domains give a :class:`Forall` term, concrete ones the plain
    ``bool`` that ``all`` would have answered, or the conjunction of the
    values that are terms (:func:`_over_points`).

    Raises:
        SymbolicBoolError: If the domain is concrete and the guard symbolic,
            which the builtin would drop (see :func:`_refuse_a_dropped_guard`).
    """
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "all")
        return _over_points(driven.values, "all")
    return Forall(driven.binders, driven.body, driven.guard)


def exists(gen: Iterable[Any]) -> Any:
    """Existential quantification; the replacement for the builtin ``any``.

    Over a concrete domain, the disjunction of the values that are terms
    unless a concrete one is true (:func:`_over_points`).

    Raises:
        SymbolicBoolError: If the domain is concrete and the guard symbolic,
            as for :func:`forall`.
    """
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "any")
        return _over_points(driven.values, "any")
    return Exists(driven.binders, driven.body, driven.guard)


def sum_(gen: Iterable[Any]) -> Any:
    """Reduction; the replacement for the builtin ``sum``, exported as ``lanky.sum``.

    Over a symbolic domain this is a :class:`Sum` term whose reduced domain is
    known; over a concrete one it is the ordinary Python (or numpy) sum, so the
    same source runs under plain ``python``.

    Raises:
        SymbolicBoolError: If the domain is concrete and the guard symbolic,
            as for :func:`forall`. A sum of symbolic values over a concrete
            domain is added up without asking any value for its truth, so
            nothing else would have noticed the guard go.
    """
    driven = _drive(gen)
    if not driven.binders:
        _refuse_a_dropped_guard(driven, "sum")
        return builtins.sum(driven.values)
    return Sum(driven.binders, driven.body, driven.guard)


def mixed_partial(function: Any, point: Any, x_order: Any, y_order: Any) -> MixedPartial:
    """Read the real mixed derivative of a scalar field on the plane at a symbolic order.

    The two orders count derivatives in the real and imaginary coordinate
    directions. Finite differences provide no exact reading of this operation.
    """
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
    """State that an infinite sum indexed by Nat converges to the given limit.

    A finite evaluation cannot determine convergence. In an annotation, write
    ``has_sum(sum(a[n] for n in Nat), limit)``.
    """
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
    """``max`` or ``min`` of two or more terms as an :class:`Extremum`; else Python's own.

    Python's own is :class:`BuiltinName`'s, which refuses a term it would
    compute on (inside a list, through a generator, under a ``key``) and a
    hash or a text of one the builtin asks for (#63, #73).
    """
    if len(values) >= 2 and not given and any(
        isinstance(value, prim.ExpressionNode) for value in values
    ):
        return Extremum(function, tuple(values))
    return BuiltinName(function)(*values, **given)


def max_(*values: Any, **given: Any) -> Any:
    """The larger of its arguments; the replacement for the builtin ``max`` (:class:`Extremum`)."""
    return _extremum("max", values, given)


def min_(*values: Any, **given: Any) -> Any:
    """The smaller of its arguments; the replacement for the builtin ``min`` (:class:`Extremum`)."""
    return _extremum("min", values, given)


def elementary_value(function: str, value: Any) -> Any:
    """The value of an elementary function at a number, as Python computes it.

    A real argument (an ``int``, a ``float``, a ``Fraction`` or a numpy scalar)
    goes to :mod:`math` and a complex one to :mod:`cmath`, so ``exp(x)`` for a
    real ``x`` is a ``float``, as it is in the file run as a program. A point
    where Python has no value is refused with :exc:`UndefinedValue`, which is a
    gap between the readings and not a counterexample. The property tester
    does not use it: in its exact reading (:func:`exact_reading`) the value is
    :func:`lanky.intervals.elementary`'s.

    Raises:
        UndefinedValue: If Python's function raises at ``value``: the logarithm
            of a number that is not positive, the square root of a negative
            one, or an exponential that overflows a float. Inside
            :func:`totalized` the first two are Mathlib's values instead.
        TypeError: If ``value`` is not a number, a ``bool`` included.
    """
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
    """The function a statement calls to apply one elementary function.

    Of a term it is an :class:`Elementary` node. Of a number it is one too
    where the code of an annotation being read calls it (#81): ``exp(1) >
    2.718281828459045`` was the float ``math.exp(1)`` compared with its own
    value, the constant ``False``, while the annotation was read, and the
    tester refuted a claim that is true of ``e``, which every oracle reads as
    the rational the float holds. Kept a node, each oracle reads it its own
    way: the tester encloses ``e`` (:func:`lanky.intervals.elementary`), the
    Lean printer writes ``Real.exp 1``, and the CAS bridge sympy's ``E``.
    Anywhere else it is Python's value (:func:`elementary_value`): in the file
    run as a program, in the annotation run again as Python by the
    faithfulness check, and in a function the annotation calls, whose code
    may compute with the number as Python does (``math.floor(exp(2))``, an
    ``if``). That is where an annotation reads a name a helper defined, so a
    helper's ``exp(1)`` is the float it computes, as any number is.
    """

    def apply(value: Any) -> Any:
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
    """Whether a statement is being read in this context: an annotation, or a written proof.

    A library whose functions build a node of its own for a term, a kernel's
    ``loopty.math.conj`` say, asks this to build lanky's instead where the
    term is a statement's: ``conj(alpha)`` in a theorem's annotation is the
    conjugate every oracle reads, and not a family named ``conj``. So is
    ``log(abs(alpha))`` in a step of the theorem's proof, which is traced
    on the same terms (:func:`asking_proof_questions`) and is matched
    against the facts it cites.
    """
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


# {{{ scope and annotation evaluation


#: The builtins an annotation may call, at concrete arguments, and get what
#: Python computes: functions of their arguments alone, which neither read nor
#: change anything else. The rest (``print``, ``open``, ``eval``, ``input``
#: and so on) are no part of a statement, and calling one is refused rather
#: than run while lanky reads the annotation.
EVALUATED_BUILTINS = frozenset(
    """
    bin bool chr complex dict divmod enumerate float frozenset hex int len list
    max min oct ord pow range reversed round set slice sorted str tuple zip
    """.split()
)


def _holds_symbolic(value: Any) -> bool:
    """Whether ``value`` is a term, or a container that holds one.

    A lanky type answers for itself: ``len(Fin[n])`` and iterating ``Nat`` are
    refused by the type, and ``len(Fin[3])`` is ``3``.
    """
    if isinstance(value, prim.ExpressionNode):
        return True
    if isinstance(value, tuple | list | set | frozenset):
        return any(_holds_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_symbolic(item) for item in (*value.keys(), *value.values()))
    return False


@contextmanager
def _untraced() -> Iterator[None]:
    """Suspend binder tracing while the block runs, whatever generator is being traced.

    A builtin called from a generator's body runs while that generator is
    traced, so a symbolic domain it iterates would bind a binder of the
    quantifier around it, and a proposition it asks for a truth value would
    be recorded as that quantifier's guard. With the stack empty both are
    refused, as they are outside any annotation.
    """
    saved = list(_TRACE_STACK)
    _TRACE_STACK.clear()
    try:
        yield
    finally:
        _TRACE_STACK[:] = saved


class BuiltinName(Var):
    """A builtin of Python's that an annotation names and nothing in it binds.

    A :class:`Scope` invents a variable for every name it does not have, and
    Python looks a name up in the globals before the builtins, so ``min``,
    ``round`` and ``complex`` in an annotation were variables like ``n``:
    ``min(x, y)`` the application of a free name, as a family is applied, and
    ``round(0.5) == 1`` a statement about whatever Lean reads ``round`` as
    (#63, #64). A builtin's name is this instead. Called at concrete
    arguments it is the builtin, if it is one of :data:`EVALUATED_BUILTINS`:
    ``round(0.5)`` is ``0`` and ``complex(-1, -0.0)`` the complex number, as
    in the file run as a program. Called with a term among its arguments, or
    a container that holds one, it is refused, naming the builtin: lanky has
    no term for the builtin, and Python would compute it on the term,
    comparing two propositions where ``min`` compares two numbers. A term's
    hash the builtin asks for is refused, as it is in the annotation's own
    frame (#73): ``set(i for k in range(1))`` hashed ``i`` here and held it,
    so ``0 in`` it was ``False``. A builtin that hands back an iterator,
    ``zip``, ``enumerate`` or ``reversed``, is run to the end where it is
    called, so that a symbolic domain it walks is refused there and binds no
    binder of the generator around it. The builtins that mean something else
    in an annotation (:data:`BUILTIN_OVERRIDES`) are never looked up here.

    Named and not called, it is the variable it always was, a free name, as
    ``x: int`` is: a theorem refuses a parameter whose annotation is one
    (:class:`lanky.theory.Theorem`), a plugin can refuse it as loopty refuses
    a sort that is a free name, and the Lean printer declines a statement
    that mentions it (:func:`lanky.lean.statement_of`).
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        """The builtin at concrete arguments; refused at symbolic ones.

        Raises:
            TypeError: If an argument is a term, or holds one, if the builtin is
                not one an annotation may call, or if the builtin raises it,
                as it does when it iterates a symbolic domain or hashes a term.
            SymbolicBoolError: If the builtin asks a proposition for its truth
                value, as ``max`` does of a generator over a concrete domain
                whose body is symbolic.
        """
        shown = ", ".join(
            [_shown(arg) for arg in args]
            + [f"{key}={_shown(value)}" for key, value in kwargs.items()]
        )
        if self.name not in EVALUATED_BUILTINS:
            raise TypeError(
                f"{self.name}({shown}) calls Python's {self.name}, which is no "
                "part of a statement: lanky evaluates an annotation, and calls "
                "only the builtins that compute a value from their arguments "
                "alone, there and then (EVALUATED_BUILTINS); bind the name as a "
                "parameter if a variable of that name is meant"
            )
        if _holds_symbolic(args) or _holds_symbolic(kwargs):
            raise TypeError(
                f"{self.name}({shown}) applies Python's {self.name} to a "
                "symbolic value, which lanky has no term for: in an annotation "
                "the builtins all, any, sum, abs, max and min build terms, and the others "
                "are Python's at concrete values only. Write what is meant with "
                "terms (lanky.exp, lanky.log and lanky.sqrt among them), or bind "
                f"{self.name} as a parameter if a variable of that name is meant"
            )
        function = getattr(builtins, self.name)
        try:
            with _untraced():
                value = function(*args, **kwargs)
                if isinstance(value, Iterator):
                    # zip, enumerate and reversed do their work as they are
                    # iterated, which is later, while the generator around
                    # them is traced, and a symbolic domain among their
                    # arguments would then bind a binder of its quantifier:
                    # zip(Fin[n], Fin[n]) two independent points where Python
                    # pairs each point with itself, and enumerate(Fin[n]) one
                    # point counted 0. So the work is done here, untraced.
                    value = iter(tuple(value))
                return value
        except SymbolicBoolError as exc:
            raise SymbolicBoolError(
                f"{self.name}({shown}) asks a symbolic proposition for its truth "
                f"value, which Python's {self.name} computes with and lanky has "
                f"no term for: {exc}"
            ) from exc
        except TypeError as exc:
            # a symbolic domain the builtin iterated, which binds nothing here,
            # or arguments Python's builtin does not take
            raise TypeError(f"Python's {self.name} raised at {self.name}({shown}): {exc}") from exc


def _shown(value: Any) -> str:
    """An argument of a builtin, as a message names it: a term rendered, a generator elided."""
    if inspect.isgenerator(value):
        return "(... for ...)"
    return render(value) if isinstance(value, prim.ExpressionNode) else repr(value)


class Scope(dict):
    """A mapping in which every unknown name is a symbolic variable.

    This is the whole of lanky's "parser": used as the globals of ``eval``, it
    lets Python itself read an annotation such as ``Fn[Fin[n], Nat]`` in which
    ``n`` has no value anywhere. Dunder names still raise :exc:`KeyError`, so
    the interpreter's own bookkeeping (``__builtins__``) is undisturbed. The
    name of one of Python's builtins is a :class:`BuiltinName`, a variable
    that is the builtin when it is called at concrete values.
    """

    def __missing__(self, name: str) -> Any:
        """Invent a variable for ``name``, remembering it for later lookups."""
        if name.startswith("__") and name.endswith("__"):
            raise KeyError(name)
        var = BuiltinName(name) if _is_builtin(name) else Var(name)
        self[name] = var
        return var


def _is_builtin(name: str) -> bool:
    """Whether ``name`` names one of Python's builtins, which no annotation defines."""
    return not name.startswith("_") and hasattr(builtins, name)


def evaluate_annotations(
    fn: Any, values: dict[str, Any] | None = None, *, quantified: Collection[str] = (),
) -> dict[str, Any]:
    """Evaluate every annotation of ``fn`` as an expression.

    Annotations are strings under ``from __future__ import annotations`` and
    objects otherwise; both are handled, the strings by evaluating them here in
    a :class:`Scope` seeded with the function's globals, the parameters as
    variable proxies, and the builtins that quantify (``all``, ``any``, ``sum``,
    ``abs``). The result is keyed by parameter name, in signature order, with
    the return annotation last under the key ``"return"``.

    ``values`` overrides the proxies, which is how the same annotation is reused
    as a predicate over concrete values.

    Names in ``quantified`` retain a binder for a literal ``Fin`` in their
    expressions. A numerical language can request this for its postcondition
    while ordinary parameter annotations keep their usual evaluation.

    While a string is evaluated, a term is unhashable to its code, so that a
    dict or a set lookup keyed by one is refused rather than answered as if
    the key were absent (see :func:`_refuse_hashing`).

    A comprehension that walks a domain with a literal bound beside one with
    a symbolic bound, ``all(grad[x, e] == ... for x in Fin[3] for e in
    Fin[ne])``, cannot be read point by point (:class:`MixedDomains`), so the
    annotation is read again with every literal domain a binder
    (:func:`literal_binders`): a universal over ``x in Fin(3), e in
    Fin(ne)``. An annotation without one reads as it always has.

    Raises:
        TypeError: If an annotation reads ``all``, ``any``, ``sum`` or ``abs``,
            which is not a parameter's name, and the function's module binds
            that name to something other than Python's builtin or lanky's
            own (see :func:`_refuse_a_shadowed_override`).
    """
    raw = inspect.get_annotations(fn, eval_str=False)
    namespace = getattr(fn, "__globals__", {})
    scope = Scope(namespace)
    scope.update(BUILTIN_OVERRIDES)
    parameters = list(inspect.signature(fn).parameters)
    for name in parameters:
        scope[name] = Var(name)
    if values:
        scope.update(values)
    # the names the scope binds over lanky's own, which no module binding reaches
    own = frozenset(parameters).union(values or ())

    out: dict[str, Any] = {}
    for name, annotation in raw.items():
        if not isinstance(annotation, str):
            _refuse_a_dim_sort_annotation(fn, name, annotation, namespace)
            out[name] = _evaluate_eager_annotation(annotation, parameters, values)
            continue
        # eval strips the spaces and tabs a string starts with, and compile
        # does not
        code = compile(annotation.lstrip(" \t"), "<string>", "eval")
        _refuse_a_shadowed_override(fn, name, code, namespace, own)
        with _reading(code), (_binding_literals() if name in quantified else nullcontext()):
            try:
                value = eval(code, scope, None)
            except MixedDomains as mixed:
                # Fin[3] walked beside Fin[n] bound: read it again with every
                # literal domain a binder, which is what it says; a reading
                # that cannot be made so is refused as the first was
                with _binding_literals():
                    try:
                        value = eval(code, scope, None)
                    except Exception:  # noqa: BLE001 - the first refusal is the one to name
                        raise mixed from None
        _refuse_a_dim_sort_annotation(fn, name, value, namespace)
        out[name] = value
    return out


@functools.cache
def _prelude_types() -> tuple[Any, Any, Any, Any]:
    """``(FinType, FnType, Refined, SumType)``, imported lazily to avoid a cycle."""
    from lanky.prelude import FinType, FnType, Refined, SumType

    return FinType, FnType, Refined, SumType


def _dim_used_as_sort(annotation: Any) -> Dim | None:
    """Return a :class:`Dim` misused in a sort position of ``annotation``, or ``None``."""
    _fin_type, fn_type, refined, sum_type = _prelude_types()
    if isinstance(annotation, Dim):
        return annotation
    if isinstance(annotation, fn_type):
        return _dim_used_as_sort(annotation.domain) or _dim_used_as_sort(annotation.codomain)
    if isinstance(annotation, refined):
        return _dim_used_as_sort(annotation.base)
    if isinstance(annotation, sum_type):
        for piece in annotation.pieces:
            found = _dim_used_as_sort(piece)
            if found is not None:
                return found
    return None


def _refuse_a_dim_sort_annotation(
    fn: Any, parameter: str, annotation: Any, namespace: Any
) -> None:
    """Refuse a :class:`Dim` misused as a parameter sort annotation.

    ``Dim("n")`` names an integer extent inside ``Fin[n]`` or an arithmetic
    expression, not a sort; annotating a parameter as ``x: n`` or
    ``x: Fn[n, Real]`` would otherwise be misread as a proposition or a
    malformed family domain.
    """
    if parameter == "return":
        return
    dim = _dim_used_as_sort(annotation)
    if dim is None and isinstance(annotation, Var) and annotation.name == parameter:
        bound = namespace.get(parameter) if hasattr(namespace, "get") else None
        if isinstance(bound, Dim):
            dim = bound
    if dim is None:
        return
    where = getattr(fn, "__code__", None)
    at = (
        f"{getattr(fn, '__qualname__', fn.__name__)} at "
        f"{os.path.basename(where.co_filename)}:{where.co_firstlineno}: "
        if where is not None
        else ""
    )
    if isinstance(annotation, Dim) or (
        isinstance(annotation, Var) and annotation.name == parameter
    ):
        raise TypeError(
            f"{at}the parameter {parameter} is annotated with Dim({dim.name!r}), "
            "which is a symbolic dimension token and not a sort or a proposition; "
            f"write Fin[{dim.name}] for an index below {dim.name}, or Nat for a natural"
        )
    raise TypeError(
        f"{at}the parameter {parameter} is annotated with {annotation}, which uses "
        f"Dim({dim.name!r}) as a sort; write Fin[{dim.name}] for an index type or "
        "Nat for a natural"
    )


def _substitute_eager(node: Any, subst: dict[str, Any], *, concrete: bool) -> Any:
    """Apply parameter shadowing and ``values`` overrides to an eagerly evaluated annotation."""
    fin_type, fn_type, refined, sum_type = _prelude_types()
    if isinstance(node, fin_type):
        return fin_type(_substitute_eager(node.bound, subst, concrete=concrete))
    if isinstance(node, fn_type):
        return fn_type(
            _substitute_eager(node.domain, subst, concrete=concrete),
            _substitute_eager(node.codomain, subst, concrete=concrete),
        )
    if isinstance(node, refined):
        return refined(
            _substitute_eager(node.base, subst, concrete=concrete),
            tuple(_substitute_eager(prop, subst, concrete=concrete) for prop in node.props),
        )
    if isinstance(node, sum_type):
        return sum_type.of(
            *(_substitute_eager(piece, subst, concrete=concrete) for piece in node.pieces)
        )
    if isinstance(node, prim.ExpressionNode):
        if concrete:
            free = free_variables(node)
            if free and all(name in subst and not _holds_symbolic(subst[name]) for name in free):
                return evaluate(node, subst)
        if isinstance(node, prim.Variable):
            return subst.get(node.name, node)
        if isinstance(node, Forall | Exists | Sum):
            inner = dict(subst)
            bound_binders = []
            for var, domain in node.binders:
                bound_binders.append((var, _substitute_eager(domain, inner, concrete=concrete)))
                inner.pop(var.name, None)
            guard = (
                None
                if node.guard is None
                else _substitute_eager(node.guard, inner, concrete=concrete)
            )
            return type(node)(
                tuple(bound_binders),
                _substitute_eager(node.body, inner, concrete=concrete),
                guard,
            )
        rebuilt = tuple(
            tuple(_substitute_eager(item, subst, concrete=concrete) for item in arg)
            if isinstance(arg, tuple)
            else _substitute_eager(arg, subst, concrete=concrete)
            for arg in init_args(node)
        )
        return type(node)(*rebuilt)
    return node


def _evaluate_eager_annotation(
    annotation: Any, parameters: Sequence[str], values: dict[str, Any] | None
) -> Any:
    """Normalize an eagerly evaluated annotation for parameter shadowing and ``values``."""
    subst: dict[str, Any] = {name: Var(name) for name in parameters}
    if values:
        subst.update(values)
    if not subst:
        return annotation
    return _substitute_eager(annotation, subst, concrete=bool(values))


#: What lanky reads each name of :data:`BUILTIN_OVERRIDES` as in an annotation.
_OVERRIDE_MEANING = {
    "all": "universal quantifier",
    "any": "existential quantifier",
    "sum": "sum",
    "abs": "absolute value",
    "max": "maximum",
    "min": "minimum",
}


def _refuse_a_shadowed_override(
    fn: Any, parameter: str, code: Any, namespace: Any, own: frozenset[str] = frozenset()
) -> None:
    """Refuse an annotation that reads a name lanky overrides and its module binds otherwise (#100).

    In an annotation ``all``, ``any``, ``sum`` and ``abs`` are lanky's
    (:data:`BUILTIN_OVERRIDES`), put in the scope after the module's globals,
    so a module's own ``def all(gen): return False``, or numpy's ``abs`` from
    ``from numpy import abs``, was passed over: the claim was read with
    lanky's ``all``, the tester passed it and Lean proved it, while Python,
    running the annotation as the module has it, calls the module's. lanky's
    ``all`` is Python's at concrete values, so the module's binding is
    honored where it is Python's builtin, and where it is lanky's own
    (``from lanky import sum``), which is what lanky reads anyway. A name the
    annotation does not read, ``sum`` of ``np.sum`` included, is no matter:
    a helper the annotation calls reads its module's binding in the reading
    as when it is run again, and the faithful fact compares the two
    (:mod:`lanky.faithful`). Nor is a name in ``own``, the names the
    annotation's scope binds over lanky's: a parameter of the function named
    ``abs`` is the parameter in both readings, whatever the module binds
    ``abs`` to (#105).

    Raises:
        TypeError: If ``code``, the annotation of ``parameter`` compiled,
            reads such a name and ``namespace`` binds it to anything else.
    """
    reads = code_reads(code).names
    for name, ours in BUILTIN_OVERRIDES.items():
        if name not in reads or name not in namespace or name in own:
            continue
        bound = namespace[name]
        if bound is ours or bound is getattr(builtins, name):
            continue
        what = "the goal" if parameter == "return" else f"the annotation of {parameter}"
        where = getattr(fn, "__code__", None)
        at = (
            f"{getattr(fn, '__qualname__', fn.__name__)} at "
            f"{os.path.basename(where.co_filename)}:{where.co_firstlineno}: "
            if where is not None
            else ""
        )
        raise TypeError(
            f"{at}{what} calls {name}, which this module binds to {_binding(bound)}, "
            f"and in an annotation lanky reads {name} as its own "
            f"{_OVERRIDE_MEANING[name]}, Python's {name} at concrete values, whatever "
            "the module binds the name to, so the claim lanky reads would not be the "
            f"one Python runs. Leave the builtin {name} unbound in a module of claims, "
            f"or call the module's function under another name, as `import numpy as "
            f"np` and `np.{name}(...)`"
        )


def _binding(value: Any) -> str:
    """What a name is bound to, as a message names it: a function by its qualified name."""
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    module = getattr(value, "__module__", None)
    if isinstance(name, str) and callable(value):
        return f"{module}.{name}" if isinstance(module, str) else name
    shown = repr(value)
    return shown if len(shown) <= 60 else f"a {type(value).__name__}"


# }}}


# {{{ evaluation at concrete values


def truth_value(value: Any, prop: Any) -> bool:
    """``value`` as the truth value of ``prop``, refusing what is not one.

    A statement is a proposition, so what it evaluates to at a draw has to be a
    truth value. ``bool()`` takes anything: ``def t(n: Nat) -> n + 1`` claims
    nothing, and Lean declines it because its goal has type ``Nat``, but
    Python's truthiness made every draw of it a pass and the malformed claim
    was reported ``TESTED``. A hypothesis was read the same way, and so was
    every operand of a connective and every body of a quantifier, so
    ``(n + 1) | (n > 5)`` passed as well. A numpy boolean, which a comparison
    of numpy values answers, is a truth value; a number, a table or ``None``
    is not.

    Raises:
        TypeError: If ``value`` is not a Boolean. The property-test oracle
            reports that as a test that could not run, so the fact stays
            ``ASSUMED`` with the reason in its provenance.
    """
    if isinstance(value, bool):
        return value
    # numpy is a dependency but nothing else here needs it, so it is imported
    # only on the way to refusing a value
    import numpy

    if isinstance(value, numpy.bool_):
        return bool(value)
    raise TypeError(
        f"{render(prop)} is not a proposition: it evaluates to {value!r}, which "
        f"is a {type(value).__name__} and not a truth value"
    )


@functools.cache
def _refined_type() -> type:
    """:class:`lanky.prelude.Refined`, imported when first asked for.

    The prelude imports this module, so the class cannot be imported at the
    top of it.
    """
    from lanky.prelude import Refined

    return Refined


def _base_domain(domain: Any) -> Any:
    """The domain a refinement refines, through any number of refinements."""
    refined = _refined_type()
    while isinstance(domain, refined):
        domain = domain.base
    return domain


class _Walk:
    """What one walk over a quantifier's binders met.

    ``sampled`` lists the domains the walk drew points from rather than
    enumerating them, each once, in the order they were met. ``visited``
    counts the assignments the refinements admitted, and ``reached`` the ones
    the guard admitted as well. ``unsure`` counts the points the walk could
    place neither in the guarded domain nor out of it (:class:`OpenPoint`).

    Whether a domain was drawn from is recorded as the walk goes rather than
    read off the binders, because a walk can end before it gets to a sampled
    binder: over ``i in Fin[n], k in Nat`` at ``n = 0`` the first binder has
    no point, ``Nat`` is never drawn from, and the domain is empty rather than
    unexplored, so the quantifier is decided over it.
    """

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
    """A point of a quantifier's walk that the values in hand put neither in its domain nor out.

    :meth:`LankyEvaluationMapper.guarded_assignments` yields one, in place of
    ``None``, where the guard or a refinement has no answer at the point (see
    :data:`_OPEN`: an undecided quantifier in it, a division by zero), and
    where a binder's domain cannot be enumerated at all, because its bound has
    no answer (``Fin[10 // i]`` at ``i = 0``). A quantifier reads its points
    as one conjunction or one disjunction, three-valued, so such a point does
    not end the walk: a body that settles it there settles it, and otherwise
    the point is open (see :meth:`LankyEvaluationMapper.map_forall`).

    Attributes:
        reason: The open answer, which is raised again when no point settles
            the quantifier.
        bound: Whether the binders are bound at the point, so that the body
            can be read there. They are where a guard or a refinement is
            open; a domain that could not be enumerated has no points to bind,
            and stands for all of them at once.
    """

    reason: Exception
    bound: bool = True


#: The nodes that say where their operands stand (see :class:`Polarity`). Every
#: other node uses the values below it as values.
_POLAR = (prim.LogicalAnd, prim.LogicalOr, prim.LogicalNot, Forall, Exists)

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


class LankyEvaluationMapper(_PymbolicEvaluationMapper):
    """Evaluate a lanky term at concrete values.

    Quantifiers and reductions need their binder domains enumerated. An index
    type says how (``points(evaluate)``); anything else, a sort such as ``Nat``
    with no finite extent, is handed to ``sampler``, which is how the property
    tester tests a statement about all naturals.

    The two kinds of domain are not equally informative, and the difference is
    the whole reason :class:`Undecided` exists. An enumerated domain is the
    domain, so both quantifiers are decided over it. A sampled domain is a
    handful of points out of infinitely many, and only one of the two answers
    survives that: a ``forall`` that fails at a drawn point really is false
    there, but an ``exists`` that finds no witness among four draws has learned
    nothing, so it declines rather than answering ``False``.

    The other answer of a ``forall``, ``True`` because every draw held, is
    evidence and not proof, and what evidence is worth depends on where it is
    read. The mapper carries the :class:`Polarity` of the node it evaluates:
    the connectives and the quantifiers say where their operands stand, and
    any other node uses the values below it as values, so a proposition under
    it stands both ways. A sampled ``forall`` answers ``True`` only where it
    stands ``POSITIVE``, where the statement asserts it and a pass is what
    ``TESTED`` means; anywhere else the ``True`` would be used as a certainty,
    and it declines. It declines as well when no draw reached its guarded
    domain, because a ``forall`` that held at no point was not seen to hold.
    A sum over a sampled domain declines wherever it stands: draws are not the
    domain, and their sum is not the sum.

    A refined domain ``T & p`` (:class:`lanky.prelude.Refined`) has the points
    of ``T`` at which ``p`` holds. ``p`` talks about the binder (``k > 0`` for
    the binder ``k``), so it can only be read with the binder bound, and that
    is done here, point by point, as a guard is read: ``T`` is walked or
    sampled, each point is bound, and the points the refinement rejects are
    skipped. Whether the domain is enumerated is whether ``T`` is, so
    ``Fin[n] & p`` still decides both quantifiers. This is the reading the Lean
    printer gives the same binder (``T`` plus the guard ``p``), so the two
    readings of the statement agree.

    A connective reads its operands three-valued (:func:`conjoin`,
    :func:`disjoin`). An operand the values in hand cannot answer does not
    stop it, and a later operand that settles it, a ``False`` in a
    conjunction or a ``True`` in a disjunction, answers it all the same, so
    the order the operands are written in does not change the answer. A
    quantifier reads its points the same way, a universal as the conjunction
    of its points and an existential as their disjunction (:meth:`map_forall`,
    :meth:`map_exists`), so ``all(p(i) for i in Fin[2])`` and ``p(0) & p(1)``
    agree; a point whose guard or refinement has no answer is settled by a
    body that settles it whatever the guard, and is open otherwise.

    Wherever a proposition's truth is read, in a connective, a guard, a
    refinement or the body of a quantifier, the value has to be a truth value
    (:func:`truth_value`). pymbolic's own connectives apply Python's
    truthiness, which reads a number as a proposition.

    A mapper made inside :func:`exact_reading` reads numbers exactly, as the
    property tester does: its constants, true divisions, powers, elementary
    functions and comparisons are :mod:`lanky.intervals`'s (``exact``). One
    made outside it reads them as Python does.
    """

    def __init__(
        self,
        context: dict[str, Any],
        sampler: Callable[[Any], Iterable[Any]] | None = None,
        polarity: Polarity = Polarity.POSITIVE,
    ) -> None:
        super().__init__(context)
        self.context: dict[str, Any] = context
        self.sampler = sampler
        #: Where the node being evaluated stands in the statement.
        self.polarity = polarity
        #: Whether numbers are read exactly (see :func:`exact_reading`).
        self.exact = _EXACT.get()

    def rec(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """Evaluate ``expr``, where the node that asked for it puts it.

        A connective or a quantifier keeps the polarity it is given and says
        where its own operands stand. So does a comparison, because what an
        equality of two enclosures is worth depends on where it stands
        (:meth:`map_comparison`); its two sides are values, and stand
        ``MIXED``. Any other node, an arithmetic operation, a call or a sum,
        uses the values below it as they are, so what is below it is evaluated
        standing ``MIXED``.
        """
        if (
            self.polarity is Polarity.MIXED
            or isinstance(expr, _POLAR)
            or isinstance(expr, prim.Comparison)
            or not isinstance(expr, prim.ExpressionNode)
        ):
            return super().rec(expr, *args, **kwargs)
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
        """Whether walking this domain visits every one of its points.

        An index type with a bound answers ``points``, so its extent is the
        whole domain; anything else is sampled. A refinement is walked by
        walking what it refines, so it is exhaustive when that is: every point
        of ``Fin[n]`` is visited and each is kept or skipped.
        """
        return getattr(_base_domain(domain), "points", None) is not None

    def _points(self, domain: Any) -> Iterable[Any]:
        """The concrete points of one binder domain, before any refinement.

        A refined domain yields the points of the domain it refines, and
        :meth:`assignments` keeps the ones the refinement admits, because the
        refinement can only be read with the binder bound. The sampler is
        handed the base too: a draw of ``Nat & p`` made without the binder's
        name could not judge ``p``, and used to come back unfiltered.
        """
        base = _base_domain(domain)
        points = getattr(base, "points", None)
        if points is not None:
            return points(self.rec)
        if self.sampler is not None:
            return self.sampler(base)
        raise ValueError(f"cannot enumerate the binder domain {domain!r}")

    def _admits(self, domain: Any, polarity: Polarity) -> bool:
        """Whether the point just bound is a point of ``domain``.

        Only a refinement can say no. Its propositions are read under the
        current assignment, the binder included, the innermost refinement
        first, so ``Nat & (k > 0) & (10 // k > 1)`` never divides by zero, and
        standing at ``polarity``. A proposition that cannot be answered
        raises, as a guard does, unless a later one rejects the point, and
        the caller decides what that means (the property tester drops the
        draw).
        """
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
        """Bind every binder in turn, yielding once per assignment.

        The restoration is in a ``finally`` because every consumer here
        short-circuits: a ``forall`` stops at a counterexample and an
        ``exists`` at a witness, and a walk that ends at the first ``yield``
        never reaches code placed after the loop. A binder that shadows an
        outer one of the same name would then leave the inner point behind,
        and the rest of the enclosing statement would be evaluated at it: the
        inner ``i`` of ``all(any(i == 0 for i in Fin[1]) & (i < 2) for i in
        Fin[3])`` would answer the outer ``i < 2`` and turn a false statement
        into a pass.

        A point a refined domain does not admit (:meth:`_admits`) is bound,
        judged and skipped, so no assignment yielded here is outside the
        domain its binder declares. The refinements stand at ``refinements``,
        by default where a universal standing here puts them, opposite to it.
        """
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
        """The walk :meth:`assignments` describes, recording what it drew in ``walk``.

        Without ``keep_open`` a refinement or a domain bound with no answer at
        a point raises, and the walk ends there. With it the walk goes on, as
        a quantifier reads its points (see :meth:`guarded_assignments`): a
        point a refinement cannot answer is bound and yielded as an
        :class:`OpenPoint`, and every point under it inherits the open answer,
        ``unsure``, unless a refinement below rejects it; a binder whose
        domain cannot be enumerated is yielded once, as an :class:`OpenPoint`
        with nothing bound, in place of the points it would have had.
        """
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
        """Bind a quantifier's binders at each point of its guarded domain.

        The points are the assignments :meth:`assignments` yields at which the
        guard holds too, and each is yielded as ``None``. A universal's
        refinements and guard are the antecedent of what it claims, and stand
        opposite to it; an existential's are conjuncts of it, and stand where
        it does. The caller evaluates the body at each point and stops at the
        answer it is looking for, a counterexample to a universal or a witness
        to an existential, which closes the walk.

        A point the guard or a refinement has no answer at is not the end of
        the walk (#29). It is bound and yielded as an :class:`OpenPoint`
        carrying the open answer, and so is a binder domain that cannot be
        enumerated, with nothing bound, since a quantifier is a conjunction or
        a disjunction of its points and reads them three-valued, as
        :func:`conjoin` reads operands. A guard or a refinement that rejects
        the point still settles it, whatever another could not answer. Only a
        point yielded as ``None`` counts as one the walk reached.

        A walk that runs to its end is where sampling can leave the answer
        open, and that is settled here, after the last point. When the walk
        drew from no sampled domain it was exhaustive, and the caller's answer
        stands: no counterexample, or no witness, anywhere in the domain.

        Raises:
            Undecided: If the walk drew from a sampled domain and the answer
                the caller would give is not one: an existential that found
                no witness among draws; a universal that reached no point of
                its guarded domain, because the guard or a refinement rejected
                every draw; and a universal that held at every point it
                reached but does not stand ``POSITIVE``, so that its ``True``
                would be used as a certainty (see :class:`Polarity`).
        """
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

    def map_logical_and(self, expr: prim.LogicalAnd) -> bool:
        """Every operand, left to right, stopping at the first false one.

        An operand the values in hand cannot answer does not stop the walk: a
        later false one still settles the conjunction (:func:`conjoin`).
        """
        return conjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_or(self, expr: prim.LogicalOr) -> bool:
        """Some operand, left to right, stopping at the first true one.

        An operand the values in hand cannot answer does not stop the walk: a
        later true one still settles the disjunction (:func:`disjoin`).
        """
        return disjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_not(self, expr: prim.LogicalNot) -> bool:
        """The negation of the operand, which stands opposite to it."""
        return not self._truth_at(self.polarity.flipped(), expr.child)

    def map_forall(self, expr: Forall) -> Any:
        """True when the body holds at every point of the guarded domain.

        A ``False`` is a real counterexample over any domain. Over a sampled
        domain a ``True`` is evidence rather than proof, which is exactly what
        the ``TESTED`` status means where the statement asserts the ``forall``
        and nothing anywhere else (:meth:`guarded_assignments` declines it
        there).

        The points are read three-valued, as the operands of a conjunction
        are (:func:`conjoin`), so the order of the domain does not change the
        answer (#29): a point whose body has no answer is passed over, and a
        later point where the body fails is a counterexample all the same;
        when none is, the first open answer is raised again. A point whose
        guard or refinement has no answer (an :class:`OpenPoint`) is settled
        when the body holds there, since an implication with a true
        consequent holds whatever its antecedent, and is open otherwise.

        The walk is closed explicitly on the way out. Leaving it to the
        collector would work in CPython and rest on refcounting for something
        that has to hold: until the walk is closed its ``finally`` has not run,
        and the binding this quantifier replaced is still the inner point.

        Raises:
            Undecided: If no point is a counterexample and one has no answer,
                or the ``ZeroDivisionError`` or :class:`UndefinedValue` that
                one raised; or if a sampled walk met no counterexample and
                that is not an answer here (:meth:`guarded_assignments`).
        """
        return self._quantify(expr)

    def map_exists(self, expr: Exists) -> Any:
        """True when the body holds somewhere in the guarded domain.

        The points are read three-valued, as the operands of a disjunction
        are (:func:`disjoin`): a witness after a point that has no answer is
        a witness all the same. A point whose guard or refinement has no
        answer is settled when the body fails there, since it is then no
        witness whatever its guard, and is open otherwise.

        Raises:
            Undecided: If no point is a witness and one has no answer, or
                the ``ZeroDivisionError`` or :class:`UndefinedValue` that one
                raised; or if no witness turned up and a binder domain was
                sampled rather than enumerated, so "no witness among these
                points" is not "no witness" (:meth:`guarded_assignments`).
        """
        return self._quantify(expr)

    def _quantify(self, expr: Forall | Exists) -> bool:
        """Read a quantifier's points as one conjunction or one disjunction, three-valued.

        A universal is settled by a point where the body fails, and an
        existential by one where it holds; such a point settles it only when
        the point is certainly in the guarded domain. When nothing settles it,
        the first open answer is raised again, whatever the end of a sampled
        walk would have said: that a sampled universal held at every draw, or
        that no witness was drawn, is not what happened at a draw that had no
        answer.
        """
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
        """Add the body over the guarded domain.

        A reduction visits every point, so nothing short-circuits here; the
        walk is still closed explicitly, because an exception raised in the
        body leaves the loop the same way a witness does. Everything in a sum
        is used as a value and stands ``MIXED``.

        Raises:
            Undecided: If the walk draws from a sampled domain. The sum of a
                handful of draws is not the sum over the domain, and it is
                declined before the body is evaluated at a draw.
        """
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
        """The larger or the smaller of the arguments' values, as Python's ``max`` or ``min``.

        In the exact reading two enclosures that overlap are not ordered,
        and the comparison declines (:class:`Undecided`) rather than pick one.
        """
        values = [self.rec(argument) for argument in expr.arguments]
        return getattr(builtins, expr.function)(values)

    def map_opaque_call(self, expr: OpaqueCall) -> Any:
        return expr.symbol.value(tuple(self.rec(arg) for arg in expr.arguments), exact=self.exact)

    def map_elementary(self, expr: Elementary) -> Any:
        """The function at the value of its argument, as :func:`elementary_value` has it.

        In the exact reading it is :func:`lanky.intervals.elementary`'s: exact
        where the value is rational, and enclosed where it is not.
        """
        value = self.rec(expr.argument)
        if self.exact:
            return _intervals().elementary(expr.function, value)
        return elementary_value(expr.function, value)

    def map_constant(self, expr: Any) -> Any:
        """A number is its own value; in the exact reading a float is the rational it holds.

        So is a complex number's pair of parts (:func:`lanky.intervals.exact`),
        which is how the Lean printer reads both literals.
        """
        if self.exact:
            return _intervals().exact(expr)
        return expr

    def map_quotient(self, expr: prim.Quotient) -> Any:
        """True division; in the exact reading, two integers divide to a fraction."""
        numerator, denominator = self.rec(expr.numerator), self.rec(expr.denominator)
        if self.exact:
            return _intervals().quotient(numerator, denominator)
        return numerator / denominator

    def map_power(self, expr: prim.Power) -> Any:
        """A power; in the exact reading, as :func:`lanky.intervals.power` takes it."""
        base, exponent = self.rec(expr.base), self.rec(expr.exponent)
        if self.exact:
            return _intervals().power(base, exponent)
        return base**exponent

    def map_comparison(self, expr: prim.Comparison) -> Any:
        """Compare the two sides, which are values and stand ``MIXED``.

        In the exact reading a side can be an enclosure (see
        :mod:`lanky.intervals`), and a comparison with one is answered by
        :func:`lanky.intervals.compare`: true where the enclosures prove it,
        false where they exclude it, and a false answer is as definite as a
        proof. Where they straddle it, it is undecided, with one exception. An
        equality between two transcendental numbers is never proved by
        enclosures, so an equality the statement asserts, one standing
        ``POSITIVE``, holds where the enclosures agree to within
        :data:`lanky.intervals.AGREEMENT` bits (:func:`lanky.intervals.agree`).
        That is evidence and not proof, which is what ``TESTED`` means, and it
        is the reading a sampled universal that held at every draw gets: under
        a negation, in a hypothesis or a guard, or used as a value, the
        ``True`` would be used as a certainty, and the comparison is undecided
        there. So is an order whose enclosures overlap, wherever it stands.

        Raises:
            Undecided: Where the enclosures straddle the comparison, but for
                an asserted equality they agree to.
        """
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

    def _settle(self, expr: prim.Comparison, answer: bool | None, left: Any, right: Any) -> bool:
        """What a comparison of enclosures answers, given what the enclosures said.

        Raises:
            Undecided: Where they straddle it (see :meth:`map_comparison`).
        """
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
        if self.polarity is not Polarity.POSITIVE:
            raise Undecided(
                f"the two sides of {render(expr)} agree to within their enclosures at "
                f"this draw, {sides}, which is evidence that they are equal and not "
                f"proof, and the equality stands where {_where(self.polarity)}, which "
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

    def map_foreign(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """A constant pymbolic has no class for, a ``Fraction``, is its own value.

        A term with one in it is written with a ``Fraction`` operand, which a
        term's operators take (#76), or built node by node, by a plugin, and
        it is a literal like any other: the Lean printer reads an integral one
        as the integer it equals, and the evaluator refused it as an invalid
        foreign object, which left the property tester unable to run the
        statement at all.
        """
        if isinstance(expr, Fraction):
            return expr
        return super().map_foreign(expr, *args, **kwargs)


class _Unset:
    """Sentinel for "this name had no value before the binder bound it"."""


_UNSET = _Unset()


def _decline_sampled_pass(expr: Forall, walk: _Walk, polarity: Polarity) -> None:
    """Decline a universal that met no counterexample among draws, where that is no answer.

    ``walk`` drew from a sampled domain, so the pass is a handful of draws
    that held. Two things make that worth nothing, and either one declines.

    No draw reached the guarded domain. A guard or a refinement that rejects
    every draw (``k > 100``, or ``Nat & (k == 1000)``, over naturals drawn up
    to five) leaves a ``forall`` that held at every point it looked at because
    it looked at none. Over an enumerated domain that is the vacuous truth it
    looks like; over draws it says nothing about whether the guarded domain is
    empty, and the guard and the refinement spellings of one statement are
    declined alike.

    The universal does not stand ``POSITIVE``. Held at every draw is evidence
    that it holds, which the statement may use where it asserts the universal
    and nowhere else: under a negation, in a hypothesis or the guard of a
    universal, the ``True`` would count against the statement or let a draw
    into the test, and inside a sum or a comparison it would be used as a
    value.

    Raises:
        Undecided: In either case.
    """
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
    """Decline a sum whose walk drew from a sampled domain.

    Raises:
        Undecided: If ``walk`` drew from one.
    """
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


@contextmanager
def count_walk_points(counter: Callable[[], None]) -> Iterator[None]:
    token = _POINT_COUNTER.set(counter)
    try:
        yield
    finally:
        _POINT_COUNTER.reset(token)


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
    """Yield once per assignment of ``binder_list``, binding them in ``context``.

    The context is mutated in place and restored afterwards, including when the
    walk is abandoned part way: the restoration is in a ``finally``, so closing
    the iterator puts back the bindings it replaced. A caller that breaks out
    of the loop should close it (``contextlib.closing``) rather than leave that
    to the collector. This is what a sampler uses to walk a quantified
    hypothesis point by point. A refined domain yields only the points its
    refinement admits (see :class:`LankyEvaluationMapper`), read as the
    antecedent of a universal the statement asserts, so standing ``NEGATIVE``.
    """
    yield from LankyEvaluationMapper(context, sampler).assignments(list(binder_list))


def evaluate(
    expr: Any,
    context: dict[str, Any] | None = None,
    sampler: Callable[[Any], Iterable[Any]] | None = None,
    polarity: Polarity = Polarity.POSITIVE,
) -> Any:
    """Evaluate ``expr`` at the values in ``context``.

    A proposition evaluates to a ``bool``, which is what makes an annotation
    double as a property test. ``polarity`` is where ``expr`` stands in the
    statement (:class:`Polarity`): a goal stands ``POSITIVE``, and a
    hypothesis ``NEGATIVE``. It matters only for what ``sampler`` draws.

    Raises:
        Undecided: If a quantifier or a sum over a domain ``sampler`` supplied
            has no answer from the draws (see
            :meth:`LankyEvaluationMapper.guarded_assignments`): an existential
            that found no witness, a universal that reached no point of its
            guarded domain or that held at every draw where it does not stand
            ``POSITIVE``, or a sum. Sampled points are not the domain, so there
            is no answer to return, and the caller drops the draw instead.
        TypeError: If an operand of a connective, a guard or the body of a
            quantifier is not a truth value (:func:`truth_value`). What the
            whole of ``expr`` evaluates to is the caller's to judge.
    """
    if not isinstance(expr, prim.ExpressionNode):
        # A constant is read as the mapper reads one, so that a float a
        # definition assigns is the rational it holds in the exact reading.
        return _intervals().exact(expr) if _EXACT.get() else expr
    return LankyEvaluationMapper(dict(context or {}), sampler, polarity)(expr)


# }}}


# {{{ structural comparison and printing


def structurally_equal(left: Any, right: Any) -> bool:
    """Compare two terms as syntax trees.

    ``==`` builds a proposition, so tests and caches need this instead.
    """
    if isinstance(left, prim.ExpressionNode) or isinstance(right, prim.ExpressionNode):
        if not (
            isinstance(left, prim.ExpressionNode) and isinstance(right, prim.ExpressionNode)
        ):
            return False
        if left.mapper_method != right.mapper_method:
            return False
        return structurally_equal(init_args(left), init_args(right))
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            structurally_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def conjuncts(prop: Any) -> tuple[Any, ...]:
    """Split a proposition into its top-level conjuncts.

    A guard built from several hypotheses is one ``and``; a tester wants them
    back as a list, because each is a separate filter.
    """
    if prop is None:
        return ()
    if isinstance(prop, prim.LogicalAnd):
        out: tuple[Any, ...] = ()
        for child in prop.children:
            out += conjuncts(child)
        return out
    return (prop,)


def _domain_names(var: Var, domain: Any) -> frozenset[str]:
    """The names a binder's domain mentions, apart from the binder itself.

    A ``Fin`` bound is read as it always was. A refinement adds the names its
    propositions mention, less its own binder, which is what they are about:
    ``Fin[n] & (k < m)`` for the binder ``k`` mentions ``n`` and ``m``. It used
    to be read through ``bound``, which a refinement does not have, so both
    were missed.
    """
    if isinstance(domain, _refined_type()):
        return _domain_names(var, domain.base) | (free_variables(domain.props) - {var.name})
    return free_variables(getattr(domain, "bound", None))


def free_variables(expr: Any) -> frozenset[str]:
    """The names a term mentions that no binder of the term binds.

    A binder's domain is read with the binders before it bound, and not its
    own: ``all(j < n for i in Fin[n] for j in Fin[i])`` evaluates ``Fin[i]``
    after the outer ``i`` is bound, so that ``i`` is the binder and the term
    mentions ``n`` alone, while in ``all(i > 0 for i in Fin[i])`` the domain is
    evaluated before its binder exists, and its ``i`` is free. A refinement is
    about its own binder, which :func:`_domain_names` leaves out.
    """
    if isinstance(expr, Var):
        return frozenset({expr.name})
    if isinstance(expr, MixedPartial):
        return (free_variables(expr.body) - {expr.variable.name}) | free_variables(
            (expr.point, expr.x_order, expr.y_order)
        )
    if isinstance(expr, Forall | Exists | Sum):
        bound: set[str] = set()
        domains: frozenset[str] = frozenset()
        for var, domain in expr.binders:
            domains |= _domain_names(var, domain) - bound
            bound.add(var.name)
        inner = free_variables(expr.body) | free_variables(expr.guard)
        return (inner - bound) | domains
    if isinstance(expr, prim.ExpressionNode):
        out: frozenset[str] = frozenset()
        for arg in init_args(expr):
            out |= free_variables(arg)
        return out
    if isinstance(expr, tuple | list):
        out = frozenset()
        for item in expr:
            out |= free_variables(item)
        return out
    return frozenset()


def free_names(expr: Any) -> frozenset[str]:
    """Every name ``expr`` mentions that no binder of it binds, wherever it stands.

    :func:`free_variables`, reading four more places, since what an oracle is
    handed has to be closed: a plain pymbolic ``Variable``, which a term built
    node by node can hold; a family's domain and codomain, which the Lean
    erasure prints as ``Int → Nat`` but which the statement still sizes by its
    bound; a sort that is itself a term, a name nothing defines, such as the
    misspelt ``Flaot`` of ``Fn[Fin[n], Flaot]`` (see :func:`sort_free_names`);
    and an argument written as a set or a dict, ``f({"slot": m})``, whose
    keys and values are read as a list's items are (#87).
    The Lean printer declines a statement with a free name
    (:func:`lanky.lean.statement_of`), and so does the property tester
    (:func:`lanky.testing.check`). :func:`free_variables` is what a plugin
    sizes a kernel with, and is left as it is.
    """
    if isinstance(expr, prim.Variable):
        return frozenset({expr.name})
    if isinstance(expr, MixedPartial):
        return (free_names(expr.body) - {expr.variable.name}) | free_names(
            (expr.point, expr.x_order, expr.y_order)
        )
    if isinstance(expr, Forall | Exists | Sum):
        bound: set[str] = set()
        found: set[str] = set()
        for var, domain in expr.binders:
            # a domain is evaluated before its own binder exists
            found |= sort_free_names(domain, var.name) - bound
            bound.add(var.name)
        for part in (expr.body, expr.guard):
            found |= free_names(part) - bound
        return frozenset(found)
    if isinstance(expr, prim.ExpressionNode):
        found = set()
        for child in init_args(expr):
            found |= free_names(child)
        return frozenset(found)
    if isinstance(expr, tuple | list | set | frozenset):
        # a node's children, and an argument written as a list, a tuple or a
        # set, which holds terms as deep as it is nested
        return frozenset().union(*(free_names(item) for item in expr))
    if isinstance(expr, dict):
        # an argument written as a dict, whose values can be terms (#87)
        return frozenset().union(*(free_names(item) for item in (*expr.keys(), *expr.values())))
    return frozenset()


def sort_free_names(sort: Any, own: str | None = None) -> frozenset[str]:
    """The free names of what a sort carries (see :func:`free_names`).

    A ``Fin`` bound, the pieces of a sum, a family's domain and codomain, and
    a refinement's propositions are read, and a sort that is a term is read as
    one, so a name standing where a sort should is free. A refinement is about
    the variable it refines, ``own``, which is not free in it. One inside a
    family's type refines the family's index, which has no name, so ``own`` is
    ``None`` there.
    """
    from lanky.prelude import FinType, FnType, Refined, SumType

    if isinstance(sort, Refined):
        props: frozenset[str] = frozenset().union(*(free_names(p) for p in sort.props))
        return sort_free_names(sort.base, own) | (props - {own})
    if isinstance(sort, FinType):
        return free_names(sort.bound)
    if isinstance(sort, FnType):
        return sort_free_names(sort.domain) | sort_free_names(sort.codomain)
    if isinstance(sort, SumType):
        return frozenset().union(*(sort_free_names(piece) for piece in sort.pieces))
    if isinstance(sort, prim.ExpressionNode):
        return free_names(sort)
    return frozenset()


#: Precedence, loosest first. ``_NEG`` is a unary minus, which binds more
#: tightly than ``*`` and more loosely than ``**``, as Python has it.
_OR, _AND, _NOT, _CMP, _ADD, _MUL, _NEG, _POW, _ATOM = range(9)


def _parens(text: str, inner: int, outer: int) -> str:
    """Parenthesize when an inner operator binds more loosely than its context."""
    return f"({text})" if inner < outer else text


def _binders_text(expr: Forall | Exists | Sum) -> str:
    """Render ``i in Fin(n), j in Fin(m)`` for a quantifier or reduction."""
    return ", ".join(f"{var.name} in {domain}" for var, domain in expr.binders)


def _negated(expr: Any) -> Any:
    """What a product ``-1*t`` negates, ``t``, or ``None`` for anything else.

    pymbolic builds ``-t`` as the product ``(-1)*t``, and ``-(x*y)`` as
    ``(-1)*x*y``, whose negated part is the product ``x*y``.
    """
    if not isinstance(expr, prim.Product) or len(expr.children) < 2:
        return None
    first = expr.children[0]
    if isinstance(first, bool) or not isinstance(first, int) or first != -1:
        return None
    rest = expr.children[1:]
    return rest[0] if len(rest) == 1 else Product(rest)


def _signed(child: Any) -> tuple[bool, str]:
    """Split a summand into a sign and its text, so that ``a + (-1)*b`` prints as ``a - b``.

    Subtraction is not a pymbolic node: ``a - b`` is a sum with a negated
    summand, and printing it as written is what makes a statement readable.
    The text is what follows a binary minus, which binds as loosely as a
    sum does.
    """
    negated = _negated(child)
    if negated is not None:
        return True, _render(negated, _MUL)
    if isinstance(child, int | float | Fraction) and not isinstance(child, bool) and child < 0:
        return True, _render(-child, _MUL)
    return False, _render(child, _ADD)


def _sum_text(children: Sequence[Any]) -> str:
    """Render the summands of a sum, with subtraction where a summand is negated.

    The first summand has no minus to stand behind, so a negation there is a
    unary minus, rendered as one (see :func:`_render`): ``-(n // 2) + 1`` is
    not ``-n // 2 + 1``, which Python reads as ``(-n) // 2 + 1``.
    """
    parts = []
    for position, child in enumerate(children):
        if position == 0:
            parts.append(_render(child, _ADD))
            continue
        negated, text = _signed(child)
        parts.append(f"{' - ' if negated else ' + '}{text}")
    return "".join(parts)


def _product_text(children: Sequence[Any], negated: bool = False) -> str:
    """Render the factors of a product, the first behind a unary minus if ``negated``.

    Python reads ``*``, ``/``, ``//`` and ``%`` from the left, so a factor
    after the first one that is a product or a division itself is bracketed,
    as the right operand of a left-associative operator has to be:
    ``a*(b // c)`` is not ``a*b // c``, which is ``(a*b) // c``. A first
    factor behind a minus is rendered as a unary minus's operand (see
    :func:`_render`).
    """
    parts = []
    for position, child in enumerate(children):
        if position == 0:
            parts.append(f"-{_render(child, _NEG)}" if negated else _render(child, _MUL))
        else:
            parts.append(_render(child, _MUL + 1))
    return "*".join(parts)


def _number_text(value: numbers.Number, outer: int) -> str:
    """Render a number, bracketed where its sign or its slash would be misread.

    ``Fraction(1, 3)`` reads ``1/3``, a division, and a negative number has
    a unary minus in front: ``x**(1/3)`` and ``(-2)**n`` are not ``x**1/3``
    and ``-2**n``, which Python reads as ``(x**1)/3`` and ``-(2**n)``.
    """
    text = str(value)
    if "/" in text:
        level = _MUL
    elif text.startswith("-"):
        level = _NEG
    else:
        level = _ATOM
    return _parens(text, level, outer)


def _render(expr: Any, outer: int) -> str:
    """Render ``expr``, parenthesized for a context of precedence ``outer``.

    A negation, which pymbolic builds as the product ``(-1)*t``, is a unary
    minus (#69): ``-x`` and ``-x*y`` rather than ``-1*x`` and ``-1*x*y``,
    and ``(-x)**2`` with its brackets. What follows the minus is rendered at
    the precedence of a unary minus, so ``-(a // b)`` keeps its brackets,
    since Python reads ``-a // b`` as ``(-a) // b``.
    """
    if isinstance(expr, Var | prim.Variable):
        return expr.name
    if isinstance(expr, numbers.Number):
        return _number_text(expr, outer)
    if isinstance(expr, Forall | Exists):
        universal = isinstance(expr, Forall)
        if not expr.binders:
            # A closed statement with hypotheses and no variables. There is
            # nothing to quantify, so it reads as the sequent it is rather than
            # as "forall nothing".
            if expr.guard is None:
                return _render(expr.body, outer)
            joiner = " |- " if universal else " and "
            text = f"{_render(expr.guard, _OR + 1)}{joiner}{_render(expr.body, _OR + 1)}"
            return _parens(text, _OR, outer)
        word = "forall" if universal else "exists"
        guard = f" where {_render(expr.guard, _OR)}" if expr.guard is not None else ""
        text = f"{word} {_binders_text(expr)}{guard}. {_render(expr.body, _OR)}"
        return _parens(text, _OR, outer)
    if isinstance(expr, MixedPartial):
        args = ", ".join(_render(arg, _OR) for arg in (expr.point, expr.x_order, expr.y_order))
        return f"mixed_partial(lambda {expr.variable.name}: {_render(expr.body, _OR)}, {args})"
    if isinstance(expr, HasSum):
        return f"has_sum({_render(expr.series, _OR)}, {_render(expr.limit, _OR)})"
    if isinstance(expr, Sum):
        guard = f" if {_render(expr.guard, _OR)}" if expr.guard is not None else ""
        return f"sum({_render(expr.body, _OR)} for {_binders_text(expr)}{guard})"
    if isinstance(expr, Abs):
        return f"abs({_render(expr.operand, _OR)})"
    if isinstance(expr, Extremum):
        return f"{expr.function}({', '.join(_render(arg, _OR) for arg in expr.arguments)})"
    if isinstance(expr, OpaqueCall):
        return f"{expr.symbol.name}({', '.join(_render(arg, _OR) for arg in expr.arguments)})"
    if isinstance(expr, Elementary):
        return f"{expr.function}({_render(expr.argument, _OR)})"
    if isinstance(expr, prim.Comparison):
        text = (
            f"{_render(expr.left, _ADD)} {expr.operator} {_render(expr.right, _ADD)}"
        )
        return _parens(text, _CMP, outer)
    if isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
        joiner, level = (
            (" and ", _AND) if isinstance(expr, prim.LogicalAnd) else (" or ", _OR)
        )
        text = joiner.join(_render(child, level + 1) for child in expr.children)
        return _parens(text, level, outer)
    if isinstance(expr, prim.LogicalNot):
        return _parens(f"not {_render(expr.child, _CMP + 1)}", _NOT, outer)
    if isinstance(expr, prim.Sum):
        return _parens(_sum_text(expr.children), _ADD, outer)
    if isinstance(expr, prim.Product):
        negated = _negated(expr)
        if negated is None:
            return _parens(_product_text(expr.children), _MUL, outer)
        if isinstance(negated, prim.Product) and _negated(negated) is None:
            # -x*y is (-x)*y, a product: its first factor stands behind the minus
            return _parens(_product_text(negated.children, negated=True), _MUL, outer)
        return _parens(f"-{_render(negated, _NEG)}", _NEG, outer)
    if isinstance(expr, prim.QuotientBase):
        if isinstance(expr, prim.FloorDiv):
            symbol = "//"
        elif isinstance(expr, prim.Remainder):
            symbol = "%"
        else:
            symbol = "/"
        text = f"{_render(expr.numerator, _MUL)} {symbol} {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if isinstance(expr, prim.Power):
        # ** groups to the right, so a power as the base is bracketed
        text = f"{_render(expr.base, _POW + 1)}**{_render(expr.exponent, _POW)}"
        return _parens(text, _POW, outer)
    if isinstance(expr, prim.Call):
        args = ", ".join(_render(arg, _OR) for arg in expr.parameters)
        return f"{_render(expr.function, _ATOM)}({args})"
    if isinstance(expr, prim.Subscript):
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return (
            f"{_render(expr.aggregate, _ATOM)}"
            f"[{', '.join(_render(i, _OR) for i in index)}]"
        )
    return str(expr)


def render(expr: Any) -> str:
    """Render a term as readable Python-like source.

    This is what the ledger shows and what a Lean printer is measured against.
    """
    return _render(expr, _OR)


# }}}
