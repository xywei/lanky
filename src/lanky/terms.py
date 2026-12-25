"""Symbolic terms: pymbolic expressions that can also be propositions."""

from __future__ import annotations

import ast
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
import re
import sys
import types
import weakref
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import closing, contextmanager, nullcontext
from contextvars import ContextVar
from fractions import Fraction
from typing import Any, ClassVar

import pymbolic.primitives as prim
from pymbolic import expr_dataclass
from pymbolic.mapper import UnsupportedExpressionError
from pymbolic.mapper.evaluator import EvaluationMapper as _PymbolicEvaluationMapper
from pymbolic.mapper.evaluator import UnknownVariableError

from lanky._term_ops import (
    code_instructions as _instructions,
)
from lanky._term_ops import (
    negated_product,
    override,
    shown_value,
)
from lanky._term_ops import (
    parens as _parens,
)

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
    """Raised when Python asks for the truth value of a symbolic proposition."""


class MixedDomains(ValueError):
    """Raised when one comprehension walks a literal domain and binds a symbolic one."""


class Undecided(Exception):
    """Raised when evaluation cannot answer a term from the points it was given."""


class UndefinedValue(ArithmeticError):
    """Raised when an elementary function is evaluated where Python gives it no value."""


class PlainMistake(Exception):  # noqa: N818 - the message is the whole answer
    """A mistake in the file, said in one line: ``lanky check`` prints it with no traceback."""


class NumbersOnly(PlainMistake, TypeError):
    """A statement applies ``math.sin`` or NumPy's ``arctan``, which work on numbers only."""


class UnknownName(PlainMistake, AttributeError):
    """A statement asks lanky for a function it does not have, as ``lanky.tanh``."""


class ReadTooEarly(PlainMistake, TypeError):
    """Python read an annotation before lanky could, and a variable of it was another value."""


class UnorderedComplex(TypeError):
    """An ordering comparison that has no truth value at a complex operand."""


class Polarity(enum.Enum):
    """Where a proposition stands in the statement being evaluated."""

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


def exact_reading() -> Any:
    """Evaluate with exact rationals and interval enclosures while the block runs."""
    return override(_EXACT, True)


#: Whether a proposition with no variable in it answers for its truth (see
#: :func:`closed_truth`).
_CLOSED_TRUTH: ContextVar[bool] = ContextVar("lanky_closed_truth", default=False)


def closed_truth() -> Any:
    """Answer the truth of a variable-free proposition while the block runs."""
    return override(_CLOSED_TRUTH, True)


#: Whether what Python has no value for is read as Lean has it (see :func:`totalized`).
_TOTALIZED: ContextVar[bool] = ContextVar("lanky_totalized", default=False)


def totalized() -> Any:
    """Read partial operations as Lean's total operations while the block runs (#99)."""
    return override(_TOTALIZED, True)


def is_totalized() -> bool:
    """Whether the block of :func:`totalized` is running."""
    return _TOTALIZED.get()


@functools.cache
def _intervals() -> Any:
    """:mod:`lanky.intervals`, imported when first asked for, since it imports this module."""
    from lanky import intervals

    return intervals


class NamedNumber:
    """A number a statement keeps by its name, as ``pi`` (:mod:`lanky.definitions`)."""

    term: Any


def as_term(value: Any) -> Any:
    """``value``, or the term of a number that has a name."""
    return value.term if isinstance(value, NamedNumber) else value


def conjoin(operands: Iterable[Callable[[], bool]]) -> bool:
    """The conjunction of ``operands``, read three-valued, as Kleene's strong ``and``."""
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
    """The disjunction of ``operands``, read three-valued; the mirror of :func:`conjoin`."""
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
    """Wrap one pymbolic arithmetic operator so that it answers a lanky node."""
    base = getattr(prim.ExpressionNode, f"__{name}__")
    build = _BUILDS[name]

    def operation(self: Any, other: Any) -> Any:
        if name == "rpow" and isinstance(other, float):
            other = _fraction_base(other, sys._getframe(1))
        other = as_term(other)
        result = build(self, other) if isinstance(other, Fraction) else base(self, other)
        if result is NotImplemented:
            return NotImplemented
        return lift(result)

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the lanky counterpart of pymbolic's ``__{name}__``."
    return operation


def _fraction_base(value: float, frame: Any) -> Any:
    """The ``Fraction`` that ``Fraction.__pow__`` made ``value`` of, or ``value``."""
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
    """Wrap one of pymbolic's ``^``, ``<<`` and ``>>`` so that it answers a lanky node."""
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
    """Operator overloading shared by every lanky term."""

    def __hash__(self) -> int:
        """Hash as the underlying pymbolic node does, but not for an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _refuse_hashing(self, sys._getframe(1))
        return super().__hash__()  # type: ignore[misc]

    def __format__(self, spec: str) -> str:
        """Format as any object is, but not for an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__format__(spec)

    def __str__(self) -> str:
        """Print as the underlying pymbolic node does, but not for an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__str__()

    def __repr__(self) -> str:
        """Represent as the underlying pymbolic node does, but not for an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _refuse_text(self, sys._getframe(1))
        return super().__repr__()

    def __bool__(self) -> bool:
        """Answer as the underlying pymbolic node does, but not for an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _refuse_truth(self, sys._getframe(1))
        asker = _PROOF_QUESTIONS.get()
        if asker is not None:
            asker.number(self, sys._getframe(1))
        answer = getattr(super(), "__bool__", None)
        return True if answer is None else answer()

    def __float__(self) -> float:
        """Python's float of a term with no variable in it, as ``math.floor(exp(2))`` asks for
        one.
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
        """``math.floor`` of a term with no variable in it, which is the floor of its float."""
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1), "math.floor")
        return math.floor(self.__float__())

    def __ceil__(self) -> int:
        """``math.ceil`` of a term with no variable in it, which is the ceiling of its float."""
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1), "math.ceil")
        return math.ceil(self.__float__())

    # {{{ comparisons build propositions

    def __eq__(self, other: Any) -> Comparison:  # type: ignore[override]
        """Build the proposition ``self == other``."""
        return Comparison(self, "==", as_term(other))

    def __ne__(self, other: Any) -> Comparison:  # type: ignore[override]
        """Build the proposition ``self != other``."""
        return Comparison(self, "!=", as_term(other))

    def __lt__(self, other: Any) -> Comparison:
        """Build the proposition ``self < other``."""
        return Comparison(self, "<", as_term(other))

    def __le__(self, other: Any) -> Comparison:
        """Build the proposition ``self <= other``."""
        return Comparison(self, "<=", as_term(other))

    def __gt__(self, other: Any) -> Comparison:
        """Build the proposition ``self > other``."""
        return Comparison(self, ">", as_term(other))

    def __ge__(self, other: Any) -> Comparison:
        """Build the proposition ``self >= other``."""
        return Comparison(self, ">=", as_term(other))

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
        """Build the absolute value ``abs(self)``, as lanky's :class:`Abs` (#94)."""
        return Abs(self)

    def __call__(self, *args: Any) -> Call:
        """Build an application ``self(...)``, the way a family is indexed."""
        return Call(self, tuple(map(as_term, args)))

    def __getitem__(self, index: Any) -> Subscript:
        """Build a subscript ``self[...]``."""
        return Subscript(self, index)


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


def _asking_context(frame: Any, code: Any, prop: Any = None) -> str:
    """Classify the bytecode that asked for a truth value: guard, or a mistake."""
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
    if jump.opname == "POP_JUMP_IF_FALSE" and _next_point(listing, index_of.get(jump.argval)):
        # False goes straight to the next point and True goes on, so the
        # condition is one the point must meet, however many others jump to
        # the same place: 3.12 compiles ``if a and b`` on a line of its own so.
        return "guard"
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
    """Whether ``prop`` is the comparison ``instruction`` makes, not one of its items'."""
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


def _next_point(listing: tuple[Any, ...], position: int | None) -> bool:
    """Whether the code at ``position`` only goes back to a loop for its next point."""
    if position is None:
        return False
    position = _past_inert(listing, position)
    if position >= len(listing) or listing[position].opname != "JUMP_BACKWARD":
        return False
    loop = listing[position].argval
    return any(other.opname == "FOR_ITER" and other.offset == loop for other in listing)


def _filters(listing: tuple[Any, ...], index_of: dict[int, int], jump_at: int) -> bool:
    """Whether the conditional jump at ``jump_at`` is a generator's ``if`` clause."""
    target = index_of.get(listing[jump_at].argval)
    if target is None:
        return False
    step = _past_inert(listing, jump_at + 1)
    if _next_point(listing, step):
        return step < target <= _past_inert(listing, step + 1)
    return _next_point(listing, target)


def _tests_a_value(listing: tuple[Any, ...], position: int) -> bool:
    """Whether the jump at ``position`` consumes a truth value of its own."""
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
    """``code`` and every code object compiled inside it, by ``id``."""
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
    """What a code object, and the code compiled inside it, reads by name."""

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
    """What ``code`` and the code compiled inside it read by name (see :class:`CodeReads`)."""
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


def _reading(code: Any) -> Any:
    """Mark ``code`` as the annotation being evaluated."""
    return override(_ANNOTATION_CODE, (*_ANNOTATION_CODE.get(), _nested_code(code)))


def _refuse_hashing(term: Any, frame: Any) -> None:
    """Refuse a term's hash to the code of an annotation being evaluated (#73)."""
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
    """Refuse a term's text to the code of an annotation being evaluated."""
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
    """Refuse the truth value of a term that is a number to an annotation's own code."""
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
    """Refuse to make a term with a variable a Python number for an annotation's own code (#112)."""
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
        raise NumbersOnly(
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
    """Whether ``frame`` runs the code of an annotation being evaluated, or a builtin it calls."""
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
    """Give ``cls`` the hash pymbolic generated for it, refused as :func:`_refuse_hashing` says."""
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


def asking_proof_questions(asker: Any) -> Any:
    """Have ``asker`` answer truth values asked by a written proof's own ``if``/``assert``."""
    return override(_PROOF_QUESTIONS, asker)


class PropositionMixin(SymbolicMixin):
    """A term whose value is a truth value."""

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
    """A symbolic dimension token for naming extents in annotations."""

    def __init__(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"Dim name must be a string, got {type(name).__name__}")
        if not name or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(
                f"Dim name must be a valid non-empty Python identifier, got {name!r}"
            )
        super().__init__(name)


def dims(names: str | Sequence[str]) -> tuple[Dim, ...]:
    """Create a tuple of :class:`Dim` tokens from a name string or sequence."""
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
    """Universal quantification over index-type binders."""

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
    """A reduction over binders: the value of ``lanky.sum(body for i in dom)``."""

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
    """The larger or the smaller of its arguments: ``max(a, b)`` or ``min(a, b)``."""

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
    """A function of one argument: ``exp(x)``, ``log(x)``, ``sqrt(x)``, ``real(z)``, ``conj(z)``."""

    function: str
    argument: Any



@dataclasses.dataclass(frozen=True, eq=False)
class OpaqueFunction:
    """A mathematical function declared by its signature, with an optional numerical reader."""

    name: str
    signature: Any
    evaluator: Callable[..., Any] | None
    sympy_name: str | None = None
    expand_func: bool = False
    #: The Lean function this one is, for a function of the library. Without a name it is any
    #: function of its signature, which a proof has to hold for.
    lean_name: str | None = None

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
    """Declare a function of complex arguments and values, or give its scalar ``Fn`` signature."""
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


_INIT_GETTERS: dict[type, Callable[[Any], tuple[Any, ...]]] = {}


def _empty_args(_expr: Any) -> tuple[Any, ...]:
    return ()


def _getinitargs_fallback(expr: Any) -> tuple[Any, ...]:
    return tuple(expr.__getinitargs__())


def _single_attr_getter(name: str) -> Callable[[Any], tuple[Any, ...]]:
    getter = operator.attrgetter(name)

    def _one(expr: Any) -> tuple[Any, ...]:
        return (getter(expr),)

    return _one


def init_args(expr: Any) -> tuple[Any, ...]:
    """Return constructor arguments of a pymbolic node in field order."""
    cls = type(expr)
    getter = _INIT_GETTERS.get(cls)
    if getter is None:
        if dataclasses.is_dataclass(cls):
            names = tuple(field.name for field in dataclasses.fields(cls))
            if not names:
                getter = _empty_args
            elif len(names) == 1:
                getter = _single_attr_getter(names[0])
            else:
                getter = operator.attrgetter(*names)
        else:
            getter = _getinitargs_fallback
        _INIT_GETTERS[cls] = getter
    return getter(expr)


def lift(expr: Any) -> Any:
    """Re-tag a plain pymbolic node as its lanky counterpart, shallowly."""
    counterpart = _COUNTERPART.get(type(expr))
    if counterpart is None:
        return expr
    return counterpart(*init_args(expr))


# }}}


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
    """Whether ``value`` is a term, or a container that holds one."""
    if isinstance(value, prim.ExpressionNode):
        return True
    if isinstance(value, tuple | list | set | frozenset):
        return any(_holds_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_symbolic(item) for item in (*value.keys(), *value.values()))
    return False


@contextmanager
def _untraced() -> Iterator[None]:
    """Suspend binder tracing while the block runs, whatever generator is being traced."""
    with override(_READING, ()):
        yield


class BuiltinName(Var):
    """A builtin of Python's that an annotation names and nothing in it binds."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        """The builtin at concrete arguments; refused at symbolic ones."""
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
    return shown_value(value, elide_generators=True)


class Scope(dict):
    """A mapping in which every unknown name is a symbolic variable."""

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


#: The function kept by its name for each typed ``def`` a statement has called.
_KEPT_BY_NAME: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _names_in(code: types.CodeType) -> set[str]:
    """The global names ``code`` and the generators in it look up."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _names_in(constant)
    return names


def _needs_a_number(stop: Exception) -> bool:
    """Whether a body stopped because it was given a term where only a number will do.

    That is a choice (``if x > 0``), a loop (``range(n)``) or a conversion (``int(x)``,
    ``float(x)``). Any other error is a mistake in the body, and is the reader's to see.
    """
    if not isinstance(stop, TypeError) or isinstance(stop, SymbolicBoolError):
        return True
    said = re.fullmatch(
        r"'(\w+)' object cannot be interpreted as an integer|int\(\) argument must .* not '(\w+)'",
        str(stop),
    )
    return said is not None and (said[1] or said[2]) in _term_names(SymbolicMixin)


def _term_names(cls: type) -> set[str]:
    """The names of the classes of terms under ``cls``."""
    return {cls.__name__}.union(*(_term_names(sub) for sub in cls.__subclasses__()))


def _kept_by_name(fn: Any, namespace: Any) -> Any:
    """``fn`` as a statement calls it, or ``None`` where its type hints are not all sorts.

    This is the one rule for a function the user wrote. A formula opens up in a statement.
    A body that needs numbers, such as a loop over the primes up to ``x``, has no term: the
    statement keeps the call by its name. The tester computes it with the body, and to Lean
    it is any function of its type, so nothing is proved from a body Lean has not seen. A
    ``math.sin`` in the body is not such a need, since lanky has the function, and is said.

    Only a function of :mod:`lanky.functions` keeps its name and a meaning for Lean
    (:mod:`lanky.definitions`).
    """
    from lanky.definitions import numbers_only
    from lanky.prelude import Fn, Sort

    if not isinstance(fn, types.FunctionType | functools._lru_cache_wrapper):
        return None
    if fn in _KEPT_BY_NAME:
        return _KEPT_BY_NAME[fn]
    hints = inspect.get_annotations(fn)
    sorts = [namespace.get(hint) if isinstance(hint, str) else hint for hint in hints.values()]
    parameters = tuple(inspect.signature(fn).parameters)
    if (
        not parameters
        or tuple(hints) != (*parameters, "return")
        or not all(isinstance(s, Sort) and s.name in ("Nat", "Int", "Real", "Complex")
                   for s in sorts)
    ):
        _KEPT_BY_NAME[fn] = None
        return None
    symbol = opaque(fn.__name__, len(parameters), evaluate=fn, signature=Fn[tuple(sorts)])

    @functools.wraps(fn)
    def call(*arguments: Any) -> Any:
        if len(arguments) != len(parameters) or not any(
            isinstance(argument, prim.ExpressionNode) for argument in arguments
        ):
            return fn(*arguments)
        try:
            return fn(*arguments)
        except (SymbolicBoolError, UnknownVariableError, TypeError) as stop:
            if not _needs_a_number(stop) or numbers_only(stop, fn, "") is not None:
                raise
            return symbol(*arguments)

    _KEPT_BY_NAME[fn] = call
    return call


_ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


class _Chains(ast.NodeTransformer):
    """Write ``a <= b <= c`` as ``(a <= b) & (b <= c)``, which is what it says.

    Python asks the first link for its truth value, and a symbolic one has none.
    """

    found = False

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        self.generic_visit(node)
        if len(node.ops) < 2 or not all(isinstance(op, _ORDER) for op in node.ops):
            return node
        self.found = True
        terms = [node.left, *node.comparators]
        links = [
            ast.copy_location(ast.Compare(terms[k], [op], [terms[k + 1]]), node)
            for k, op in enumerate(node.ops)
        ]
        whole: ast.expr = links[0]
        for link in links[1:]:
            whole = ast.copy_location(ast.BinOp(whole, ast.BitAnd(), link), node)
        return whole


def _compiled(annotation: str) -> Any:
    """The code of an annotation's text, a chained comparison read as all of its links."""
    code = compile(annotation, "<string>", "eval")
    tree = ast.parse(annotation, "<string>", "eval")
    chains = _Chains()
    tree = chains.visit(tree)
    return compile(tree, "<string>", "eval") if chains.found else code


def evaluate_annotations(
    fn: Any, values: dict[str, Any] | None = None, *, quantified: Collection[str] = (),
) -> dict[str, Any]:
    """Evaluate every annotation of ``fn`` as an expression."""
    raw = inspect.get_annotations(fn, eval_str=False)
    namespace = getattr(fn, "__globals__", {})
    if not all(isinstance(annotation, str) for annotation in raw.values()):
        from lanky.mistakes import read_too_early

        said = read_too_early(fn, raw)
        if said is not None:
            raise ReadTooEarly(said)
    scope = Scope(namespace)
    scope.update({k: v.term for k, v in namespace.items() if isinstance(v, NamedNumber)})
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
        code = _compiled(annotation.lstrip(" \t"))
        _refuse_a_shadowed_override(fn, name, code, namespace, own)
        for used in _names_in(code) - own - BUILTIN_OVERRIDES.keys():
            if kept := _kept_by_name(namespace.get(used), namespace):
                scope[used] = kept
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
            except Exception as exc:
                from lanky.definitions import numbers_only
                from lanky.mistakes import not_in_lanky

                text = annotation.lstrip(" \t")
                said = numbers_only(exc, fn, text, any_name=True)
                if said is not None:
                    raise NumbersOnly(said) from None
                said = not_in_lanky(exc, f"{os.path.basename(fn.__code__.co_filename)}:"
                                    f"{fn.__code__.co_firstlineno}")
                if said is not None:
                    raise UnknownName(said) from None
                raise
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
    """Refuse a :class:`Dim` misused as a parameter sort annotation."""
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
    """Refuse an annotation that reads a name lanky overrides and its module binds otherwise
    (#100).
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


@functools.cache
def _refined_type() -> type:
    """:class:`lanky.prelude.Refined`, imported when first asked for."""
    from lanky.prelude import Refined

    return Refined


def _base_domain(domain: Any) -> Any:
    """The domain a refinement refines, through any number of refinements."""
    refined = _refined_type()
    while isinstance(domain, refined):
        domain = domain.base
    return domain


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
    """Evaluate a lanky term at concrete values."""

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
        """Evaluate ``expr`` at ``self.polarity`` (``MIXED`` below value nodes)."""
        if not args and not kwargs and type(self) is LankyEvaluationMapper:
            if not isinstance(expr, prim.ExpressionNode):
                return _intervals().exact(expr) if self.exact else expr
            return _eval_cached(expr, self.context, self.sampler, self.polarity, self.exact)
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

    def map_logical_and(self, expr: prim.LogicalAnd) -> bool:
        """Every operand, left to right, stopping at the first false one."""
        return conjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_or(self, expr: prim.LogicalOr) -> bool:
        """Some operand, left to right, stopping at the first true one."""
        return disjoin(lambda child=child: self._truth(child) for child in expr.children)

    def map_logical_not(self, expr: prim.LogicalNot) -> bool:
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

    def _settle(self, expr: prim.Comparison, answer: bool | None, left: Any, right: Any) -> bool:
        """Resolve an interval comparison answer at ``self.polarity``."""
        return _settle_exact(expr, self.polarity, answer, left, right)

    def map_foreign(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        """A constant pymbolic has no class for, a ``Fraction``, is its own value."""
        if isinstance(expr, Fraction):
            return expr
        return super().map_foreign(expr, *args, **kwargs)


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
    expr: prim.Comparison, polarity: Polarity, answer: bool | None, left: Any, right: Any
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
    expr: prim.Comparison,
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


_CANONICAL_EXPR_TYPES: dict[type, type] = {
    int: int,
    bool: bool,
    float: float,
    complex: complex,
    Fraction: Fraction,
    str: str,
    tuple: tuple,
    list: list,
    dict: dict,
    type(None): type(None),
    Var: Var,
    prim.Variable: prim.Variable,
    Add: Add,
    prim.Sum: prim.Sum,
    Product: Product,
    prim.Product: prim.Product,
    Comparison: Comparison,
    prim.Comparison: prim.Comparison,
    Subscript: Subscript,
    prim.Subscript: prim.Subscript,
    Call: Call,
    prim.Call: prim.Call,
    FloorDiv: FloorDiv,
    prim.FloorDiv: prim.FloorDiv,
    Remainder: Remainder,
    prim.Remainder: prim.Remainder,
    Quotient: Quotient,
    prim.Quotient: prim.Quotient,
    Power: Power,
    prim.Power: prim.Power,
    LogicalAnd: LogicalAnd,
    prim.LogicalAnd: prim.LogicalAnd,
    LogicalOr: LogicalOr,
    prim.LogicalOr: prim.LogicalOr,
    LogicalNot: LogicalNot,
    prim.LogicalNot: prim.LogicalNot,
    LeftShift: LeftShift,
    prim.LeftShift: prim.LeftShift,
    RightShift: RightShift,
    prim.RightShift: prim.RightShift,
    BitwiseXor: BitwiseXor,
    prim.BitwiseXor: prim.BitwiseXor,
    Forall: Forall,
    Exists: Exists,
    Sum: Sum,
    Abs: Abs,
    Elementary: Elementary,
    Extremum: Extremum,
    OpaqueCall: OpaqueCall,
    MixedPartial: MixedPartial,
    HasSum: HasSum,
}


def _canonical_expr_type(expr: Any) -> type:
    """Canonical lanky/pymbolic node class for ``expr``, caching plugin subclasses."""
    cls = type(expr)
    known = _CANONICAL_EXPR_TYPES.get(cls)
    if known is not None:
        return known
    for base in cls.__mro__[1:]:
        known = _CANONICAL_EXPR_TYPES.get(base)
        if known is not None:
            _CANONICAL_EXPR_TYPES[cls] = known
            return known
    _CANONICAL_EXPR_TYPES[cls] = cls
    return cls


def _eval_direct(
    expr: Any, context: dict[str, Any], sampler: Any, polarity: Polarity, exact: bool
) -> Any:
    """Direct ``type(node)`` dispatch evaluator without pymbolic mapper overhead."""
    cls = _canonical_expr_type(expr)
    if cls is int or cls is bool or cls is Fraction:
        return expr
    if cls is Var or cls is prim.Variable:
        try:
            return context[expr.name]
        except KeyError:
            raise UnknownVariableError(expr.name) from None
    if cls is float or cls is complex:
        return _intervals().exact(expr) if exact else expr
    if cls is Add or cls is prim.Sum:
        children = expr.children
        if not children:
            return 0
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc + _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if cls is Product or cls is prim.Product:
        children = expr.children
        if not children:
            return 1
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc * _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if cls is Comparison or cls is prim.Comparison:
        left = _eval_direct(expr.left, context, sampler, Polarity.MIXED, exact)
        right = _eval_direct(expr.right, context, sampler, Polarity.MIXED, exact)
        op_fn = _COMPARISONS[expr.operator]
        if exact:
            return _exact_cmp(op_fn, expr.operator, expr, polarity, left, right)
        if expr.operator in ("==", "!="):
            return op_fn(left, right)
        return _ord_cmp(op_fn, left, right)
    if cls is Subscript or cls is prim.Subscript:
        agg = _eval_direct(expr.aggregate, context, sampler, Polarity.MIXED, exact)
        idx = _eval_direct(expr.index, context, sampler, Polarity.MIXED, exact)
        return agg[idx]
    if cls is Call or cls is prim.Call:
        fn = _eval_direct(expr.function, context, sampler, Polarity.MIXED, exact)
        params = expr.parameters
        if len(params) == 1:
            return fn(_eval_direct(params[0], context, sampler, Polarity.MIXED, exact))
        return fn(*(_eval_direct(p, context, sampler, Polarity.MIXED, exact) for p in params))
    if cls is FloorDiv or cls is prim.FloorDiv:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return num // den
    if cls is Remainder or cls is prim.Remainder:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return num % den
    if cls is Quotient or cls is prim.Quotient:
        num = _eval_direct(expr.numerator, context, sampler, Polarity.MIXED, exact)
        den = _eval_direct(expr.denominator, context, sampler, Polarity.MIXED, exact)
        return _exact_quot(num, den) if exact else num / den
    if cls is Power or cls is prim.Power:
        base = _eval_direct(expr.base, context, sampler, Polarity.MIXED, exact)
        exp_val = _eval_direct(expr.exponent, context, sampler, Polarity.MIXED, exact)
        return _exact_pow(base, exp_val) if exact else base**exp_val
    if cls is LogicalAnd or cls is prim.LogicalAnd:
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
    if cls is LogicalOr or cls is prim.LogicalOr:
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
    if cls is LogicalNot or cls is prim.LogicalNot:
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
    if cls is LeftShift or cls is prim.LeftShift:
        return _eval_direct(expr.shiftee, context, sampler, Polarity.MIXED, exact) << _eval_direct(
            expr.shift, context, sampler, Polarity.MIXED, exact
        )
    if cls is RightShift or cls is prim.RightShift:
        return _eval_direct(expr.shiftee, context, sampler, Polarity.MIXED, exact) >> _eval_direct(
            expr.shift, context, sampler, Polarity.MIXED, exact
        )
    if cls is BitwiseXor or cls is prim.BitwiseXor:
        children = expr.children
        acc = _eval_direct(children[0], context, sampler, Polarity.MIXED, exact)
        for child in children[1:]:
            acc = acc ^ _eval_direct(child, context, sampler, Polarity.MIXED, exact)
        return acc
    if not isinstance(expr, prim.ExpressionNode):
        return _intervals().exact(expr) if exact else expr
    mapper = LankyEvaluationMapper(context, sampler, polarity)
    mapper.exact = exact
    return _PymbolicEvaluationMapper.rec(mapper, expr)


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
    Forall, Exists, Sum, LogicalAnd, LogicalOr, LogicalNot,
    prim.LogicalAnd, prim.LogicalOr, prim.LogicalNot, MixedPartial, HasSum,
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
        if nc is Var or nc is prim.Variable:
            var_names.add(node.name)
            return f"ctx[{node.name!r}]"
        if nc is Fraction:
            return bind(node)
        if nc is float or nc is complex:
            return bind(_intervals().exact(node) if exact else node)
        if nc is Add or nc is prim.Sum:
            if not node.children:
                return "0"
            return "(" + " + ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Product or nc is prim.Product:
            if not node.children:
                return "1"
            return "(" + " * ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is FloorDiv or nc is prim.FloorDiv:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['fdiv']}({a}, {b})" if "fdiv" in ops else f"({a} // {b})"
        if nc is Remainder or nc is prim.Remainder:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            return f"{ops['mod']}({a}, {b})" if "mod" in ops else f"({a} % {b})"
        if nc is Quotient or nc is prim.Quotient:
            a, b = emit(node.numerator, Polarity.MIXED), emit(node.denominator, Polarity.MIXED)
            if "tdiv" in ops:
                return f"{ops['tdiv']}({a}, {b})"
            return f"_quot({a}, {b})" if exact else f"({a} / {b})"
        if nc is Power or nc is prim.Power:
            a, b = emit(node.base, Polarity.MIXED), emit(node.exponent, Polarity.MIXED)
            if "pow" in ops:
                return f"{ops['pow']}({a}, {b})"
            return f"_pow({a}, {b})" if exact else f"({a} ** {b})"
        if nc is LeftShift or nc is prim.LeftShift:
            a, b = emit(node.shiftee, Polarity.MIXED), emit(node.shift, Polarity.MIXED)
            return f"{ops['lsh']}({a}, {b})" if "lsh" in ops else f"({a} << {b})"
        if nc is RightShift or nc is prim.RightShift:
            return f"({emit(node.shiftee, Polarity.MIXED)} >> {emit(node.shift, Polarity.MIXED)})"
        if nc is BitwiseXor or nc is prim.BitwiseXor:
            return "(" + " ^ ".join(emit(c, Polarity.MIXED) for c in node.children) + ")"
        if nc is Subscript or nc is prim.Subscript:
            return f"{emit(node.aggregate, Polarity.MIXED)}[{emit(node.index, Polarity.MIXED)}]"
        if nc is Call or nc is prim.Call:
            args = ", ".join(emit(p, Polarity.MIXED) for p in node.parameters)
            return f"{emit(node.function, Polarity.MIXED)}({args})"
        if nc is Comparison or nc is prim.Comparison:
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
        if not isinstance(node, prim.ExpressionNode):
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
    if not isinstance(expr, prim.ExpressionNode):
        val = _intervals().exact(expr) if exact else expr
        return lambda _ctx, _s, _v=val: _v

    key = (id(expr), exact, polarity.value)
    cached = _EXACT_COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    cls = _canonical_expr_type(expr)
    if cls is LogicalAnd or cls is prim.LogicalAnd:
        fn = _compile_logical(expr.children, False, exact, polarity)
    elif cls is LogicalOr or cls is prim.LogicalOr:
        fn = _compile_logical(expr.children, True, exact, polarity)
    elif cls is LogicalNot or cls is prim.LogicalNot:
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
                return _PymbolicEvaluationMapper.rec(mapper, _e)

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
    if not isinstance(expr, prim.ExpressionNode):
        return _intervals().exact(expr) if exact else expr
    ctx = {} if context is None else (context if type(context) is dict else dict(context))
    return _eval_cached(expr, ctx, sampler, polarity, exact)


# }}}


# {{{ structural comparison and printing


def structurally_equal(left: Any, right: Any) -> bool:
    """Compare two terms as syntax trees (``==`` on terms builds a proposition)."""
    if left is right and type(left) is not float and type(left) is not complex:
        return True
    if isinstance(left, prim.ExpressionNode):
        if not isinstance(right, prim.ExpressionNode):
            return False
        if left.mapper_method != right.mapper_method:
            return False
        la, ra = init_args(left), init_args(right)
        if len(la) != len(ra):
            return False
        for a, b in zip(la, ra, strict=True):
            if a is b and type(a) is not float and type(a) is not complex:
                continue
            if not structurally_equal(a, b):
                return False
        return True
    if isinstance(right, prim.ExpressionNode):
        return False
    if isinstance(left, tuple) and isinstance(right, tuple):
        if len(left) != len(right):
            return False
        for a, b in zip(left, right, strict=True):
            if a is b and type(a) is not float and type(a) is not complex:
                continue
            if not structurally_equal(a, b):
                return False
        return True
    return bool(left == right)


def conjuncts(prop: Any) -> tuple[Any, ...]:
    """Split a proposition into its top-level conjuncts."""
    if prop is None:
        return ()
    if isinstance(prop, prim.LogicalAnd):
        out: list[Any] = []
        for child in prop.children:
            out.extend(conjuncts(child))
        return tuple(out)
    return (prop,)


def _collect_domain_names(var: Var, domain: Any, out: set[str]) -> None:
    if isinstance(domain, _refined_type()):
        _collect_domain_names(var, domain.base, out)
        props: set[str] = set()
        _collect_free_variables(domain.props, props)
        props.discard(var.name)
        out.update(props)
        return
    bound = getattr(domain, "bound", None)
    if bound is not None:
        _collect_free_variables(bound, out)


def _collect_free_variables(expr: Any, out: set[str]) -> None:
    cls = type(expr)
    if cls is int or cls is float or cls is Fraction or cls is bool or expr is None or cls is str:
        return
    if cls is Var:
        out.add(expr.name)
        return
    if cls is Add or cls is Product or cls is LogicalAnd or cls is LogicalOr:
        for child in expr.children:
            _collect_free_variables(child, out)
        return
    if cls is Comparison:
        _collect_free_variables(expr.left, out)
        _collect_free_variables(expr.right, out)
        return
    if cls is Subscript:
        _collect_free_variables(expr.aggregate, out)
        _collect_free_variables(expr.index, out)
        return
    if cls is Call:
        _collect_free_variables(expr.function, out)
        for p in expr.parameters:
            _collect_free_variables(p, out)
        return
    if cls is tuple or cls is list:
        for item in expr:
            _collect_free_variables(item, out)
        return
    if cls is Forall or cls is Exists or cls is Sum or isinstance(expr, Forall | Exists | Sum):
        bound: set[str] = set()
        for var, domain in expr.binders:
            dom: set[str] = set()
            _collect_domain_names(var, domain, dom)
            if bound:
                dom.difference_update(bound)
            out.update(dom)
            bound.add(var.name)
        inner: set[str] = set()
        _collect_free_variables(expr.body, inner)
        if expr.guard is not None:
            _collect_free_variables(expr.guard, inner)
        inner.difference_update(bound)
        out.update(inner)
        return
    if cls is MixedPartial or isinstance(expr, MixedPartial):
        inner = set()
        _collect_free_variables(expr.body, inner)
        inner.discard(expr.variable.name)
        out.update(inner)
        _collect_free_variables(expr.point, out)
        _collect_free_variables(expr.x_order, out)
        _collect_free_variables(expr.y_order, out)
        return
    if isinstance(expr, Var):
        out.add(expr.name)
        return
    if isinstance(expr, prim.ExpressionNode):
        for arg in init_args(expr):
            _collect_free_variables(arg, out)
        return
    if isinstance(expr, tuple | list):
        for item in expr:
            _collect_free_variables(item, out)


def free_variables(expr: Any) -> frozenset[str]:
    """Return names mentioned by ``Var`` nodes in ``expr`` that no binder binds."""
    if type(expr) is Var:
        return frozenset((expr.name,))
    out: set[str] = set()
    _collect_free_variables(expr, out)
    return frozenset(out)


def _collect_sort_free_names(sort: Any, own: str | None, out: set[str]) -> None:
    fin_type, fn_type, refined, sum_type = _prelude_types()
    if isinstance(sort, refined):
        _collect_sort_free_names(sort.base, own, out)
        props: set[str] = set()
        for p in sort.props:
            _collect_free_names(p, props)
        if own is not None:
            props.discard(own)
        out.update(props)
    elif isinstance(sort, fin_type):
        _collect_free_names(sort.bound, out)
    elif isinstance(sort, fn_type):
        _collect_sort_free_names(sort.domain, None, out)
        _collect_sort_free_names(sort.codomain, None, out)
    elif isinstance(sort, sum_type):
        for piece in sort.pieces:
            _collect_sort_free_names(piece, None, out)
    elif isinstance(sort, prim.ExpressionNode):
        _collect_free_names(sort, out)


def _collect_free_names(expr: Any, out: set[str]) -> None:
    cls = type(expr)
    if cls is int or cls is float or cls is Fraction or cls is bool or expr is None or cls is str:
        return
    if cls is Var or cls is prim.Variable:
        out.add(expr.name)
        return
    if cls is Add or cls is Product or cls is LogicalAnd or cls is LogicalOr:
        for child in expr.children:
            _collect_free_names(child, out)
        return
    if cls is Comparison:
        _collect_free_names(expr.left, out)
        _collect_free_names(expr.right, out)
        return
    if cls is Subscript:
        _collect_free_names(expr.aggregate, out)
        _collect_free_names(expr.index, out)
        return
    if cls is Call:
        _collect_free_names(expr.function, out)
        for p in expr.parameters:
            _collect_free_names(p, out)
        return
    if cls is tuple or cls is list:
        for item in expr:
            _collect_free_names(item, out)
        return
    if cls is Forall or cls is Exists or cls is Sum or isinstance(expr, Forall | Exists | Sum):
        bound: set[str] = set()
        for var, domain in expr.binders:
            dom: set[str] = set()
            _collect_sort_free_names(domain, var.name, dom)
            if bound:
                dom.difference_update(bound)
            out.update(dom)
            bound.add(var.name)
        inner: set[str] = set()
        _collect_free_names(expr.body, inner)
        if expr.guard is not None:
            _collect_free_names(expr.guard, inner)
        inner.difference_update(bound)
        out.update(inner)
        return
    if cls is MixedPartial or isinstance(expr, MixedPartial):
        inner = set()
        _collect_free_names(expr.body, inner)
        inner.discard(expr.variable.name)
        out.update(inner)
        _collect_free_names(expr.point, out)
        _collect_free_names(expr.x_order, out)
        _collect_free_names(expr.y_order, out)
        return
    if isinstance(expr, prim.Variable):
        out.add(expr.name)
        return
    if isinstance(expr, prim.ExpressionNode):
        for child in init_args(expr):
            _collect_free_names(child, out)
        return
    if isinstance(expr, tuple | list | set | frozenset):
        for item in expr:
            _collect_free_names(item, out)
        return
    if cls is dict or isinstance(expr, dict):
        for k, v in expr.items():
            _collect_free_names(k, out)
            _collect_free_names(v, out)


def free_names(expr: Any) -> frozenset[str]:
    """Return every unbound name in ``expr``, including plain ``Variable``s, sorts, and
    containers.
    """
    if type(expr) is Var or type(expr) is prim.Variable:
        return frozenset((expr.name,))
    out: set[str] = set()
    _collect_free_names(expr, out)
    return frozenset(out)


def sort_free_names(sort: Any, own: str | None = None) -> frozenset[str]:
    """Return free names carried by a sort (excluding ``own`` in refinements)."""
    out: set[str] = set()
    _collect_sort_free_names(sort, own, out)
    return frozenset(out)


#: Precedence, loosest first.
_OR, _AND, _NOT, _CMP, _ADD, _MUL, _NEG, _POW, _ATOM = range(9)


def _binders_text(expr: Forall | Exists | Sum) -> str:
    return ", ".join(f"{var.name} in {domain}" for var, domain in expr.binders)


def _negated(expr: Any) -> Any:
    return negated_product(expr, product_cls=Product)


def _signed(child: Any) -> tuple[bool, str]:
    cls = type(child)
    if cls is int:
        if child < 0:
            return True, str(-child)
        return False, str(child)
    negated = _negated(child)
    if negated is not None:
        return True, _render(negated, _MUL)
    if isinstance(child, int | float | Fraction) and not isinstance(child, bool) and child < 0:
        return True, _render(-child, _MUL)
    return False, _render(child, _ADD)


def _sum_text(children: Sequence[Any]) -> str:
    parts = [_render(children[0], _ADD)]
    for child in children[1:]:
        negated, text = _signed(child)
        parts.append(f"{' - ' if negated else ' + '}{text}")
    return "".join(parts)


def _product_text(children: Sequence[Any], negated: bool = False) -> str:
    first = f"-{_render(children[0], _NEG)}" if negated else _render(children[0], _MUL)
    if len(children) == 1:
        return first
    parts = [first, *(_render(child, _MUL + 1) for child in children[1:])]
    return "*".join(parts)


def _number_text(value: numbers.Number, outer: int) -> str:
    text = str(value)
    if "/" in text:
        level = _MUL
    elif text.startswith("-"):
        level = _NEG
    else:
        level = _ATOM
    return _parens(text, level, outer)


def _render(expr: Any, outer: int) -> str:
    cls = _canonical_expr_type(expr)
    if cls is Var or cls is prim.Variable:
        return expr.name
    if cls is int:
        return str(expr) if expr >= 0 or outer <= _NEG else f"({expr})"
    if cls is Add or cls is prim.Sum:
        return _parens(_sum_text(expr.children), _ADD, outer)
    if cls is Product or cls is prim.Product:
        negated = _negated(expr)
        if negated is None:
            return _parens(_product_text(expr.children), _MUL, outer)
        if isinstance(negated, prim.Product) and _negated(negated) is None:
            return _parens(_product_text(negated.children, negated=True), _MUL, outer)
        return _parens(f"-{_render(negated, _NEG)}", _NEG, outer)
    if cls is Comparison or cls is prim.Comparison:
        text = f"{_render(expr.left, _ADD)} {expr.operator} {_render(expr.right, _ADD)}"
        return _parens(text, _CMP, outer)
    if cls is Subscript or cls is prim.Subscript:
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return f"{_render(expr.aggregate, _ATOM)}[{', '.join(_render(i, _OR) for i in index)}]"
    if cls is Call or cls is prim.Call:
        args = ", ".join(_render(arg, _OR) for arg in expr.parameters)
        return f"{_render(expr.function, _ATOM)}({args})"
    if cls is FloorDiv or cls is prim.FloorDiv:
        text = f"{_render(expr.numerator, _MUL)} // {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Quotient or cls is prim.Quotient:
        text = f"{_render(expr.numerator, _MUL)} / {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Remainder or cls is prim.Remainder:
        text = f"{_render(expr.numerator, _MUL)} % {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Power or cls is prim.Power:
        text = f"{_render(expr.base, _POW + 1)}**{_render(expr.exponent, _POW)}"
        return _parens(text, _POW, outer)
    if cls is LogicalAnd or cls is prim.LogicalAnd:
        return _parens(" and ".join(_render(c, _AND + 1) for c in expr.children), _AND, outer)
    if cls is LogicalOr or cls is prim.LogicalOr:
        return _parens(" or ".join(_render(c, _OR + 1) for c in expr.children), _OR, outer)
    if cls is LogicalNot or cls is prim.LogicalNot:
        return _parens(f"not {_render(expr.child, _CMP + 1)}", _NOT, outer)
    if cls is Forall or cls is Exists:
        universal = cls is Forall
        if not expr.binders:
            if expr.guard is None:
                return _render(expr.body, outer)
            joiner = " |- " if universal else " and "
            text = f"{_render(expr.guard, _OR + 1)}{joiner}{_render(expr.body, _OR + 1)}"
            return _parens(text, _OR, outer)
        word = "forall" if universal else "exists"
        guard = f" where {_render(expr.guard, _OR)}" if expr.guard is not None else ""
        text = f"{word} {_binders_text(expr)}{guard}. {_render(expr.body, _OR)}"
        return _parens(text, _OR, outer)
    if cls is Sum:
        guard = f" if {_render(expr.guard, _OR)}" if expr.guard is not None else ""
        return f"sum({_render(expr.body, _OR)} for {_binders_text(expr)}{guard})"
    if cls is Abs:
        return f"abs({_render(expr.operand, _OR)})"
    if cls is Elementary:
        return f"{expr.function}({_render(expr.argument, _OR)})"
    if cls is Extremum:
        return f"{expr.function}({', '.join(_render(arg, _OR) for arg in expr.arguments)})"
    if cls is OpaqueCall and not expr.arguments:
        return expr.symbol.name
    if cls is OpaqueCall:
        return f"{expr.symbol.name}({', '.join(_render(arg, _OR) for arg in expr.arguments)})"
    if cls is MixedPartial:
        args = ", ".join(_render(arg, _OR) for arg in (expr.point, expr.x_order, expr.y_order))
        return f"mixed_partial(lambda {expr.variable.name}: {_render(expr.body, _OR)}, {args})"
    if cls is HasSum:
        return f"has_sum({_render(expr.series, _OR)}, {_render(expr.limit, _OR)})"
    if isinstance(expr, prim.Variable):
        return expr.name
    if isinstance(expr, numbers.Number):
        return _number_text(expr, outer)
    if isinstance(expr, prim.QuotientBase):
        symbol = (
            "//" if isinstance(expr, prim.FloorDiv)
            else "%" if isinstance(expr, prim.Remainder)
            else "/"
        )
        return _parens(
            f"{_render(expr.numerator, _MUL)} {symbol} {_render(expr.denominator, _POW)}",
            _MUL,
            outer,
        )
    return str(expr)


def render(expr: Any) -> str:
    """Render a term as readable Python-like source."""
    return _render(expr, _OR)


# }}}
