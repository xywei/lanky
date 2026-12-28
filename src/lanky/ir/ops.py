"""Operator-overloading mixins, truth-asking inspection, and annotation refusal guards.

Lossless ``TermIR`` construction contract
-----------------------------------------
Operators in this module build faithful syntax trees and MUST NOT perform
meaning-changing algebraic simplification before Lean or an oracle sees the
goal.

* **Permitted syntactic normalizations (purely structural):**
  - Associative flattening of nested ``Add``, non-negated ``Product``, and
    ``BitwiseXor`` nodes.
  - Unary negation ``-t`` represented as ``Product((-1, t))`` for ``Term``
    operands (without cancelling double negation ``-(-t)``).
  - Recovering an exact ``Fraction`` in ``__rpow__`` *only* when CPython's own
    ``Fraction.__pow__`` coerced ``self`` to ``float`` before delegating.

* **Forbidden silent simplifications (never performed here):**
  - Zero annihilation (``0 * x`` must NOT fold to ``0``; ``x`` may be ``1 / 0``).
  - Self-cancellation (``x - x`` must NOT fold to ``0``; ``x / x`` and
    ``(x / y) * y`` must NOT cancel).
  - Identity folding (``x + 0``, ``1 * x``, ``x ** 1``, ``x ** 0``, ``abs(x) ** 2``).
  - Silent ``float``-to-``Fraction`` coercion or integer-division truncation.
"""

from __future__ import annotations

import dataclasses
import dis
import functools
import math
import numbers
import sys
from collections.abc import Callable
from contextvars import ContextVar
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from lanky._term_ops import code_instructions as _instructions
from lanky._term_ops import override
from lanky.ir.errors import (
    _CLOSED_TRUTH,
    NumbersOnly,
    SymbolicBoolError,
    UnknownVariableError,
    UnsupportedExpressionError,
    _terms_hook,
    as_term,
)

if TYPE_CHECKING:
    from lanky.ir.nodes import (
        Abs,
        Call,
        Comparison,
        LogicalAnd,
        LogicalNot,
        LogicalOr,
        Subscript,
    )

__all__ = [
    "CodeReads",
    "PropositionMixin",
    "SymbolicMixin",
    "asking_proof_questions",
    "code_reads",
]

_NODE_REGISTRY: dict[str, Any] = {}


def _register_nodes(**mapping: Any) -> None:
    """Register AST constructors from :mod:`lanky.ir.nodes` once that module loads."""
    _NODE_REGISTRY.update(mapping)


def _node_cls(name: str) -> Any:
    cls = _NODE_REGISTRY.get(name)
    if cls is None:
        import lanky.ir.nodes  # noqa: F401 - populates _NODE_REGISTRY

        cls = _NODE_REGISTRY[name]
    return cls


def _is_term(value: Any) -> bool:
    term_cls = _NODE_REGISTRY.get("Term")
    if term_cls is None:
        import lanky.ir.nodes  # noqa: F401 - populates _NODE_REGISTRY

        term_cls = _NODE_REGISTRY["Term"]
    return isinstance(value, term_cls)


def _is_scalar(value: Any) -> bool:
    """Whether ``value`` is a numeric scalar accepted by symbolic arithmetic (not ``bool``)."""
    cls = type(value)
    if cls is int or cls is float or cls is Fraction or cls is complex:
        return True
    if cls is bool or isinstance(value, bool):
        return False
    return isinstance(value, numbers.Number)


def _is_int_scalar(value: Any) -> bool:
    """Whether ``value`` is an integral scalar accepted by bitwise operators (not ``bool``)."""
    cls = type(value)
    if cls is int:
        return True
    if cls is bool or isinstance(value, bool):
        return False
    return isinstance(value, numbers.Integral)


def _is_negation(expr: Any) -> bool:
    """Whether ``expr`` is a unary negation ``Product((-1, ...))``."""
    prod_cls = _node_cls("Product")
    if type(expr) is not prod_cls or len(expr.children) < 2:
        return False
    first = expr.children[0]
    return (type(first) is int and first == -1) or (
        isinstance(first, numbers.Integral) and not isinstance(first, bool) and int(first) == -1
    )


def _build_add(left: Any, right: Any) -> Any:
    """Build an ``Add`` node, flattening nested ``Add`` operands."""
    add_cls = _node_cls("Add")
    left_parts = left.children if type(left) is add_cls else (left,)
    right_parts = right.children if type(right) is add_cls else (right,)
    return add_cls((*left_parts, *right_parts))


def _build_product(left: Any, right: Any) -> Any:
    """Build a ``Product`` node, flattening nested non-negated ``Product`` operands."""
    prod_cls = _node_cls("Product")
    left_parts = left.children if type(left) is prod_cls and not _is_negation(left) else (left,)
    right_parts = (
        right.children if type(right) is prod_cls and not _is_negation(right) else (right,)
    )
    return prod_cls((*left_parts, *right_parts))


def _build_neg(operand: Any) -> Any:
    """Build unary negation ``-operand`` as ``Product((-1, operand))`` (or negated scalar)."""
    if _is_term(operand):
        return _node_cls("Product")((-1, operand))
    return -operand


def _build_xor(left: Any, right: Any) -> Any:
    """Build a ``BitwiseXor`` node, flattening nested ``BitwiseXor`` operands."""
    xor_cls = _node_cls("BitwiseXor")
    left_parts = left.children if type(left) is xor_cls else (left,)
    right_parts = right.children if type(right) is xor_cls else (right,)
    return xor_cls((*left_parts, *right_parts))


# {{{ operator-overloading mixins


#: What each arithmetic operator builds from the term it is called on and the other operand.
_BUILDS: dict[str, Callable[[Any, Any], Any]] = {
    "add": lambda term, other: _build_add(term, other),
    "radd": lambda term, other: _build_add(other, term),
    "sub": lambda term, other: _build_add(term, _build_neg(other)),
    "rsub": lambda term, other: _build_add(other, _build_neg(term)),
    "mul": lambda term, other: _build_product(term, other),
    "rmul": lambda term, other: _build_product(other, term),
    "truediv": lambda term, other: _node_cls("Quotient")(term, other),
    "rtruediv": lambda term, other: _node_cls("Quotient")(other, term),
    "floordiv": lambda term, other: _node_cls("FloorDiv")(term, other),
    "rfloordiv": lambda term, other: _node_cls("FloorDiv")(other, term),
    "mod": lambda term, other: _node_cls("Remainder")(term, other),
    "rmod": lambda term, other: _node_cls("Remainder")(other, term),
    "pow": lambda term, other: _node_cls("Power")(term, other),
    "rpow": lambda term, other: _node_cls("Power")(other, term),
}

_BITWISE_BUILDS: dict[str, Callable[[Any, Any], Any]] = {
    "xor": lambda term, other: _build_xor(term, other),
    "rxor": lambda term, other: _build_xor(other, term),
    "lshift": lambda term, other: _node_cls("LeftShift")(term, other),
    "rlshift": lambda term, other: _node_cls("LeftShift")(other, term),
    "rshift": lambda term, other: _node_cls("RightShift")(term, other),
    "rrshift": lambda term, other: _node_cls("RightShift")(other, term),
}


def _make_binary(name: str) -> Callable[..., Any]:
    """Build one native arithmetic operator returning a lanky :class:`Term`."""
    build = _BUILDS[name]

    def operation(self: Any, other: Any) -> Any:
        if name == "rpow" and isinstance(other, float):
            other = _fraction_base(other, sys._getframe(1))
        other = as_term(other)
        if not (_is_term(other) or _is_scalar(other)):
            return NotImplemented
        return build(self, other)

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the native lanky term for ``__{name}__``."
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
    """Build one native unary operator (``-`` or ``+``)."""

    def operation(self: Any) -> Any:
        if name == "neg":
            return _build_neg(self)
        return self

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the native lanky term for ``__{name}__``."
    return operation


def _make_bitwise(name: str) -> Callable[..., Any]:
    """Build one native bitwise operator (``^``, ``<<`` or ``>>``)."""
    build = _BITWISE_BUILDS[name]

    def operation(self: Any, other: Any) -> Any:
        other = as_term(other)
        if not (_is_term(other) or _is_int_scalar(other)):
            return NotImplemented
        return build(self, other)

    operation.__name__ = f"__{name}__"
    operation.__qualname__ = f"SymbolicMixin.__{name}__"
    operation.__doc__ = f"Build the native lanky term for ``__{name}__``."
    return operation


class SymbolicMixin:
    """Operator overloading shared by every lanky term."""

    __slots__ = ()

    def __hash__(self) -> int:
        """Hash structurally via :class:`Term`, but refuse inside an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_hashing", _refuse_hashing)(self, sys._getframe(1))
        return super().__hash__()  # type: ignore[misc]

    def __format__(self, spec: str) -> str:
        """Format as text, but refuse inside an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_text", _refuse_text)(self, sys._getframe(1))
        return format(super().__str__(), spec)

    def __str__(self) -> str:
        """Render as readable source, but refuse inside an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_text", _refuse_text)(self, sys._getframe(1))
        return super().__str__()

    def __repr__(self) -> str:
        """Represent structurally, but refuse inside an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_text", _refuse_text)(self, sys._getframe(1))
        return super().__repr__()

    def __bool__(self) -> bool:
        """Answer truth value outside annotations, refusing inside an annotation's own code."""
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_truth", _refuse_truth)(self, sys._getframe(1))
        asker = _PROOF_QUESTIONS.get()
        if asker is not None:
            asker.number(self, sys._getframe(1))
        return True

    def __float__(self) -> float:
        """Python's float of a term with no variable in it, as ``math.floor(exp(2))`` asks for
        one.
        """
        if _ANNOTATION_CODE.get():
            _refuse_a_number(self, sys._getframe(1))
        from lanky.ir.eval import evaluate
        from lanky.ir.pretty import free_variables, render

        if free_variables(self):
            var_cls = _node_cls("Var")
            if isinstance(self, var_cls):
                raise UnknownVariableError(self.name)
            raise UnsupportedExpressionError(
                f"cannot handle symbolic expression {render(self)!r} as float"
            )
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
        return _node_cls("Comparison")(self, "==", as_term(other))

    def __ne__(self, other: Any) -> Comparison:  # type: ignore[override]
        """Build the proposition ``self != other``."""
        return _node_cls("Comparison")(self, "!=", as_term(other))

    def __lt__(self, other: Any) -> Comparison:
        """Build the proposition ``self < other``."""
        return _node_cls("Comparison")(self, "<", as_term(other))

    def __le__(self, other: Any) -> Comparison:
        """Build the proposition ``self <= other``."""
        return _node_cls("Comparison")(self, "<=", as_term(other))

    def __gt__(self, other: Any) -> Comparison:
        """Build the proposition ``self > other``."""
        return _node_cls("Comparison")(self, ">", as_term(other))

    def __ge__(self, other: Any) -> Comparison:
        """Build the proposition ``self >= other``."""
        return _node_cls("Comparison")(self, ">=", as_term(other))

    # }}}

    # {{{ logical connectives

    def __and__(self, other: Any) -> LogicalAnd:
        """Build the conjunction ``self and other``."""
        return _node_cls("LogicalAnd")((self, other))

    def __rand__(self, other: Any) -> LogicalAnd:
        """Build the conjunction ``other and self``."""
        return _node_cls("LogicalAnd")((other, self))

    def __or__(self, other: Any) -> LogicalOr:
        """Build the disjunction ``self or other``."""
        return _node_cls("LogicalOr")((self, other))

    def __ror__(self, other: Any) -> LogicalOr:
        """Build the disjunction ``other or self``."""
        return _node_cls("LogicalOr")((other, self))

    def __invert__(self) -> LogicalNot:
        """Build the negation ``not self``."""
        return _node_cls("LogicalNot")(self)

    # }}}

    def __abs__(self) -> Abs:
        """Build the absolute value ``abs(self)``, as lanky's :class:`Abs` (#94)."""
        return _node_cls("Abs")(self)

    def __call__(self, *args: Any) -> Call:
        """Build an application ``self(...)``, the way a family is indexed."""
        return _node_cls("Call")(self, tuple(map(as_term, args)))

    def __getitem__(self, index: Any) -> Subscript:
        """Build a subscript ``self[...]``."""
        return _node_cls("Subscript")(self, index)

    # Disable Python's legacy __getitem__-based sequence iteration protocol so
    # ``for i in some_term`` raises TypeError immediately instead of looping forever.
    __iter__: Any = None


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
    if not isinstance(prop, _node_cls("Comparison")):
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
    from lanky.ir.pretty import render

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
    from lanky.ir.pretty import render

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
    from lanky.ir.pretty import render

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
    from lanky.ir.nodes import Call, Elementary, Subscript, Var
    from lanky.ir.pretty import free_variables, render

    if not _asked_by_annotation(frame) or not free_variables(term):
        return
    shown = render(term)
    operand = (
        shown if isinstance(term, Var | Subscript | Call | Elementary)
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
    from lanky.ir.scope import BuiltinName
    from lanky.ir.trace import _extremum, max_, min_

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
    """Ensure ``cls.__hash__`` respects :func:`_refuse_hashing` during annotation evaluation."""
    generated = cls.__hash__

    def __hash__(self: Any) -> int:
        if _ANNOTATION_CODE.get():
            _terms_hook("_refuse_hashing", _refuse_hashing)(self, sys._getframe(1))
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

    __slots__ = ()

    def __bool__(self) -> bool:
        """Record a guard while tracing binders; answer a proof's case split; otherwise refuse."""
        from lanky.ir.trace import current_trace

        trace = current_trace()
        if trace is None:
            asker = _PROOF_QUESTIONS.get()
            if asker is not None:
                return asker.ask(self, sys._getframe(1))
            if _CLOSED_TRUTH.get():
                from lanky.ir.eval import evaluate
                from lanky.ir.pretty import free_names

                if not free_names(self):
                    answer = evaluate(self, {})
                    if isinstance(answer, bool):
                        return answer
            from lanky.ir.pretty import render

            raise SymbolicBoolError(
                f"the truth value of the symbolic proposition {render(self)!r} is "
                "undefined; evaluate the @claim at concrete values (claim(...), "
                "claim.test()) or keep it symbolic"
            )
        context = _terms_hook("_asking_context", _asking_context)(
            sys._getframe(1), trace.code, self
        )
        if context != "guard":
            from lanky.ir.pretty import render

            raise SymbolicBoolError(_MISUSE[context].format(prop=render(self)))
        trace.add_guard(self)
        return True


# }}}
