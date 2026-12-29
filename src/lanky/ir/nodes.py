"""Core native zero-pymbolic TermIR AST nodes, OpKind, TermKey, and opaque symbols."""

from __future__ import annotations

import dataclasses
import enum
import keyword
import numbers
import operator
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, ClassVar, Self

from lanky.ir.errors import Undecided, _intervals
from lanky.ir.ops import (
    _ANNOTATION_CODE,
    PropositionMixin,
    SymbolicMixin,
    _asked_by_annotation,
    _register_nodes,
)

__all__ = [
    "Abs",
    "Add",
    "BitwiseXor",
    "Call",
    "Comparison",
    "Dim",
    "ELEMENTARY_FUNCTIONS",
    "Elementary",
    "Exists",
    "ExprTerm",
    "Extremum",
    "FloorDiv",
    "Forall",
    "HasSum",
    "LeftShift",
    "LogicalAnd",
    "LogicalNot",
    "LogicalOr",
    "MixedPartial",
    "OpKind",
    "OpaqueCall",
    "OpaqueFunction",
    "Power",
    "Product",
    "PropTerm",
    "Quotient",
    "Remainder",
    "RightShift",
    "Subscript",
    "Sum",
    "Term",
    "TermKey",
    "Var",
    "dims",
    "init_args",
    "lift",
    "opaque",
]


# {{{ base TermIR hierarchy, OpKind, and TermKey


class OpKind(enum.StrEnum):
    """Canonical operator tags for native :class:`Term` nodes."""

    VAR = "var"
    ADD = "add"
    PRODUCT = "product"
    QUOTIENT = "quotient"
    FLOOR_DIV = "floor_div"
    REMAINDER = "remainder"
    POWER = "power"
    BITWISE_XOR = "bitwise_xor"
    LEFT_SHIFT = "left_shift"
    RIGHT_SHIFT = "right_shift"
    CALL = "call"
    SUBSCRIPT = "subscript"
    COMPARISON = "comparison"
    LOGICAL_AND = "logical_and"
    LOGICAL_OR = "logical_or"
    LOGICAL_NOT = "logical_not"
    FORALL = "forall"
    EXISTS = "exists"
    SUM = "sum"
    MIXED_PARTIAL = "mixed_partial"
    HAS_SUM = "has_sum"
    ABS = "abs"
    EXTREMUM = "extremum"
    ELEMENTARY = "elementary"
    OPAQUE_CALL = "opaque_call"
    CUSTOM = "custom"


class _ChildTuple(tuple[Any, ...]):
    """A ``tuple`` of child terms that is also callable as ``node.children()``."""

    __slots__ = ()

    def __call__(self) -> tuple[Any, ...]:
        return tuple(self)

    def __reduce__(self) -> tuple[type, tuple[tuple[Any, ...]]]:
        return (tuple, (tuple(self),))


def _check_arity(node: Any, new_children: Sequence[Any], expected: int) -> None:
    if len(new_children) != expected:
        raise ValueError(
            f"{type(node).__name__} expects {expected} child(ren), got {len(new_children)}"
        )


def _structural_value_hash(value: Any) -> int:
    """Compute a memoized structural hash for ``value`` in O(1) per shared DAG node."""
    if isinstance(value, Term):
        return value._structural_hash()
    cls = type(value)
    if cls is tuple or cls is _ChildTuple:
        return hash(tuple(_structural_value_hash(item) for item in value))
    if cls is list:
        return hash(("__list__", tuple(_structural_value_hash(item) for item in value)))
    return hash(value)


def _structural_value_key(value: Any) -> Any:
    """Convert ``value`` into a deterministic, hashable, ``==``-safe structural key."""
    if isinstance(value, Term):
        return value.structural_key()
    cls = type(value)
    if cls is int or cls is str or value is None or cls is bool:
        return value
    if cls is float or cls is complex or cls is Fraction:
        return value
    if isinstance(value, tuple):
        return tuple(_structural_value_key(item) for item in value)
    if isinstance(value, list):
        return ("__list__", tuple(_structural_value_key(item) for item in value))
    return value


class Term:
    """Abstract immutable base class for lossless native Lanky TermIR AST nodes.

    When to use / Gotchas:
        Build expressions from :class:`Var`, arithmetic operators, and
        :class:`Quotient`/:class:`Elementary` — never folded silently (``x - x``
        and ``0 * (1 / x)`` stay intact). ``==`` builds a :class:`Comparison`,
        not a ``bool``; use :meth:`same` or :class:`TermKey` for structural
        equality and hashing. Plugin nodes subclass :class:`ExprTerm` or
        :class:`PropTerm` with ``@dataclass(frozen=True, eq=False)``.

    Example:
        >>> from lanky.ir import Var
        >>> x = Var("x")
        >>> (x - x).same(0)
        False

    Trust / Evidence:
        Untrusted syntax tree (outside the Lean TCB); proof strength is carried
        by :class:`~lanky.proof_ir.Certificate` (``lean-proved``,
        ``egraph-proved``, ``interval-proved``, or ``numerically-tested``).
    """

    __slots__ = ("__weakref__", "_cached_hash")

    op: ClassVar[OpKind] = OpKind.CUSTOM

    def children(self) -> tuple[Any, ...]:
        """Return direct child sub-terms in canonical order."""
        return ()

    def with_children(self, new_children: Sequence[Any]) -> Self:
        """Rebuild this node with ``new_children``, preserving identity when unchanged."""
        _check_arity(self, new_children, 0)
        return self

    def structural_key(self) -> tuple[Any, ...]:
        """Return a deterministic, hashable, ``==``-safe structural key for this node."""
        tag: Any = self.op if self.op is not OpKind.CUSTOM else (OpKind.CUSTOM, type(self))
        return (tag, *(_structural_value_key(arg) for arg in init_args(self)))

    def _structural_hash(self) -> int:
        cached = getattr(self, "_cached_hash", None)
        if cached is not None:
            return cached
        if type(self).structural_key is not Term.structural_key:
            computed = hash(self.structural_key())
        else:
            tag: Any = self.op if self.op is not OpKind.CUSTOM else (OpKind.CUSTOM, type(self))
            computed = hash((tag, *(_structural_value_hash(arg) for arg in init_args(self))))
        object.__setattr__(self, "_cached_hash", computed)
        return computed

    def __hash__(self) -> int:
        return self._structural_hash()

    def same(self, other: Any) -> bool:
        """Return ``True`` iff ``self`` and ``other`` are structurally equal syntax trees."""
        from lanky.ir.pretty import structurally_equal

        return structurally_equal(self, other)

    def render_term(self, outer: int = 0) -> str:
        """Render this term as readable Python-like source (override in plugin subclasses)."""
        from lanky.ir.pretty import render

        rendered_children = ", ".join(render(child) for child in self.children())
        return f"{type(self).__name__}({rendered_children})"

    def __str__(self) -> str:
        from lanky.ir.pretty import render

        return render(self)

    def __repr__(self) -> str:
        args = ", ".join(repr(arg) for arg in init_args(self))
        return f"{type(self).__name__}({args})"

    def __reduce__(self) -> tuple[type[Self], tuple[Any, ...]]:
        args = tuple(tuple(a) if type(a) is _ChildTuple else a for a in init_args(self))
        return (type(self), args)


class ExprTerm(SymbolicMixin, Term):
    """Base class for value-producing symbolic IR expressions."""

    __slots__ = ()


class PropTerm(PropositionMixin, Term):
    """Base class for boolean/proposition symbolic IR terms."""

    __slots__ = ()


_UNSET_KEY = object()
_STRUCTURALLY_EQUAL: Callable[[Any, Any], bool] | None = None


def _get_structurally_equal() -> Callable[[Any, Any], bool]:
    global _STRUCTURALLY_EQUAL
    fn = _STRUCTURALLY_EQUAL
    if fn is None:
        from lanky.ir.pretty import structurally_equal

        _STRUCTURALLY_EQUAL = fn = structurally_equal
    return fn


class TermKey:
    """Lightweight hashable wrapper for using :class:`Term` values as dict/set keys.

    Equality (``==``) compares syntax trees structurally and always returns a
    ``bool`` — it never builds a :class:`Comparison` or raises
    :class:`~lanky.ir.errors.SymbolicBoolError`.
    """

    __slots__ = ("term", "_key", "_hash")

    def __init__(self, term: Any) -> None:
        self.term = term
        self._key: Any = _UNSET_KEY
        self._hash: int | None = None

    def _structural_key(self) -> Any:
        key = self._key
        if key is _UNSET_KEY:
            key = _structural_value_key(self.term)
            self._key = key
        return key

    def __hash__(self) -> int:
        cached = self._hash
        if cached is None:
            if isinstance(self.term, Term):
                cached = self.term._structural_hash()
            else:
                cached = hash(self._structural_key())
            self._hash = cached
        return cached

    def __eq__(self, other: object) -> bool:
        if type(other) is not TermKey and not isinstance(other, TermKey):
            return NotImplemented
        a, b = self.term, other.term
        if a is b and type(a) is not float and type(a) is not complex:
            return True
        if self._hash is not None and other._hash is not None and self._hash != other._hash:
            return False
        if isinstance(a, Term) and isinstance(b, Term):
            if a._structural_hash() != b._structural_hash():
                return False
        fn = _STRUCTURALLY_EQUAL
        if fn is None:
            fn = _get_structurally_equal()
        return fn(a, b)

    def __repr__(self) -> str:
        return f"TermKey({self.term!r})"


# }}}


# {{{ node types


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Var(ExprTerm):
    """A symbolic variable that builds propositions on comparison."""

    op: ClassVar[OpKind] = OpKind.VAR
    name: str


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Dim(Var):
    """A symbolic dimension token for naming extents in annotations."""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"Dim name must be a string, got {type(self.name).__name__}")
        if not self.name or not self.name.isidentifier() or keyword.iskeyword(self.name):
            raise ValueError(
                f"Dim name must be a valid non-empty Python identifier, got {self.name!r}"
            )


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


class _NaryChildrenMixin:
    """Shared ``__post_init__`` and ``with_children`` for n-ary nodes with a ``children`` tuple."""

    __slots__ = ()
    children: tuple[Any, ...]

    def __post_init__(self) -> None:
        if type(self.children) is not _ChildTuple:
            object.__setattr__(self, "children", _ChildTuple(self.children))

    def with_children(self, new_children: Sequence[Any]) -> Self:
        old = self.children
        if len(old) == len(new_children) and all(
            a is b for a, b in zip(old, new_children, strict=True)
        ):
            return self
        return type(self)(tuple(new_children))  # type: ignore[call-arg]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Add(_NaryChildrenMixin, ExprTerm):
    """Addition. Named ``Add`` because :class:`Sum` here is the reduction."""

    op: ClassVar[OpKind] = OpKind.ADD
    children: tuple[Any, ...]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Product(_NaryChildrenMixin, ExprTerm):
    """Multiplication."""

    op: ClassVar[OpKind] = OpKind.PRODUCT
    children: tuple[Any, ...]


class _BinaryNumDenMixin:
    """Shared ``children``/``with_children`` for ``(numerator, denominator)`` binary nodes."""

    __slots__ = ()
    numerator: Any
    denominator: Any

    def children(self) -> tuple[Any, ...]:
        return (self.numerator, self.denominator)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 2)
        c0, c1 = new_children[0], new_children[1]
        if c0 is self.numerator and c1 is self.denominator:
            return self
        return type(self)(c0, c1)  # type: ignore[call-arg]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Quotient(_BinaryNumDenMixin, ExprTerm):
    """True division."""

    op: ClassVar[OpKind] = OpKind.QUOTIENT
    numerator: Any
    denominator: Any


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class FloorDiv(_BinaryNumDenMixin, ExprTerm):
    """Floor division."""

    op: ClassVar[OpKind] = OpKind.FLOOR_DIV
    numerator: Any
    denominator: Any


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Remainder(_BinaryNumDenMixin, ExprTerm):
    """Remainder."""

    op: ClassVar[OpKind] = OpKind.REMAINDER
    numerator: Any
    denominator: Any


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Power(ExprTerm):
    """Exponentiation."""

    op: ClassVar[OpKind] = OpKind.POWER
    base: Any
    exponent: Any

    def children(self) -> tuple[Any, ...]:
        return (self.base, self.exponent)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 2)
        c0, c1 = new_children[0], new_children[1]
        if c0 is self.base and c1 is self.exponent:
            return self
        return type(self)(c0, c1)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class BitwiseXor(_NaryChildrenMixin, ExprTerm):
    """Exclusive or, of integers bit by bit, as in ``k ^ 1``."""

    op: ClassVar[OpKind] = OpKind.BITWISE_XOR
    children: tuple[Any, ...]


class _BinaryShiftMixin:
    """Shared ``children``/``with_children`` for ``(shiftee, shift)`` binary nodes."""

    __slots__ = ()
    shiftee: Any
    shift: Any

    def children(self) -> tuple[Any, ...]:
        return (self.shiftee, self.shift)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 2)
        c0, c1 = new_children[0], new_children[1]
        if c0 is self.shiftee and c1 is self.shift:
            return self
        return type(self)(c0, c1)  # type: ignore[call-arg]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class LeftShift(_BinaryShiftMixin, ExprTerm):
    """Left shift of an integer, as in ``k << 2``."""

    op: ClassVar[OpKind] = OpKind.LEFT_SHIFT
    shiftee: Any
    shift: Any


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class RightShift(_BinaryShiftMixin, ExprTerm):
    """Right shift of an integer, as in ``k >> 1``."""

    op: ClassVar[OpKind] = OpKind.RIGHT_SHIFT
    shiftee: Any
    shift: Any


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Call(ExprTerm):
    """Application of a family to arguments, as in ``off(r)``."""

    op: ClassVar[OpKind] = OpKind.CALL
    function: Any
    parameters: tuple[Any, ...]

    def children(self) -> tuple[Any, ...]:
        return (self.function, *self.parameters)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        if not new_children:
            raise ValueError(f"{type(self).__name__} expects at least 1 child (function), got 0")
        fn = new_children[0]
        params = tuple(new_children[1:])
        if (
            fn is self.function
            and len(params) == len(self.parameters)
            and all(a is b for a, b in zip(self.parameters, params, strict=True))
        ):
            return self
        return type(self)(fn, params)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Subscript(ExprTerm):
    """Subscript of an array-like term, as in ``x[i]``."""

    op: ClassVar[OpKind] = OpKind.SUBSCRIPT
    aggregate: Any
    index: Any

    @property
    def index_tuple(self) -> tuple[Any, ...]:
        """Return ``index`` normalized as a tuple."""
        return self.index if isinstance(self.index, tuple) else (self.index,)

    def children(self) -> tuple[Any, ...]:
        if isinstance(self.index, tuple):
            return (self.aggregate, *self.index)
        return (self.aggregate, self.index)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        if isinstance(self.index, tuple):
            if len(new_children) < 1:
                raise ValueError(
                    f"{type(self).__name__} expects at least 1 child (aggregate), got 0"
                )
            agg = new_children[0]
            idx = tuple(new_children[1:])
            if (
                agg is self.aggregate
                and len(idx) == len(self.index)
                and all(a is b for a, b in zip(self.index, idx, strict=True))
            ):
                return self
            return type(self)(agg, idx)
        _check_arity(self, new_children, 2)
        agg, idx_single = new_children[0], new_children[1]
        if agg is self.aggregate and idx_single is self.index:
            return self
        return type(self)(agg, idx_single)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Comparison(PropTerm):
    """A comparison proposition, as in ``off(0) == 0``."""

    op: ClassVar[OpKind] = OpKind.COMPARISON
    left: Any
    operator: str
    right: Any

    def children(self) -> tuple[Any, ...]:
        return (self.left, self.right)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 2)
        left, right = new_children[0], new_children[1]
        if left is self.left and right is self.right:
            return self
        return type(self)(left, self.operator, right)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class LogicalAnd(_NaryChildrenMixin, PropTerm):
    """Conjunction."""

    op: ClassVar[OpKind] = OpKind.LOGICAL_AND
    children: tuple[Any, ...]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class LogicalOr(_NaryChildrenMixin, PropTerm):
    """Disjunction."""

    op: ClassVar[OpKind] = OpKind.LOGICAL_OR
    children: tuple[Any, ...]


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class LogicalNot(PropTerm):
    """Negation."""

    op: ClassVar[OpKind] = OpKind.LOGICAL_NOT
    child: Any

    def children(self) -> tuple[Any, ...]:
        return (self.child,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 1)
        child = new_children[0]
        return self if child is self.child else type(self)(child)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Forall(PropTerm):
    """Universal quantification over index-type binders."""

    op: ClassVar[OpKind] = OpKind.FORALL
    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None

    def children(self) -> tuple[Any, ...]:
        return (self.body,) if self.guard is None else (self.body, self.guard)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        expected = 1 if self.guard is None else 2
        _check_arity(self, new_children, expected)
        body = new_children[0]
        guard = None if expected == 1 else new_children[1]
        if body is self.body and guard is self.guard:
            return self
        return type(self)(self.binders, body, guard)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Exists(PropTerm):
    """Existential quantification, with the same shape as :class:`Forall`."""

    op: ClassVar[OpKind] = OpKind.EXISTS
    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None

    def children(self) -> tuple[Any, ...]:
        return (self.body,) if self.guard is None else (self.body, self.guard)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        expected = 1 if self.guard is None else 2
        _check_arity(self, new_children, expected)
        body = new_children[0]
        guard = None if expected == 1 else new_children[1]
        if body is self.body and guard is self.guard:
            return self
        return type(self)(self.binders, body, guard)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Sum(ExprTerm):
    """A reduction over binders: the value of ``lanky.sum(body for i in dom)``."""

    op: ClassVar[OpKind] = OpKind.SUM
    binders: tuple[tuple[Var, Any], ...]
    body: Any
    guard: Any = None

    def children(self) -> tuple[Any, ...]:
        return (self.body,) if self.guard is None else (self.body, self.guard)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        expected = 1 if self.guard is None else 2
        _check_arity(self, new_children, expected)
        body = new_children[0]
        guard = None if expected == 1 else new_children[1]
        if body is self.body and guard is self.guard:
            return self
        return type(self)(self.binders, body, guard)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class MixedPartial(ExprTerm):
    """A real mixed partial of a scalar field on the complex plane, along 1 and i."""

    op: ClassVar[OpKind] = OpKind.MIXED_PARTIAL
    variable: Var
    body: Any
    point: Any
    x_order: Any
    y_order: Any

    def children(self) -> tuple[Any, ...]:
        return (self.body, self.point, self.x_order, self.y_order)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 4)
        body, point, x_order, y_order = new_children
        if (
            body is self.body
            and point is self.point
            and x_order is self.x_order
            and y_order is self.y_order
        ):
            return self
        return type(self)(self.variable, body, point, x_order, y_order)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class HasSum(PropTerm):
    """Convergence of a numeric series indexed by the naturals to its specified limit."""

    op: ClassVar[OpKind] = OpKind.HAS_SUM
    series: Sum
    limit: Any

    def children(self) -> tuple[Any, ...]:
        return (self.series, self.limit)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 2)
        c0, c1 = new_children[0], new_children[1]
        if c0 is self.series and c1 is self.limit:
            return self
        return type(self)(c0, c1)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Abs(ExprTerm):
    """Absolute value."""

    op: ClassVar[OpKind] = OpKind.ABS
    operand: Any

    def children(self) -> tuple[Any, ...]:
        return (self.operand,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 1)
        operand = new_children[0]
        return self if operand is self.operand else type(self)(operand)


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Extremum(ExprTerm):
    """The larger or the smaller of its arguments: ``max(a, b)`` or ``min(a, b)``."""

    op: ClassVar[OpKind] = OpKind.EXTREMUM
    function: str
    arguments: tuple[Any, ...]

    def children(self) -> tuple[Any, ...]:
        return tuple(self.arguments)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        old = self.arguments
        if len(old) == len(new_children) and all(
            a is b for a, b in zip(old, new_children, strict=True)
        ):
            return self
        return type(self)(self.function, tuple(new_children))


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


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class Elementary(ExprTerm):
    """A function of one argument: ``exp(x)``, ``log(x)``, ``sqrt(x)``, ``real(z)``, ``conj(z)``."""

    op: ClassVar[OpKind] = OpKind.ELEMENTARY
    function: str
    argument: Any

    def children(self) -> tuple[Any, ...]:
        return (self.argument,)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        _check_arity(self, new_children, 1)
        arg = new_children[0]
        return self if arg is self.argument else type(self)(self.function, arg)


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
        if any(isinstance(arg, Term) for arg in arguments) or (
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


@dataclasses.dataclass(frozen=True, eq=False, repr=False, slots=True)
class OpaqueCall(ExprTerm):
    """An application of one declared symbol; distinct declarations can share a spelling."""

    op: ClassVar[OpKind] = OpKind.OPAQUE_CALL
    symbol: OpaqueFunction
    arguments: tuple[Any, ...]

    def children(self) -> tuple[Any, ...]:
        return tuple(self.arguments)

    def with_children(self, new_children: Sequence[Any]) -> Self:
        old = self.arguments
        if len(old) == len(new_children) and all(
            a is b for a, b in zip(old, new_children, strict=True)
        ):
            return self
        return type(self)(self.symbol, tuple(new_children))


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


#: Retained as an empty mapping after retiring external node counterparts.
_COUNTERPART: dict[type, type] = {}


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
    """Return constructor arguments of a :class:`Term` node in field order."""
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
        elif hasattr(cls, "__getinitargs__"):
            getter = _getinitargs_fallback
        else:
            getter = _empty_args
        _INIT_GETTERS[cls] = getter
    return getter(expr)


def lift(expr: Any) -> Any:
    """Identity helper on native :class:`Term` nodes."""
    return expr


# }}}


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
    Add: Add,
    Product: Product,
    Comparison: Comparison,
    Subscript: Subscript,
    Call: Call,
    FloorDiv: FloorDiv,
    Remainder: Remainder,
    Quotient: Quotient,
    Power: Power,
    LogicalAnd: LogicalAnd,
    LogicalOr: LogicalOr,
    LogicalNot: LogicalNot,
    LeftShift: LeftShift,
    RightShift: RightShift,
    BitwiseXor: BitwiseXor,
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
    """Canonical native lanky node class for ``expr``, caching plugin subclasses."""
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


# Preserve canonical ``lanky.terms`` module identity on AST classes for
# OpTrait/TermVisitor dispatch, proof hints, and serialization compatibility.
for _cls in (
    Term, ExprTerm, PropTerm, Var, Dim, Add, Product, Quotient, FloorDiv,
    Remainder, Power, BitwiseXor, LeftShift, RightShift, Call, Subscript,
    Comparison, LogicalAnd, LogicalOr, LogicalNot, Forall, Exists, Sum,
    MixedPartial, HasSum, Abs, Extremum, Elementary, OpaqueFunction, OpaqueCall,
):
    _cls.__module__ = "lanky.terms"
del _cls

_register_nodes(
    Abs=Abs,
    Add=Add,
    BitwiseXor=BitwiseXor,
    Call=Call,
    Comparison=Comparison,
    Elementary=Elementary,
    FloorDiv=FloorDiv,
    LeftShift=LeftShift,
    LogicalAnd=LogicalAnd,
    LogicalNot=LogicalNot,
    LogicalOr=LogicalOr,
    Power=Power,
    Product=Product,
    Quotient=Quotient,
    Remainder=Remainder,
    RightShift=RightShift,
    Subscript=Subscript,
    Term=Term,
    Var=Var,
    lift=lift,
)
