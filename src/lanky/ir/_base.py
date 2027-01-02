"""Base native TermIR classes (``Term``, ``ExprTerm``, ``PropTerm``, ``OpKind``, ``TermKey``)."""

from __future__ import annotations

import dataclasses
import enum
import operator
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, ClassVar, Self

from lanky.ir.ops import (
    PropositionMixin,
    SymbolicMixin,
)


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

    __slots__ = ("__weakref__", "_cached_hash", "_eval_cache")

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
