"""Core symbolic IR AST node classes, opaque symbols, and node-type dispatch tables."""

from __future__ import annotations

import dataclasses
import keyword
import numbers
import operator
import sys
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, ClassVar

import pymbolic.primitives as prim
from pymbolic import expr_dataclass

from lanky.ir.errors import Undecided, _intervals
from lanky.ir.ops import (
    _ANNOTATION_CODE,
    PropositionMixin,
    SymbolicMixin,
    _asked_by_annotation,
    _hashed_unless_annotation,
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
    "Extremum",
    "FloorDiv",
    "Forall",
    "HasSum",
    "LeftShift",
    "LogicalAnd",
    "LogicalNot",
    "LogicalOr",
    "MixedPartial",
    "OpaqueCall",
    "OpaqueFunction",
    "Power",
    "Product",
    "Quotient",
    "Remainder",
    "RightShift",
    "Subscript",
    "Sum",
    "Var",
    "dims",
    "init_args",
    "lift",
    "opaque",
]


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


# Preserve canonical ``lanky.terms`` module identity on AST classes for
# OpTrait/TermVisitor dispatch, proof hints, and serialization compatibility.
for _cls in (
    Var, Dim, Add, Product, Quotient, FloorDiv, Remainder, Power,
    BitwiseXor, LeftShift, RightShift, Call, Subscript, Comparison,
    LogicalAnd, LogicalOr, LogicalNot, Forall, Exists, Sum,
    MixedPartial, HasSum, Abs, Extremum, Elementary, OpaqueFunction, OpaqueCall,
):
    _cls.__module__ = "lanky.terms"
del _cls

_register_nodes(
    Abs=Abs,
    Call=Call,
    Comparison=Comparison,
    Elementary=Elementary,
    LogicalAnd=LogicalAnd,
    LogicalNot=LogicalNot,
    LogicalOr=LogicalOr,
    Subscript=Subscript,
    lift=lift,
)
