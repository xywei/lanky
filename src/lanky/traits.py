"""Declarative algebraic and semantic traits for Lanky IR expression nodes.

This module intentionally has zero dependencies on ``sympy``, ``numpy``,
``pymbolic``, or ``lanky.lean`` so core passes can query operator properties
without pulling in heavy numeric or solver backends.
"""

from __future__ import annotations

from enum import Flag, auto
from typing import Any

__all__ = [
    "OpTrait",
    "has_trait",
    "op_traits",
    "register_op_traits",
]


class OpTrait(Flag):
    """Bitflags describing algebraic and semantic properties of an IR operator."""

    NONE = 0
    PURE = auto()
    COMMUTATIVE = auto()
    ASSOCIATIVE = auto()
    IDEMPOTENT = auto()
    DISTRIBUTIVE = auto()
    LINEAR = auto()
    MONOTONE = auto()
    EXACT_INT = auto()
    BOOLEAN = auto()
    QUANTIFIER = auto()
    COMPARISON = auto()


_ADD_TRAITS = (
    OpTrait.PURE
    | OpTrait.COMMUTATIVE
    | OpTrait.ASSOCIATIVE
    | OpTrait.LINEAR
    | OpTrait.MONOTONE
)
_PRODUCT_TRAITS = (
    OpTrait.PURE
    | OpTrait.COMMUTATIVE
    | OpTrait.ASSOCIATIVE
    | OpTrait.DISTRIBUTIVE
)
_EXACT_INT_OP = OpTrait.PURE | OpTrait.EXACT_INT
_BITWISE_XOR_TRAITS = (
    OpTrait.PURE
    | OpTrait.COMMUTATIVE
    | OpTrait.ASSOCIATIVE
    | OpTrait.EXACT_INT
)
_COMPARISON_TRAITS = OpTrait.PURE | OpTrait.BOOLEAN | OpTrait.COMPARISON
_LOGIC_LATTICE_TRAITS = (
    OpTrait.PURE
    | OpTrait.COMMUTATIVE
    | OpTrait.ASSOCIATIVE
    | OpTrait.IDEMPOTENT
    | OpTrait.DISTRIBUTIVE
    | OpTrait.BOOLEAN
)
_LOGIC_UNARY_TRAITS = OpTrait.PURE | OpTrait.BOOLEAN
_QUANTIFIER_TRAITS = OpTrait.PURE | OpTrait.BOOLEAN | OpTrait.QUANTIFIER
_EXTREMUM_TRAITS = (
    OpTrait.PURE
    | OpTrait.COMMUTATIVE
    | OpTrait.ASSOCIATIVE
    | OpTrait.IDEMPOTENT
    | OpTrait.MONOTONE
)

#: Built-in operator traits keyed by ``(module, class_name)`` so querying traits
#: never forces an eager import of ``lanky.terms`` or ``pymbolic``.
_BUILTIN_TRAITS: dict[tuple[str, str], OpTrait] = {
    # lanky.terms nodes
    ("lanky.terms", "Var"): OpTrait.PURE,
    ("lanky.terms", "Dim"): OpTrait.PURE,
    ("lanky.terms", "BuiltinName"): OpTrait.PURE,
    ("lanky.terms", "Add"): _ADD_TRAITS,
    ("lanky.terms", "Product"): _PRODUCT_TRAITS,
    ("lanky.terms", "Quotient"): OpTrait.PURE,
    ("lanky.terms", "FloorDiv"): _EXACT_INT_OP,
    ("lanky.terms", "Remainder"): _EXACT_INT_OP,
    ("lanky.terms", "Power"): OpTrait.PURE,
    ("lanky.terms", "BitwiseXor"): _BITWISE_XOR_TRAITS,
    ("lanky.terms", "LeftShift"): _EXACT_INT_OP,
    ("lanky.terms", "RightShift"): _EXACT_INT_OP,
    ("lanky.terms", "Call"): OpTrait.PURE,
    ("lanky.terms", "Subscript"): OpTrait.PURE,
    ("lanky.terms", "Comparison"): _COMPARISON_TRAITS,
    ("lanky.terms", "LogicalAnd"): _LOGIC_LATTICE_TRAITS,
    ("lanky.terms", "LogicalOr"): _LOGIC_LATTICE_TRAITS,
    ("lanky.terms", "LogicalNot"): _LOGIC_UNARY_TRAITS,
    ("lanky.terms", "Forall"): _QUANTIFIER_TRAITS,
    ("lanky.terms", "Exists"): _QUANTIFIER_TRAITS,
    ("lanky.terms", "Sum"): OpTrait.PURE | OpTrait.LINEAR | OpTrait.MONOTONE,
    ("lanky.terms", "MixedPartial"): OpTrait.PURE | OpTrait.LINEAR,
    ("lanky.terms", "HasSum"): OpTrait.PURE | OpTrait.BOOLEAN,
    ("lanky.terms", "Abs"): OpTrait.PURE | OpTrait.IDEMPOTENT,
    ("lanky.terms", "Extremum"): _EXTREMUM_TRAITS,
    ("lanky.terms", "Elementary"): OpTrait.PURE,
    ("lanky.terms", "OpaqueCall"): OpTrait.PURE,
    # Plain pymbolic.primitives counterparts
    ("pymbolic.primitives", "Variable"): OpTrait.PURE,
    ("pymbolic.primitives", "Sum"): _ADD_TRAITS,
    ("pymbolic.primitives", "Product"): _PRODUCT_TRAITS,
    ("pymbolic.primitives", "Quotient"): OpTrait.PURE,
    ("pymbolic.primitives", "FloorDiv"): _EXACT_INT_OP,
    ("pymbolic.primitives", "Remainder"): _EXACT_INT_OP,
    ("pymbolic.primitives", "Power"): OpTrait.PURE,
    ("pymbolic.primitives", "BitwiseXor"): _BITWISE_XOR_TRAITS,
    ("pymbolic.primitives", "LeftShift"): _EXACT_INT_OP,
    ("pymbolic.primitives", "RightShift"): _EXACT_INT_OP,
    ("pymbolic.primitives", "Call"): OpTrait.PURE,
    ("pymbolic.primitives", "Subscript"): OpTrait.PURE,
    ("pymbolic.primitives", "Comparison"): _COMPARISON_TRAITS,
    ("pymbolic.primitives", "LogicalAnd"): _LOGIC_LATTICE_TRAITS,
    ("pymbolic.primitives", "LogicalOr"): _LOGIC_LATTICE_TRAITS,
    ("pymbolic.primitives", "LogicalNot"): _LOGIC_UNARY_TRAITS,
}

#: Explicit user/extension registrations taking precedence over built-in defaults.
_REGISTRY: dict[type[Any], OpTrait] = {}

#: Memoized class-level trait lookup table, cleared whenever registrations change.
_CLASS_CACHE: dict[type[Any], OpTrait] = {}

#: Built-in elementary function instance refinements.
_ELEMENTARY_EXTRA: dict[str, OpTrait] = {
    "exp": OpTrait.MONOTONE,
    "log": OpTrait.MONOTONE,
    "sqrt": OpTrait.MONOTONE,
    "real": OpTrait.LINEAR | OpTrait.IDEMPOTENT,
    "imag": OpTrait.LINEAR,
    "conj": OpTrait.LINEAR,
}


def register_op_traits(cls: type[Any], traits: OpTrait) -> OpTrait:
    """Register (or override) the :class:`OpTrait` bitmask for AST node class ``cls``.

    Returns the registered :class:`OpTrait` value.
    """
    if not isinstance(cls, type):
        raise TypeError(f"register_op_traits expects a class, got {cls!r}")
    if not isinstance(traits, OpTrait):
        raise TypeError(f"register_op_traits expects an OpTrait, got {traits!r}")
    _REGISTRY[cls] = traits
    _CLASS_CACHE.clear()
    return traits


def _class_traits(cls: type[Any]) -> OpTrait:
    cached = _CLASS_CACHE.get(cls)
    if cached is not None:
        return cached
    resolved = OpTrait.NONE
    for base in cls.__mro__:
        if base in _REGISTRY:
            resolved = _REGISTRY[base]
            break
        builtin = _BUILTIN_TRAITS.get((base.__module__, base.__name__))
        if builtin is not None:
            resolved = builtin
            break
    _CLASS_CACHE[cls] = resolved
    return resolved


def op_traits(node: Any) -> OpTrait:
    """Return the :class:`OpTrait` flags for an IR node instance or node class.

    For instances of ``Comparison`` with ``==`` or ``!=``, ``OpTrait.COMMUTATIVE``
    is included. For instances of ``Elementary``, function-specific refinements
    (e.g. ``MONOTONE`` for ``exp``/``log``/``sqrt``, ``LINEAR`` for
    ``real``/``imag``/``conj``) are added unless the class was explicitly
    overridden via :func:`register_op_traits`.
    """
    if isinstance(node, type):
        return _class_traits(node)
    cls = type(node)
    traits = _class_traits(cls)
    if cls not in _REGISTRY:
        key = (cls.__module__, cls.__name__)
        if key in (("lanky.terms", "Comparison"), ("pymbolic.primitives", "Comparison")):
            if getattr(node, "operator", None) in ("==", "!="):
                traits |= OpTrait.COMMUTATIVE
        elif key == ("lanky.terms", "Elementary"):
            extra = _ELEMENTARY_EXTRA.get(getattr(node, "function", ""))
            if extra is not None:
                traits |= extra
    return traits


def has_trait(node: Any, trait: OpTrait) -> bool:
    """Return whether ``node`` (instance or class) carries every flag in ``trait``."""
    if not isinstance(trait, OpTrait):
        raise TypeError(f"has_trait expects an OpTrait, got {trait!r}")
    return (op_traits(node) & trait) == trait
