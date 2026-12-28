"""Strictly-lazy bidirectional bridge between ``lanky.ir`` and ``pymbolic.primitives``.

Allows users across the ``inducer`` ecosystem (``pymbolic``, ``loopy``, ``sumpy``,
``pytential``, ``meshmode``) to translate cleanly between ``pymbolic`` expression
trees and ``lanky``'s native zero-``pymbolic`` :class:`~lanky.ir.Term` IR without
adding ``pymbolic`` to ``lanky``'s core dependencies.

``pymbolic`` is never imported at module import time; it is imported lazily only
when :func:`to_pymbolic`, :func:`from_pymbolic`, :func:`pymbolic_module`, or
:func:`optional_pymbolic` is invoked.
"""

from __future__ import annotations

import numbers
import sys
from collections.abc import Callable
from fractions import Fraction
from importlib.util import find_spec
from typing import Any

from lanky.ir.errors import as_term
from lanky.ir.nodes import (
    ELEMENTARY_FUNCTIONS,
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    HasSum,
    LeftShift,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Var,
)

__all__ = [
    "Untranslatable",
    "from_pymbolic",
    "is_available",
    "optional_pymbolic",
    "pymbolic_module",
    "to_pymbolic",
]

_ELEMENTARY_SET: frozenset[str] = frozenset(ELEMENTARY_FUNCTIONS)
_FORMAL_ONLY_TYPES = (Forall, Exists, HasSum, MixedPartial, Sum)
_INSTALL_HINT = (
    'pymbolic is not installed; lanky.interop.pymbolic needs it '
    '(pip install "lanky[pymbolic]")'
)


class Untranslatable(ValueError):
    """Raised when a lanky term or pymbolic expression has no direct counterpart."""


def is_available() -> bool:
    """Return whether optional ``pymbolic`` is importable, without importing it."""
    if "pymbolic" in sys.modules:
        return sys.modules["pymbolic"] is not None
    try:
        spec = find_spec("pymbolic")
    except (ImportError, ValueError):  # pragma: no cover
        return False
    return spec is not None and spec.origin is not None


def pymbolic_module() -> Any:
    """Import and return ``pymbolic``, raising a helpful ``ImportError`` if absent."""
    try:
        import pymbolic
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return pymbolic


def optional_pymbolic() -> Any | None:
    """Return the ``pymbolic`` module when installed, or ``None`` without raising."""
    if not is_available():
        return None
    try:
        return pymbolic_module()
    except ImportError:
        return None


def _primitives() -> Any:
    """Lazily import ``pymbolic.primitives`` with a clear install hint on failure."""
    try:
        import pymbolic.primitives as prim
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc
    return prim


def _is_numpy_bool(value: Any) -> bool:
    """Detect ``numpy.bool_`` without importing ``numpy``."""
    cls = type(value)
    return cls.__module__ == "numpy" and cls.__name__ in ("bool", "bool_")


def _library_definition(name: str) -> Any | None:
    """Look up a built-in :mod:`lanky.functions` definition by name, lazily."""
    from lanky.definitions import named

    return named(name)


def to_pymbolic(
    term: Any,
    *,
    on_unknown: Callable[[Any], Any] | None = None,
) -> Any:
    """Translate a native :mod:`lanky.ir` term (or numeric scalar) to ``pymbolic.primitives``.

    ``Abs``, ``Elementary``, ``Extremum``, and ``OpaqueCall`` nodes are mapped to
    ``pymbolic.primitives.Call(Variable(name), args)`` so ``pymbolic``'s
    ``StringifyMapper`` and downstream compilers (``loopy``/``sumpy``) handle
    them without errors. Exact :class:`fractions.Fraction` values with
    denominator 1 become ``int``, and non-integer rationals become exact
    ``pymbolic.primitives.Quotient(numerator, denominator)`` nodes.

    Formal-only nodes (:class:`~lanky.ir.Forall`, :class:`~lanky.ir.Exists`,
    :class:`~lanky.ir.HasSum`, :class:`~lanky.ir.MixedPartial`,
    :class:`~lanky.ir.Sum`) and custom plugin nodes raise :class:`Untranslatable`
    unless ``on_unknown`` is supplied.
    """
    prim = _primitives()
    return _to_pymbolic_node(term, prim, on_unknown)


def _to_pymbolic_node(
    term: Any,
    prim: Any,
    on_unknown: Callable[[Any], Any] | None,
) -> Any:
    term = as_term(term)

    # Core scalars (check bool before numbers.Integral since bool subclasses int)
    if isinstance(term, bool) or _is_numpy_bool(term):
        return bool(term)
    if type(term) is int:
        return term
    if isinstance(term, numbers.Integral):
        return int(term)
    if isinstance(term, Fraction) or isinstance(term, numbers.Rational):
        num = int(term.numerator)
        den = int(term.denominator)
        return num if den == 1 else prim.Quotient(num, den)
    if type(term) is float:
        return term
    if isinstance(term, numbers.Real):
        return float(term)
    if type(term) is complex:
        return term
    if isinstance(term, numbers.Complex):
        return complex(term)

    # Variables (includes Dim and BuiltinName subclasses)
    if isinstance(term, Var):
        return prim.Variable(term.name)

    # N-ary arithmetic and bitwise ops
    if isinstance(term, Add):
        return prim.Sum(tuple(_to_pymbolic_node(c, prim, on_unknown) for c in term.children))
    if isinstance(term, Product):
        return prim.Product(tuple(_to_pymbolic_node(c, prim, on_unknown) for c in term.children))
    if isinstance(term, BitwiseXor):
        return prim.BitwiseXor(
            tuple(_to_pymbolic_node(c, prim, on_unknown) for c in term.children)
        )

    # Binary arithmetic and shift ops
    if isinstance(term, Quotient):
        return prim.Quotient(
            _to_pymbolic_node(term.numerator, prim, on_unknown),
            _to_pymbolic_node(term.denominator, prim, on_unknown),
        )
    if isinstance(term, FloorDiv):
        return prim.FloorDiv(
            _to_pymbolic_node(term.numerator, prim, on_unknown),
            _to_pymbolic_node(term.denominator, prim, on_unknown),
        )
    if isinstance(term, Remainder):
        return prim.Remainder(
            _to_pymbolic_node(term.numerator, prim, on_unknown),
            _to_pymbolic_node(term.denominator, prim, on_unknown),
        )
    if isinstance(term, Power):
        return prim.Power(
            _to_pymbolic_node(term.base, prim, on_unknown),
            _to_pymbolic_node(term.exponent, prim, on_unknown),
        )
    if isinstance(term, LeftShift):
        return prim.LeftShift(
            _to_pymbolic_node(term.shiftee, prim, on_unknown),
            _to_pymbolic_node(term.shift, prim, on_unknown),
        )
    if isinstance(term, RightShift):
        return prim.RightShift(
            _to_pymbolic_node(term.shiftee, prim, on_unknown),
            _to_pymbolic_node(term.shift, prim, on_unknown),
        )

    # Calls and subscripts
    if isinstance(term, Call):
        return prim.Call(
            _to_pymbolic_node(term.function, prim, on_unknown),
            tuple(_to_pymbolic_node(p, prim, on_unknown) for p in term.parameters),
        )
    if isinstance(term, Subscript):
        agg = _to_pymbolic_node(term.aggregate, prim, on_unknown)
        if isinstance(term.index, tuple):
            idx: Any = tuple(_to_pymbolic_node(i, prim, on_unknown) for i in term.index)
        else:
            idx = _to_pymbolic_node(term.index, prim, on_unknown)
        return prim.Subscript(agg, idx)

    # Comparisons and boolean connectives
    if isinstance(term, Comparison):
        return prim.Comparison(
            _to_pymbolic_node(term.left, prim, on_unknown),
            term.operator,
            _to_pymbolic_node(term.right, prim, on_unknown),
        )
    if isinstance(term, LogicalAnd):
        return prim.LogicalAnd(
            tuple(_to_pymbolic_node(c, prim, on_unknown) for c in term.children)
        )
    if isinstance(term, LogicalOr):
        return prim.LogicalOr(
            tuple(_to_pymbolic_node(c, prim, on_unknown) for c in term.children)
        )
    if isinstance(term, LogicalNot):
        return prim.LogicalNot(_to_pymbolic_node(term.child, prim, on_unknown))

    # Standard mathematical calls lowered to prim.Call(Variable(name), args)
    if isinstance(term, Abs):
        return prim.Call(
            prim.Variable("abs"),
            (_to_pymbolic_node(term.operand, prim, on_unknown),),
        )
    if isinstance(term, Elementary):
        return prim.Call(
            prim.Variable(term.function),
            (_to_pymbolic_node(term.argument, prim, on_unknown),),
        )
    if isinstance(term, Extremum):
        return prim.Call(
            prim.Variable(term.function),
            tuple(_to_pymbolic_node(a, prim, on_unknown) for a in term.arguments),
        )
    if isinstance(term, OpaqueCall):
        return prim.Call(
            prim.Variable(term.symbol.name),
            tuple(_to_pymbolic_node(a, prim, on_unknown) for a in term.arguments),
        )

    if on_unknown is not None:
        return on_unknown(term)
    if isinstance(term, _FORMAL_ONLY_TYPES):
        raise Untranslatable(
            f"cannot translate formal-only lanky node {type(term).__name__} to pymbolic; "
            "pass on_unknown= to handle it"
        )
    raise Untranslatable(
        f"cannot translate {type(term).__name__} ({term!r}) to pymbolic; "
        "pass on_unknown= to handle it"
    )


def from_pymbolic(
    expr: Any,
    *,
    on_unknown: Callable[[Any], Any] | None = None,
    recognize_builtins: bool = True,
) -> Any:
    """Translate a ``pymbolic.primitives`` expression (or scalar) to native :mod:`lanky.ir`.

    When ``recognize_builtins`` is ``True`` (the default), calls to ``abs``,
    ``min``/``max``, elementary functions (``exp``, ``log``, ``sqrt``, ``real``,
    ``imag``, ``conj``), and built-in :mod:`lanky.functions` definitions
    (``sin``, ``cos``, ``tan``, ``pi``) with matching arity are lifted to their
    native ``lanky.ir`` nodes (:class:`~lanky.ir.Abs`,
    :class:`~lanky.ir.Extremum`, :class:`~lanky.ir.Elementary`,
    :class:`~lanky.ir.OpaqueCall`). Exact integers and :class:`fractions.Fraction`
    scalars are preserved without precision loss.

    Unsupported ``pymbolic`` nodes (such as ``If``, ``Lookup``, ``CallWithKwargs``,
    or custom expression classes) raise :class:`Untranslatable` unless
    ``on_unknown`` is supplied.
    """
    prim = _primitives()
    return _from_pymbolic_node(expr, prim, on_unknown, recognize_builtins)


def _from_pymbolic_node(
    expr: Any,
    prim: Any,
    on_unknown: Callable[[Any], Any] | None,
    recognize_builtins: bool,
) -> Any:
    def rec(node: Any) -> Any:
        return _from_pymbolic_node(node, prim, on_unknown, recognize_builtins)

    # Scalars (preserve exact int and Fraction; check bool before Integral)
    if isinstance(expr, bool) or _is_numpy_bool(expr):
        return bool(expr)
    if type(expr) is int:
        return expr
    if isinstance(expr, numbers.Integral):
        return int(expr)
    if isinstance(expr, Fraction):
        return expr
    if isinstance(expr, numbers.Rational):
        return Fraction(int(expr.numerator), int(expr.denominator))
    if type(expr) is float:
        return expr
    if isinstance(expr, numbers.Real):
        return float(expr)
    if type(expr) is complex:
        return expr
    if isinstance(expr, numbers.Complex):
        return complex(expr)

    # NaN primitive
    if isinstance(expr, prim.NaN):
        return float("nan")

    # Variables
    if isinstance(expr, prim.Variable):
        return Var(expr.name)

    # N-ary arithmetic and bitwise ops
    if isinstance(expr, prim.Sum):
        return Add(tuple(rec(c) for c in expr.children))
    if isinstance(expr, prim.Product):
        return Product(tuple(rec(c) for c in expr.children))
    if isinstance(expr, prim.BitwiseXor):
        return BitwiseXor(tuple(rec(c) for c in expr.children))

    # Binary arithmetic and shift ops
    if isinstance(expr, prim.Quotient):
        return Quotient(rec(expr.numerator), rec(expr.denominator))
    if isinstance(expr, prim.FloorDiv):
        return FloorDiv(rec(expr.numerator), rec(expr.denominator))
    if isinstance(expr, prim.Remainder):
        return Remainder(rec(expr.numerator), rec(expr.denominator))
    if isinstance(expr, prim.Power):
        return Power(rec(expr.base), rec(expr.exponent))
    if isinstance(expr, prim.LeftShift):
        return LeftShift(rec(expr.shiftee), rec(expr.shift))
    if isinstance(expr, prim.RightShift):
        return RightShift(rec(expr.shiftee), rec(expr.shift))

    # Min / Max primitives
    if isinstance(expr, prim.Min):
        return Extremum("min", tuple(rec(c) for c in expr.children))
    if isinstance(expr, prim.Max):
        return Extremum("max", tuple(rec(c) for c in expr.children))

    # Subscripts
    if isinstance(expr, prim.Subscript):
        agg = rec(expr.aggregate)
        idx: Any = (
            tuple(rec(i) for i in expr.index)
            if isinstance(expr.index, tuple)
            else rec(expr.index)
        )
        return Subscript(agg, idx)

    # Comparisons and boolean connectives
    if isinstance(expr, prim.Comparison):
        return Comparison(rec(expr.left), expr.operator, rec(expr.right))
    if isinstance(expr, prim.LogicalAnd):
        return LogicalAnd(tuple(rec(c) for c in expr.children))
    if isinstance(expr, prim.LogicalOr):
        return LogicalOr(tuple(rec(c) for c in expr.children))
    if isinstance(expr, prim.LogicalNot):
        return LogicalNot(rec(expr.child))

    # Calls (exact prim.Call; exclude CallWithKwargs subclass so kwargs are not silently dropped)
    if type(expr) is prim.Call or (
        isinstance(expr, prim.Call) and not isinstance(expr, prim.CallWithKwargs)
    ):
        args = tuple(rec(p) for p in expr.parameters)
        if recognize_builtins and isinstance(expr.function, prim.Variable):
            fn_name = expr.function.name
            if fn_name == "abs" and len(args) == 1:
                return Abs(args[0])
            if fn_name in _ELEMENTARY_SET and len(args) == 1:
                return Elementary(fn_name, args[0])
            if fn_name in ("min", "max") and len(args) >= 2:
                return Extremum(fn_name, args)
            defn = _library_definition(fn_name)
            if defn is not None and len(args) == len(defn.parameters):
                return OpaqueCall(defn, args)
        return Call(rec(expr.function), args)

    if on_unknown is not None:
        return on_unknown(expr)
    raise Untranslatable(
        f"cannot translate {type(expr).__name__} ({expr!r}) from pymbolic; "
        "pass on_unknown= to handle it"
    )
