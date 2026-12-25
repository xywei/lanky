"""Computer-algebra bridge: strict translation between lanky terms and SymPy expressions.

Only mutually agreed fragments cross: exact numbers, numeric-sort bound variables, arithmetic,
``abs``, ``exp``/``log``/``sqrt``/``real``/``imag``/``conj`` (requiring SymPy-proven
nonnegativity for real ``log``/``sqrt``), and declared :class:`~lanky.terms.OpaqueCall` symbols.
SymPy (the ``cas`` extra) is imported lazily on translation.
"""

from __future__ import annotations

import math
import numbers
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from importlib.util import find_spec
from numbers import Number
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import unrefined as _unrefined
from lanky.definitions import named
from lanky.prelude import FinType, Sort
from lanky.terms import (
    Abs,
    Add,
    Comparison,
    Elementary,
    Exists,
    Extremum,
    Forall,
    OpaqueCall,
    OpaqueFunction,
    Power,
    Product,
    Quotient,
    Sum,
    Var,
    evaluate,
    render,
)

__all__ = [
    "Equation",
    "Untranslatable",
    "affine_poly",
    "applied_undef_atoms",
    "cancel_expr",
    "check_shape",
    "collect_expr",
    "diff_expr",
    "equations",
    "expand_expr",
    "factor_expr",
    "from_sympy",
    "is_available",
    "is_finite_expr",
    "lower_expr",
    "make_function",
    "make_integer",
    "make_rational",
    "make_symbol",
    "optional_sympy",
    "simplify_difference",
    "simplify_expr",
    "solve_linear",
    "symbol_for",
    "sympy_module",
    "to_sympy",
]


class Untranslatable(ValueError):
    """Raised when a lanky term or SymPy expression has no sound counterpart on the other side."""


def is_available() -> bool:
    """Return whether optional ``sympy`` is importable, without eagerly importing it."""
    if "sympy" in sys.modules:
        return sys.modules["sympy"] is not None
    try:
        spec = find_spec("sympy")
    except (ImportError, ValueError):  # pragma: no cover
        return False
    return spec is not None and spec.origin is not None


def sympy_module() -> Any:
    """sympy, imported now; ``ImportError`` saying how to install it when it is missing."""
    try:
        import sympy
    except ImportError as exc:
        raise ImportError(
            'sympy is not installed; the CAS bridge needs it (pip install "lanky[cas]")'
        ) from exc
    return sympy


def optional_sympy() -> Any | None:
    """Return the ``sympy`` module when installed, or ``None`` without raising."""
    if not is_available():
        return None
    try:
        return sympy_module()
    except ImportError:
        return None


# {{{ lanky to sympy

#: The sympy assumptions a variable of each sort is made with.
_ASSUMPTIONS: dict[str, dict[str, bool]] = {
    "Real": {"real": True},
    "Complex": {},
    "Int": {"integer": True},
    "Nat": {"integer": True, "nonnegative": True},
}


def symbol_for(name: str, domain: Any) -> Any:
    """Create a SymPy symbol for ``name`` with assumptions matching ``domain``."""
    return sympy_module().Symbol(name, **_assumptions(name, domain))


def _assumptions(name: str, domain: Any) -> dict[str, bool]:
    base = _unrefined(domain)
    if isinstance(base, FinType):
        return {"integer": True, "nonnegative": True}
    if isinstance(base, Sort) and base.name in _ASSUMPTIONS:
        return dict(_ASSUMPTIONS[base.name])
    raise Untranslatable(
        f"{name} ranges over {domain}, which is not a set of numbers a simplifier "
        "may treat as commuting scalars"
    )


def _number(value: Any, sympy: Any = None) -> Any:
    """Convert a Python number to an exact SymPy number, or validate without SymPy."""
    if isinstance(value, bool):
        raise Untranslatable(f"{value} is a truth value, not a number")
    if isinstance(value, numbers.Integral):
        return None if sympy is None else sympy.Integer(int(value))
    if isinstance(value, numbers.Rational):
        if sympy is None:
            return None
        return sympy.Rational(int(value.numerator), int(value.denominator))
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            raise Untranslatable(f"{value} is not a finite number")
        if sympy is None:
            return None
        exact = Fraction(float(value))
        return sympy.Rational(exact.numerator, exact.denominator)
    if isinstance(value, numbers.Complex):
        real, imag = _number(value.real, sympy), _number(value.imag, sympy)
        return None if sympy is None else real + sympy.I * imag
    raise Untranslatable(f"{value!r} is not a number")


_ELEMENTARY_NAMES = {
    "exp": "exp",
    "log": "log",
    "sqrt": "sqrt",
    "real": "re",
    "imag": "im",
    "conj": "conjugate",
}

#: The functions whose real argument has to be seen not to be negative, by
#: what a message calls their value.
_REAL_DOMAIN = {"log": "logarithm", "sqrt": "square root"}


def to_sympy(expr: Any, symbols: Mapping[str, Any]) -> Any:
    """Translate a lanky arithmetic term ``expr`` to SymPy using ``symbols``."""
    return _translate(expr, symbols, sympy_module())


def _translate(expr: Any, symbols: Mapping[str, Any], sympy: Any) -> Any:
    """Translate ``expr`` to SymPy, or validate its shape when ``sympy`` is ``None``."""
    if isinstance(expr, prim.Variable):
        if expr.name not in symbols:
            raise Untranslatable(
                f"{expr.name} is not bound by a quantifier of the statement, so its "
                "sort is not known"
            )
        return symbols[expr.name]
    if not isinstance(expr, prim.ExpressionNode):
        return _number(expr, sympy)
    if isinstance(expr, prim.Sum | prim.Product):
        children = [_translate(child, symbols, sympy) for child in expr.children]
        if sympy is None:
            return None
        return (sympy.Add if isinstance(expr, prim.Sum) else sympy.Mul)(*children)
    if isinstance(expr, prim.FloorDiv | prim.Remainder):
        kind = "floor division" if isinstance(expr, prim.FloorDiv) else "remainder"
        raise Untranslatable(f"{render(expr)} is a {kind}, which the bridge does not take")
    if isinstance(expr, prim.Quotient):
        numerator = _translate(expr.numerator, symbols, sympy)
        denominator = _translate(expr.denominator, symbols, sympy)
        return None if sympy is None else numerator / denominator
    if isinstance(expr, prim.Power):
        base = _translate(expr.base, symbols, sympy)
        exponent = _translate(expr.exponent, symbols, sympy)
        return None if sympy is None else sympy.Pow(base, exponent)
    if isinstance(expr, OpaqueCall):
        if expr.symbol.sympy_name is None:
            raise Untranslatable(f"{expr.symbol.name} has no declared SymPy counterpart")
        args = [_translate(arg, symbols, sympy) for arg in expr.arguments]
        if sympy is None:
            return None
        counterpart = getattr(sympy, expr.symbol.sympy_name, None)
        if counterpart is None:
            raise Untranslatable(f"SymPy has no {expr.symbol.sympy_name}")
        return counterpart(*args) if args else counterpart
    if isinstance(expr, Elementary):
        argument = _translate(expr.argument, symbols, sympy)
        if sympy is None:
            return None
        if (
            expr.function in _REAL_DOMAIN
            and argument.is_extended_real
            and not argument.is_nonnegative
        ):
            raise Untranslatable(
                f"{render(expr)} is the {_REAL_DOMAIN[expr.function]} of a real number "
                "sympy cannot show is not negative, where sympy's value is complex, "
                "Python's math raises and Mathlib's value is real"
            )
        function = getattr(sympy, _ELEMENTARY_NAMES[expr.function])
        return function(argument)
    if isinstance(expr, Abs):
        operand = _translate(expr.operand, symbols, sympy)
        return None if sympy is None else sympy.Abs(operand)
    if isinstance(expr, Extremum):
        arguments = [_translate(argument, symbols, sympy) for argument in expr.arguments]
        if sympy is None:
            return None
        return (sympy.Max if expr.function == "max" else sympy.Min)(*arguments)
    if isinstance(expr, prim.Call):
        what = "a family applied to an argument"
    elif isinstance(expr, prim.Subscript):
        what = "a subscript"
    elif isinstance(expr, Sum):
        what = "a reduction"
    elif isinstance(
        expr, Forall | Exists | prim.Comparison | prim.LogicalAnd | prim.LogicalOr | prim.LogicalNot
    ):
        what = "a proposition used as a number"
    else:
        what = f"a {type(expr).__name__}"
    raise Untranslatable(f"{render(expr)} is {what}, which the bridge does not take")


@dataclass(frozen=True, eq=False)
class Equation:
    """One equation of a statement, as written and as sympy reads its sides.

    Attributes:
        term: The comparison as the statement has it, for messages.
        left: Its left side, as a sympy expression.
        right: Its right side.
    """

    term: Any
    left: Any
    right: Any


def equations(term: Any) -> tuple[Equation, ...]:
    """Translate each top-level equation asserted by ``term`` into SymPy expressions."""
    found = check_shape(term)
    symbols: dict[tuple[str, int], Any] = {}
    out = []
    for comparison, binders in found:
        scope: dict[str, Any] = {}
        for var, domain in binders:
            key = (var.name, id(domain))
            if key not in symbols:
                symbols[key] = symbol_for(var.name, domain)
            scope[var.name] = symbols[key]
        out.append(
            Equation(
                comparison,
                to_sympy(comparison.left, scope),
                to_sympy(comparison.right, scope),
            )
        )
    return tuple(out)


def check_shape(term: Any) -> tuple[tuple[Any, tuple], ...]:
    """Extract and validate the equations of ``term`` and their binders without importing SymPy."""
    found = tuple(_comparisons(term, ()))
    if not found:
        raise Untranslatable(f"{render(term)} asserts no equation")
    for comparison, binders in found:
        scope: dict[str, None] = {}
        for var, domain in binders:
            _assumptions(var.name, domain)
            scope[var.name] = None
        _translate(comparison.left, scope, None)
        _translate(comparison.right, scope, None)
    return found


def _comparisons(term: Any, binders: tuple) -> Iterator[tuple[Any, tuple]]:
    """Each equation of ``term``, with the binders in scope around it, outermost first."""
    if isinstance(term, Forall):
        yield from _comparisons(term.body, (*binders, *term.binders))
        return
    if isinstance(term, prim.LogicalAnd):
        for child in term.children:
            yield from _comparisons(child, binders)
        return
    if isinstance(term, prim.Comparison) and term.operator == "==":
        yield term, binders
        return
    if isinstance(term, bool):
        raise Untranslatable(f"the statement is the constant {term}")
    raise Untranslatable(
        f"{render(term)} is not an equation, a conjunction of equations or a "
        "universal over them"
    )


# }}}


# {{{ sympy to lanky


def simplify_expr(expr: Any) -> Any:
    """Simplify a CAS expression via SymPy."""
    return sympy_module().simplify(expr)


def expand_expr(expr: Any, **kwargs: Any) -> Any:
    """Expand a CAS expression via SymPy."""
    return sympy_module().expand(expr, **kwargs)


def factor_expr(expr: Any) -> Any:
    """Factor a CAS expression via SymPy."""
    return sympy_module().factor(expr)


def cancel_expr(expr: Any) -> Any:
    """Put a rational CAS expression into canonical cancelled form via SymPy."""
    return sympy_module().cancel(expr)


def collect_expr(expr: Any, syms: Any, *, func: Any = None) -> Any:
    """Collect terms of ``expr`` in ``syms``, optionally transforming coefficients via ``func``."""
    return sympy_module().collect(expr, syms, func=func)


def diff_expr(expr: Any, var: Any) -> Any:
    """Differentiate ``expr`` with respect to ``var`` via SymPy."""
    return sympy_module().diff(expr, var)


def solve_linear(
    equations: Sequence[Any], unknowns: Sequence[Any]
) -> tuple[tuple[Any, ...], ...] | None:
    """Solve linear ``equations`` for ``unknowns``, returning finite solutions or ``None``."""
    sympy = sympy_module()
    try:
        solutions = sympy.linsolve(list(equations), list(unknowns))
    except (ValueError, TypeError, NotImplementedError, sympy.PolynomialError):
        return None
    if not isinstance(solutions, sympy.FiniteSet):
        return None
    return tuple(tuple(solution) for solution in solutions)


def make_symbol(name: str, *, dummy: bool = False, **assumptions: Any) -> Any:
    """Create a SymPy ``Symbol`` (or ``Dummy`` when ``dummy=True``) with ``assumptions``."""
    sympy = sympy_module()
    return (sympy.Dummy if dummy else sympy.Symbol)(name, **assumptions)


def make_function(name: str) -> Any:
    """Create an undefined SymPy ``Function`` named ``name``."""
    return sympy_module().Function(name)


def make_integer(value: int) -> Any:
    """Create an exact SymPy ``Integer``."""
    return sympy_module().Integer(value)


def make_rational(numerator: int, denominator: int = 1) -> Any:
    """Create an exact SymPy ``Rational``."""
    return sympy_module().Rational(numerator, denominator)


def applied_undef_atoms(expr: Any) -> set[Any]:
    """Return every applied undefined function atom in ``expr``."""
    sympy = sympy_module()
    return set(expr.atoms(sympy.core.function.AppliedUndef))


def affine_poly(expr: Any, symbols: Sequence[Any]) -> Any | None:
    """Return a SymPy ``Poly`` of total degree at most 1 over ``symbols``, or ``None``."""
    sympy = sympy_module()
    try:
        polynomial = sympy.Poly(expr, *symbols)
    except sympy.PolynomialError:
        return None
    if polynomial.total_degree() > 1:
        return None
    return polynomial


def is_finite_expr(expr: Any) -> bool:
    """Return whether ``expr`` contains no SymPy ``zoo``, ``nan``, or ``oo``."""
    sympy = sympy_module()
    return not expr.has(sympy.zoo, sympy.nan, sympy.oo)


def lower_expr(
    expr: Any,
    *,
    resolve_var: Callable[[prim.Variable], Any] | None = None,
    resolve_app: Callable[[prim.Call | prim.Subscript], Any] | None = None,
    resolve_other: Callable[[Any], Any] | None = None,
) -> Any:
    """Lower a lanky arithmetic term to a CAS expression with pluggable var/app/other hooks."""
    sympy = sympy_module()

    def _convert(node: Any) -> Any:
        if isinstance(node, bool):
            raise Untranslatable(f"{node} is a truth value")
        if isinstance(node, prim.Variable):
            if resolve_var is not None:
                return resolve_var(node)
            return sympy.Symbol(node.name)
        if isinstance(node, numbers.Number):
            return _number(node, sympy)
        if isinstance(node, prim.Call | prim.Subscript):
            if resolve_app is not None:
                return resolve_app(node)
            raise Untranslatable("an application of something that is not a family")
        if isinstance(node, prim.Sum):
            return sympy.Add(*(_convert(child) for child in node.children))
        if isinstance(node, prim.Product):
            return sympy.Mul(*(_convert(child) for child in node.children))
        if isinstance(node, prim.Quotient):
            return _convert(node.numerator) / _convert(node.denominator)
        if isinstance(node, prim.Power):
            return sympy.Pow(_convert(node.base), _convert(node.exponent))
        if isinstance(node, Elementary):
            attr = _ELEMENTARY_NAMES.get(node.function)
            if attr is None:
                raise Untranslatable(f"the function {node.function}")
            return getattr(sympy, attr)(_convert(node.argument))
        if isinstance(node, Abs):
            return sympy.Abs(_convert(node.operand))
        if isinstance(node, Extremum):
            arguments = [_convert(argument) for argument in node.arguments]
            return (sympy.Max if node.function == "max" else sympy.Min)(*arguments)
        if resolve_other is not None:
            return resolve_other(node)
        raise Untranslatable(f"a {type(node).__name__}")

    return _convert(expr)


def simplify_difference(difference: Any, *, expand_func: bool = False) -> Any:
    """Simplify an exact difference, optionally expanding special functions."""
    sympy = sympy_module()
    difference = sympy.simplify(difference)
    if difference != 0 and expand_func:
        return sympy.simplify(sympy.expand_func(difference))
    return difference


def from_sympy(
    expr: Any, variables: Mapping[str, Any] | None = None, *,
    functions: tuple[OpaqueFunction, ...] = (),
) -> Any:
    """Convert a SymPy expression into lanky AST nodes (evaluating if all symbols are numeric)."""
    sympy = sympy_module()
    expression = sympy.sympify(expr)
    substitutions: dict[Any, Any] = dict(variables or {})
    for declared in functions:
        name = declared.sympy_name
        if name is None:
            raise Untranslatable(f"{declared.name} has no known SymPy interpretation")
        identity = getattr(sympy, name)
        if identity in substitutions and substitutions[identity] is not declared:
            raise Untranslatable(f"multiple opaque declarations interpret SymPy's {name}")
        substitutions[identity] = declared
    term = _from_sympy(sympy, expression, substitutions)
    if expression.free_symbols and all(
        isinstance(substitutions.get(symbol.name), Number) for symbol in expression.free_symbols
    ):
        return evaluate(term, {})
    return term


def _product(factors: list[Any]) -> Any:
    """The product of ``factors``: the one factor itself, or ``1`` for none."""
    if not factors:
        return 1
    if len(factors) == 1:
        return factors[0]
    return Product(tuple(factors))


#: sympy's relational classes, by the operator a lanky comparison writes.
_RELATIONS = {
    "Equality": "==",
    "Unequality": "!=",
    "StrictLessThan": "<",
    "LessThan": "<=",
    "StrictGreaterThan": ">",
    "GreaterThan": ">=",
}


def _from_sympy(sympy: Any, expr: Any, variables: Mapping[Any, Any]) -> Any:
    """:func:`from_sympy` of one node."""
    function = variables.get(expr.func)
    if isinstance(function, OpaqueFunction):
        args = tuple(_from_sympy(sympy, argument, variables) for argument in expr.args)
        if len(args) != len(function.signature.indices):
            raise Untranslatable(f"{function.name} has a different arity from {expr.func}")
        return OpaqueCall(function, args)
    if isinstance(expr, sympy.Symbol):
        given = variables.get(expr.name)
        return given if given is not None else Var(expr.name)
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Rational):
        return Fraction(int(expr.p), int(expr.q))
    if expr is sympy.I:
        return 1j
    if expr is sympy.E:
        return Elementary("exp", 1)
    if isinstance(expr, sympy.Float):
        raise Untranslatable(
            f"{expr} is a float sympy holds to a precision of its own; write it as a Rational"
        )
    if isinstance(expr, sympy.Add):
        return Add(tuple(_summand(sympy, arg, variables) for arg in expr.args))
    if isinstance(expr, sympy.Mul):
        return _from_mul(sympy, expr, variables)
    if isinstance(expr, sympy.Pow):
        return _from_pow(sympy, expr, variables)
    if isinstance(expr, sympy.exp):
        return Elementary("exp", _from_sympy(sympy, expr.args[0], variables))
    if isinstance(expr, sympy.log) and len(expr.args) == 1:
        return Elementary("log", _from_sympy(sympy, expr.args[0], variables))
    for function, name in (("real", "re"), ("imag", "im"), ("conj", "conjugate")):
        if isinstance(expr, getattr(sympy, name)):
            return Elementary(function, _from_sympy(sympy, expr.args[0], variables))
    if isinstance(expr, sympy.Abs):
        return Abs(_from_sympy(sympy, expr.args[0], variables))
    found = named(expr.func.__name__ if expr.args else str(expr))
    if found is not None:
        return OpaqueCall(found, tuple(_from_sympy(sympy, a, variables) for a in expr.args))
    relation = _RELATIONS.get(type(expr).__name__)
    if relation is not None:
        left, right = (_from_sympy(sympy, arg, variables) for arg in expr.args)
        return Comparison(left, relation, right)
    raise Untranslatable(f"{expr} ({type(expr).__name__}) has no lanky counterpart")


def _summand(sympy: Any, expr: Any, variables: Mapping[Any, Any]) -> Any:
    """Emit a negative-coefficient summand as ``Product((-1, -expr))`` for clean subtraction."""
    if isinstance(expr, sympy.Mul):
        coefficient, _rest = expr.as_coeff_Mul()
        if coefficient.is_Rational and coefficient < 0:
            return Product((-1, _from_sympy(sympy, -expr, variables)))
    return _from_sympy(sympy, expr, variables)


def _from_mul(sympy: Any, expr: Any, variables: Mapping[Any, Any]) -> Any:
    """A product, as a quotient when some factor is to a negative power."""
    numerator: list[Any] = []
    denominator: list[Any] = []
    for factor in expr.args:
        base, exponent = factor.as_base_exp()
        if isinstance(exponent, sympy.Rational) and exponent < 0 and not factor.is_Number:
            denominator.append(_from_sympy(sympy, sympy.Pow(base, -exponent), variables))
        else:
            numerator.append(_from_sympy(sympy, factor, variables))
    top = _product(numerator)
    return Quotient(top, _product(denominator)) if denominator else top


def _from_pow(sympy: Any, expr: Any, variables: Mapping[Any, Any]) -> Any:
    """A power, as a square root, a quotient, or a power."""
    base, exponent = expr.args
    if isinstance(exponent, sympy.Rational) and exponent < 0:
        return Quotient(1, _from_sympy(sympy, sympy.Pow(base, -exponent), variables))
    lanky_base = _from_sympy(sympy, base, variables)
    if exponent == sympy.Rational(1, 2):
        return Elementary("sqrt", lanky_base)
    if isinstance(exponent, sympy.Rational) and exponent.q == 2:
        return Power(Elementary("sqrt", lanky_base), int(exponent.p))
    return Power(lanky_base, _from_sympy(sympy, exponent, variables))


# }}}
