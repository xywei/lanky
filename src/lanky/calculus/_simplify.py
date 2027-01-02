"""Pure-Python exact algebraic simplification and substitution helpers for :mod:`lanky.calculus`.

Keeps zero eager heavy imports (no ``sympy``, ``numpy``, ``pymbolic``, or Lean) and
preserves exact ``int`` / ``Fraction`` arithmetic without silent float coercion.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from lanky.ir.errors import NamedNumber, as_term
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Elementary,
    Exists,
    Extremum,
    Forall,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Subscript,
    Sum,
    Term,
    TermKey,
    Var,
)
from lanky.ir.pretty import free_variables, structurally_equal

__all__ = [
    "normalize_scalar",
    "is_zero",
    "is_one",
    "is_neg_one",
    "is_exact_scalar",
    "depends_on",
    "s_neg",
    "s_add",
    "s_sub",
    "s_mul",
    "s_div",
    "s_pow",
    "s_abs",
    "make_func_call",
    "substitute_term_exact",
]


def is_exact_scalar(value: Any) -> bool:
    """Whether ``value`` is an exact ``int`` or ``Fraction`` (excluding ``bool``)."""
    return (isinstance(value, int) and not isinstance(value, bool)) or isinstance(value, Fraction)


def is_numeric_scalar(value: Any) -> bool:
    """Whether ``value`` is a numeric scalar (``int``, ``Fraction``, ``float``, ``complex``)."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, float, Fraction, complex, numbers.Number))


def normalize_scalar(value: Any) -> Any:
    """Normalize exact ``Fraction`` values with denominator 1 to ``int``."""
    if isinstance(value, Fraction) and value.denominator == 1:
        return int(value.numerator)
    return value


def is_zero(value: Any) -> bool:
    """Whether ``value`` is a numeric zero literal."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, Fraction)):
        return value == 0
    if isinstance(value, (float, complex)):
        return value == 0
    return False


def is_one(value: Any) -> bool:
    """Whether ``value`` is a numeric one literal."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, Fraction)):
        return value == 1
    if isinstance(value, (float, complex)):
        return value == 1
    return False


def is_neg_one(value: Any) -> bool:
    """Whether ``value`` is a numeric ``-1`` literal."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, Fraction)):
        return value == -1
    if isinstance(value, (float, complex)):
        return value == -1
    return False


def _to_exact_fraction(value: Any) -> Fraction | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Fraction):
        return value
    return None


def _exact_sqrt(value: Any) -> Any | None:
    """Return exact rational square root of ``value`` when it is a perfect rational square."""
    q = _to_exact_fraction(value)
    if q is None or q < 0:
        return None
    if q == 0:
        return 0
    nr = math.isqrt(q.numerator)
    dr = math.isqrt(q.denominator)
    if nr * nr == q.numerator and dr * dr == q.denominator:
        return normalize_scalar(Fraction(nr, dr))
    return None


def depends_on(expr: Any, var_name: str) -> bool:
    """Return whether ``var_name`` occurs free in ``expr``."""
    if not isinstance(expr, Term):
        return False
    return var_name in free_variables(expr)


def _split_numeric_factor(expr: Any) -> tuple[Any, Any]:
    """Split ``expr`` into ``(numeric_coeff, base_term)`` with ``base_term`` non-numeric."""
    if is_numeric_scalar(expr):
        return normalize_scalar(expr), 1
    if isinstance(expr, Product) and expr.children:
        coeff: Any = 1
        rest: list[Any] = []
        for child in expr.children:
            if is_numeric_scalar(child):
                coeff = normalize_scalar(coeff * child)
            else:
                rest.append(child)
        if not rest:
            return coeff, 1
        base = rest[0] if len(rest) == 1 else Product(tuple(rest))
        return coeff, base
    return 1, expr


def s_neg(expr: Any) -> Any:
    """Simplified unary negation ``-expr``."""
    if isinstance(expr, NamedNumber):
        expr = as_term(expr)
    if is_numeric_scalar(expr):
        return normalize_scalar(-expr)
    if isinstance(expr, Product) and expr.children:
        first = expr.children[0]
        if is_numeric_scalar(first):
            neg_first = normalize_scalar(-first)
            rest = expr.children[1:]
            if is_one(neg_first):
                return rest[0] if len(rest) == 1 else Product(rest)
            return Product((neg_first, *rest))
    if isinstance(expr, Quotient):
        return s_div(s_neg(expr.numerator), expr.denominator)
    return Product((-1, expr))


def s_add(*terms: Any) -> Any:
    """Simplified sum of ``terms`` with constant folding, zero drop, and like-term merging."""
    flat: list[Any] = []
    for raw in terms:
        item = as_term(raw) if isinstance(raw, NamedNumber) else raw
        if isinstance(item, Add):
            flat.extend(item.children)
        else:
            flat.append(item)

    const_acc: Any = 0
    # Preserve order while merging structurally identical terms (and identical denominators)
    ordered_keys: list[TermKey] = []
    coeff_by_key: dict[TermKey, Any] = {}
    base_by_key: dict[TermKey, Any] = {}

    quot_order: list[TermKey] = []
    quot_nums: dict[TermKey, list[Any]] = {}
    quot_den: dict[TermKey, Any] = {}

    for item in flat:
        if is_zero(item):
            continue
        if is_numeric_scalar(item):
            const_acc = normalize_scalar(const_acc + item)
            continue
        if isinstance(item, Quotient):
            dkey = TermKey(item.denominator)
            if dkey not in quot_nums:
                quot_order.append(dkey)
                quot_nums[dkey] = [item.numerator]
                quot_den[dkey] = item.denominator
            else:
                quot_nums[dkey].append(item.numerator)
            continue
        coeff, base = _split_numeric_factor(item)
        if is_zero(coeff):
            continue
        if is_one(base):
            const_acc = normalize_scalar(const_acc + coeff)
            continue
        bkey = TermKey(base)
        if bkey in coeff_by_key:
            coeff_by_key[bkey] = normalize_scalar(coeff_by_key[bkey] + coeff)
        else:
            ordered_keys.append(bkey)
            coeff_by_key[bkey] = coeff
            base_by_key[bkey] = base

    out: list[Any] = []
    if not is_zero(const_acc):
        out.append(const_acc)
    for bkey in ordered_keys:
        coeff = coeff_by_key[bkey]
        if is_zero(coeff):
            continue
        base = base_by_key[bkey]
        if is_one(coeff):
            out.append(base)
        elif is_neg_one(coeff):
            out.append(s_neg(base))
        else:
            out.append(s_mul(coeff, base))
    for dkey in quot_order:
        nums = quot_nums[dkey]
        num = nums[0] if len(nums) == 1 else s_add(*nums)
        combined = s_div(num, quot_den[dkey])
        if not is_zero(combined):
            out.append(combined)

    if not out:
        return 0
    if len(out) == 1:
        return out[0]
    return Add(tuple(out))


def s_sub(left: Any, right: Any) -> Any:
    """Simplified difference ``left - right``."""
    return s_add(left, s_neg(right))


def s_mul(*factors: Any) -> Any:
    """Simplified product of ``factors`` with constant folding, power merge, and quotient lift."""
    flat: list[Any] = []
    for raw in factors:
        item = as_term(raw) if isinstance(raw, NamedNumber) else raw
        if isinstance(item, Product):
            flat.extend(item.children)
        else:
            flat.append(item)

    const_acc: Any = 1
    non_const: list[Any] = []
    dens: list[Any] = []

    for item in flat:
        if is_zero(item):
            return 0
        if is_one(item):
            continue
        if is_numeric_scalar(item):
            const_acc = normalize_scalar(const_acc * item)
            continue
        if isinstance(item, Quotient):
            if is_zero(item.numerator):
                return 0
            num_c, num_b = _split_numeric_factor(item.numerator)
            const_acc = normalize_scalar(const_acc * num_c)
            if not is_one(num_b):
                if isinstance(num_b, Product):
                    non_const.extend(num_b.children)
                else:
                    non_const.append(num_b)
            dens.append(item.denominator)
            continue
        non_const.append(item)

    if is_zero(const_acc):
        return 0

    # Combine repeated bases with exact nonnegative integer exponents (e.g. x * x**2 -> x**3)
    merged: list[Any] = []
    base_pos: dict[TermKey, int] = {}
    base_exp: list[tuple[Any, Any | None]] = []

    for factor in non_const:
        if isinstance(factor, Power) and is_exact_scalar(factor.exponent):
            base, exp = factor.base, normalize_scalar(factor.exponent)
        else:
            base, exp = factor, 1
        bkey = TermKey(base)
        if bkey in base_pos:
            idx = base_pos[bkey]
            prev_base, prev_exp = base_exp[idx]
            if prev_exp is not None and is_exact_scalar(prev_exp) and is_exact_scalar(exp):
                new_exp = normalize_scalar(prev_exp + exp)
                base_exp[idx] = (prev_base, new_exp)
                continue
        base_pos[bkey] = len(base_exp)
        base_exp.append((base, exp))

    for base, exp in base_exp:
        if exp is None:
            merged.append(base)
        elif is_zero(exp):
            continue
        elif is_one(exp):
            merged.append(base)
        else:
            merged.append(s_pow(base, exp))

    parts: list[Any] = []
    if not is_one(const_acc):
        parts.append(const_acc)
    parts.extend(merged)

    if not parts:
        num_res: Any = 1
    elif len(parts) == 1:
        num_res = parts[0]
    else:
        num_res = Product(tuple(parts))

    if dens:
        den_res = dens[0] if len(dens) == 1 else s_mul(*dens)
        return s_div(num_res, den_res)
    return num_res


def s_div(num: Any, den: Any) -> Any:
    """Simplified quotient ``num / den`` with exact rational folding and fraction flattening."""
    if isinstance(num, NamedNumber):
        num = as_term(num)
    if isinstance(den, NamedNumber):
        den = as_term(den)
    if is_zero(num):
        return 0
    if is_one(den):
        return num
    if is_neg_one(den):
        return s_neg(num)
    if isinstance(num, Quotient):
        return s_div(num.numerator, s_mul(num.denominator, den))
    if isinstance(den, Quotient):
        return s_div(s_mul(num, den.denominator), den.numerator)

    nq = _to_exact_fraction(num)
    dq = _to_exact_fraction(den)
    if nq is not None and dq is not None and dq != 0:
        return normalize_scalar(nq / dq)

    # Cancel exact numeric factors between numerator and denominator
    nc, nb = _split_numeric_factor(num)
    dc, db = _split_numeric_factor(den)
    nc_q = _to_exact_fraction(nc)
    dc_q = _to_exact_fraction(dc)
    if nc_q is not None and dc_q is not None and dc_q != 0 and (dc_q != 1 or nc_q.denominator != 1):
        ratio = nc_q / dc_q
        new_num = s_mul(ratio.numerator, nb) if ratio.numerator != 1 else nb
        new_den = s_mul(ratio.denominator, db) if ratio.denominator != 1 else db
        if is_one(new_den):
            return new_num
        return Quotient(new_num, new_den)

    if is_numeric_scalar(num) and is_numeric_scalar(den) and not is_zero(den):
        return num / den
    return Quotient(num, den)


def s_pow(base: Any, exp: Any) -> Any:
    """Simplified power ``base ** exp`` with exact integer/rational exponent folding."""
    if isinstance(base, NamedNumber):
        base = as_term(base)
    if isinstance(exp, NamedNumber):
        exp = as_term(exp)
    if is_zero(exp):
        return 1
    if is_one(exp):
        return base
    if is_one(base):
        return 1
    bq = _to_exact_fraction(base)
    eq = _to_exact_fraction(exp)
    if is_zero(base) and eq is not None and eq > 0:
        return 0
    if bq is not None and eq is not None and eq.denominator == 1:
        e_int = int(eq.numerator)
        if e_int >= 0 or bq != 0:
            return normalize_scalar(bq**e_int)
    if isinstance(base, Power) and is_exact_scalar(base.exponent) and is_exact_scalar(exp):
        be = _to_exact_fraction(base.exponent)
        ee = _to_exact_fraction(exp)
        if be is not None and ee is not None and be.denominator == 1 and ee.denominator == 1:
            if be > 0 and ee > 0:
                return s_pow(base.base, int(be * ee))
    return Power(base, exp)


def s_abs(operand: Any) -> Any:
    """Simplified ``abs(operand)``."""
    if isinstance(operand, NamedNumber):
        operand = as_term(operand)
    if is_numeric_scalar(operand):
        return normalize_scalar(abs(operand))
    return Abs(operand)


def make_func_call(name: str, args: tuple[Any, ...], *, prefer_opaque: bool = False) -> Any:
    """Construct a canonical Lanky IR node for standard math function ``name``."""
    if name in ("exp", "log", "sqrt", "real", "imag", "conj") and len(args) == 1:
        return Elementary(name, args[0])
    if prefer_opaque and name in ("sin", "cos", "tan") and len(args) == 1:
        from lanky import functions as _fns

        return OpaqueCall(getattr(_fns, name), args)
    return Call(Var(name), args)


def _eval_exact_func(name: str, args: tuple[Any, ...], *, prefer_opaque: bool = False) -> Any:
    """Fold exact known special values of math functions (e.g. ``exp(0)=1``, ``cos(0)=1``)."""
    if len(args) == 1:
        a = args[0]
        if name == "exp" and is_zero(a):
            return 1
        if name == "expm1" and is_zero(a):
            return 0
        if name == "log" and is_one(a):
            return 0
        if name == "log1p" and is_zero(a):
            return 0
        if name == "sqrt":
            exact = _exact_sqrt(a)
            if exact is not None:
                return exact
        if name in ("sin", "tan", "sinh", "tanh", "asin", "atan", "asinh", "atanh") and is_zero(a):
            return 0
        if name in ("cos", "cosh") and is_zero(a):
            return 1
        if name == "acosh" and is_one(a):
            return 0
        if name == "real" and is_numeric_scalar(a):
            return normalize_scalar(a.real if isinstance(a, complex) else a)
        if name == "imag" and is_numeric_scalar(a):
            return normalize_scalar(a.imag if isinstance(a, complex) else 0)
        if name == "conj" and is_numeric_scalar(a):
            return normalize_scalar(a.conjugate() if isinstance(a, complex) else a)
    elif len(args) == 2:
        a0, a1 = args
        if name == "atan2" and is_zero(a0):
            q1 = _to_exact_fraction(a1)
            if q1 is not None and q1 > 0:
                return 0
        if name == "hypot":
            if is_zero(a0):
                return s_abs(a1)
            if is_zero(a1):
                return s_abs(a0)
            q0, q1 = _to_exact_fraction(a0), _to_exact_fraction(a1)
            if q0 is not None and q1 is not None:
                exact = _exact_sqrt(q0 * q0 + q1 * q1)
                if exact is not None:
                    return exact
    elif len(args) == 3 and name == "fma":
        return s_add(s_mul(args[0], args[1]), args[2])
    return make_func_call(name, args, prefer_opaque=prefer_opaque)


def substitute_term_exact(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """Substitute variable names in ``mapping`` into ``expr`` with exact constant/zero folding."""
    if isinstance(expr, NamedNumber):
        expr = as_term(expr)
    if not isinstance(expr, Term):
        return normalize_scalar(expr) if is_exact_scalar(expr) else expr
    if not mapping:
        return expr

    if isinstance(expr, Var):
        if expr.name in mapping:
            val = mapping[expr.name]
            val = as_term(val) if isinstance(val, NamedNumber) else val
            return normalize_scalar(val) if is_exact_scalar(val) else val
        return expr

    if isinstance(expr, Add):
        return s_add(*(substitute_term_exact(c, mapping) for c in expr.children))
    if isinstance(expr, Product):
        return s_mul(*(substitute_term_exact(c, mapping) for c in expr.children))
    if isinstance(expr, Quotient):
        return s_div(
            substitute_term_exact(expr.numerator, mapping),
            substitute_term_exact(expr.denominator, mapping),
        )
    if isinstance(expr, Power):
        return s_pow(
            substitute_term_exact(expr.base, mapping),
            substitute_term_exact(expr.exponent, mapping),
        )
    if isinstance(expr, Abs):
        return s_abs(substitute_term_exact(expr.operand, mapping))
    if isinstance(expr, Elementary):
        arg = substitute_term_exact(expr.argument, mapping)
        return _eval_exact_func(expr.function, (arg,), prefer_opaque=False)
    if isinstance(expr, OpaqueCall):
        new_args = tuple(substitute_term_exact(a, mapping) for a in expr.arguments)
        name = expr.symbol.name
        if name in ("sin", "cos", "tan") and len(new_args) == 1:
            folded = _eval_exact_func(name, new_args, prefer_opaque=True)
            if not isinstance(folded, OpaqueCall) or folded.symbol is expr.symbol:
                return folded
        return OpaqueCall(expr.symbol, new_args)
    if isinstance(expr, Call):
        fn_name = expr.function.name if isinstance(expr.function, Var) else None
        new_args = tuple(substitute_term_exact(a, mapping) for a in expr.parameters)
        if fn_name is not None:
            return _eval_exact_func(fn_name, new_args, prefer_opaque=False)
        return Call(substitute_term_exact(expr.function, mapping), new_args)
    if isinstance(expr, Extremum):
        return Extremum(
            expr.function, tuple(substitute_term_exact(a, mapping) for a in expr.arguments)
        )
    if isinstance(expr, Subscript):
        agg = substitute_term_exact(expr.aggregate, mapping)
        if isinstance(expr.index, tuple):
            return Subscript(agg, tuple(substitute_term_exact(i, mapping) for i in expr.index))
        return Subscript(agg, substitute_term_exact(expr.index, mapping))
    if isinstance(expr, (Sum, Forall, Exists)):
        bound = {v.name for v, _ in expr.binders}
        inner_map = {k: v for k, v in mapping.items() if k not in bound}
        if not inner_map:
            return expr
        new_body = substitute_term_exact(expr.body, inner_map)
        new_guard = (
            None if expr.guard is None else substitute_term_exact(expr.guard, inner_map)
        )
        return type(expr)(expr.binders, new_body, new_guard)

    # Generic structural fallback via Term.children() / with_children()
    old_kids = expr.children()
    new_kids = tuple(substitute_term_exact(c, mapping) for c in old_kids)
    if all(structurally_equal(a, b) for a, b in zip(old_kids, new_kids, strict=True)):
        return expr
    return expr.with_children(new_kids)
