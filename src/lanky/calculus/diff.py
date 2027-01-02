"""Exact symbolic differentiation over native :mod:`lanky.ir` terms.

Supports:
* :func:`diff`: exact partial derivative ``d^k f / dx^k`` for arithmetic, powers,
  ``sqrt``, ``exp``, ``expm1``, ``log``, ``log1p``, ``sin``, ``cos``, ``tan``,
  ``sinh``, ``cosh``, ``tanh``, inverse trig/hyperbolic functions, ``atan2``,
  ``hypot``, ``fma``, ``abs`` (smooth away from 0), and finite ``Sum`` reductions,
  with automatic constant/zero simplification and optional E-graph CSE/cancellation
  simplification.
* :func:`grad`: symbolic gradient tuple ``(df/dx_1, ..., df/dx_n)``.
* :func:`jacobian`: symbolic Jacobian matrix ``[[df_i/dx_j]]``.
* :func:`hessian`: symbolic Hessian matrix ``[[d^2 f / (dx_i dx_j)]]``.
* :func:`laplacian`: symbolic Laplacian ``sum_i d^2 f / dx_i^2``.

Pure Python at import time (zero eager ``sympy``, ``numpy``, ``pymbolic``, or Lean imports).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lanky.calculus._simplify import (
    depends_on,
    is_numeric_scalar,
    is_zero,
    make_func_call,
    normalize_scalar,
    s_abs,
    s_add,
    s_div,
    s_mul,
    s_neg,
    s_pow,
    s_sub,
)
from lanky.ir.errors import NamedNumber, as_term
from lanky.ir.nodes import (
    Abs,
    Add,
    Call,
    Elementary,
    OpaqueCall,
    Power,
    Product,
    PropTerm,
    Quotient,
    Subscript,
    Sum,
    Term,
    Var,
)
from lanky.ir.pretty import free_variables, render

if TYPE_CHECKING:
    from lanky.egraph.types import CostModel, RewriteRule

__all__ = [
    "DifferentiationError",
    "diff",
    "grad",
    "hessian",
    "jacobian",
    "laplacian",
]


class DifferentiationError(ValueError):
    """Raised when symbolic differentiation encounters a non-differentiable or unknown construct."""


def _var_name(var: Var | str) -> str:
    if isinstance(var, Var):
        return var.name
    if isinstance(var, str) and var.strip():
        return var
    raise TypeError(f"differentiation variable must be a Var or non-empty str, got {var!r}")


def _egraph_simplify_term(
    term: Any,
    *,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> Any:
    """Optionally optimize ``term`` via proof-carrying E-graph CSE/cancellation extraction."""
    if not isinstance(term, Term):
        return term
    from lanky.egraph.cancellation import CANCELLATION_RULES, CancellationCostModel
    from lanky.egraph.rules import DEFAULT_RULES, RING_RULES, simplify_with_proof
    from lanky.egraph.types import CseCostModel

    model: CostModel = CseCostModel() if cost_model is None else cost_model
    if rules is None:
        active_rules: Sequence[RewriteRule] = (
            (*RING_RULES, *CANCELLATION_RULES)
            if isinstance(model, CancellationCostModel)
            else DEFAULT_RULES
        )
    else:
        active_rules = rules
    res = simplify_with_proof(
        term,
        rules=active_rules,
        cost_model=model,
        max_iters=max_iters,
        max_nodes=max_nodes,
        fold_constants=True,
    )
    return res.simplified_expr


def _diff_unary_func(
    name: str,
    arg: Any,
    darg: Any,
    *,
    prefer_opaque: bool,
) -> Any:
    """Apply the chain rule ``f'(u) * du`` for a known smooth unary function."""
    if is_zero(darg):
        return 0
    if name in ("exp", "expm1"):
        return s_mul(Elementary("exp", arg), darg)
    if name == "log":
        return s_div(darg, arg)
    if name == "log1p":
        return s_div(darg, s_add(1, arg))
    if name == "sqrt":
        return s_div(darg, s_mul(2, Elementary("sqrt", arg)))
    if name == "sin":
        return s_mul(make_func_call("cos", (arg,), prefer_opaque=prefer_opaque), darg)
    if name == "cos":
        return s_mul(s_neg(make_func_call("sin", (arg,), prefer_opaque=prefer_opaque)), darg)
    if name == "tan":
        cos_u = make_func_call("cos", (arg,), prefer_opaque=prefer_opaque)
        return s_div(darg, s_pow(cos_u, 2))
    if name == "sinh":
        return s_mul(make_func_call("cosh", (arg,), prefer_opaque=False), darg)
    if name == "cosh":
        return s_mul(make_func_call("sinh", (arg,), prefer_opaque=False), darg)
    if name == "tanh":
        cosh_u = make_func_call("cosh", (arg,), prefer_opaque=False)
        return s_div(darg, s_pow(cosh_u, 2))
    if name == "asin":
        return s_div(darg, Elementary("sqrt", s_sub(1, s_pow(arg, 2))))
    if name == "acos":
        return s_div(s_neg(darg), Elementary("sqrt", s_sub(1, s_pow(arg, 2))))
    if name == "atan":
        return s_div(darg, s_add(1, s_pow(arg, 2)))
    if name == "asinh":
        return s_div(darg, Elementary("sqrt", s_add(s_pow(arg, 2), 1)))
    if name == "acosh":
        return s_div(darg, Elementary("sqrt", s_sub(s_pow(arg, 2), 1)))
    if name == "atanh":
        return s_div(darg, s_sub(1, s_pow(arg, 2)))
    if name in ("real", "imag", "conj"):
        return Elementary(name, darg)
    if name == "abs":
        return s_mul(s_div(arg, s_abs(arg)), darg)
    raise DifferentiationError(f"unsupported unary function for symbolic differentiation: {name!r}")


def _diff_once(expr: Any, vname: str) -> Any:
    """Compute one exact symbolic partial derivative ``d(expr)/d(vname)``."""
    if isinstance(expr, NamedNumber):
        expr = as_term(expr)
    if is_numeric_scalar(expr):
        return 0
    if isinstance(expr, bool):
        raise DifferentiationError("cannot differentiate a boolean literal")
    if isinstance(expr, PropTerm):
        raise DifferentiationError(f"cannot differentiate proposition {render(expr)!r}")
    if not isinstance(expr, Term):
        raise DifferentiationError(
            f"cannot differentiate unsupported value of type {type(expr).__name__}"
        )

    if isinstance(expr, Var):
        return 1 if expr.name == vname else 0

    if not depends_on(expr, vname):
        return 0

    if isinstance(expr, Add):
        return s_add(*(_diff_once(c, vname) for c in expr.children))

    if isinstance(expr, Product):
        kids = expr.children
        if not kids:
            return 0
        # Separate constant factors (independent of vname) from dependent factors
        const_factors: list[Any] = []
        dep_factors: list[Any] = []
        for child in kids:
            if depends_on(child, vname):
                dep_factors.append(child)
            else:
                const_factors.append(child)
        if not dep_factors:
            return 0
        if len(dep_factors) == 1:
            d_only = _diff_once(dep_factors[0], vname)
            return s_mul(*const_factors, d_only)
        terms: list[Any] = []
        for idx, dep in enumerate(dep_factors):
            d_dep = _diff_once(dep, vname)
            if is_zero(d_dep):
                continue
            others = [f for j, f in enumerate(dep_factors) if j != idx]
            terms.append(s_mul(*others, d_dep))
        inner_sum = s_add(*terms)
        return s_mul(*const_factors, inner_sum) if const_factors else inner_sum

    if isinstance(expr, Quotient):
        u, v = expr.numerator, expr.denominator
        u_dep = depends_on(u, vname)
        v_dep = depends_on(v, vname)
        if not u_dep and not v_dep:
            return 0
        if not v_dep:
            return s_div(_diff_once(u, vname), v)
        if not u_dep:
            dv = _diff_once(v, vname)
            return s_div(s_neg(s_mul(u, dv)), s_pow(v, 2))
        du = _diff_once(u, vname)
        dv = _diff_once(v, vname)
        return s_div(s_sub(s_mul(du, v), s_mul(u, dv)), s_pow(v, 2))

    if isinstance(expr, Power):
        u, v = expr.base, expr.exponent
        u_dep = depends_on(u, vname)
        v_dep = depends_on(v, vname)
        if not u_dep and not v_dep:
            return 0
        if not v_dep:
            # Power rule: v * u**(v - 1) * du
            if is_zero(v):
                return 0
            du = _diff_once(u, vname)
            if is_zero(du):
                return 0
            v_minus_1 = s_sub(v, 1)
            return s_mul(v, s_pow(u, v_minus_1), du)
        if not u_dep:
            # Exponential rule: u**v * log(u) * dv
            dv = _diff_once(v, vname)
            if is_zero(dv):
                return 0
            return s_mul(expr, Elementary("log", u), dv)
        # General u(x)**v(x): u**v * (dv * log(u) + v * du / u)
        du = _diff_once(u, vname)
        dv = _diff_once(v, vname)
        bracket = s_add(s_mul(dv, Elementary("log", u)), s_div(s_mul(v, du), u))
        return s_mul(expr, bracket)

    if isinstance(expr, Elementary):
        darg = _diff_once(expr.argument, vname)
        return _diff_unary_func(expr.function, expr.argument, darg, prefer_opaque=False)

    if isinstance(expr, Abs):
        darg = _diff_once(expr.operand, vname)
        if is_zero(darg):
            return 0
        return s_mul(s_div(expr.operand, expr), darg)

    if isinstance(expr, OpaqueCall):
        name = expr.symbol.name
        args = expr.arguments
        if len(args) == 1:
            darg = _diff_once(args[0], vname)
            try:
                return _diff_unary_func(name, args[0], darg, prefer_opaque=True)
            except DifferentiationError:
                unfold = getattr(expr.symbol, "unfold", None)
                if callable(unfold):
                    return _diff_once(unfold(*args), vname)
                raise
        if name == "atan2" and len(args) == 2:
            y, x = args
            dy, dx = _diff_once(y, vname), _diff_once(x, vname)
            return s_div(s_sub(s_mul(x, dy), s_mul(y, dx)), s_add(s_pow(x, 2), s_pow(y, 2)))
        if name == "hypot" and len(args) == 2:
            a, b = args
            da, db = _diff_once(a, vname), _diff_once(b, vname)
            return s_div(s_add(s_mul(a, da), s_mul(b, db)), expr)
        unfold = getattr(expr.symbol, "unfold", None)
        if callable(unfold):
            return _diff_once(unfold(*args), vname)
        raise DifferentiationError(f"cannot differentiate opaque function {name!r}")

    if isinstance(expr, Call):
        fn_name = expr.function.name if isinstance(expr.function, Var) else None
        args = expr.parameters
        if fn_name is not None:
            if len(args) == 1:
                darg = _diff_once(args[0], vname)
                return _diff_unary_func(fn_name, args[0], darg, prefer_opaque=False)
            if fn_name == "atan2" and len(args) == 2:
                y, x = args
                dy, dx = _diff_once(y, vname), _diff_once(x, vname)
                return s_div(
                    s_sub(s_mul(x, dy), s_mul(y, dx)), s_add(s_pow(x, 2), s_pow(y, 2))
                )
            if fn_name == "hypot" and len(args) == 2:
                a, b = args
                da, db = _diff_once(a, vname), _diff_once(b, vname)
                return s_div(s_add(s_mul(a, da), s_mul(b, db)), expr)
            if fn_name == "fma" and len(args) == 3:
                a, b, c = args
                da, db, dc = _diff_once(a, vname), _diff_once(b, vname), _diff_once(c, vname)
                return s_add(s_mul(da, b), s_mul(a, db), dc)
        raise DifferentiationError(f"cannot differentiate call expression {render(expr)!r}")

    if isinstance(expr, Sum):
        bound = {v.name for v, _ in expr.binders}
        if vname in bound:
            return 0
        # Ensure differentiation variable does not appear in binder domain bounds or guard
        for _v, dom in expr.binders:
            bnd = getattr(dom, "bound", None)
            if bnd is not None and depends_on(bnd, vname):
                raise DifferentiationError(
                    f"cannot differentiate Sum whose binder bound depends on {vname!r}"
                )
        if expr.guard is not None and vname in free_variables(expr.guard):
            raise DifferentiationError(
                f"cannot differentiate Sum whose guard depends on {vname!r}"
            )
        d_body = _diff_once(expr.body, vname)
        if is_zero(d_body):
            return 0
        return Sum(expr.binders, d_body, expr.guard)

    if isinstance(expr, Subscript):
        raise DifferentiationError(
            f"cannot differentiate subscript {render(expr)!r} with respect to {vname!r}"
        )

    raise DifferentiationError(
        f"cannot differentiate {type(expr).__name__} node {render(expr)!r}"
    )


def diff(
    term: Any,
    var: Var | str,
    order: int = 1,
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> Any:
    """Compute the exact symbolic partial derivative ``d^order(term) / d(var)^order``.

    Performs automatic constant/zero algebraic simplification at every step, and
    when ``simplify=True`` further optimizes the result via Lanky's proof-carrying
    E-graph engine (defaulting to :class:`~lanky.egraph.CseCostModel`, or a custom
    cost model such as :class:`~lanky.egraph.CancellationCostModel`).
    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError(f"diff order must be a nonnegative int, got {order!r}")
    if order < 0:
        raise ValueError(f"diff order must be >= 0, got {order}")
    vname = _var_name(var)
    cur = as_term(term) if isinstance(term, NamedNumber) else term
    cur = normalize_scalar(cur) if is_numeric_scalar(cur) else cur
    for _ in range(order):
        cur = _diff_once(cur, vname)
        if is_zero(cur):
            break
    if simplify:
        cur = _egraph_simplify_term(
            cur,
            cost_model=cost_model,
            rules=rules,
            max_iters=max_iters,
            max_nodes=max_nodes,
        )
    return cur


def grad(
    term: Any,
    vars: Sequence[Var | str],
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> tuple[Any, ...]:
    """Compute the exact symbolic gradient ``(d(term)/dv for v in vars)``."""
    return tuple(
        diff(
            term,
            v,
            order=1,
            simplify=simplify,
            cost_model=cost_model,
            rules=rules,
            max_iters=max_iters,
            max_nodes=max_nodes,
        )
        for v in vars
    )


def jacobian(
    terms: Sequence[Any],
    vars: Sequence[Var | str],
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> tuple[tuple[Any, ...], ...]:
    """Compute the exact symbolic Jacobian matrix ``[[d(t_i)/d(v_j)]]``."""
    return tuple(
        grad(
            t,
            vars,
            simplify=simplify,
            cost_model=cost_model,
            rules=rules,
            max_iters=max_iters,
            max_nodes=max_nodes,
        )
        for t in terms
    )


def hessian(
    term: Any,
    vars: Sequence[Var | str],
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> tuple[tuple[Any, ...], ...]:
    """Compute the exact symbolic Hessian matrix ``[[d^2(term)/(d(v_i) d(v_j))]]``."""
    first = [diff(term, v, order=1, simplify=False) for v in vars]
    return tuple(
        tuple(
            diff(
                df_i,
                v_j,
                order=1,
                simplify=simplify,
                cost_model=cost_model,
                rules=rules,
                max_iters=max_iters,
                max_nodes=max_nodes,
            )
            for v_j in vars
        )
        for df_i in first
    )


def laplacian(
    term: Any,
    vars: Sequence[Var | str],
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> Any:
    """Compute the exact symbolic Laplacian ``sum_i d^2(term) / d(v_i)^2``."""
    if not vars:
        return 0
    second_partials = [diff(term, v, order=2, simplify=False) for v in vars]
    total = s_add(*second_partials)
    if simplify:
        total = _egraph_simplify_term(
            total,
            cost_model=cost_model,
            rules=rules,
            max_iters=max_iters,
            max_nodes=max_nodes,
        )
    return total
