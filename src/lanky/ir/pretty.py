"""Structural equality, free-variable analysis, and pretty-printing for IR terms."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from lanky._term_ops import negated_product
from lanky._term_ops import parens as _parens
from lanky.ir.errors import _prelude_types, _refined_type
from lanky.ir.nodes import (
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
    OpKind,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
    Subscript,
    Sum,
    Term,
    Var,
    _canonical_expr_type,
    init_args,
)

__all__ = [
    "conjuncts",
    "free_names",
    "free_variables",
    "render",
    "sort_free_names",
    "structurally_equal",
]


# {{{ structural comparison and printing


def structurally_equal(left: Any, right: Any) -> bool:
    """Compare two terms as syntax trees (``==`` on terms builds a proposition)."""
    if left is right and type(left) is not float and type(left) is not complex:
        return True
    if isinstance(left, Term):
        if not isinstance(right, Term):
            return False
        if left.op != right.op:
            return False
        lh = getattr(left, "_cached_hash", None)
        rh = getattr(right, "_cached_hash", None)
        if lh is not None and rh is not None and lh != rh:
            return False
        lt = type(left)
        if lt is Var and type(right) is Var:
            return left.name == right.name
        if (lt is Add or lt is Product) and type(right) is lt:
            lc, rc = left.children, right.children
            if len(lc) != len(rc):
                return False
            for a, b in zip(lc, rc, strict=True):
                if a is b and type(a) is not float and type(a) is not complex:
                    continue
                if not structurally_equal(a, b):
                    return False
            return True
        if left.op is OpKind.CUSTOM:
            if type(left) is not type(right):
                return False
            if type(left).structural_key is not Term.structural_key:
                return bool(left.structural_key() == right.structural_key())
        la, ra = init_args(left), init_args(right)
        if len(la) != len(ra):
            return False
        for a, b in zip(la, ra, strict=True):
            if a is b and type(a) is not float and type(a) is not complex:
                continue
            if not structurally_equal(a, b):
                return False
        return True
    if isinstance(right, Term):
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
    if isinstance(prop, LogicalAnd):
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
    if isinstance(expr, Term):
        sub_items = (
            expr.children() if type(expr).children is not Term.children else init_args(expr)
        )
        for arg in sub_items:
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
    elif isinstance(sort, Term):
        _collect_free_names(sort, out)


def _collect_free_names(expr: Any, out: set[str]) -> None:
    cls = type(expr)
    if cls is int or cls is float or cls is Fraction or cls is bool or expr is None or cls is str:
        return
    if cls is Var:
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
    if isinstance(expr, Var):
        out.add(expr.name)
        return
    if isinstance(expr, Term):
        sub_items = (
            expr.children() if type(expr).children is not Term.children else init_args(expr)
        )
        for child in sub_items:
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
    """Return every unbound name in ``expr``, including variables, sorts, and containers."""
    if type(expr) is Var:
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
_OR, _AND, _NOT, _CMP, _BXOR, _SHIFT, _ADD, _MUL, _NEG, _POW, _ATOM = range(11)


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
    if isinstance(expr, Term) and type(expr).render_term is not Term.render_term:
        return expr.render_term(outer)
    cls = _canonical_expr_type(expr)
    if cls is Var:
        return expr.name
    if cls is int:
        return str(expr) if expr >= 0 or outer <= _NEG else f"({expr})"
    if cls is Add:
        return _parens(_sum_text(expr.children), _ADD, outer)
    if cls is Product:
        negated = _negated(expr)
        if negated is None:
            return _parens(_product_text(expr.children), _MUL, outer)
        if isinstance(negated, Product) and _negated(negated) is None:
            return _parens(_product_text(negated.children, negated=True), _MUL, outer)
        return _parens(f"-{_render(negated, _NEG)}", _NEG, outer)
    if cls is Comparison:
        text = f"{_render(expr.left, _BXOR)} {expr.operator} {_render(expr.right, _BXOR)}"
        return _parens(text, _CMP, outer)
    if cls is Subscript:
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return f"{_render(expr.aggregate, _ATOM)}[{', '.join(_render(i, _OR) for i in index)}]"
    if cls is Call:
        args = ", ".join(_render(arg, _OR) for arg in expr.parameters)
        return f"{_render(expr.function, _ATOM)}({args})"
    if cls is FloorDiv:
        text = f"{_render(expr.numerator, _MUL)} // {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Quotient:
        text = f"{_render(expr.numerator, _MUL)} / {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Remainder:
        text = f"{_render(expr.numerator, _MUL)} % {_render(expr.denominator, _POW)}"
        return _parens(text, _MUL, outer)
    if cls is Power:
        text = f"{_render(expr.base, _POW + 1)}**{_render(expr.exponent, _POW)}"
        return _parens(text, _POW, outer)
    if cls is BitwiseXor:
        first = _render(expr.children[0], _BXOR)
        parts = [first, *(_render(c, _BXOR + 1) for c in expr.children[1:])]
        return _parens(" ^ ".join(parts), _BXOR, outer)
    if cls is LeftShift:
        text = f"{_render(expr.shiftee, _SHIFT)} << {_render(expr.shift, _SHIFT + 1)}"
        return _parens(text, _SHIFT, outer)
    if cls is RightShift:
        text = f"{_render(expr.shiftee, _SHIFT)} >> {_render(expr.shift, _SHIFT + 1)}"
        return _parens(text, _SHIFT, outer)
    if cls is LogicalAnd:
        return _parens(" and ".join(_render(c, _AND + 1) for c in expr.children), _AND, outer)
    if cls is LogicalOr:
        return _parens(" or ".join(_render(c, _OR + 1) for c in expr.children), _OR, outer)
    if cls is LogicalNot:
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
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, numbers.Number):
        return _number_text(expr, outer)
    if isinstance(expr, Term):
        return expr.render_term(outer)
    return str(expr)


def render(expr: Any) -> str:
    """Render a term as readable Python-like source."""
    return _render(expr, _OR)


# }}}
