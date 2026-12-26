"""Canonical single-dispatch visitor, folder, and structural-sharing rewriter for Lanky IR.

This module intentionally avoids importing ``sympy``, ``numpy``, ``pymbolic``,
or ``lanky.lean`` so core passes can traverse and transform Lanky ASTs without
pulling in numeric or solver backends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

__all__ = [
    "TermFolder",
    "TermRewriter",
    "TermVisitor",
    "children",
    "free_vars",
    "rebuild",
    "substitute_term",
    "term_size",
    "walk_terms",
]

_ChildrenFn = Callable[[Any], tuple[Any, ...]]
_RebuildFn = Callable[[Any, Sequence[Any]], Any]


# {{{ per-node children & rebuild protocol


def _no_children(_node: Any) -> tuple[Any, ...]:
    return ()


def _rebuild_leaf(node: Any, new_children: Sequence[Any]) -> Any:
    if new_children:
        raise ValueError(
            f"{type(node).__name__} is a leaf node and takes 0 children, got {len(new_children)}"
        )
    return node


def _check_arity(node: Any, new_children: Sequence[Any], expected: int) -> None:
    if len(new_children) != expected:
        raise ValueError(
            f"{type(node).__name__} expects {expected} child(ren), got {len(new_children)}"
        )


def _children_nary(node: Any) -> tuple[Any, ...]:
    return tuple(node.children)


def _rebuild_nary(node: Any, new_children: Sequence[Any]) -> Any:
    old = node.children
    if len(old) == len(new_children) and all(
        a is b for a, b in zip(old, new_children, strict=True)
    ):
        return node
    return type(node)(tuple(new_children))


def _children_quotient(node: Any) -> tuple[Any, ...]:
    return (node.numerator, node.denominator)


def _rebuild_binary(node: Any, new_children: Sequence[Any], old: tuple[Any, Any]) -> Any:
    _check_arity(node, new_children, 2)
    c0, c1 = new_children[0], new_children[1]
    if c0 is old[0] and c1 is old[1]:
        return node
    return type(node)(c0, c1)


def _rebuild_quotient(node: Any, new_children: Sequence[Any]) -> Any:
    return _rebuild_binary(node, new_children, (node.numerator, node.denominator))


def _children_power(node: Any) -> tuple[Any, ...]:
    return (node.base, node.exponent)


def _rebuild_power(node: Any, new_children: Sequence[Any]) -> Any:
    return _rebuild_binary(node, new_children, (node.base, node.exponent))


def _children_shift(node: Any) -> tuple[Any, ...]:
    return (node.shiftee, node.shift)


def _rebuild_shift(node: Any, new_children: Sequence[Any]) -> Any:
    return _rebuild_binary(node, new_children, (node.shiftee, node.shift))


def _children_call(node: Any) -> tuple[Any, ...]:
    return (node.function, *node.parameters)


def _rebuild_call(node: Any, new_children: Sequence[Any]) -> Any:
    if not new_children:
        raise ValueError(f"{type(node).__name__} expects at least 1 child (function), got 0")
    fn = new_children[0]
    params = tuple(new_children[1:])
    if (
        fn is node.function
        and len(params) == len(node.parameters)
        and all(a is b for a, b in zip(node.parameters, params, strict=True))
    ):
        return node
    return type(node)(fn, params)


def _children_subscript(node: Any) -> tuple[Any, ...]:
    idx = node.index
    if isinstance(idx, tuple):
        return (node.aggregate, *idx)
    return (node.aggregate, idx)


def _rebuild_subscript(node: Any, new_children: Sequence[Any]) -> Any:
    if isinstance(node.index, tuple):
        if len(new_children) < 1:
            raise ValueError(f"{type(node).__name__} expects at least 1 child (aggregate), got 0")
        agg = new_children[0]
        idx = tuple(new_children[1:])
        if (
            agg is node.aggregate
            and len(idx) == len(node.index)
            and all(a is b for a, b in zip(node.index, idx, strict=True))
        ):
            return node
        return type(node)(agg, idx)
    _check_arity(node, new_children, 2)
    agg, idx_single = new_children[0], new_children[1]
    if agg is node.aggregate and idx_single is node.index:
        return node
    return type(node)(agg, idx_single)


def _children_comparison(node: Any) -> tuple[Any, ...]:
    return (node.left, node.right)


def _rebuild_comparison(node: Any, new_children: Sequence[Any]) -> Any:
    _check_arity(node, new_children, 2)
    left, right = new_children[0], new_children[1]
    if left is node.left and right is node.right:
        return node
    return type(node)(left, node.operator, right)


def _children_logical_not(node: Any) -> tuple[Any, ...]:
    return (node.child,)


def _rebuild_logical_not(node: Any, new_children: Sequence[Any]) -> Any:
    _check_arity(node, new_children, 1)
    child = new_children[0]
    return node if child is node.child else type(node)(child)


def _children_binder(node: Any) -> tuple[Any, ...]:
    return (node.body,) if node.guard is None else (node.body, node.guard)


def _rebuild_binder(node: Any, new_children: Sequence[Any]) -> Any:
    expected = 1 if node.guard is None else 2
    _check_arity(node, new_children, expected)
    body = new_children[0]
    guard = None if expected == 1 else new_children[1]
    if body is node.body and guard is node.guard:
        return node
    return type(node)(node.binders, body, guard)


def _children_mixed_partial(node: Any) -> tuple[Any, ...]:
    return (node.body, node.point, node.x_order, node.y_order)


def _rebuild_mixed_partial(node: Any, new_children: Sequence[Any]) -> Any:
    _check_arity(node, new_children, 4)
    body, point, x_order, y_order = new_children
    if (
        body is node.body
        and point is node.point
        and x_order is node.x_order
        and y_order is node.y_order
    ):
        return node
    return type(node)(node.variable, body, point, x_order, y_order)


def _children_has_sum(node: Any) -> tuple[Any, ...]:
    return (node.series, node.limit)


def _rebuild_has_sum(node: Any, new_children: Sequence[Any]) -> Any:
    return _rebuild_binary(node, new_children, (node.series, node.limit))


def _children_abs(node: Any) -> tuple[Any, ...]:
    return (node.operand,)


def _rebuild_abs(node: Any, new_children: Sequence[Any]) -> Any:
    _check_arity(node, new_children, 1)
    operand = new_children[0]
    return node if operand is node.operand else type(node)(operand)


def _children_extremum(node: Any) -> tuple[Any, ...]:
    return tuple(node.arguments)


def _rebuild_extremum(node: Any, new_children: Sequence[Any]) -> Any:
    old = node.arguments
    if len(old) == len(new_children) and all(
        a is b for a, b in zip(old, new_children, strict=True)
    ):
        return node
    return type(node)(node.function, tuple(new_children))


def _children_elementary(node: Any) -> tuple[Any, ...]:
    return (node.argument,)


def _rebuild_elementary(node: Any, new_children: Sequence[Any]) -> Any:
    _check_arity(node, new_children, 1)
    arg = new_children[0]
    return node if arg is node.argument else type(node)(node.function, arg)


def _children_opaque_call(node: Any) -> tuple[Any, ...]:
    return tuple(node.arguments)


def _rebuild_opaque_call(node: Any, new_children: Sequence[Any]) -> Any:
    old = node.arguments
    if len(old) == len(new_children) and all(
        a is b for a, b in zip(old, new_children, strict=True)
    ):
        return node
    return type(node)(node.symbol, tuple(new_children))


def _children_custom_expr(node: Any) -> tuple[Any, ...]:
    cls = type(node)
    if getattr(cls, "__dataclass_fields__", None) is not None:
        from dataclasses import fields

        return tuple(getattr(node, field.name) for field in fields(cls))
    getinitargs = getattr(node, "__getinitargs__", None)
    if callable(getinitargs):
        return tuple(getinitargs())
    return ()


def _rebuild_custom_expr(node: Any, new_children: Sequence[Any]) -> Any:
    old = _children_custom_expr(node)
    _check_arity(node, new_children, len(old))
    if all(a is b for a, b in zip(old, new_children, strict=True)):
        return node
    return type(node)(*new_children)


_NodeSpec = tuple[_ChildrenFn, _RebuildFn]

_BUILTIN_SPECS: dict[tuple[str, str], _NodeSpec] = {
    # lanky.terms nodes
    ("lanky.terms", "Var"): (_no_children, _rebuild_leaf),
    ("lanky.terms", "Dim"): (_no_children, _rebuild_leaf),
    ("lanky.terms", "BuiltinName"): (_no_children, _rebuild_leaf),
    ("lanky.terms", "Add"): (_children_nary, _rebuild_nary),
    ("lanky.terms", "Product"): (_children_nary, _rebuild_nary),
    ("lanky.terms", "Quotient"): (_children_quotient, _rebuild_quotient),
    ("lanky.terms", "FloorDiv"): (_children_quotient, _rebuild_quotient),
    ("lanky.terms", "Remainder"): (_children_quotient, _rebuild_quotient),
    ("lanky.terms", "Power"): (_children_power, _rebuild_power),
    ("lanky.terms", "BitwiseXor"): (_children_nary, _rebuild_nary),
    ("lanky.terms", "LeftShift"): (_children_shift, _rebuild_shift),
    ("lanky.terms", "RightShift"): (_children_shift, _rebuild_shift),
    ("lanky.terms", "Call"): (_children_call, _rebuild_call),
    ("lanky.terms", "Subscript"): (_children_subscript, _rebuild_subscript),
    ("lanky.terms", "Comparison"): (_children_comparison, _rebuild_comparison),
    ("lanky.terms", "LogicalAnd"): (_children_nary, _rebuild_nary),
    ("lanky.terms", "LogicalOr"): (_children_nary, _rebuild_nary),
    ("lanky.terms", "LogicalNot"): (_children_logical_not, _rebuild_logical_not),
    ("lanky.terms", "Forall"): (_children_binder, _rebuild_binder),
    ("lanky.terms", "Exists"): (_children_binder, _rebuild_binder),
    ("lanky.terms", "Sum"): (_children_binder, _rebuild_binder),
    ("lanky.terms", "MixedPartial"): (_children_mixed_partial, _rebuild_mixed_partial),
    ("lanky.terms", "HasSum"): (_children_has_sum, _rebuild_has_sum),
    ("lanky.terms", "Abs"): (_children_abs, _rebuild_abs),
    ("lanky.terms", "Extremum"): (_children_extremum, _rebuild_extremum),
    ("lanky.terms", "Elementary"): (_children_elementary, _rebuild_elementary),
    ("lanky.terms", "OpaqueCall"): (_children_opaque_call, _rebuild_opaque_call),
    # Plain pymbolic.primitives counterparts
    ("pymbolic.primitives", "Variable"): (_no_children, _rebuild_leaf),
    ("pymbolic.primitives", "Sum"): (_children_nary, _rebuild_nary),
    ("pymbolic.primitives", "Product"): (_children_nary, _rebuild_nary),
    ("pymbolic.primitives", "Quotient"): (_children_quotient, _rebuild_quotient),
    ("pymbolic.primitives", "FloorDiv"): (_children_quotient, _rebuild_quotient),
    ("pymbolic.primitives", "Remainder"): (_children_quotient, _rebuild_quotient),
    ("pymbolic.primitives", "Power"): (_children_power, _rebuild_power),
    ("pymbolic.primitives", "BitwiseXor"): (_children_nary, _rebuild_nary),
    ("pymbolic.primitives", "LeftShift"): (_children_shift, _rebuild_shift),
    ("pymbolic.primitives", "RightShift"): (_children_shift, _rebuild_shift),
    ("pymbolic.primitives", "Call"): (_children_call, _rebuild_call),
    ("pymbolic.primitives", "Subscript"): (_children_subscript, _rebuild_subscript),
    ("pymbolic.primitives", "Comparison"): (_children_comparison, _rebuild_comparison),
    ("pymbolic.primitives", "LogicalAnd"): (_children_nary, _rebuild_nary),
    ("pymbolic.primitives", "LogicalOr"): (_children_nary, _rebuild_nary),
    ("pymbolic.primitives", "LogicalNot"): (_children_logical_not, _rebuild_logical_not),
}

_SPEC_CACHE: dict[type[Any], _NodeSpec] = {}


def _spec_for(cls: type[Any]) -> _NodeSpec:
    spec = _SPEC_CACHE.get(cls)
    if spec is not None:
        return spec
    for base in cls.__mro__:
        found = _BUILTIN_SPECS.get((base.__module__, base.__name__))
        if found is not None:
            _SPEC_CACHE[cls] = found
            return found
    if hasattr(cls, "mapper_method"):
        fallback: _NodeSpec = (_children_custom_expr, _rebuild_custom_expr)
    else:
        fallback = (_no_children, _rebuild_leaf)
    _SPEC_CACHE[cls] = fallback
    return fallback


def children(node: Any) -> tuple[Any, ...]:
    """Return the direct child sub-terms of ``node`` in canonical order.

    Metadata fields (such as comparison operators, elementary function names,
    opaque symbols, or binder declarations) are omitted so every returned item
    is a child term. Leaf nodes and non-term literals return ``()``.
    """
    return _spec_for(type(node))[0](node)


def rebuild(node: Any, new_children: Sequence[Any]) -> Any:
    """Reconstruct ``node`` with ``new_children``, preserving identity if unchanged.

    When every child in ``new_children`` is identical (``is``) to the
    corresponding child of ``node``, ``node`` itself is returned with zero
    re-allocation.
    """
    return _spec_for(type(node))[1](node, new_children)


# }}}


# {{{ canonical visitor, folder, and rewriter


#: Canonical dispatch names for plain pymbolic primitives whose class names differ
#: from their ``lanky.terms`` counterparts (notably ``prim.Sum`` vs ``lanky.terms.Sum``).
_DISPATCH_NAME_OVERRIDES: dict[tuple[str, str], str] = {
    ("pymbolic.primitives", "Variable"): "Var",
    ("pymbolic.primitives", "Sum"): "Add",
}

#: Per-(visitor_cls, node_cls) cache of resolved unbound ``visit_*`` functions.
_DISPATCH_CACHE: dict[tuple[type[Any], type[Any]], Callable[[Any, Any], Any]] = {}


def _resolve_visit_method(
    visitor_cls: type[TermVisitor[Any]], node_cls: type[Any]
) -> Callable[[Any, Any], Any]:
    key = (visitor_cls, node_cls)
    cached = _DISPATCH_CACHE.get(key)
    if cached is not None:
        return cached
    for base in node_cls.__mro__:
        if base is object:
            break
        canonical = _DISPATCH_NAME_OVERRIDES.get((base.__module__, base.__name__), base.__name__)
        method = getattr(visitor_cls, f"visit_{canonical}", None)
        if callable(method):
            _DISPATCH_CACHE[key] = method
            return method
    fallback = visitor_cls.generic_visit
    _DISPATCH_CACHE[key] = fallback
    return fallback


class TermVisitor[T]:
    """Single-dispatch AST visitor over Lanky terms.

    Subclasses implement ``visit_<ClassName>(self, node)`` methods (for example
    ``visit_Add``, ``visit_Product``, ``visit_Forall``, ``visit_Var``). Dispatch
    walks ``type(node).__mro__`` so ``visit_Var`` handles ``Var``, ``Dim``,
    ``BuiltinName``, and plain ``pymbolic.primitives.Variable``, while
    ``visit_Add`` handles both ``lanky.terms.Add`` and ``pymbolic.primitives.Sum``.
    Unmatched nodes fall through to :meth:`generic_visit`.
    """

    def visit(self, node: Any) -> T:
        """Dispatch ``node`` to the most specific ``visit_<ClassName>`` handler."""
        handler = _resolve_visit_method(type(self), type(node))
        return handler(self, node)

    __call__ = visit

    def generic_visit(self, node: Any) -> Any:
        """Visit every direct child term of ``node`` in order."""
        for child in children(node):
            self.visit(child)
        return None


class TermFolder[T](TermVisitor[T]):
    """Bottom-up catamorphism (fold) over a Lanky term tree.

    Subclasses implement :meth:`combine` to merge ``(node, child_results)`` into
    a result of type ``T``, and may also override specific ``visit_<ClassName>``
    methods for custom handling.
    """

    def combine(self, node: Any, child_results: tuple[T, ...]) -> T:
        """Combine ``node`` with the folded results of its direct children."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement combine(node, child_results)"
        )

    def generic_visit(self, node: Any) -> T:
        """Fold all direct children first, then call :meth:`combine`."""
        folded = tuple(self.visit(child) for child in children(node))
        return self.combine(node, folded)


class TermRewriter(TermVisitor[Any]):
    """Structure-preserving bottom-up AST rewriter with exact structural sharing.

    :meth:`generic_visit` recursively rewrites every direct child via
    :func:`children`. If no child changed identity (``all(old is new ...)``),
    the exact original ``node`` is returned with zero re-allocation.
    """

    def generic_visit(self, node: Any) -> Any:
        """Rewrite direct children and rebuild only if at least one child changed."""
        kids = children(node)
        if not kids:
            return node
        new_kids = tuple(self.visit(child) for child in kids)
        if all(old is new for old, new in zip(kids, new_kids, strict=True)):
            return node
        return rebuild(node, new_kids)


# }}}


# {{{ domain helpers (zero-dep structural inspection of lanky.prelude types)


def _domain_kind(domain: Any) -> str | None:
    cls = type(domain)
    if cls.__module__ == "lanky.prelude":
        return cls.__name__
    for base in cls.__mro__:
        if base.__module__ == "lanky.prelude" and base.__name__ in (
            "FinType",
            "Refined",
            "FnType",
            "SumType",
        ):
            return base.__name__
    return None


def _collect_domain_free_vars(domain: Any, own: str | None, out: set[str]) -> None:
    kind = _domain_kind(domain)
    if kind == "FinType":
        _FreeVarsVisitor(out).visit(domain.bound)
    elif kind == "Refined":
        _collect_domain_free_vars(domain.base, own, out)
        props: set[str] = set()
        visitor = _FreeVarsVisitor(props)
        for prop in domain.props:
            visitor.visit(prop)
        if own is not None:
            props.discard(own)
        out.update(props)
    elif kind == "FnType":
        _collect_domain_free_vars(domain.domain, None, out)
        _collect_domain_free_vars(domain.codomain, None, out)
    elif kind == "SumType":
        for piece in domain.pieces:
            _collect_domain_free_vars(piece, None, out)


def _substitute_domain(
    domain: Any, rewriter: _SubstituteRewriter, own: str | None = None
) -> Any:
    if not rewriter.mapping:
        return domain
    kind = _domain_kind(domain)
    if kind == "FinType":
        bound = rewriter.visit(domain.bound)
        return domain if bound is domain.bound else type(domain)(bound)
    if kind == "Refined":
        base = _substitute_domain(domain.base, rewriter, own=own)
        if own is not None and own in rewriter.mapping:
            prop_map = dict(rewriter.mapping)
            prop_map.pop(own, None)
            prop_rewriter = _SubstituteRewriter(prop_map) if prop_map else None
        else:
            prop_rewriter = rewriter
        props = (
            domain.props
            if prop_rewriter is None
            else tuple(prop_rewriter.visit(prop) for prop in domain.props)
        )
        if base is domain.base and all(a is b for a, b in zip(domain.props, props, strict=True)):
            return domain
        return type(domain)(base, props)
    if kind == "FnType":
        dom = _substitute_domain(domain.domain, rewriter)
        cod = _substitute_domain(domain.codomain, rewriter)
        return domain if dom is domain.domain and cod is domain.codomain else type(domain)(dom, cod)
    if kind == "SumType":
        pieces = tuple(_substitute_domain(piece, rewriter) for piece in domain.pieces)
        if all(a is b for a, b in zip(domain.pieces, pieces, strict=True)):
            return domain
        return type(domain)(pieces)
    return domain


# }}}


# {{{ utility helpers built on the visitor / folder / rewriter


def walk_terms(expr: Any) -> Iterator[Any]:
    """Yield ``expr`` and every reachable sub-term in left-to-right pre-order."""
    stack: list[Any] = [expr]
    while stack:
        node = stack.pop()
        yield node
        kids = children(node)
        if kids:
            stack.extend(reversed(kids))


class _FreeVarsVisitor(TermVisitor[None]):
    def __init__(self, found: set[str] | None = None) -> None:
        self.found: set[str] = set() if found is None else found

    def visit_Var(self, node: Any) -> None:
        self.found.add(node.name)

    def _visit_binder(self, node: Any) -> None:
        bound: set[str] = set()
        for var, domain in node.binders:
            dom_vars: set[str] = set()
            _collect_domain_free_vars(domain, var.name, dom_vars)
            if bound:
                dom_vars.difference_update(bound)
            self.found.update(dom_vars)
            bound.add(var.name)
        inner: set[str] = set()
        inner_visitor = _FreeVarsVisitor(inner)
        inner_visitor.visit(node.body)
        if node.guard is not None:
            inner_visitor.visit(node.guard)
        inner.difference_update(bound)
        self.found.update(inner)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def visit_MixedPartial(self, node: Any) -> None:
        inner: set[str] = set()
        _FreeVarsVisitor(inner).visit(node.body)
        inner.discard(node.variable.name)
        self.found.update(inner)
        self.visit(node.point)
        self.visit(node.x_order)
        self.visit(node.y_order)


def free_vars(expr: Any) -> frozenset[str]:
    """Return the names of all unbound variables in ``expr``."""
    visitor = _FreeVarsVisitor()
    visitor.visit(expr)
    return frozenset(visitor.found)


class _SubstituteRewriter(TermRewriter):
    def __init__(self, mapping: dict[str, Any]) -> None:
        self.mapping = mapping

    def visit_Var(self, node: Any) -> Any:
        return self.mapping.get(node.name, node)

    def _visit_binder(self, node: Any) -> Any:
        current = self
        new_binders: list[tuple[Any, Any]] = []
        changed = False
        for var, domain in node.binders:
            new_domain = _substitute_domain(domain, current, own=var.name)
            if new_domain is not domain:
                changed = True
            new_binders.append((var, new_domain))
            if var.name in current.mapping:
                next_map = dict(current.mapping)
                next_map.pop(var.name, None)
                current = _SubstituteRewriter(next_map)
        new_body = current.visit(node.body) if current.mapping else node.body
        new_guard = (
            None
            if node.guard is None
            else (current.visit(node.guard) if current.mapping else node.guard)
        )
        if not changed and new_body is node.body and new_guard is node.guard:
            return node
        return type(node)(tuple(new_binders), new_body, new_guard)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def visit_MixedPartial(self, node: Any) -> Any:
        if node.variable.name in self.mapping:
            body_map = dict(self.mapping)
            body_map.pop(node.variable.name, None)
            new_body = _SubstituteRewriter(body_map).visit(node.body) if body_map else node.body
        else:
            new_body = self.visit(node.body)
        new_point = self.visit(node.point)
        new_x = self.visit(node.x_order)
        new_y = self.visit(node.y_order)
        if (
            new_body is node.body
            and new_point is node.point
            and new_x is node.x_order
            and new_y is node.y_order
        ):
            return node
        return type(node)(node.variable, new_body, new_point, new_x, new_y)


def substitute_term(expr: Any, mapping: Mapping[Any, Any]) -> Any:
    """Substitute variables in ``expr`` according to ``mapping`` with structural sharing.

    Keys in ``mapping`` may be variable name strings or ``Var`` instances.
    Binders in ``Forall``, ``Exists``, ``Sum``, and ``MixedPartial`` shadow
    outer bindings of the same name; binder domains (such as ``Fin[n]`` and
    refinements) are substituted with the enclosing mapping.
    """
    if not mapping:
        return expr
    normalized: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(key, str):
            normalized[key] = value
        elif hasattr(key, "name") and isinstance(key.name, str):
            normalized[key.name] = value
        else:
            raise TypeError(
                f"substitute_term mapping keys must be variable names or Var nodes, got {key!r}"
            )
    return _SubstituteRewriter(normalized).visit(expr)


class _TermSizeFolder(TermFolder[int]):
    def combine(self, node: Any, child_results: tuple[int, ...]) -> int:
        return 1 + sum(child_results)


_TERM_SIZE = _TermSizeFolder()


def term_size(expr: Any) -> int:
    """Return the total number of AST nodes (including leaves) in ``expr``."""
    return _TERM_SIZE.visit(expr)


# }}}
