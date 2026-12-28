"""Shared low-level AST, term-inspection, and formatting helpers for core lanky modules."""

from __future__ import annotations

import dis
import functools
import inspect
import numbers
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

from lanky.visitor import TermVisitor, children

_IR_NODES_CACHE: tuple[type, type, type, type, type, type] | None = None


def _ir_nodes() -> tuple[type, type, type, type, type, type]:
    """Return ``(Term, Var, Add, Product, Call, Subscript)`` lazily to keep imports acyclic."""
    global _IR_NODES_CACHE
    if _IR_NODES_CACHE is None:
        from lanky.ir.nodes import Add, Call, Product, Subscript, Term, Var

        _IR_NODES_CACHE = (Term, Var, Add, Product, Call, Subscript)
    return _IR_NODES_CACHE

__all__ = [
    "CONSTANT_KEY",
    "affine_form",
    "affine_int",
    "affine_rational",
    "application_nodes",
    "application_spine",
    "application_spine_or_empty",
    "application_triples",
    "applications",
    "code_instructions",
    "fresh_name",
    "is_positive_literal",
    "negated_product",
    "override",
    "parens",
    "shown_value",
    "subscript_application",
    "unrefined",
]

#: Dictionary key holding the constant term in affine-form mappings.
CONSTANT_KEY = ""


@contextmanager
def override(var: ContextVar[Any], value: Any) -> Iterator[None]:
    """Temporarily set a ``ContextVar`` to ``value`` and restore it on exit."""
    token = var.set(value)
    try:
        yield
    finally:
        var.reset(token)


def unrefined(sort: Any) -> Any:
    """Strip any :class:`~lanky.prelude.Refined` wrappers from ``sort``."""
    from lanky.prelude import Refined

    while isinstance(sort, Refined):
        sort = sort.base
    return sort


def application_spine(expr: Any) -> tuple[str, tuple[Any, ...]] | None:
    """Return ``(family_name, arguments)`` for ``f(i)(j)`` or ``f[i, j]``, else ``None``."""
    _term, var_cls, _add, _prod, call_cls, sub_cls = _ir_nodes()
    arguments: tuple[Any, ...] = ()
    node = expr
    while isinstance(node, call_cls | sub_cls):
        if isinstance(node, call_cls):
            arguments = (*node.parameters, *arguments)
            node = node.function
        else:
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            arguments = (*index, *arguments)
            node = node.aggregate
    if node is expr or not isinstance(node, var_cls) or not arguments:
        return None
    return node.name, arguments


def application_spine_or_empty(expr: Any) -> tuple[str | None, tuple[Any, ...]]:
    """Return ``(family_name, arguments)`` for an application, or ``(None, ())``."""
    spine = application_spine(expr)
    return spine if spine is not None else (None, ())


def subscript_application(family: str, arguments: tuple[Any, ...]) -> Any:
    """Build ``Var(family)[arguments]`` in lanky's subscript application form."""
    from lanky.terms import Subscript, Var

    index = arguments[0] if len(arguments) == 1 else arguments
    return Subscript(Var(family), index)


def applications(term: Any) -> list[tuple[str, tuple[Any, ...]]]:
    """Return every family application ``(name, arguments)`` in ``term``, outermost first."""
    found: list[tuple[str, tuple[Any, ...]]] = []
    stack: list[Any] = [term]
    while stack:
        node = stack.pop()
        spine = application_spine(node)
        if spine is not None:
            found.append(spine)
            stack.extend(reversed(spine[1]))
            continue
        if isinstance(node, tuple):
            stack.extend(reversed(node))
        else:
            kids = children(node)
            if kids:
                stack.extend(reversed(kids))
    return found


def application_nodes(term: Any, families: Mapping[str, Any]) -> list[Any]:
    """Return application nodes in ``term`` whose head is in ``families``, outermost first."""
    found: list[Any] = []
    stack: list[Any] = [term]
    while stack:
        node = stack.pop()
        spine = application_spine(node)
        if spine is not None and spine[0] in families:
            found.append(node)
            stack.extend(spine[1])
            continue
        if isinstance(node, tuple):
            stack.extend(node)
        else:
            kids = children(node)
            if kids:
                stack.extend(kids)
    return found


class _ApplicationTriplesVisitor(TermVisitor[None]):
    """Collect ``(family, arguments, node)`` triples in pre-order."""

    def __init__(self, out: list[tuple[str, tuple[Any, ...], Any]]) -> None:
        self.out = out

    def visit(self, node: Any) -> None:
        spine = application_spine(node)
        if spine is not None:
            name, arguments = spine
            self.out.append((name, arguments, node))
            for arg in arguments:
                self.visit(arg)
            return
        super().visit(node)

    def _visit_seq(self, node: tuple[Any, ...] | list[Any]) -> None:
        for item in node:
            self.visit(item)

    visit_tuple = _visit_seq
    visit_list = _visit_seq


def application_triples(expr: Any, out: list[tuple[str, tuple[Any, ...], Any]]) -> None:
    """Append every ``(family, arguments, node)`` application under ``expr`` to ``out``."""
    _ApplicationTriplesVisitor(out).visit(expr)


def fresh_name(
    stem: str,
    used: set[str],
    *,
    start: int = 1,
    prefix: str = "",
    always_suffix: bool = False,
    mutate: bool = True,
) -> str:
    """Return a name based on ``stem`` that does not appear in ``used``."""
    if not always_suffix:
        name = f"{prefix}{stem}"
        index = start
        while name in used:
            name = f"{prefix}{stem}_{index}"
            index += 1
    else:
        index = start
        while f"{prefix}{stem}_{index}" in used:
            index += 1
        name = f"{prefix}{stem}_{index}"
    if mutate:
        used.add(name)
    return name


def negated_product(
    expr: Any,
    *,
    product_cls: type[Any] | None = None,
    allow_trailing: bool = False,
) -> Any:
    """Return ``t`` when ``expr`` is ``(-1) * t``, else ``None``."""
    _term, _var, _add, prod_cls, _call, _sub = _ir_nodes()
    target_cls = prod_cls if product_cls is None else product_cls
    if not isinstance(expr, prod_cls) or len(expr.children) < 2:
        return None
    first = expr.children[0]
    if (type(first) is int and first == -1) or (
        isinstance(first, numbers.Integral) and not isinstance(first, bool) and int(first) == -1
    ):
        rest = expr.children[1:]
        return rest[0] if len(rest) == 1 else target_cls(rest)
    if allow_trailing and len(expr.children) == 2:
        second = expr.children[1]
        if (
            (type(second) is int and second == -1)
            or (
                isinstance(second, numbers.Integral)
                and not isinstance(second, bool)
                and int(second) == -1
            )
        ):
            return first
    return None


def _is_constant_form(form: Mapping[str, Any]) -> bool:
    return len(form) == 1 or all(value == 0 for name, value in form.items() if name != CONSTANT_KEY)


_FRACTION_ZERO = Fraction(0)
_FRACTION_ONE = Fraction(1)


def affine_form(
    expr: Any,
    *,
    rational: bool = False,
    integral_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any] | None:
    """Return ``expr`` as ``{var: coeff, "": constant}``, or ``None`` if non-affine."""
    cls = type(expr)
    if cls is bool:
        return None
    if cls is int:
        return {CONSTANT_KEY: Fraction(expr) if rational else expr}
    if rational:
        if cls is Fraction:
            return {CONSTANT_KEY: expr}
        if isinstance(expr, int | Fraction) and not isinstance(expr, bool):
            return {CONSTANT_KEY: Fraction(expr)}
    else:
        coerced = integral_fn(expr) if integral_fn is not None else expr
        if type(coerced) is int:
            return {CONSTANT_KEY: coerced}
        if isinstance(coerced, numbers.Integral) and not isinstance(coerced, bool):
            return {CONSTANT_KEY: int(coerced)}

    zero: Any = _FRACTION_ZERO if rational else 0
    one: Any = _FRACTION_ONE if rational else 1
    _term, var_cls, add_cls, prod_cls, _call, _sub = _ir_nodes()
    if isinstance(expr, var_cls):
        return {CONSTANT_KEY: zero, expr.name: one}
    if isinstance(expr, add_cls):
        total: dict[str, Any] = {CONSTANT_KEY: zero}
        for child in expr.children:
            part = affine_form(child, rational=rational, integral_fn=integral_fn)
            if part is None:
                return None
            for name, value in part.items():
                total[name] = total.get(name, zero) + value
        return total
    if isinstance(expr, prod_cls):
        total = {CONSTANT_KEY: one}
        for child in expr.children:
            part = affine_form(child, rational=rational, integral_fn=integral_fn)
            if part is None:
                return None
            if _is_constant_form(total):
                scale = total[CONSTANT_KEY]
                total = {name: value * scale for name, value in part.items()}
            elif _is_constant_form(part):
                scale = part[CONSTANT_KEY]
                total = {name: value * scale for name, value in total.items()}
            else:
                return None
        return total
    return None


def affine_int(
    expr: Any, *, integral_fn: Callable[[Any], Any] | None = None
) -> dict[str, int] | None:
    """Integer affine form ``{var: int, "": int}``, or ``None``."""
    return affine_form(expr, rational=False, integral_fn=integral_fn)


def affine_rational(expr: Any) -> dict[str, Fraction] | None:
    """Exact rational affine form ``{var: Fraction, "": Fraction}``, or ``None``."""
    return affine_form(expr, rational=True)


def is_positive_literal(expr: Any, *, integer_only: bool = False) -> bool:
    """Whether ``expr`` is a positive numeric literal (excluding ``bool``)."""
    cls = type(expr)
    if cls is int:
        return expr > 0
    if cls is bool or isinstance(expr, bool):
        return False
    if integer_only:
        if cls is Fraction or isinstance(expr, Fraction):
            return expr.denominator == 1 and expr.numerator > 0
        return isinstance(expr, int) and expr > 0
    if cls is float or cls is Fraction:
        return expr > 0
    return isinstance(expr, int | float | Fraction) and expr > 0


@functools.lru_cache(maxsize=1024)
def code_instructions(code: Any) -> tuple[tuple[Any, ...], dict[int, int]]:
    """Return ``(instructions, {offset: index})`` for a Python code object."""
    listing = tuple(dis.get_instructions(code))
    return listing, {instruction.offset: index for index, instruction in enumerate(listing)}


def parens(text: str, inner: int, outer: int) -> str:
    """Parenthesize ``text`` when ``inner`` binds more loosely than ``outer``."""
    return f"({text})" if inner < outer else text


def shown_value(
    value: Any,
    *,
    max_len: int | None = None,
    elide_generators: bool = False,
) -> str:
    """Format a value or term for messages, honoring ``.shown()`` and rendering terms."""
    if elide_generators and inspect.isgenerator(value):
        return "(... for ...)"
    shown = getattr(value, "shown", None)
    if callable(shown):
        text = str(shown())
    elif isinstance(value, _ir_nodes()[0]):
        from lanky.ir.pretty import render

        text = render(value)
    else:
        text = repr(value)
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text
