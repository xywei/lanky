"""Sort/number-kind inference and branch-cut side-condition helpers for Lean printing."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from lanky.backends.lean.printer_core import (
    _CUT_FUNCTIONS,
    _KIND_RANK,
    _PROP_TYPES,
    UnsupportedTerm,
    _integral,
    _node_children,
    _node_type,
    _OffTheCut,
    _spine,
    _Types,
    _unrefined,
)
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Abs,
    Add,
    BuiltinName,
    Call,
    Comparison,
    Dim,
    Elementary,
    Exists,
    Extremum,
    FloorDiv,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    MixedPartial,
    OpaqueCall,
    Power,
    Product,
    Quotient,
    Remainder,
    Subscript,
    Sum,
    Term,
    Var,
    free_variables,
    render,
    structurally_equal,
)

_PARTS = {
    "real": "Complex.re",
    "imag": "Complex.im",
    "conj": "starRingEnd",
}


def _application_type(expr: Any, types: _Types) -> Any:
    found = _spine(expr)
    if found is None:
        return None
    name, arguments = found
    current = types.get(name)
    if current is None:
        return None
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return None
        current = base.codomain
    return current


def _sort_kind(obj: Any) -> str:
    base = _unrefined(obj)
    if type(base) is Sort:
        name = base.name
        if name in ("Real", "Complex"):
            return name
        if name in ("Bool", "Prop"):
            return "Prop"
    return "Int"


def _widest_pair(a: str, b: str) -> str:
    ra = _KIND_RANK.get(a, -1)
    rb = _KIND_RANK.get(b, -1)
    if ra < 0 and rb < 0:
        return "Int"
    return a if ra >= rb else b


def _kind(expr: Any, types: _Types) -> str:
    """Numeric kind of ``expr`` (``Int``, ``Real``, ``Complex``, or ``Prop``)."""
    t = _node_type(expr)
    if t is int:
        return "Int"
    if t is Var or t is Dim or t is BuiltinName:
        return _sort_kind(types.get(expr.name))
    if t is Subscript or t is Call:
        return _sort_kind(_application_type(expr, types))
    if t is Add or t is Product:
        best = -1
        best_kind = "Int"
        for child in expr.children:
            k = _kind(child, types)
            r = _KIND_RANK.get(k, -1)
            if r > best:
                best = r
                best_kind = k
                if best == 2:
                    return "Complex"
        return best_kind
    if t is FloorDiv or t is Remainder:
        return "Int"
    if t is Power:
        k = _kind(expr.base, types)
        return k if k in _KIND_RANK else "Int"
    if t is Quotient:
        inner_k = _widest_pair(_kind(expr.numerator, types), _kind(expr.denominator, types))
        return _widest_pair("Real", inner_k)
    if t is float:
        return "Real"
    if t is Fraction:
        return "Int" if expr.denominator == 1 else "Real"
    if t is complex:
        return "Complex"
    if t is bool:
        return "Prop"
    if t in _PROP_TYPES or t is _OffTheCut:
        return "Prop"
    if t is Sum:
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
        return _kind(expr.body, inner)
    if t is Abs:
        return "Int" if _kind(expr.operand, types) == "Int" else "Real"
    if t is Elementary:
        argument = _kind(expr.argument, types)
        if expr.function in _PARTS:
            return argument if (expr.function == "conj" or argument != "Complex") else "Real"
        return "Complex" if argument == "Complex" else "Real"
    if t is Extremum:
        best = -1
        best_kind = "Int"
        for arg in expr.arguments:
            k = _kind(arg, types)
            r = _KIND_RANK.get(k, -1)
            if r > best:
                best, best_kind = r, k
        return best_kind
    if t is OpaqueCall:
        return _sort_kind(expr.symbol.signature.entries)
    if t is MixedPartial:
        return "Real"
    if isinstance(expr, Var):
        return _sort_kind(types.get(expr.name))
    if isinstance(expr, Call | Subscript):
        return _sort_kind(_application_type(expr, types))
    if isinstance(expr, int):
        return "Int"
    if isinstance(expr, Fraction | float):
        return "Int" if isinstance(expr, Fraction) and expr.denominator == 1 else "Real"
    if isinstance(expr, complex):
        return "Complex"
    return "Int"


def _require_integers(expr: FloorDiv | Remainder, types: _Types) -> None:
    for operand in (expr.numerator, expr.denominator):
        kind = _kind(operand, types)
        if kind != "Int":
            raise UnsupportedTerm(
                f"{render(expr)} is floor division or a remainder of a {kind} "
                f"operand ({render(operand)}), which Python computes in floating "
                "point and Lean's Int.fdiv and Int.fmod do not take"
            )


def _require_integer_bound(domain: FinType, types: _Types) -> None:
    kind = _kind(domain.bound, types)
    if kind != "Int":
        raise UnsupportedTerm(
            f"{domain} has a {kind} bound, which Python truncates to an integer "
            "and Lean would compare the index with as it stands"
        )


def _exp_of_complex_log(expr: Elementary, types: _Types) -> bool:
    return (
        expr.function == "exp"
        and isinstance(expr.argument, Elementary)
        and expr.argument.function == "log"
        and _kind(expr.argument.argument, types) == "Complex"
    )


def _literal_on_the_cut(function: str, argument: Any) -> bool:
    if function not in _CUT_FUNCTIONS or not isinstance(argument, complex) or argument.imag != 0:
        return False
    return argument.real <= 0 if function == "log" else argument.real < 0


def _side_conditions(term: Any, types: _Types | None = None) -> list[Any]:
    """Branch-cut side conditions ensuring complex operations match Python."""
    found: list[Any] = []
    _collect_cuts(term, (), _free_scope(term) if types is None else types, found)
    return found


def _collect_cuts(
    expr: Any,
    context: tuple[tuple[Any, Any], ...],
    types: _Types,
    found: list[Any],
) -> None:
    if isinstance(expr, Forall | Exists | Sum):
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
            _refuse_cuts_in_domain(var, domain, inner)
        if expr.guard is not None:
            _collect_cuts(expr.guard, (*context, (expr.binders, None)), inner, found)
        if isinstance(expr, Exists):
            conditions: list[Any] = []
            _collect_cuts(expr.body, (), inner, conditions)
            if conditions:
                safe = conditions[0] if len(conditions) == 1 else LogicalAnd(tuple(conditions))
                every = Forall(expr.binders, safe, expr.guard)
                witness = Exists(expr.binders, LogicalAnd((safe, expr.body)), expr.guard)
                _add_condition(LogicalOr((every, witness)), context, found)
        else:
            _collect_cuts(expr.body, (*context, (expr.binders, expr.guard)), inner, found)
        return
    if isinstance(expr, LogicalAnd | LogicalOr):
        prior = context
        for child in expr.children:
            _collect_cuts(child, prior, types, found)
            needed = child if isinstance(expr, LogicalAnd) else LogicalNot(child)
            prior = (*prior, ((), needed))
        return
    if not isinstance(expr, Term):
        return
    if isinstance(expr, Elementary):
        if _exp_of_complex_log(expr, types):
            argument = expr.argument.argument
            if not isinstance(_integral(argument), int | float | Fraction | complex):
                _add_condition(Comparison(argument, "!=", 0), context, found)
            _collect_cuts(argument, context, types, found)
            return
        if (
            expr.function in _CUT_FUNCTIONS
            and not isinstance(_integral(expr.argument), int | float | Fraction | complex)
            and _kind(expr.argument, types) == "Complex"
        ):
            _add_condition(_OffTheCut(expr.function, expr.argument), context, found)
    for child in _node_children(expr):
        _collect_cuts(child, context, types, found)


def _add_condition(
    condition: Any, context: tuple[tuple[Any, Any], ...], found: list[Any]
) -> None:
    for binders, guard in reversed(context):
        condition = Forall(binders, condition, guard)
    if not any(structurally_equal(condition, seen) for seen in found):
        found.append(condition)


def _refuse_cuts_in_domain(var: Var, domain: Any, types: _Types) -> None:
    for node in _domain_terms(domain):
        found: list[Any] = []
        _collect_cuts(node, (), types, found)
        if found:
            raise UnsupportedTerm(
                f"the domain of {var.name} ({domain}) takes a complex logarithm or "
                "square root, which lanky cannot keep off its branch cut there"
            )


def _domain_terms(domain: Any) -> list[Any]:
    t = type(domain)
    if t is Sort:
        return []
    if t is Refined:
        return [*_domain_terms(domain.base), *domain.props]
    if t is FinType:
        return [domain.bound]
    if t is FnType:
        return [*_domain_terms(domain.domain), *_domain_terms(domain.codomain)]
    return []


def elementary_arguments(term: Any) -> list[tuple[Elementary, str]]:
    """Every ``exp``, ``log``, and ``sqrt`` in ``term`` with its argument's numeric kind."""
    found: list[tuple[Elementary, str]] = []
    _walk_elementary(term, _free_scope(term), found)
    return found


def _walk_elementary(expr: Any, types: _Types, found: list[tuple[Elementary, str]]) -> None:
    if isinstance(expr, Forall | Exists | Sum):
        inner = dict(types)
        for var, domain in expr.binders:
            inner[var.name] = domain
            for node in _domain_terms(domain):
                _walk_elementary(node, inner, found)
        for part in (expr.guard, expr.body):
            _walk_elementary(part, inner, found)
        return
    if not isinstance(expr, Term):
        return
    if isinstance(expr, Elementary):
        found.append((expr, _kind(expr.argument, types)))
    for child in _node_children(expr):
        _walk_elementary(child, types, found)


def _free_scope(term: Any) -> dict[str, Any]:
    return dict.fromkeys(sorted(free_variables(term)))
