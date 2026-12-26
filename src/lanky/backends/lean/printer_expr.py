"""Expression, proposition, and Mathlib-dialect rendering to Lean 4 source."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import is_positive_literal
from lanky._term_ops import parens as _parens
from lanky.backends.lean.printer_checks import _affine, check_applications
from lanky.backends.lean.printer_core import (
    _ADD,
    _AND,
    _APP,
    _ARROW,
    _ATOM,
    _CMP,
    _CUT_FUNCTIONS,
    _FIELDS,
    _KIND_RANK,
    _MATHLIB_SORT_NAMES,
    _MUL,
    _NOT,
    _NUMBER_KINDS,
    _OR,
    _POW,
    _POWER_TYPES,
    _PROP_TYPES,
    _QUANT,
    ROOT_NAMES,
    UnsupportedTerm,
    _analyze,
    _in_mathlib,
    _integral,
    _lean_type,
    _names_of,
    _node_children,
    _node_type,
    _OffTheCut,
    _shadowing,
    _spine,
    _Types,
    _unrefined,
    dialect,
    global_name,
    is_natural,
    lean_identifier,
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
    HasSum,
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
    Var,
    conjuncts,
    free_variables,
    render,
    structurally_equal,
)


def domain_guards(
    var: Var, domain: Any, types: _Types | None = None, mathlib: bool | None = None
) -> list[str]:
    """The propositions a binder's domain imposes on its variable."""
    with dialect(mathlib):
        return _domain_guards(var, domain, types or {})


def _domain_guards(
    var: Var, domain: Any, types: _Types, outer: int = _ARROW + 1
) -> list[str]:
    t = type(domain)
    if t is Sort:
        if domain.name == "Nat":
            return [f"0 ≤ {lean_identifier(var.name)}"]
        return []
    if t is FinType:
        if _in_mathlib():
            _require_integer_bound(domain, types)
        name = lean_identifier(var.name)
        return [f"0 ≤ {name}", f"{name} < {_render(domain.bound, _CMP + 1, types)}"]
    if t is Refined:
        inner = {**types, var.name: domain}
        return _domain_guards(var, domain.base, types, outer) + [
            _render_prop(p, outer, inner) for p in domain.props
        ]
    return []


# }}}


# {{{ expressions

_RELATIONS = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


def _render_number(value: Any) -> str:
    t = type(value)
    if t is int:
        return str(value)
    if t is bool:
        return "true" if value else "false"
    if _in_mathlib() and t in (Fraction, float, complex):
        return _field_literal(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if _in_mathlib() and isinstance(value, Fraction | float | complex):
        return _field_literal(value)
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        raise UnsupportedTerm(
            f"the rational literal {value} needs a field, which is Mathlib"
        )
    if isinstance(value, float):
        raise UnsupportedTerm(
            f"the floating-point literal {value} has no core-Lean sort (Real needs Mathlib)"
        )
    raise UnsupportedTerm(f"cannot print the literal {value!r} in Lean")


def _rational_text(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator} / {value.denominator}"


def _exact(value: float) -> Fraction:
    if value != value or value in (float("inf"), float("-inf")):
        raise UnsupportedTerm(f"the floating-point value {value} is not a real number")
    return Fraction(value)


def _field_literal(value: Fraction | float | complex) -> str:
    if isinstance(value, complex):
        real, imaginary = _exact(value.real), _exact(value.imag)
        sign = "-" if imaginary < 0 else "+"
        return (
            f"({_rational_text(real)} {sign} {_rational_text(abs(imaginary))} "
            f"* {global_name('Complex.I')} : ℂ)"
        )
    if isinstance(value, float):
        value = _exact(value)
    return f"({_rational_text(value)} : ℝ)"


def _negated(child: Any) -> tuple[bool, Any] | None:
    """Recognize ``(-1) * x`` or a negative integer literal for subtraction printing."""
    child = _integral(child)
    t = type(child)
    if t is int:
        return (True, -child) if child < 0 else None
    if t is Product or isinstance(child, prim.Product):
        if child.children:
            first = _integral(child.children[0])
            if type(first) is int and first == -1:
                rest = child.children[1:]
                return (True, rest[0] if len(rest) == 1 else prim.Product(rest))
    elif isinstance(child, int) and not isinstance(child, bool) and child < 0:
        return True, -child
    return None


def _render_sum(expr: prim.Sum, types: _Types) -> str:
    parts = []
    for position, child in enumerate(expr.children):
        negation = _negated(child)
        if negation is None:
            text = _render(child, _ADD, types)
            parts.append(text if position == 0 else f" + {text}")
        else:
            text = _render(negation[1], _MUL, types)
            parts.append(f"-{text}" if position == 0 else f" - {text}")
    return "".join(parts)


def _is_positive_literal(expr: Any) -> bool:
    return is_positive_literal(expr, integer_only=True)


def _render_division(expr: prim.FloorDiv | prim.Remainder, outer: int, types: _Types) -> str:
    floor = isinstance(expr, prim.FloorDiv)
    in_mathlib = _in_mathlib()
    if in_mathlib:
        _require_integers(expr, types)
    if _is_positive_literal(expr.denominator):
        symbol = "/" if floor else "%"
        text = (
            f"{_render(expr.numerator, _MUL, types)} {symbol} "
            f"{_render(expr.denominator, _MUL + 1, types)}"
        )
        if in_mathlib:
            return f"({text} : ℤ)"
        return _parens(text, _MUL, outer)
    function = global_name("Int.fdiv" if floor else "Int.fmod")
    text = (
        f"{function} {_render(expr.numerator, _ATOM, types)} "
        f"{_render(expr.denominator, _ATOM, types)}"
    )
    return _parens(text, _APP, outer)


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


def _application_text(expr: prim.Call | prim.Subscript, types: _Types) -> str:
    if isinstance(expr, prim.Call):
        head, arguments = expr.function, tuple(expr.parameters)
    else:
        head = expr.aggregate
        arguments = expr.index if type(expr.index) is tuple else (expr.index,)
    args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
    return f"{_render(head, _APP, types)} {args}"


def _render_exponent(expr: Any, types: _Types) -> str:
    expr = _integral(expr)
    if type(expr) is int and expr >= 0:
        return str(expr)
    if isinstance(expr, int) and not isinstance(expr, bool) and expr >= 0:
        return str(expr)
    if isinstance(expr, prim.Variable) and is_natural(types.get(expr.name)):
        return f"{lean_identifier(expr.name)}.toNat"
    if isinstance(expr, prim.Call | prim.Subscript) and is_natural(_application_type(expr, types)):
        return _application_text(expr, types)
    form = _affine(expr)
    if (
        form is not None
        and all(coefficient >= 0 for coefficient in form.values())
        and all(is_natural(types.get(name)) for name in _names_of(expr))
    ):
        value = _render(expr, _QUANT, types)
        if _closed_arithmetic(expr):
            value = f"{value} : {global_name('Int')}"
        return f"({value}).toNat"
    shown_natural = _PROOF_EXPONENTS.get()
    if shown_natural is not None and shown_natural(expr):
        return f"({_render(expr, _QUANT, types)}).toNat"
    raise UnsupportedTerm(
        f"the exponent {render(expr)} is not known to be natural: Lean's ^ on Int "
        "takes a Nat, and a negative exponent is a float in Python"
    )


_PROOF_EXPONENTS: ContextVar[Any] = ContextVar("lanky_lean_proof_exponents", default=None)


@contextmanager
def proof_exponents(shown_natural: Any) -> Iterator[None]:
    """Print an exponent ``shown_natural`` says is natural as ``(e).toNat``, inside a step."""
    token = _PROOF_EXPONENTS.set(shown_natural)
    try:
        yield
    finally:
        _PROOF_EXPONENTS.reset(token)


def _render_base(expr: Any, types: _Types) -> str:
    expr = _integral(expr)
    if (type(expr) is int) or (isinstance(expr, int) and not isinstance(expr, bool)):
        return f"({expr} : {global_name('Int')})"
    if _closed_arithmetic(expr):
        return f"({_render(expr, _QUANT, types)} : {global_name('Int')})"
    return _render(expr, _POW + 1, types)


# {{{ the Mathlib dialect: kinds of number, and what only it prints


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
    if t is Var or t is prim.Variable or t is Dim or t is BuiltinName:
        return _sort_kind(types.get(expr.name))
    if t is Subscript or t is Call or t is prim.Subscript or t is prim.Call:
        return _sort_kind(_application_type(expr, types))
    if t is Add or t is Product or t is prim.Sum or t is prim.Product:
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
    if t is FloorDiv or t is Remainder or t is prim.FloorDiv or t is prim.Remainder:
        return "Int"
    if t is Power or t is prim.Power:
        k = _kind(expr.base, types)
        return k if k in _KIND_RANK else "Int"
    if t is Quotient or t is prim.Quotient:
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
    if isinstance(expr, prim.Variable):
        return _sort_kind(types.get(expr.name))
    if isinstance(expr, prim.Call | prim.Subscript):
        return _sort_kind(_application_type(expr, types))
    if isinstance(expr, int):
        return "Int"
    if isinstance(expr, Fraction | float):
        return "Int" if isinstance(expr, Fraction) and expr.denominator == 1 else "Real"
    if isinstance(expr, complex):
        return "Complex"
    return "Int"


def _require_integers(expr: prim.FloorDiv | prim.Remainder, types: _Types) -> None:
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


def _render_quotient(expr: prim.Quotient, outer: int, types: _Types) -> str:
    kind = _widest_pair(_kind(expr.numerator, types), _kind(expr.denominator, types))
    text = (
        f"({_render(expr.numerator, _QUANT, types)} : {_FIELDS[kind]}) / "
        f"{_render(expr.denominator, _MUL + 1, types)}"
    )
    return _parens(text, _MUL, outer)


def _render_abs(expr: Abs, types: _Types) -> str:
    inner = _render(expr.operand, _QUANT, types)
    if _closed_arithmetic(expr.operand):
        return f"|({inner} : ℤ)|"
    if _kind(expr.operand, types) == "Complex":
        return f"‖{inner}‖"
    if "|" in inner:
        inner = f"({inner})"
    return f"|{inner}|"


def _render_extremum(expr: Extremum, outer: int, types: _Types) -> str:
    if expr.function not in ("max", "min") or len(expr.arguments) < 2:
        raise UnsupportedTerm(f"{render(expr)} is no max or min of two or more values")
    if any(_kind(argument, types) == "Complex" for argument in expr.arguments):
        raise UnsupportedTerm(
            f"{render(expr)} compares complex numbers, which have no order, as in Python"
        )
    first, *rest = expr.arguments
    text = _render(first, _ATOM, types)
    for index, argument in enumerate(rest):
        text = f"{expr.function} {text} {_render(argument, _ATOM, types)}"
        if index < len(rest) - 1:
            text = f"({text})"
    return _parens(text, _APP, outer)


_ELEMENTARY = {
    "exp": ("Real.exp", "Complex.exp"),
    "log": ("Real.log", "Complex.log"),
    "sqrt": ("Real.sqrt", "Complex.sqrt"),
}

_PARTS = {
    "real": "Complex.re",
    "imag": "Complex.im",
    "conj": "starRingEnd",
}


def _render_elementary(expr: Elementary, outer: int, types: _Types) -> str:
    if expr.function in _PARTS:
        return _render_part(expr, outer, types)
    if expr.function not in _ELEMENTARY:
        raise UnsupportedTerm(
            f"{render(expr)} applies {expr.function!r}, which lanky does not print"
        )
    real, complex_ = _ELEMENTARY[expr.function]
    is_complex = _kind(expr.argument, types) == "Complex"
    if _exp_of_complex_log(expr, types):
        argument = expr.argument.argument
        if not isinstance(argument, complex) or argument != 0:
            logged = f"{global_name('Complex.log')} {_render(argument, _ATOM, types)}"
            return _parens(f"{global_name('Complex.exp')} ({logged})", _APP, outer)
    if is_complex and _literal_on_the_cut(expr.function, expr.argument):
        kind, axis = _CUT_FUNCTIONS[expr.function]
        raise UnsupportedTerm(
            f"{render(expr)} is a complex {kind} on its branch cut, {axis}, where "
            "Python and Lean do not agree: cmath picks a side of the cut by the "
            "sign of a zero imaginary part, or has no value at all, and Lean's "
            "complex numbers have no signed zero"
        )
    name = complex_ if is_complex else real
    return _parens(f"{global_name(name)} {_render(expr.argument, _ATOM, types)}", _APP, outer)


def _render_defined(expr: OpaqueCall, outer: int, types: _Types) -> str:
    name = global_name(expr.symbol.lean_name)
    if not expr.arguments:
        return name
    if any(_kind(argument, types) not in ("Int", "Real") for argument in expr.arguments):
        raise UnsupportedTerm(f"{render(expr)}: {expr.symbol.name} takes real numbers")
    given = " ".join(_render(argument, _ATOM, types) for argument in expr.arguments)
    return _parens(f"{name} {given}", _APP, outer)


def _render_part(expr: Elementary, outer: int, types: _Types) -> str:
    kind = _kind(expr.argument, types)
    argument = expr.argument
    family = isinstance(argument, prim.Variable) and isinstance(
        _unrefined(types.get(argument.name)), FnType
    )
    if kind not in _NUMBER_KINDS or family:
        raise UnsupportedTerm(
            f"{render(expr)} takes a part of {render(argument)}, which is not a "
            "number; Python's real, imag and conj take numbers only"
        )
    if kind != "Complex":
        if expr.function == "imag":
            return f"(0 : {'ℤ' if kind == 'Int' else 'ℝ'})"
        return _render(expr.argument, outer, types)
    rendered = _render(expr.argument, _ATOM, types)
    if expr.function == "conj":
        return _parens(f"({global_name('starRingEnd')} ℂ) {rendered}", _APP, outer)
    return _parens(f"{global_name(_PARTS[expr.function])} {rendered}", _APP, outer)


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



def _render_off_the_cut(expr: _OffTheCut, outer: int, types: _Types) -> str:
    argument = _render(expr.argument, _ATOM, types)
    relation = "<" if expr.function == "log" else "≤"
    text = (
        f"0 {relation} {global_name('Complex.re')} {argument} ∨ "
        f"{global_name('Complex.im')} {argument} ≠ 0"
    )
    return _parens(text, _OR, outer)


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
                safe = conditions[0] if len(conditions) == 1 else prim.LogicalAnd(tuple(conditions))
                every = Forall(expr.binders, safe, expr.guard)
                witness = Exists(expr.binders, prim.LogicalAnd((safe, expr.body)), expr.guard)
                _add_condition(prim.LogicalOr((every, witness)), context, found)
        else:
            _collect_cuts(expr.body, (*context, (expr.binders, expr.guard)), inner, found)
        return
    if isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
        prior = context
        for child in expr.children:
            _collect_cuts(child, prior, types, found)
            needed = child if isinstance(expr, prim.LogicalAnd) else prim.LogicalNot(child)
            prior = (*prior, ((), needed))
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    if isinstance(expr, Elementary):
        if _exp_of_complex_log(expr, types):
            argument = expr.argument.argument
            if not isinstance(_integral(argument), int | float | Fraction | complex):
                _add_condition(prim.Comparison(argument, "!=", 0), context, found)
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
    if not isinstance(expr, prim.ExpressionNode):
        return
    if isinstance(expr, Elementary):
        found.append((expr, _kind(expr.argument, types)))
    for child in _node_children(expr):
        _walk_elementary(child, types, found)



def _render_reduction(expr: Sum, outer: int, types: _Types) -> str:
    layers = [dict(types)]
    for var, domain in expr.binders:
        if not isinstance(_unrefined(domain), FinType):
            raise UnsupportedTerm(
                f"{render(expr)} sums over {domain}, which is not a Fin: Mathlib's "
                "∑ is over a finite set, and the sum has no finite extent"
            )
        layers.append({**layers[-1], var.name: domain})
    inner = layers[-1]
    if _closed_arithmetic(expr.body):
        text = f"({_render(expr.body, _QUANT, inner)} : ℤ)"
    else:
        text = _render(expr.body, _ADD + 1, inner)
    guards = list(conjuncts(expr.guard))
    ico = global_name("Finset.Ico")
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        base = _unrefined(domain)
        _require_integer_bound(base, layers[position])
        bound = _render(base.bound, _ATOM, layers[position])
        conditions: list[str] = []
        refined = domain
        while isinstance(refined, Refined):
            conditions = [
                _render_prop(p, _AND + 1, layers[position + 1]) for p in refined.props
            ] + conditions
            refined = refined.base
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, _AND + 1, inner) for guard in guards]
        condition = f" with {' ∧ '.join(conditions)}" if conditions else ""
        text = f"∑ {lean_identifier(var.name)} ∈ {ico} (0 : ℤ) {bound}{condition}, {text}"
    return _parens(text, _QUANT, outer)


# }}}


def _render_quantifier(expr: Forall | Exists, outer: int, types: _Types) -> str:
    universal = type(expr) is Forall
    word = "∀" if universal else "∃"
    joiner = "→" if universal else "∧"
    condition_outer = _ARROW + 1 if universal else _AND + 1
    guards = list(conjuncts(expr.guard))
    if not expr.binders:
        if not guards:
            return _render_prop(expr.body, outer, types)
        text = _render_prop(expr.body, _ARROW if universal else _AND + 1, types)
        for guard in reversed(guards):
            text = f"{_render_prop(guard, condition_outer, types)} {joiner} {text}"
        return _parens(text, _ARROW if universal else _AND, outer)
    layers = [dict(types)]
    for var, domain in expr.binders:
        layers.append({**layers[-1], var.name: domain})
    inner = layers[-1]
    text = _render_prop(expr.body, _QUANT if universal else _AND + 1, inner)
    for position in reversed(range(len(expr.binders))):
        var, domain = expr.binders[position]
        conditions = _domain_guards(var, domain, layers[position], condition_outer)
        if position == len(expr.binders) - 1:
            conditions += [_render_prop(guard, condition_outer, inner) for guard in guards]
        for condition in reversed(conditions):
            text = f"{condition} {joiner} {text}"
        text = f"{word} {lean_identifier(var.name)} : {_lean_type(domain)}, {text}"
    return _parens(text, _QUANT, outer)


def _render_prop(expr: Any, outer: int, types: _Types) -> str:
    if type(expr) is bool:
        return global_name("True" if expr else "False")
    return _render(expr, outer, types)


def _render_mixed_partial(expr: MixedPartial, outer: int, types: _Types) -> str:
    from lanky.prelude import Complex

    if not _in_mathlib():
        raise UnsupportedTerm("mixed partial derivatives need Mathlib's iteratedFDeriv")
    inner = {**types, expr.variable.name: Complex}
    if _kind(expr.body, inner) not in ("Real", "Int") or _kind(expr.point, types) == "Prop":
        raise UnsupportedTerm("mixed_partial expects a real-valued scalar field on the plane")
    if _kind(expr.x_order, types) != "Int" or _kind(expr.y_order, types) != "Int":
        raise UnsupportedTerm("mixed_partial needs nonnegative integer orders")
    x = _render_exponent(expr.x_order, types)
    y = _render_exponent(expr.y_order, types)
    body = _render(expr.body, _QUANT, inner)
    field = f"(fun {lean_identifier(expr.variable.name)} : ℂ => ({body} : ℝ))"
    directions = (
        f"{global_name('Fin.append')} (fun _ : {global_name('Fin')} ({x}) => (1 : ℂ)) "
        f"(fun _ : {global_name('Fin')} ({y}) => {global_name('Complex.I')})"
    )
    return _parens(
        f"{global_name('iteratedFDeriv')} ℝ ({x} + {y}) {field} "
        f"({_render(expr.point, _QUANT, types)} : ℂ) ({directions})",
        _APP,
        outer,
    )


def _render_has_sum(expr: HasSum, outer: int, types: _Types) -> str:
    from lanky.prelude import Nat

    series = expr.series
    if not _in_mathlib():
        raise UnsupportedTerm("series convergence needs Mathlib's HasSum")
    if (
        not isinstance(series, Sum)
        or len(series.binders) != 1
        or series.binders[0][1] is not Nat
        or series.guard is not None
    ):
        raise UnsupportedTerm("HasSum requires an unguarded series over Nat")
    var, domain = series.binders[0]
    name = lean_identifier(var.name)
    inner = {**types, var.name: domain}
    kinds = (_kind(series.body, inner), _kind(expr.limit, types))
    if "Prop" in kinds:
        raise UnsupportedTerm("a series and its limit must have numeric values")
    scalar = "ℂ" if "Complex" in kinds else "ℝ"
    body = _render(series.body, _QUANT, inner)
    limit = _render(expr.limit, _QUANT, types)
    return _parens(
        f"{global_name('HasSum')} (fun {name} : {global_name('Nat')} => "
        f"let {name} : {global_name('Int')} := {global_name('Int.ofNat')} {name}; "
        f"({body} : {scalar})) ({limit} : {scalar})",
        _APP,
        outer,
    )


def _render_comparison(expr: prim.Comparison, outer: int, types: _Types) -> str:
    relation = _RELATIONS.get(expr.operator)
    if relation is None:
        raise UnsupportedTerm(f"unknown comparison operator {expr.operator!r}")
    if (
        _in_mathlib()
        and expr.operator not in ("==", "!=")
        and "Complex" in (_kind(expr.left, types), _kind(expr.right, types))
    ):
        raise UnsupportedTerm(
            f"{render(expr)} orders complex numbers, which Python refuses "
            "and Mathlib orders only under a scoped instance"
        )
    left = _render(expr.left, _CMP + 1, types)
    if _closed_arithmetic(expr.left) and _closed_arithmetic(expr.right):
        left = f"({_render(expr.left, _QUANT, types)} : {global_name('Int')})"
    text = f"{left} {relation} {_render(expr.right, _CMP + 1, types)}"
    return _parens(text, _CMP, outer)


def _render_app(expr: prim.Call | prim.Subscript, outer: int, types: _Types) -> str:
    t = type(expr)
    if t is Subscript or t is prim.Subscript:
        head = expr.aggregate
        idx = expr.index
        arguments = idx if type(idx) is tuple else (idx,)
    elif t is Call or t is prim.Call:
        head = expr.function
        arguments = expr.parameters
    elif isinstance(expr, prim.Call):
        head, arguments = expr.function, tuple(expr.parameters)
    else:
        head = expr.aggregate
        arguments = expr.index if type(expr.index) is tuple else (expr.index,)
    if type(head) is Var:
        args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
        text = f"{lean_identifier(head.name)} {args}"
        cur = types.get(head.name)
        if cur is not None:
            for _ in arguments:
                base = _unrefined(cur)
                if type(base) is not FnType:
                    cur = None
                    break
                cur = base.codomain
            if cur is not None and is_natural(cur):
                return f"({text} : {global_name('Int')})"
        return _parens(text, _APP, outer)
    args = " ".join(_render(arg, _ATOM, types) for arg in arguments)
    text = f"{_render(head, _APP, types)} {args}"
    if is_natural(_application_type(expr, types)):
        return f"({text} : {global_name('Int')})"
    return _parens(text, _APP, outer)


def _render_literal(expr: Any, outer: int, types: _Types) -> str:
    expr = _integral(expr)
    text = _render_number(expr)
    if type(expr) is bool and text in types:
        text = global_name(f"Bool.{text}")
    atomic = text.startswith("(") or not _is_negative(expr)
    return _parens(text, _ATOM if atomic else _ADD, outer)


def _render(expr: Any, outer: int, types: _Types) -> str:
    """Print ``expr`` as Lean source, parenthesized for precedence ``outer``."""
    t = _node_type(expr)
    if t is Var or t is prim.Variable or t is Dim or t is BuiltinName:
        return lean_identifier(expr.name)
    if t is int:
        text = str(expr)
        return _parens(text, _ATOM if expr >= 0 else _ADD, outer)
    if t is Subscript or t is Call or t is prim.Subscript or t is prim.Call:
        return _render_app(expr, outer, types)
    if t is Product or t is prim.Product:
        return _parens(" * ".join(_render(c, _MUL + 1, types) for c in expr.children), _MUL, outer)
    if t is Add or t is prim.Sum:
        return _parens(_render_sum(expr, types), _ADD, outer)
    if t is Comparison or t is prim.Comparison:
        return _render_comparison(expr, outer, types)
    if t is Power or t is prim.Power:
        text = f"{_render_base(expr.base, types)} ^ {_render_exponent(expr.exponent, types)}"
        return _parens(text, _POW, outer)
    if t is FloorDiv or t is Remainder or t is prim.FloorDiv or t is prim.Remainder:
        return _render_division(expr, outer, types)
    if t is Quotient or t is prim.Quotient:
        if _in_mathlib():
            return _render_quotient(expr, outer, types)
        raise UnsupportedTerm(
            "true division needs a field, which is Mathlib; use // for the "
            "floor division Nat and Int have"
        )
    if t is Sum:
        if _in_mathlib():
            return _render_reduction(expr, outer, types)
        raise UnsupportedTerm(
            "a reduction needs Finset.sum, which is Mathlib; core Lean cannot state it"
        )
    if t is Forall or t is Exists:
        return _render_quantifier(expr, outer, types)
    if t is LogicalAnd or t is prim.LogicalAnd:
        text = " ∧ ".join(_render_prop(c, _AND + 1, types) for c in expr.children)
        return _parens(text, _AND, outer)
    if t is LogicalOr or t is prim.LogicalOr:
        text = " ∨ ".join(_render_prop(c, _OR + 1, types) for c in expr.children)
        return _parens(text, _OR, outer)
    if t is LogicalNot or t is prim.LogicalNot:
        return _parens(f"¬{_render_prop(expr.child, _APP, types)}", _NOT, outer)
    if t is float or t is Fraction or t is bool or t is complex:
        return _render_literal(expr, outer, types)
    if t is Elementary:
        if _in_mathlib():
            return _render_elementary(expr, outer, types)
        raise UnsupportedTerm(f"{expr.function} needs Real.{expr.function}, which is Mathlib")
    if t is Abs:
        if _in_mathlib():
            return _render_abs(expr, types)
        raise UnsupportedTerm(
            "an absolute value needs the abs of an ordered ring, which is Mathlib"
        )
    if t is Extremum:
        return _render_extremum(expr, outer, types)
    if t is OpaqueCall and expr.symbol.lean_name is not None:
        if _in_mathlib():
            return _render_defined(expr, outer, types)
        raise UnsupportedTerm(f"{expr.symbol.name} needs {expr.symbol.lean_name}, which is Mathlib")
    if t is OpaqueCall:
        from lanky.opaque_parameters import proof_application

        return _render(proof_application(expr), outer, types)
    if t is MixedPartial:
        return _render_mixed_partial(expr, outer, types)
    if t is HasSum:
        return _render_has_sum(expr, outer, types)
    if t is _OffTheCut:
        return _render_off_the_cut(expr, outer, types)
    if expr is None:
        raise UnsupportedTerm("cannot print an empty term in Lean")
    if isinstance(expr, prim.Variable):
        return lean_identifier(expr.name)
    if isinstance(expr, int | float | Fraction | bool | complex):
        return _render_literal(expr, outer, types)
    if isinstance(expr, prim.Call | prim.Subscript):
        return _render_app(expr, outer, types)
    raise UnsupportedTerm(f"cannot print {type(expr).__name__} in Lean: {expr!r}")


def _closed_arithmetic(expr: Any) -> bool:
    """Whether ``expr`` is closed arithmetic on integer literals alone."""
    t = _node_type(expr)
    if t is int:
        return True
    if t is Var or t is prim.Variable or t is bool or t is Subscript or t is Call:
        return False
    if t is Fraction:
        return expr.denominator == 1
    if t in (Add, Product, prim.Sum, prim.Product):
        return all(_closed_arithmetic(child) for child in expr.children)
    if t in (FloorDiv, Remainder, prim.FloorDiv, prim.Remainder):
        return _closed_arithmetic(expr.numerator) and _closed_arithmetic(expr.denominator)
    if t in _POWER_TYPES:
        return _closed_arithmetic(expr.base) and _closed_arithmetic(expr.exponent)
    expr = _integral(expr)
    return isinstance(expr, int) and not isinstance(expr, bool)


def _is_negative(value: Any) -> bool:
    return isinstance(value, int | float | Fraction) and not isinstance(value, bool) and value < 0


def print_lean(expr: Any, mathlib: bool | None = None) -> str:
    """Render a lanky term as one Lean 4 proposition."""
    mentioned, free, has_opaque, _ = _analyze(expr)
    if has_opaque:
        from lanky.opaque_parameters import parameterize

        expr, _ = parameterize(expr)
        mentioned, free, _, _ = _analyze(expr)
    roots = frozenset(mentioned) & ROOT_NAMES
    with dialect(mathlib), _shadowing(roots):
        check_applications(expr)
        return _render_prop(expr, _QUANT, dict.fromkeys(sorted(free)))


def render_term(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
    atomic: bool = False,
) -> str:
    """Print one term as it stands inside a proof, with the names around it typed."""
    with dialect(mathlib), _shadowing(shadowed):
        return _render(expr, _ATOM if atomic else _QUANT, dict(types))


def render_prop(
    expr: Any,
    types: Mapping[str, Any],
    mathlib: bool | None = None,
    shadowed: Collection[str] = frozenset(),
) -> str:
    """Print one proposition as it stands inside a proof, with the names around it typed."""
    with dialect(mathlib), _shadowing(shadowed):
        return _render_prop(expr, _QUANT, dict(types))


def number_type(expr: Any, types: Mapping[str, Any], mathlib: bool | None = None) -> str:
    """The Lean type a term's value is in: ``Int``, ``ℝ``, or ``ℂ``."""
    with dialect(mathlib):
        kind = _kind(expr, dict(types))
        return _MATHLIB_SORT_NAMES.get(kind) or global_name("Int")


def _free_scope(term: Any) -> dict[str, Any]:
    return dict.fromkeys(sorted(free_variables(term)))


# }}}

