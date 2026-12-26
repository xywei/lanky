"""Domain-bounds and binder-capture verification for Lean family applications."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import CONSTANT_KEY as _CONSTANT
from lanky._term_ops import affine_int
from lanky.backends.lean.printer_core import (
    _BIN_CMP_TYPES,
    _CALL_TYPES,
    _CHILDREN_TYPES,
    _LEAF_SCALARS,
    _QUANT_TYPES,
    _SUBSCRIPT_TYPES,
    _VAR_TYPES,
    _ZERO_FORM,
    UnsupportedTerm,
    _integral,
    _names_of,
    _node_children,
    _node_type,
    _spine,
    _unrefined,
    codomain_bound,
    is_natural,
)
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Exists,
    Forall,
    Sum,
    Var,
    conjuncts,
    render,
    structurally_equal,
)

# {{{ applications of a family, and the domain it declares

_SUBSTITUTIONS = 16


def _affine(expr: Any) -> dict[str, int] | None:
    """``expr`` as ``{variable: coefficient, "": constant}``, or ``None``."""
    t = type(expr)
    if t is int:
        return {_CONSTANT: expr}
    if t is Var or t is prim.Variable:
        return {_CONSTANT: 0, expr.name: 1}
    return affine_int(expr, integral_fn=_integral)


def _add(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    total = dict(left)
    for name, coefficient in right.items():
        total[name] = total.get(name, 0) + coefficient
    return total


def _scale(form: dict[str, int], factor: int) -> dict[str, int]:
    return {name: coefficient * factor for name, coefficient in form.items()}


def _is_constant(form: dict[str, int]) -> bool:
    return all(value == 0 for name, value in form.items() if name != _CONSTANT)


@dataclass(slots=True)
class _Scope:
    """Binder bounds, family types, and affine guards active while checking applications."""

    lower: dict[str, dict[str, int]] = field(default_factory=dict)
    upper: dict[str, dict[str, int]] = field(default_factory=dict)
    families: dict[str, FnType] = field(default_factory=dict)
    bounded: set[str] = field(default_factory=set)
    bindings: dict[str, int] = field(default_factory=dict)
    seen: dict[str, dict[str, int]] = field(default_factory=dict)
    integers: set[str] = field(default_factory=set)
    guards: list[dict[str, int]] = field(default_factory=list)
    finite: dict[str, FinType] = field(default_factory=dict)
    extra_conditions: dict[str, Any] | None = None

    def copy(self) -> _Scope:
        return _Scope(
            dict(self.lower),
            dict(self.upper),
            dict(self.families),
            set(self.bounded),
            dict(self.bindings),
            dict(self.seen),
            set(self.integers),
            list(self.guards),
            dict(self.finite),
            self.extra_conditions,
        )

    def extended(self, binders: Any) -> _Scope:
        out = self.copy()
        for var, domain in binders:
            out.bind(var.name, domain)
        return out

    def declared_fin(self, value: Any, bound: Any) -> bool:
        """Whether ``value`` is an unshadowed variable bound to ``Fin[bound]``."""
        if not isinstance(value, Var) or _shadowed_in(value.name, self) is not None:
            return False
        actual = self.finite.get(value.name)
        return actual is not None and structurally_equal(actual.bound, bound)

    def nonnegative(self, expr: Any) -> bool:
        """Whether ``expr`` is provably at least zero in this scope."""
        return _nonnegative(expr, self)

    def bind(self, name: str, domain: Any) -> None:
        base = _unrefined(domain)
        if name in self.bindings:
            for bounds in (self.lower, self.upper):
                for dependent in [k for k, v in bounds.items() if v.get(name)]:
                    del bounds[dependent]
            if self.guards:
                self.guards = [guard for guard in self.guards if not guard.get(name)]
            self.integers.discard(name)
            self.lower.pop(name, None)
            self.upper.pop(name, None)
            self.families.pop(name, None)
            self.finite.pop(name, None)
            self.bounded.discard(name)
            self.seen.pop(name, None)
            self.bindings[name] = self.bindings.pop(name) + 1
        else:
            self.bindings[name] = 1
        tb = type(base)
        if tb is FinType or (tb is Sort and base.name in ("Nat", "Int")):
            self.integers.add(name)
        if tb is FnType or tb is FinType:
            self.seen[name] = {
                mentioned: self.bindings.get(mentioned, 0) for mentioned in _type_names(base)
            }
            if tb is FnType:
                self.families[name] = base
                return
            self.finite[name] = base
            self.lower[name] = _ZERO_FORM
            bound = base.bound
            t_bound = type(bound)
            if t_bound is Var:
                self.upper[name] = {_CONSTANT: -1, bound.name: 1}
            elif t_bound is int:
                self.upper[name] = {_CONSTANT: bound - 1}
            else:
                form = _affine(bound)
                if form is not None:
                    form[_CONSTANT] -= 1
                    self.upper[name] = form
            return
        if tb is Sort and base.name == "Nat":
            self.lower[name] = _ZERO_FORM


def _resolve(form: dict[str, int], scope: _Scope, maximize: bool) -> int | None:
    form = dict(form)
    bindings = scope.bindings
    upper, lower = scope.upper, scope.lower
    for _ in range(_SUBSTITUTIONS):
        name = None
        for key in reversed(bindings):
            if form.get(key):
                name = key
                break
        if name is None:
            return form[_CONSTANT] if _is_constant(form) else None
        coefficient = form[name]
        bound = (upper if (coefficient > 0) == maximize else lower).get(name)
        if bound is None:
            return None
        form[name] = 0
        for key, value in bound.items():
            form[key] = form.get(key, 0) + value * coefficient
    return None


def _at_least_zero(form: dict[str, int], scope: _Scope) -> bool:
    lowest = _resolve(form, scope, False)
    if lowest is not None and lowest >= 0:
        return True
    for guard in scope.guards:
        residual = _resolve(_add(form, _scale(guard, -1)), scope, False)
        if residual is not None and residual >= 0:
            return True
    return False


def _fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    if type(argument) is Var:
        fin = scope.finite.get(argument.name)
        if fin is not None:
            fb, db = fin.bound, domain.bound
            if fb is db or (type(fb) is Var and type(db) is Var and fb.name == db.name):
                if _shadowed_in(argument.name, scope) is None:
                    return True
    arg = _affine(argument)
    if arg is None:
        return False
    limit = _affine(domain.bound)
    if limit is None:
        return False
    remaining = _add(_add(limit, _scale(arg, -1)), {_CONSTANT: -1})
    return _at_least_zero(remaining, scope) and _at_least_zero(arg, scope)


def _strategy_domain_fits(argument: Any, domain: FinType, scope: _Scope) -> bool:
    if scope.extra_conditions is None:
        return False
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        checker = getattr(strategy, "check_domain", None)
        if not callable(checker):
            continue
        result = checker(argument, domain, scope)
        if result is not None:
            suffix, cond_term = result
            if suffix and cond_term is not None:
                scope.extra_conditions.setdefault(suffix, cond_term)
            return True
    return False


def _nonnegative(argument: Any, scope: _Scope) -> bool:
    arg = _affine(argument)
    if arg is None:
        return _nonnegative_polynomial(argument, scope) or _natural_value(argument, scope)
    return _at_least_zero(arg, scope)


def _nonnegative_polynomial(argument: Any, scope: _Scope) -> bool:
    expr = _integral(argument)
    if type(expr) is int:
        return expr >= 0
    if isinstance(expr, bool):
        return False
    if isinstance(expr, int):
        return expr >= 0
    if isinstance(expr, prim.Sum | prim.Product):
        return all(_nonnegative(child, scope) for child in expr.children)
    if isinstance(expr, prim.Power):
        exponent = _integral(expr.exponent)
        return (
            isinstance(exponent, int)
            and not isinstance(exponent, bool)
            and exponent >= 0
            and _nonnegative(expr.base, scope)
        )
    return False


def _natural_value(argument: Any, scope: _Scope) -> bool:
    found = _spine(argument)
    if found is None:
        return False
    name, arguments = found
    current: Any = scope.families.get(name)
    if current is None:
        return False
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return False
        current = base.codomain
    return is_natural(current)


def _type_names(sort: Any) -> set[str]:
    names: set[str] = set()
    current = _unrefined(sort)
    while type(current) is FnType:
        names |= _type_names(current.domain)
        current = _unrefined(current.codomain)
    if type(current) is FinType:
        names |= _names_of(current.bound)
    return names


def _shadowed_in(family: str, scope: _Scope) -> str | None:
    seen = scope.seen.get(family)
    if not seen:
        return None
    bindings = scope.bindings
    for name in sorted(seen):
        then = seen[name]
        now = bindings.get(name, 0)
        if now != then and not (then == 0 and now == 1):
            return name
    return None


def _shadowed_refusal(expr: Any, name: str, family: Any, shadowed: str) -> UnsupportedTerm:
    return UnsupportedTerm(
        f"{render(expr)} applies {name}, whose type ({family}) mentions "
        f"{shadowed}, and a binder inside binds {shadowed} again: the bounds "
        f"lanky reads against are the inner {shadowed}'s, and {name}'s type means "
        f"the outer one, so lanky cannot place the application; name the inner "
        "binder apart"
    )


def _fin_value(argument: Any, domain: FinType, scope: _Scope) -> bool:
    found = _spine(argument)
    if found is None:
        return False
    name, arguments = found
    current: Any = scope.families.get(name)
    if current is None or name not in scope.bounded:
        return False
    if _shadowed_in(name, scope) is not None:
        return False
    for _ in arguments:
        base = _unrefined(current)
        if type(base) is not FnType:
            return False
        current = base.codomain
    values = _unrefined(current)
    if type(values) is not FinType:
        return False
    high, limit = _affine(values.bound), _affine(domain.bound)
    if high is None or limit is None:
        return False
    gap = _resolve(_add(high, _scale(limit, -1)), scope, True)
    return gap is not None and gap <= 0


def _check_chain(
    expr: Any,
    name: str,
    arguments: tuple[Any, ...],
    family: FnType,
    scope: _Scope,
) -> None:
    shadowed = _shadowed_in(name, scope)
    if shadowed is not None:
        raise _shadowed_refusal(expr, name, family, shadowed)
    current: Any = family
    for argument in arguments:
        base = current.base if isinstance(current, Refined) else current
        if type(base) is not FnType:
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} more times than its type "
                f"({family}) has arguments, so the erased Lean function would "
                "be given an argument it does not take"
            )
        domain = base.domain
        td = type(domain)
        if td is Refined:
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} over the refined domain "
                f"({domain}): a family prints as a total function and its "
                "bounds live in the guards, which carry nothing about a "
                "refinement, and lanky discharges an argument by affine "
                "arithmetic over the binders rather than by a solver, so it "
                "cannot show that the argument is a point of the domain"
            )
        if td is FinType:
            fits = (
                _fits(argument, domain, scope)
                or _fin_value(argument, domain, scope)
                or _strategy_domain_fits(argument, domain, scope)
            )
            bad = not fits
        elif td is Sort and domain.name == "Nat":
            bad = not (_nonnegative(argument, scope) or _natural_value(argument, scope))
        else:
            bad = False
        if bad:
            inner = _spine(argument)
            inner_family = scope.families.get(inner[0]) if inner else None
            if inner_family is not None:
                inner_shadowed = _shadowed_in(inner[0], scope)
                if inner_shadowed is not None:
                    raise _shadowed_refusal(argument, inner[0], inner_family, inner_shadowed)
            raise UnsupportedTerm(
                f"{render(expr)} applies {name} outside the domain it declares "
                f"({domain}): lanky cannot show that {render(argument)} is a point "
                f"of {domain}, and a family prints as a total function from Int, "
                "so Lean would be reasoning about a value the statement does not "
                "have"
            )
        current = base.codomain


def _check_domain_before(domain: Any, scope: _Scope) -> list[Any]:
    """Check domain terms evaluated before the binder exists; return refinement props."""
    t = type(domain)
    if t is Sort:
        return []
    if t is FinType:
        _check(domain.bound, scope)
        return []
    if t is Refined:
        props = _check_domain_before(domain.base, scope)
        props.extend(domain.props)
        return props
    if t is FnType:
        for part in (domain.domain, domain.codomain):
            for prop in _check_domain_before(part, scope):
                _check(prop, scope)
    return []


def _names_in_domain(domain: Any) -> set[str]:
    t = type(domain)
    if t is Sort:
        return set()
    if t is FinType:
        return _names_of(domain.bound)
    if t is Refined:
        return _names_in_domain(domain.base)
    if t is FnType:
        return _names_in_domain(domain.domain) | _names_in_domain(domain.codomain)
    return set()


def _check_capture(var: Var, domain: Any) -> None:
    if type(domain) is Sort:
        return
    if var.name in _names_in_domain(domain):
        raise UnsupportedTerm(
            f"the binder {var.name} in {domain} captures the {var.name} its own "
            f"domain mentions: Python reads {domain} before {var.name} is bound, "
            "and Lean would read the printed guard as the bound variable itself"
        )


def _check_guarded(term: Forall | Exists | Sum, scope: _Scope) -> None:
    if term.guard is None:
        _check(term.body, scope)
        return
    _check(term.guard, scope)
    extra_guards: list[dict[str, int]] = []
    for condition in conjuncts(term.guard):
        if not isinstance(condition, prim.Comparison):
            continue
        left, right = _affine(condition.left), _affine(condition.right)
        if left is None or right is None or not (_names_of(condition) <= scope.integers):
            continue
        difference = _add(left, _scale(right, -1))
        strict = {_CONSTANT: -1 if condition.operator in ("<", ">") else 0}
        if condition.operator in (">", ">=", "=="):
            extra_guards.append(_add(difference, strict))
        if condition.operator in ("<", "<=", "=="):
            extra_guards.append(_add(_scale(difference, -1), strict))
    if not extra_guards:
        _check(term.body, scope)
        return
    inner = scope.copy()
    inner.guards.extend(extra_guards)
    _check(term.body, inner)


def _check(expr: Any, scope: _Scope) -> None:
    t = _node_type(expr)
    if t is Var or t is int:
        return
    if t in _SUBSCRIPT_TYPES:
        found = _spine(expr)
        if found is not None:
            name, arguments = found
            family = scope.families.get(name)
            if family is not None:
                _check_chain(expr, name, arguments, family, scope)
        _check(expr.aggregate, scope)
        idx = expr.index
        if type(idx) is tuple:
            for item in idx:
                if type(item) is not Var and type(item) is not int:
                    _check(item, scope)
        elif type(idx) is not Var and type(idx) is not int:
            _check(idx, scope)
        return
    if t in _CHILDREN_TYPES:
        for child in expr.children:
            if type(child) is not Var and type(child) is not int:
                _check(child, scope)
        return
    if t in _BIN_CMP_TYPES:
        _check(expr.left, scope)
        _check(expr.right, scope)
        return
    if t in _QUANT_TYPES:
        _check_guarded(expr, _bound_scope(expr.binders, scope))
        return
    if t in _LEAF_SCALARS or t in _VAR_TYPES:
        return
    if t in _CALL_TYPES:
        found = _spine(expr)
        if found is not None:
            name, arguments = found
            family = scope.families.get(name)
            if family is not None:
                _check_chain(expr, name, arguments, family, scope)
        _check(expr.function, scope)
        for arg in expr.parameters:
            if type(arg) is not Var and type(arg) is not int:
                _check(arg, scope)
        return
    if not isinstance(expr, prim.ExpressionNode):
        return
    for child in _node_children(expr):
        if type(child) is not Var and type(child) is not int:
            _check(child, scope)


def _bound_scope(binders: Any, scope: _Scope, *, copy: bool = True) -> _Scope:
    inner = scope.copy() if copy else scope
    for var, domain in binders:
        if type(domain) is Sort:
            inner.bind(var.name, domain)
            continue
        _check_capture(var, domain)
        props = _check_domain_before(domain, inner)
        inner.bind(var.name, domain)
        for prop in props:
            _check(prop, inner)
    return inner


def check_applications(
    term: Any, codomain_bounds: bool = False, *, extra_conditions: dict[str, Any] | None = None
) -> None:
    """Refuse a statement that applies a family outside its declared domain or captures a binder."""
    scope = _Scope(extra_conditions=extra_conditions)
    if not (codomain_bounds and type(term) is Forall):
        _check(term, scope)
        return
    inner = _bound_scope(term.binders, scope, copy=False)
    last = {var.name: (var, domain) for var, domain in term.binders}
    inner.bounded = {
        name for name, (var, domain) in last.items() if codomain_bound(var, domain) is not None
    }
    _check_guarded(term, inner)


# }}}

