"""Algebra of written-proof cases before Lean: what a path decides and which variables it fixes."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import CONSTANT_KEY, affine_form, unrefined
from lanky.induction import domain_conditions, substitute
from lanky.prelude import FinType, FnType, Sort
from lanky.terms import Comparison, Forall, LogicalNot, Var, conjuncts, render

__all__ = [
    "Shape",
    "affine",
    "decide",
    "from_affine",
    "integer_sort",
    "negated",
    "offset_of",
    "pins",
    "shape_of",
]

_SYMPY_MISSING = False


def _has_sympy() -> bool:
    """Whether optional ``sympy`` is importable (cached after a miss)."""
    global _SYMPY_MISSING
    if "sympy" in sys.modules:
        return True
    if _SYMPY_MISSING:
        return False
    try:
        import sympy  # noqa: F401
    except ImportError:
        _SYMPY_MISSING = True
        return False
    return True


# {{{ affine forms


def affine(term: Any) -> dict[str | None, Fraction] | None:
    """``term`` as rational multiples of variables plus a constant (key ``None``), or ``None``."""
    raw = affine_form(term, rational=True)
    if raw is not None:
        return {(None if key == CONSTANT_KEY else key): val for key, val in raw.items() if val}
    if isinstance(term, prim.Quotient):
        num, den = affine(term.numerator), affine(term.denominator)
        if num is None or den is None or not set(den) <= {None}:
            return None
        divisor = den.get(None, Fraction(0))
        return {key: val / divisor for key, val in num.items()} if divisor else None
    return None


def offset_of(value: Any, name: str) -> int | None:
    """Return ``k`` when ``value`` is ``name + k`` for integer ``k``, else ``None``."""
    if isinstance(value, prim.Variable):
        return 0 if value.name == name else None
    form = affine(value)
    if form is None or form.get(name) != 1:
        return None
    if any(key is not None and key != name for key in form):
        return None
    constant = form.get(None, Fraction(0))
    return int(constant) if constant.denominator == 1 else None


def _diff_affine(left: Any, right: Any) -> dict[str | None, Fraction] | None:
    """Return ``affine(left) - affine(right)`` with zeros removed, or ``None``."""
    a, b = affine(left), affine(right)
    if a is None or b is None:
        return None
    form = dict(a)
    for key, val in b.items():
        combined = form.get(key, Fraction(0)) - val
        if combined:
            form[key] = combined
        else:
            form.pop(key, None)
    return form


def _number(value: Fraction) -> int | Fraction:
    return int(value) if value.denominator == 1 else value


def from_affine(form: Mapping[str | None, Fraction], order: Sequence[str] = ()) -> Any:
    """Render an affine form as a readable lanky term (``order``, then sorted, constant last)."""
    names = [name for name in order if name in form]
    names += sorted(name for name in form if name is not None and name not in names)
    term: Any = None
    for name in names:
        coeff = form[name]
        piece: Any = Var(name) if coeff == 1 else _number(coeff) * Var(name)
        if term is None:
            term = -Var(name) if coeff == -1 else piece
        elif coeff < 0:
            term = term - (Var(name) if coeff == -1 else _number(-coeff) * Var(name))
        else:
            term = term + piece
    constant = form.get(None, Fraction(0))
    if term is None:
        return _number(constant)
    if constant > 0:
        return term + _number(constant)
    if constant < 0:
        return term - _number(-constant)
    return term


# }}}


# {{{ the shape of a fact


@dataclass(frozen=True, eq=False)
class Shape:
    """A fact as Lean applies it: ``binders``, ``premises`` (value/proof), and ``body``."""

    binders: tuple[tuple[Var, Any], ...]
    premises: tuple[tuple[str, Any], ...]
    body: Any

    def at(self, values: Mapping[str, Any]) -> tuple[Any, list[Any]]:
        """The body and guards instantiated at ``values``."""
        guards = [substitute(term, values) for kind, term in self.premises if kind == "proof"]
        return substitute(self.body, values), guards


def shape_of(prop: Any) -> Shape:
    """Decompose nested ``Forall`` quantifiers into Lean's binder/premise order."""
    binders: list[tuple[Var, Any]] = []
    premises: list[tuple[str, Any]] = []
    node = prop
    while isinstance(node, Forall):
        for var, domain in node.binders:
            binders.append((var, domain))
            premises.append(("value", var.name))
            premises.extend(("proof", guard) for guard in domain_conditions(var, domain))
        premises.extend(("proof", guard) for guard in conjuncts(node.guard))
        node = node.body
    return Shape(tuple(binders), tuple(premises), node)


# }}}


# {{{ cases: what a path's conditions decide


_NEGATION = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def negated(prop: Any) -> Any:
    """Negate a proposition, flipping comparisons (``a < 2`` -> ``a >= 2``)."""
    if isinstance(prop, prim.Comparison) and prop.operator in _NEGATION:
        return Comparison(prop.left, _NEGATION[prop.operator], prop.right)
    if isinstance(prop, prim.LogicalNot):
        return prop.child
    return LogicalNot(prop)


def integer_sort(sort: Any) -> bool:
    """Whether ``sort`` is an integer sort (``Nat``, ``Int``, or ``Fin``)."""
    base = unrefined(sort)
    return isinstance(base, FinType) or (isinstance(base, Sort) and base.name in ("Nat", "Int"))


def _natural(sort: Any) -> bool:
    base = unrefined(sort)
    return isinstance(base, FinType) or (isinstance(base, Sort) and base.name == "Nat")


def _families(types: Mapping[str, Any]) -> frozenset[str]:
    return frozenset(name for name, sort in types.items() if isinstance(unrefined(sort), FnType))


def decide(prop: Any, facts: Sequence[Any], types: Mapping[str, Any]) -> bool | None:
    """Whether ``facts`` and variable bounds decide ``prop`` (``True``, ``False``, or ``None``)."""
    key = render(prop)
    neg_prop = negated(prop)
    neg_key = render(neg_prop)
    prop_forall = isinstance(prop, Forall)
    for fact in facts:
        if isinstance(fact, Forall) != prop_forall:
            continue
        rendered = render(fact)
        if rendered == key:
            return True
        if rendered == neg_key:
            return False
    if not _has_sympy():
        return None
    from lanky.induction import Case, _Algebra, _bounds, _implied, _known, _sympy

    bounds: dict[str, tuple[Any, Any]] = {}
    for name, sort in types.items():
        base = unrefined(sort)
        if isinstance(base, FinType):
            bounds[name] = (0, base.bound - 1)
        elif _natural(base):
            bounds[name] = (0, None)
    case = Case(
        name="case",
        goal=prop,
        lemmas=(),
        variables=dict(types),
        bounds=bounds,
        families=_families(types),
        facts=tuple(facts),
    )
    algebra = _Algebra(_sympy(), case)
    try:
        symbol_bounds = _bounds(algebra, case)
        known = _known(algebra, _sharpened(facts, types))
        if _implied(algebra, prop, {}, symbol_bounds, known):
            return True
        if _implied(algebra, neg_prop, {}, symbol_bounds, known):
            return False
    except Exception:  # noqa: BLE001 - unreadable condition stays undecided
        return None
    return None


def _sharpened(facts: Sequence[Any], types: Mapping[str, Any]) -> list[Any]:
    out = []
    for fact in facts:
        out.append(fact)
        if not (isinstance(fact, prim.Comparison) and fact.operator == "!="):
            continue
        form = _diff_affine(fact.left, fact.right)
        if not form or form.get(None):
            continue
        signs = {val > 0 for val in form.values()}
        if len(signs) == 1 and all(
            name is not None and name in types and _natural(types[name]) for name in form
        ):
            total = from_affine(form)
            out.append(Comparison(total, ">=", 1) if signs.pop() else Comparison(total, "<=", -1))
    return out


def _at_the_bottom(prop: Any, types: Mapping[str, Any]) -> list[tuple[str, Any]]:
    form = (
        _diff_affine(prop.left, prop.right)
        if prop.operator in ("<", "<=")
        else _diff_affine(prop.right, prop.left)
    )
    if form is None:
        return []
    names = [name for name in form if name is not None]
    if len(names) != 1 or form[names[0]] != 1:
        return []
    (name,) = names
    if name not in types or not _natural(types[name]):
        return []
    bound = -form.get(None, Fraction(0)) - (1 if prop.operator in ("<", ">") else 0)
    return [(name, 0)] if bound == 0 else []


def pins(prop: Any, types: Mapping[str, Any], local: Sequence[str] = ()) -> list[tuple[str, Any]]:
    """Integer variables fixed by ``prop``, paired with their fixed values."""
    if not isinstance(prop, prim.Comparison):
        return []
    if prop.operator in ("<", "<=", ">", ">="):
        return _at_the_bottom(prop, types)
    if prop.operator != "==":
        return []
    form = _diff_affine(prop.left, prop.right)
    if form is None:
        return []
    names = [name for name in form if name is not None]
    if not names or any(name not in types or not integer_sort(types[name]) for name in names):
        return []
    if len(names) == 1:
        (name,) = names
        coeff = form[name]
        if coeff not in (1, -1):
            return []
        value = -form.get(None, Fraction(0)) / coeff
        return [(name, int(value))] if value.denominator == 1 else []
    constant = form.get(None, Fraction(0))
    signs = {form[name] > 0 for name in names}
    if constant == 0 and len(signs) == 1 and all(_natural(types[name]) for name in names):
        return [(name, 0) for name in names]
    for name in local:
        if name in form and form[name] in (1, -1):
            scale = -1 / form[name]
            rest = {key: val * scale for key, val in form.items() if key != name}
            if all(val.denominator == 1 for val in rest.values()):
                return [(name, from_affine(rest))]
    return []


# }}}
