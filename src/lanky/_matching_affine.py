"""Affine integer forms, structural equivalence, and integer arithmetic helpers for matching."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky._term_ops import (
    CONSTANT_KEY as _CONSTANT,
)
from lanky._term_ops import (
    affine_rational as _affine,
)
from lanky._term_ops import (
    application_spine as _spine,
)
from lanky._term_ops import (
    fresh_name,
)
from lanky._term_ops import (
    unrefined as _base_sort,
)
from lanky.induction import substitute, substitute_domain
from lanky.prelude import FinType, Refined, Sort
from lanky.terms import (
    Comparison,
    Exists,
    Forall,
    LogicalAnd,
    LogicalNot,
    OpKind,
    Sum,
    Term,
    Var,
    init_args,
    lift,
    render,
    structurally_equal,
)
from lanky.visitor import TermVisitor

_ONE: dict[str, Fraction] = {_CONSTANT: Fraction(1)}


@dataclass(frozen=True, eq=False)
class FamilyValue:
    """A family bound to a function of its arguments: ``k ↦ r ** k``."""

    parameters: tuple[Var, ...]
    body: Any

    def apply(self, arguments: Sequence[Any]) -> Any:
        """The body with ``arguments`` for the parameters.

        Raises:
            TypeError: If the number of arguments is not the number of parameters.
        """
        if len(arguments) != len(self.parameters):
            raise TypeError(
                f"{self.shown()} takes {len(self.parameters)} arguments, not {len(arguments)}"
            )
        values = {
            var.name: argument for var, argument in zip(self.parameters, arguments, strict=True)
        }
        return substitute(self.body, values)

    def __getitem__(self, index: Any) -> Any:
        """``f[i]`` and ``f[i, j]``: the body at the index."""
        return self.apply(index if isinstance(index, tuple) else (index,))

    def __call__(self, *arguments: Any) -> Any:
        """``f(i)`` and ``f(i, j)``: the body at the arguments."""
        return self.apply(arguments)

    def shown(self) -> str:
        """``lambda k: r**k``, as a message shows the value."""
        names = ", ".join(var.name for var in self.parameters)
        return f"lambda {names}: {render(self.body)}"

    def __repr__(self) -> str:
        """The value as Python would write it."""
        return f"<family {self.shown()}>"


def higher_order_value(
    arguments: Sequence[Any], target: Any, bound: Mapping[str, str]
) -> FamilyValue | None:
    """Bind a family applied to distinct bound variables ``arguments`` to ``target``."""
    names: list[str] = []
    for argument in arguments:
        if not isinstance(argument, Var) or argument.name not in bound:
            return None
        names.append(bound[argument.name])
    if len(set(names)) != len(names):
        return None
    escaping = (set(bound.values()) - set(names)) & _names(target)
    if escaping:
        return None
    return FamilyValue(tuple(Var(name) for name in names), target)


def _constant_only(form: Mapping[str, Fraction]) -> bool:
    """Whether every variable of the form has the coefficient ``0``."""
    return all(value == 0 for name, value in form.items() if name != _CONSTANT)


def _clean(form: Mapping[str, Fraction]) -> dict[str, Fraction]:
    """The form without its zero coefficients, the constant kept."""
    out = {name: value for name, value in form.items() if value != 0 and name != _CONSTANT}
    out[_CONSTANT] = form.get(_CONSTANT, Fraction(0))
    return out


def _term(form: Mapping[str, Fraction]) -> Any:
    """Render an affine form as a lanky term with variables sorted and constant last."""
    parts: list[Any] = []
    for name in sorted(name for name in form if name != _CONSTANT):
        coefficient = form[name]
        if coefficient == 0:
            continue
        number = int(coefficient) if coefficient.denominator == 1 else coefficient
        parts.append(Var(name) if number == 1 else number * Var(name))
    constant = form.get(_CONSTANT, Fraction(0))
    if constant != 0 or not parts:
        parts.append(int(constant) if constant.denominator == 1 else constant)
    term = parts[0]
    for part in parts[1:]:
        term = term + part
    return term


def solve_index(
    pattern: Any, target: Any, unknowns: Mapping[str, Any], sigma: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Solve affine integer index ``pattern == target`` for a single remaining unknown."""
    known = {name: value for name, value in sigma.items() if name in unknowns}
    pattern = substitute(pattern, known)
    form = _affine(pattern)
    if form is None:
        return dict(sigma) if same(pattern, target) else None
    left = [name for name in form if name != _CONSTANT and name in unknowns and form[name] != 0]
    if not left:
        return dict(sigma) if same(pattern, target) else None
    if len(left) > 1:
        return None
    (name,) = left
    coefficient = form[name]
    if coefficient not in (1, -1):
        return None
    rest = {key: value for key, value in form.items() if key != name}
    target_form = _affine(target)
    if target_form is None:
        # x + c = T for a T that is no affine form: x = T - c, as a term
        if coefficient != 1:
            return None
        value = target - _term(rest) if not _zero(rest) else target
        return {**sigma, name: lift(value) if isinstance(value, Term) else value}
    difference = dict(target_form)
    for key, value in rest.items():
        difference[key] = difference.get(key, Fraction(0)) - value
    if coefficient == -1:
        difference = {key: -value for key, value in difference.items()}
    if any(value.denominator != 1 for value in difference.values()):
        return None
    return {**sigma, name: _term(_clean(difference))}


def _zero(form: Mapping[str, Fraction]) -> bool:
    """Whether a form is ``0``."""
    return all(value == 0 for value in form.values())


def same(left: Any, right: Any) -> bool:
    """Whether two terms match structurally, as affine forms, or up to binder renaming."""
    if left is right or structurally_equal(left, right):
        return True
    first, second = _affine(left), _affine(right)
    if first is not None and second is not None:
        return _clean(first) == _clean(second)
    spine_left, spine_right = _spine(left), _spine(right)
    if spine_left is not None and spine_right is not None:
        (head, arguments), (other, values) = spine_left, spine_right
        return (
            head == other
            and len(arguments) == len(values)
            and all(same(a, b) for a, b in zip(arguments, values, strict=True))
        )
    if isinstance(left, Forall | Exists | Sum) or isinstance(right, Forall | Exists | Sum):
        return type(left) is type(right) and _same_binding(left, right)
    if isinstance(left, Term) and isinstance(right, Term):
        if left.op != right.op or (left.op is OpKind.CUSTOM and type(left) is not type(right)):
            return False
        first_args, second_args = init_args(left), init_args(right)
        return _same_parts(first_args, second_args)
    return False


def _same_binding(left: Forall | Exists | Sum, right: Forall | Exists | Sum) -> bool:
    """Whether two binders (quantifiers or sums) agree up to alpha-renaming."""
    if len(left.binders) != len(right.binders):
        return False
    if (left.guard is None) != (right.guard is None):
        return False
    taken = _names(left) | _names(right)
    mine: dict[str, Any] = {}
    theirs: dict[str, Any] = {}
    for (var, domain), (other, other_domain) in zip(left.binders, right.binders, strict=True):
        fresh = _fresh(var.name, taken)
        taken.add(fresh)
        mine[var.name] = Var(fresh)
        theirs[other.name] = Var(fresh)
        if not _same_domain(
            substitute_domain(domain, mine), substitute_domain(other_domain, theirs)
        ):
            return False
    if not same(substitute(left.body, mine), substitute(right.body, theirs)):
        return False
    if left.guard is None:
        return True
    return same(substitute(left.guard, mine), substitute(right.guard, theirs))


def _same_domain(left: Any, right: Any) -> bool:
    """Whether two binders' domains are the same: a ``Fin``'s bound as the integer it is."""
    if isinstance(left, FinType) or isinstance(right, FinType):
        return (
            isinstance(left, FinType)
            and isinstance(right, FinType)
            and same(left.bound, right.bound)
        )
    if isinstance(left, Refined) or isinstance(right, Refined):
        return (
            isinstance(left, Refined)
            and isinstance(right, Refined)
            and _same_domain(left.base, right.base)
            and len(left.props) == len(right.props)
            and all(same(a, b) for a, b in zip(left.props, right.props, strict=True))
        )
    return str(left) == str(right)


def _fresh(stem: str, taken: set[str]) -> str:
    """A name like ``stem`` that is not in ``taken``."""
    return fresh_name(stem, taken, prefix="_", start=0, always_suffix=True, mutate=False)


def same_function(left: FamilyValue, right: FamilyValue) -> bool:
    """Whether two :class:`FamilyValue` functions agree up to parameter renaming."""
    if len(left.parameters) != len(right.parameters):
        return False
    taken = _names(left.body) | _names(right.body)
    taken |= {var.name for var in (*left.parameters, *right.parameters)}
    arguments = []
    for var in left.parameters:
        fresh = _fresh(var.name, taken)
        taken.add(fresh)
        arguments.append(Var(fresh))
    return same(left.apply(arguments), right.apply(arguments))


def _same_parts(left: Any, right: Any) -> bool:
    """:func:`same`, for the constructor arguments of two nodes of one kind."""
    if isinstance(left, tuple) and isinstance(right, tuple):
        return len(left) == len(right) and all(
            _same_parts(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, Term) or isinstance(right, Term):
        return same(left, right)
    return structurally_equal(left, right)


class _MentionedNamesVisitor(TermVisitor[None]):
    """Collect every variable name a term mentions, including binder variables and bounds."""

    def __init__(self) -> None:
        self.found: set[str] = set()

    def visit_Var(self, node: Any) -> None:
        self.found.add(node.name)

    def _visit_binder(self, node: Forall | Exists | Sum) -> None:
        for var, domain in node.binders:
            self.found.add(var.name)
            bound = getattr(domain, "bound", None)
            if bound is not None:
                self.visit(bound)
        self.generic_visit(node)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder

    def _visit_sequence(self, node: tuple[Any, ...] | list[Any]) -> None:
        for item in node:
            self.visit(item)

    visit_tuple = _visit_sequence
    visit_list = _visit_sequence


def _names(expr: Any) -> set[str]:
    """Every variable name a term mentions, bound ones included."""
    visitor = _MentionedNamesVisitor()
    visitor.visit(expr)
    return visitor.found


def _integer_sort(sort: Any) -> bool:
    """Whether a value of the sort is an integer: ``Nat``, ``Int`` or a point of ``Fin``."""
    base = _base_sort(sort)
    return isinstance(base, FinType) or (isinstance(base, Sort) and base.name in ("Nat", "Int"))


def _bounds(types: Mapping[str, Any]) -> list[dict[str, Fraction]]:
    """The bounds the types give, each an affine form that is at least ``0``."""
    out: list[dict[str, Fraction]] = []
    for name, sort in types.items():
        base = _base_sort(sort)
        if isinstance(base, Sort) and base.name == "Nat":
            out.append({_CONSTANT: Fraction(0), name: Fraction(1)})
        elif isinstance(base, FinType):
            out.append({_CONSTANT: Fraction(0), name: Fraction(1)})
            bound = _affine(base.bound)
            if bound is not None:
                upper = dict(bound)
                upper[name] = upper.get(name, Fraction(0)) - 1
                upper[_CONSTANT] = upper.get(_CONSTANT, Fraction(0)) - 1
                out.append(upper)
        if isinstance(sort, Refined):
            for prop in sort.props:
                out.extend(_nonnegative(prop))
    return out


#: The comparison that holds where one does not, between integers.
_NEGATED = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def _negate(form: Mapping[str, Fraction]) -> dict[str, Fraction]:
    return {key: -value for key, value in form.items()}


def _nonnegative(prop: Any) -> list[dict[str, Fraction]]:
    """Convert an integer comparison or conjunction into affine forms ``>= 0``."""
    if isinstance(prop, LogicalNot) and isinstance(prop.child, Comparison):
        flipped = _NEGATED.get(prop.child.operator)
        if flipped is None:
            return []
        prop = Comparison(prop.child.left, flipped, prop.child.right)
    if isinstance(prop, LogicalAnd):
        return [form for child in prop.children for form in _nonnegative(child)]
    if not isinstance(prop, Comparison):
        return []
    left, right = _affine(prop.left), _affine(prop.right)
    if left is None or right is None:
        return []
    difference = _minus(left, right)
    negative = _negate(difference)
    if prop.operator == ">=":
        return [difference]
    if prop.operator == "<=":
        return [negative]
    if prop.operator == ">":
        return [_minus(difference, _ONE)]
    if prop.operator == "<":
        return [_minus(negative, _ONE)]
    if prop.operator == "==":
        return [difference, negative]
    return []


def _minus(form: Mapping[str, Fraction], other: Mapping[str, Fraction]) -> dict[str, Fraction]:
    out = dict(form)
    for key, value in other.items():
        out[key] = out.get(key, Fraction(0)) - value
    return out


def _shown_by(form: Mapping[str, Fraction], known: Sequence[Mapping[str, Fraction]]) -> bool:
    """Whether ``form >= 0`` follows from summing at most three ``known`` nonnegative forms."""
    for count in range(min(3, len(known)) + 1):
        for chosen in itertools.combinations(known, count):
            rest = dict(form)
            for each in chosen:
                rest = _minus(rest, each)
            if _constant_only(rest) and rest.get(_CONSTANT, Fraction(0)) >= 0:
                return True
    return False


def implied(guard: Any, facts: Sequence[Any], types: Mapping[str, Any]) -> bool | None:
    """Whether ``guard`` follows from ``facts`` and ``types`` (``None`` if unread)."""
    if guard is True:
        return True
    for fact in facts:
        if structurally_equal(fact, guard):
            return True
    if isinstance(guard, LogicalAnd):
        answers = [implied(child, facts, types) for child in guard.children]
        if any(answer is False for answer in answers):
            return False
        return True if all(answers) else None
    if not isinstance(guard, Comparison):
        return None
    left, right = _affine(guard.left), _affine(guard.right)
    if left is None or right is None:
        return None
    if not all(_integer_name(name, types) for name in (*left, *right) if name != _CONSTANT):
        return None
    known = _known(facts, types)
    if guard.operator == "!=":
        difference = _minus(left, right)
        negative = _negate(difference)
        if _shown_by(_minus(difference, _ONE), known) or _shown_by(_minus(negative, _ONE), known):
            return True
        for fact in facts:
            found = _disequality(fact)
            if found is not None and _clean(found) in (_clean(difference), _clean(negative)):
                return True
        return False
    forms = _nonnegative(guard)
    if not forms:
        return None
    return all(_shown_by(form, known) for form in forms)


def _known(facts: Sequence[Any], types: Mapping[str, Any]) -> list[dict[str, Fraction]]:
    """Nonnegative affine forms from type bounds, facts, and sharpened disequalities."""
    known = _bounds(types)
    for fact in facts:
        known.extend(_nonnegative(fact))
    for fact in facts:
        difference = _disequality(fact)
        if difference is None:
            continue
        negative = _negate(difference)
        if _shown_by(difference, known):
            known.append(_minus(difference, _ONE))
        elif _shown_by(negative, known):
            known.append(_minus(negative, _ONE))
    return known


def _disequality(fact: Any) -> dict[str, Fraction] | None:
    """``left - right`` of a fact that says two integers differ, ``a != b`` or ``not (a == b)``."""
    if isinstance(fact, LogicalNot) and isinstance(fact.child, Comparison):
        if fact.child.operator != "==":
            return None
        fact = fact.child
    elif not (isinstance(fact, Comparison) and fact.operator == "!="):
        return None
    left, right = _affine(fact.left), _affine(fact.right)
    if left is None or right is None:
        return None
    return _minus(left, right)


def _integer_name(name: str, types: Mapping[str, Any]) -> bool:
    """Whether a name of the scope is an integer, by its type."""
    sort = types.get(name)
    return sort is not None and _integer_sort(sort)
