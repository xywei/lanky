"""Matching: finding the point at which an uncalled fact supports a proof step.

Lining a fact up with a step uses three rules: first-order typed binding (:func:`kind_fits`),
affine index-offset solving (:func:`solve_index`), and higher-order family binding
(:class:`FamilyValue`, :func:`higher_order_value`). :func:`single_point` selects the unique
fitting (or touching) point, checked against what the case knows (:func:`implied`).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import (
    CONSTANT_KEY as _CONSTANT,
)
from lanky._term_ops import (
    affine_rational as _affine,
)
from lanky._term_ops import (
    application_nodes as _applications,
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
from lanky.induction import Lemma, substitute, substitute_domain
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Comparison,
    Exists,
    Forall,
    Sum,
    Var,
    init_args,
    lift,
    render,
    structurally_equal,
)
from lanky.visitor import TermRewriter, TermVisitor, children

__all__ = [
    "FamilyValue",
    "NoSinglePoint",
    "candidate_points",
    "family_scope",
    "fits",
    "higher_order_value",
    "implied",
    "instantiate",
    "kind_fits",
    "match",
    "same",
    "same_function",
    "single_point",
    "solve_index",
    "touches",
]

#: How many orders of the operands of a sum or a product are tried, at most.
_ORDERS = 24
_ONE: dict[str, Fraction] = {_CONSTANT: Fraction(1)}


class NoSinglePoint(LookupError):
    """Raised when zero or multiple points of a fact fit a step."""

    def __init__(
        self, message: str, candidates: Sequence[tuple[Any, ...]] = (), several: bool = False
    ) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)
        self.several = several


# {{{ a family's value, bound by the higher-order rule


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
        if not isinstance(argument, prim.Variable) or argument.name not in bound:
            return None
        names.append(bound[argument.name])
    if len(set(names)) != len(names):
        return None
    escaping = (set(bound.values()) - set(names)) & _names(target)
    if escaping:
        return None
    return FamilyValue(tuple(Var(name) for name in names), target)


# }}}


# {{{ affine forms over the integers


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
        return {**sigma, name: lift(value) if isinstance(value, prim.ExpressionNode) else value}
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
    if isinstance(left, prim.ExpressionNode) and isinstance(right, prim.ExpressionNode):
        if left.mapper_method != right.mapper_method:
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
    if isinstance(left, prim.ExpressionNode) or isinstance(right, prim.ExpressionNode):
        return same(left, right)
    return structurally_equal(left, right)


# }}}


# {{{ the rules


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


def kind_fits(sort: Any, term: Any, types: Mapping[str, Any]) -> bool:
    """Whether ``term`` may bind a fact variable of ``sort`` under ``types``."""
    from lanky.lean import number_type

    base = _base_sort(sort)
    if isinstance(base, FnType):
        if isinstance(term, FamilyValue):
            inner, codomain = family_scope(base, term, types)
            return kind_fits(codomain, term.body, inner)
        return isinstance(term, prim.Variable)
    if isinstance(term, FamilyValue) or isinstance(term, bool):
        return False
    try:
        kind = number_type(term, types, mathlib=True)
    except Exception:  # noqa: BLE001 - a term the printer cannot read is Lean's to judge
        return True
    if _integer_sort(sort):
        return kind not in ("ℝ", "ℂ")
    if isinstance(base, Sort) and base.name == "Real":
        return kind != "ℂ"
    return True


def family_scope(
    sort: Any, value: FamilyValue, types: Mapping[str, Any]
) -> tuple[dict[str, Any], Any]:
    """Scope with ``value``'s parameters typed by ``sort``, and the remaining codomain."""
    inner = dict(types)
    current = _base_sort(sort)
    for var in value.parameters:
        if not isinstance(current, FnType):
            break
        inner[var.name] = current.domain
        current = _base_sort(current.codomain)
    return inner, current


def match(
    pattern: Any,
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str] | None = None,
    local: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    """Yield every assignment extending ``sigma`` that matches ``pattern`` to ``target``."""
    bound = bound or {}
    if isinstance(pattern, prim.Variable) and pattern.name in bound:
        if isinstance(target, prim.Variable) and target.name == bound[pattern.name]:
            yield dict(sigma)
        return
    if isinstance(pattern, prim.Variable) and pattern.name in unknowns:
        yield from _bind(pattern.name, target, unknowns, sigma, types, local)
        return
    spine = _spine(pattern)
    if spine is not None:
        yield from _match_application(spine, target, unknowns, sigma, types, bound, local)
        return
    if isinstance(pattern, prim.Comparison):
        if not isinstance(target, prim.Comparison):
            return
        if pattern.operator == target.operator:
            for found in match(pattern.left, target.left, unknowns, sigma, types, bound, local):
                yield from match(pattern.right, target.right, unknowns, found, types, bound, local)
        mirrored = _MIRRORED.get(pattern.operator)
        if mirrored == target.operator:
            for found in match(pattern.left, target.right, unknowns, sigma, types, bound, local):
                yield from match(pattern.right, target.left, unknowns, found, types, bound, local)
        return
    if isinstance(pattern, Forall | Exists | Sum):
        yield from _match_binding(pattern, target, unknowns, sigma, types, bound, local)
        return
    if isinstance(pattern, prim.Sum | prim.Product):
        yield from _match_operands(pattern, target, unknowns, sigma, types, bound, local)
        return
    if isinstance(pattern, prim.ExpressionNode):
        if not isinstance(target, prim.ExpressionNode) or pattern.mapper_method != (
            target.mapper_method
        ):
            return
        yield from _match_sequence(
            init_args(pattern), init_args(target), unknowns, sigma, types, bound, local
        )
        return
    if isinstance(pattern, tuple):
        if isinstance(target, tuple) and len(target) == len(pattern):
            yield from _match_sequence(pattern, target, unknowns, sigma, types, bound, local)
        return
    if _free_of(pattern, unknowns) and same(substitute(pattern, {}), target):
        yield dict(sigma)


#: The comparison an operator reads as with its sides swapped.
_MIRRORED = {"==": "==", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _free_of(pattern: Any, unknowns: Mapping[str, Any]) -> bool:
    """Whether the pattern mentions none of the unknowns."""
    return not (_names(pattern) & set(unknowns))


def _bind(
    name: str,
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """The unknown ``name`` bound to ``target``, or checked against its value."""
    if name in sigma:
        value = sigma[name]
        if isinstance(value, FamilyValue):
            return
        if same(value, target):
            yield dict(sigma)
        return
    if _names(target) & local:
        return
    if not kind_fits(unknowns[name], target, types):
        return
    yield {**sigma, name: target}


def _match_application(
    spine: tuple[str, tuple[Any, ...]],
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """Match a family application against ``target`` (bound, by name, or higher-order)."""
    head, arguments = spine
    renaming = {key: Var(item) for key, item in bound.items()}
    if head in unknowns:
        value = sigma.get(head)
        if isinstance(value, FamilyValue):
            plain = {key: item for key, item in sigma.items() if not isinstance(item, FamilyValue)}
            values = [substitute(substitute(argument, renaming), plain) for argument in arguments]
            if same(value.apply(values), target):
                yield dict(sigma)
            return
        matched = False
        target_spine = _spine(target)
        if target_spine is not None:
            name, values = target_spine
            fits_value = value is None or (isinstance(value, prim.Variable) and value.name == name)
            if fits_value and len(values) == len(arguments) and name not in local:
                extended = {**sigma, head: Var(name)}
                for found in _match_indices(
                    arguments, values, unknowns, extended, types, bound, local
                ):
                    matched = True
                    yield found
        if not matched and value is None:
            function = higher_order_value(arguments, target, bound)
            if function is not None:
                yield {**sigma, head: function}
        return
    target_spine = _spine(target)
    if target_spine is None or target_spine[0] != head or len(target_spine[1]) != len(arguments):
        return
    yield from _match_indices(arguments, target_spine[1], unknowns, sigma, types, bound, local)


def _match_indices(
    arguments: Sequence[Any],
    values: Sequence[Any],
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """Match family indices, solving affine offsets and retrying deferred multi-unknown indices."""
    states: list[dict[str, Any]] = [dict(sigma)]
    pending = list(zip(arguments, values, strict=True))
    for _ in range(len(pending) + 1):
        if not pending:
            break
        later: list[tuple[Any, Any]] = []
        next_states: list[dict[str, Any]] = []
        for state in states:
            current = [state]
            deferred: list[tuple[Any, Any]] = []
            for argument, value in pending:
                argument = substitute(argument, {key: Var(item) for key, item in bound.items()})
                widened: list[dict[str, Any]] = []
                for each in current:
                    if isinstance(argument, prim.Variable) and argument.name in unknowns:
                        widened.extend(_bind(argument.name, value, unknowns, each, types, local))
                        continue
                    solved = solve_index(argument, value, unknowns, each)
                    if solved is None:
                        if _unknowns_left(argument, unknowns, each) > 1:
                            widened.append(each)
                            deferred.append((argument, value))
                        continue
                    if any(_names(solved[key]) & local for key in solved if key not in each):
                        continue
                    widened.append(solved)
                current = widened
            next_states.extend(current)
            later = deferred
        states = next_states
        pending = later
    if pending:
        return
    seen: list[dict[str, Any]] = []
    for state in states:
        if not any(_same_sigma(state, other) for other in seen):
            seen.append(state)
            yield state


def _unknowns_left(argument: Any, unknowns: Mapping[str, Any], sigma: Mapping[str, Any]) -> int:
    """How many unknowns an index has that ``sigma`` gives no value."""
    return len((_names(argument) & set(unknowns)) - set(sigma))


def _same_sigma(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Whether two assignments give the same values."""
    if set(left) != set(right):
        return False
    for key, value in left.items():
        other = right[key]
        if isinstance(value, FamilyValue) or isinstance(other, FamilyValue):
            # a value's parameters are lanky variables, whose == builds a
            # proposition: two functions are compared as functions
            if not (
                isinstance(value, FamilyValue)
                and isinstance(other, FamilyValue)
                and same_function(value, other)
            ):
                return False
        elif not same(value, other):
            return False
    return True


def _match_sequence(
    patterns: Sequence[Any],
    targets: Sequence[Any],
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """Each pattern against the target in its place, in order."""
    if not patterns:
        yield dict(sigma)
        return
    for found in match(patterns[0], targets[0], unknowns, sigma, types, bound, local):
        yield from _match_sequence(patterns[1:], targets[1:], unknowns, found, types, bound, local)


def _match_operands(
    pattern: Any,
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """A sum or a product against one of the same kind and length, in each order of its operands."""
    kind = prim.Sum if isinstance(pattern, prim.Sum) else prim.Product
    if not isinstance(target, kind) or len(target.children) != len(pattern.children):
        return
    for count, order in enumerate(itertools.permutations(target.children)):
        if count >= _ORDERS:
            return
        yield from _match_sequence(pattern.children, order, unknowns, sigma, types, bound, local)


def _match_binding(
    pattern: Forall | Exists | Sum,
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """Match a quantifier or sum binder by binder, then body and guard."""
    if type(pattern) is not type(target) or len(pattern.binders) != len(target.binders):
        return
    states: list[dict[str, Any]] = [dict(sigma)]
    inner = dict(bound)
    inner_local = set(local)
    for (pattern_var, pattern_domain), (target_var, target_domain) in zip(
        pattern.binders, target.binders, strict=True
    ):
        widened: list[dict[str, Any]] = []
        for state in states:
            widened.extend(
                _match_domain(
                    pattern_domain,
                    target_domain,
                    unknowns,
                    state,
                    types,
                    inner,
                    frozenset(inner_local),
                )
            )
        states = widened
        inner[pattern_var.name] = target_var.name
        inner_local.add(target_var.name)
    inner_types = dict(types)
    for var, domain in target.binders:
        inner_types[var.name] = domain
    if (pattern.guard is None) != (target.guard is None):
        return
    for state in states:
        for found in match(
            pattern.body, target.body, unknowns, state, inner_types, inner, frozenset(inner_local)
        ):
            if pattern.guard is None:
                yield found
                continue
            yield from match(
                pattern.guard,
                target.guard,
                unknowns,
                found,
                inner_types,
                inner,
                frozenset(inner_local),
            )


def _match_domain(
    pattern: Any,
    target: Any,
    unknowns: Mapping[str, Any],
    sigma: Mapping[str, Any],
    types: Mapping[str, Any],
    bound: Mapping[str, str],
    local: frozenset[str],
) -> Iterator[dict[str, Any]]:
    """A binder's domain against the target's: a ``Fin``'s bound solved as an index."""
    if isinstance(pattern, FinType):
        if not isinstance(target, FinType):
            return
        argument = substitute(pattern.bound, {key: Var(item) for key, item in bound.items()})
        if isinstance(argument, prim.Variable) and argument.name in unknowns:
            yield from _bind(argument.name, target.bound, unknowns, sigma, types, local)
            return
        solved = solve_index(argument, target.bound, unknowns, sigma)
        if solved is not None:
            yield solved
        return
    if isinstance(pattern, Refined):
        if not isinstance(target, Refined) or len(pattern.props) != len(target.props):
            return
        for state in _match_domain(pattern.base, target.base, unknowns, sigma, types, bound, local):
            yield from _match_sequence(
                pattern.props, target.props, unknowns, state, types, bound, local
            )
        return
    if str(pattern) == str(target):
        yield dict(sigma)


# }}}


# {{{ a fact at a point


def instantiate(term: Any, values: Mapping[str, Any]) -> Any:
    """Substitute ``values`` into ``term``, beta-reducing any :class:`FamilyValue` applications."""
    if not values:
        return term
    if not any(isinstance(value, FamilyValue) for value in values.values()):
        return substitute(term, values)
    families = {name: value for name, value in values.items() if isinstance(value, FamilyValue)}
    plain = {name: value for name, value in values.items() if name not in families}
    return _apply_families(substitute(term, plain) if plain else term, families)


class _ApplyFamiliesRewriter(TermRewriter):
    """Replace applications of families in ``families`` with their applied bodies."""

    def __init__(self, families: Mapping[str, FamilyValue]) -> None:
        self.families = families

    def visit(self, node: Any) -> Any:
        spine = _spine(node)
        if spine is not None and spine[0] in self.families:
            arguments = tuple(self.visit(argument) for argument in spine[1])
            return self.families[spine[0]].apply(arguments)
        return super().visit(node)

    def _visit_binder(self, node: Forall | Exists | Sum) -> Any:
        inner = dict(self.families)
        for var, _ in node.binders:
            inner.pop(var.name, None)
        if not inner:
            return node
        rewriter = self if len(inner) == len(self.families) else _ApplyFamiliesRewriter(inner)
        guard = None if node.guard is None else rewriter.visit(node.guard)
        body = rewriter.visit(node.body)
        if guard is node.guard and body is node.body:
            return node
        return type(node)(node.binders, body, guard)

    visit_Forall = _visit_binder
    visit_Exists = _visit_binder
    visit_Sum = _visit_binder


def _apply_families(term: Any, families: Mapping[str, FamilyValue]) -> Any:
    """Replace applications of families in ``families`` with their applied bodies."""
    if not families:
        return term
    return _ApplyFamiliesRewriter(families).visit(term)


def _subterms(
    term: Any, local: frozenset[str] = frozenset()
) -> Iterator[tuple[Any, frozenset[str]]]:
    """Every subterm of ``term``, with the variables bound around it."""
    yield term, local
    if isinstance(term, Forall | Exists | Sum):
        inner = local | {var.name for var, _ in term.binders}
        for child in children(term):
            yield from _subterms(child, inner)
        return
    for child in children(term):
        yield from _subterms(child, local)


def _families(types: Mapping[str, Any]) -> dict[str, Any]:
    """The names of ``types`` that are families."""
    return {name: sort for name, sort in types.items() if isinstance(_base_sort(sort), FnType)}


def _patterns(lemma: Lemma, types: Mapping[str, Any]) -> list[Any]:
    """What of a fact is lined up with a step: its family applications, then its sides."""
    unknowns = {var.name for var, _ in lemma.binders}
    families = {**_families(types), **_families(dict((v.name, d) for v, d in lemma.binders))}
    out: list[Any] = []
    for application in _applications(lemma.equation, families):
        if _names(application) & unknowns:
            out.append(application)
    for side in _sides(lemma.equation):
        if isinstance(side, prim.ExpressionNode) and _names(side) & unknowns:
            if not isinstance(side, prim.Variable):
                out.append(side)
    return out


def candidate_points(
    lemma: Lemma, terms: Sequence[Any], types: Mapping[str, Any]
) -> list[tuple[Any, ...]]:
    """Sorted points of ``lemma`` at which some part of it matches a subterm of ``terms``."""
    unknowns = {var.name: domain for var, domain in lemma.binders}
    if not unknowns:
        return [()]
    partial: list[dict[str, Any]] = []
    for pattern in _patterns(lemma, types):
        for subterm, local in _subterms_of(terms):
            for found in match(pattern, subterm, unknowns, {}, types, None, local):
                if found and not any(_same_sigma(found, other) for other in partial):
                    partial.append(found)
    complete: list[dict[str, Any]] = []
    for found in partial:
        _complete(found, partial, unknowns, complete)
    points = [tuple(found[var.name] for var, _ in lemma.binders) for found in complete]
    return sorted(points, key=lambda point: tuple(_key(value) for value in point))


def _subterms_of(terms: Sequence[Any]) -> Iterator[tuple[Any, frozenset[str]]]:
    """Every subterm of every term, with the variables bound around it."""
    for term in terms:
        yield from _subterms(term)


def _complete(
    found: dict[str, Any],
    partial: list[dict[str, Any]],
    unknowns: Mapping[str, Any],
    out: list[dict[str, Any]],
    depth: int = 0,
) -> None:
    """Join ``found`` with the other partial assignments until every unknown has a value."""
    if set(found) >= set(unknowns):
        if not any(_same_sigma(found, other) for other in out):
            out.append(found)
        return
    if depth > len(unknowns):
        return
    for other in partial:
        if set(other) <= set(found):
            continue
        if all(
            _same_sigma({key: found[key]}, {key: other[key]}) for key in set(found) & set(other)
        ):
            _complete({**found, **other}, partial, unknowns, out, depth + 1)


def _key(value: Any) -> str:
    """A value as text, to sort points by."""
    if isinstance(value, FamilyValue):
        return value.shown()
    if isinstance(value, prim.ExpressionNode):
        return render(value)
    return repr(value)


def fits(
    lemma: Lemma, point: tuple[Any, ...], terms: Sequence[Any], types: Mapping[str, Any]
) -> bool:
    """Whether every family call (or a side) of ``lemma`` at ``point`` occurs in ``terms``."""
    values = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
    instance = instantiate(lemma.equation, values)
    families = _families(types)
    present = [subterm for subterm, _ in _subterms_of(terms)]
    applications = _applications(instance, families)
    if applications:
        return all(any(same(found, other) for other in present) for found in applications)
    return any(
        any(same(side, other) for other in present)
        for side in _sides(instance)
        if isinstance(side, prim.ExpressionNode)
    )


def touches(
    lemma: Lemma, point: tuple[Any, ...], terms: Sequence[Any], types: Mapping[str, Any]
) -> bool:
    """Whether at least one family application of ``lemma`` at ``point`` occurs in ``terms``."""
    values = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
    instance = instantiate(lemma.equation, values)
    present = [subterm for subterm, _ in _subterms_of(terms)]
    return any(
        any(same(found, other) for other in present)
        for found in _applications(instance, _families(types))
    )


def _sides(comparison: Any) -> tuple[Any, ...]:
    """The two sides of a comparison; none for a fact that is no comparison."""
    if isinstance(comparison, prim.Comparison):
        return (comparison.left, comparison.right)
    return ()


def _both_sides(
    lemma: Lemma, point: tuple[Any, ...], terms: Sequence[Any]
) -> bool:
    """Whether both sides of the fact at ``point`` are terms of the step.

    A side that is a number, the ``0`` of ``D[a + 2, b] + D[a, b + 2] == 0``,
    is no term of the step to look for, and counts as one.
    """
    values = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
    instance = instantiate(lemma.equation, values)
    if not isinstance(instance, prim.Comparison):
        return False
    present = [subterm for subterm, _ in _subterms_of(terms)]
    return all(
        not isinstance(side, prim.ExpressionNode) or any(same(side, other) for other in present)
        for side in (instance.left, instance.right)
    )


def single_point(
    lemma: Lemma,
    terms: Sequence[Any],
    types: Mapping[str, Any],
    facts: Sequence[Any] = (),
    name: str = "the fact",
) -> tuple[Any, ...]:
    """Return the unique point of ``lemma`` fitting (or touching) ``terms``, or raise."""
    candidates = candidate_points(lemma, terms, types)
    fitting = [point for point in candidates if fits(lemma, point, terms, types)]
    if len(fitting) > 1:
        # several fit: the ones whose conditions do not follow from the case go
        shown_ones = [
            point for point in fitting if _conditions(lemma, point, facts, types) is not False
        ]
        fitting = shown_ones or fitting
    if len(fitting) > 1:
        # still several: the step is the fact itself at the point where both
        # of its sides are the step's, as one_more_term at n is for the link
        # from sum(i**3 for i in Fin(n + 1)) to sum(i**3 for i in Fin(n)) + n**3,
        # where at n - 1 only its left side is
        whole = [point for point in fitting if _both_sides(lemma, point, terms)]
        fitting = whole or fitting
    if not fitting:
        fitting = [point for point in candidates if touches(lemma, point, terms, types)]
        if len(fitting) > 1:
            # several give one of its terms: the ones the case rules out go, and
            # a point the case merely does not show stays a choice to write
            fitting = [
                point for point in fitting if not _refuted(lemma, point, facts, types)
            ] or fitting
    if len(fitting) == 1:
        return fitting[0]
    # the points whose conditions the case shows come first, the fix a message names
    fitting.sort(key=lambda point: _conditions(lemma, point, facts, types) is not True)
    shown = [f"({', '.join(_key(value) for value in point)})" for point in fitting or candidates]
    arguments = ", ".join(var.name for var, _ in lemma.binders)
    if not fitting:
        tried = f"; the points tried were {', '.join(shown[:4])}" if shown else ""
        raise NoSinglePoint(
            f"no single point of {name} fits this step{tried}; write it, as "
            f"by({name}({arguments})) with the values meant",
            candidates,
        )
    raise NoSinglePoint(
        f"{name} fits this step at {len(fitting)} points, {', '.join(shown)}; write the "
        f"one meant, as by({name}{shown[0]})",
        fitting,
        several=True,
    )


def _refuted(
    lemma: Lemma, point: tuple[Any, ...], facts: Sequence[Any], types: Mapping[str, Any]
) -> bool:
    """Whether the case rules out a condition of the fact at ``point``: its negation follows."""
    values = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
    for guard in lemma.guards:
        here = instantiate(guard, values)
        if isinstance(here, prim.Comparison) and here.operator in _NEGATED:
            negation = Comparison(here.left, _NEGATED[here.operator], here.right)
            if implied(negation, facts, types) is True:
                return True
    return False


def _conditions(
    lemma: Lemma, point: tuple[Any, ...], facts: Sequence[Any], types: Mapping[str, Any]
) -> bool | None:
    """Whether the fact's conditions at ``point`` follow from the case: ``None`` if unread."""
    values = dict(zip((var.name for var, _ in lemma.binders), point, strict=True))
    answers = [implied(instantiate(guard, values), facts, types) for guard in lemma.guards]
    if any(answer is False for answer in answers):
        return False
    return True if all(answers) else None


# }}}


# {{{ what the case knows, read as integer arithmetic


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


def _negate(form: Mapping[str, Fraction]) -> dict[str, Fraction]:
    return {key: -value for key, value in form.items()}


def _nonnegative(prop: Any) -> list[dict[str, Fraction]]:
    """Convert an integer comparison or conjunction into affine forms ``>= 0``."""
    if isinstance(prop, prim.LogicalNot) and isinstance(prop.child, prim.Comparison):
        flipped = _NEGATED.get(prop.child.operator)
        if flipped is None:
            return []
        prop = Comparison(prop.child.left, flipped, prop.child.right)
    if isinstance(prop, prim.LogicalAnd):
        return [form for child in prop.children for form in _nonnegative(child)]
    if not isinstance(prop, prim.Comparison):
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


#: The comparison that holds where one does not, between integers.
_NEGATED = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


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
    if isinstance(guard, prim.LogicalAnd):
        answers = [implied(child, facts, types) for child in guard.children]
        if any(answer is False for answer in answers):
            return False
        return True if all(answers) else None
    if not isinstance(guard, prim.Comparison):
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
    if isinstance(fact, prim.LogicalNot) and isinstance(fact.child, prim.Comparison):
        if fact.child.operator != "==":
            return None
        fact = fact.child
    elif not (isinstance(fact, prim.Comparison) and fact.operator == "!="):
        return None
    left, right = _affine(fact.left), _affine(fact.right)
    if left is None or right is None:
        return None
    return _minus(left, right)


def _integer_name(name: str, types: Mapping[str, Any]) -> bool:
    """Whether a name of the scope is an integer, by its type."""
    sort = types.get(name)
    return sort is not None and _integer_sort(sort)


# }}}
