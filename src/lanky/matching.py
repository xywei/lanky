"""Matching: finding the point at which an uncalled fact supports a proof step.

Lining a fact up with a step uses three rules: first-order typed binding (:func:`kind_fits`),
affine index-offset solving (:func:`solve_index`), and higher-order family binding
(:class:`FamilyValue`, :func:`higher_order_value`). :func:`single_point` selects the unique
fitting (or touching) point, checked against what the case knows (:func:`implied`).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from lanky._matching_affine import (  # noqa: F401
    _CONSTANT,
    _NEGATED,
    _ONE,
    FamilyValue,
    _affine,
    _bounds,
    _clean,
    _constant_only,
    _disequality,
    _fresh,
    _integer_name,
    _integer_sort,
    _known,
    _MentionedNamesVisitor,
    _minus,
    _names,
    _negate,
    _nonnegative,
    _same_binding,
    _same_domain,
    _same_parts,
    _shown_by,
    _term,
    _zero,
    higher_order_value,
    implied,
    same,
    same_function,
    solve_index,
)
from lanky._term_ops import (
    application_nodes as _applications,
)
from lanky._term_ops import (
    application_spine as _spine,
)
from lanky._term_ops import (
    unrefined as _base_sort,
)
from lanky.induction import Lemma, substitute
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Add,
    Comparison,
    Exists,
    Forall,
    OpKind,
    Product,
    Sum,
    Term,
    Var,
    init_args,
    render,
)
from lanky.visitor import TermRewriter, children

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


class NoSinglePoint(LookupError):
    """Raised when zero or multiple points of a fact fit a step."""

    def __init__(
        self, message: str, candidates: Sequence[tuple[Any, ...]] = (), several: bool = False
    ) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)
        self.several = several


# {{{ a family's value, bound by the higher-order rule






# }}}


# {{{ affine forms over the integers
























# }}}


# {{{ the rules








def kind_fits(sort: Any, term: Any, types: Mapping[str, Any]) -> bool:
    """Whether ``term`` may bind a fact variable of ``sort`` under ``types``."""
    from lanky.lean import number_type

    base = _base_sort(sort)
    if isinstance(base, FnType):
        if isinstance(term, FamilyValue):
            inner, codomain = family_scope(base, term, types)
            return kind_fits(codomain, term.body, inner)
        return isinstance(term, Var)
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
    if isinstance(pattern, Var) and pattern.name in bound:
        if isinstance(target, Var) and target.name == bound[pattern.name]:
            yield dict(sigma)
        return
    if isinstance(pattern, Var) and pattern.name in unknowns:
        yield from _bind(pattern.name, target, unknowns, sigma, types, local)
        return
    spine = _spine(pattern)
    if spine is not None:
        yield from _match_application(spine, target, unknowns, sigma, types, bound, local)
        return
    if isinstance(pattern, Comparison):
        if not isinstance(target, Comparison):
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
    if isinstance(pattern, Add | Product):
        yield from _match_operands(pattern, target, unknowns, sigma, types, bound, local)
        return
    if isinstance(pattern, Term):
        if not isinstance(target, Term) or pattern.op != target.op or (
            pattern.op is OpKind.CUSTOM and type(pattern) is not type(target)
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
            fits_value = value is None or (isinstance(value, Var) and value.name == name)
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
                    if isinstance(argument, Var) and argument.name in unknowns:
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
    kind = Add if isinstance(pattern, Add) else Product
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
        if isinstance(argument, Var) and argument.name in unknowns:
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
        if isinstance(side, Term) and _names(side) & unknowns:
            if not isinstance(side, Var):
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
    if isinstance(value, Term):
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
        if isinstance(side, Term)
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
    if isinstance(comparison, Comparison):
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
    if not isinstance(instance, Comparison):
        return False
    present = [subterm for subterm, _ in _subterms_of(terms)]
    return all(
        not isinstance(side, Term) or any(same(side, other) for other in present)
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
        if isinstance(here, Comparison) and here.operator in _NEGATED:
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
