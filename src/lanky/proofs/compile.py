"""Compile a traced :class:`~lanky.proofs.trace.Proof` into a Lean command with source origins."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine, fresh_name
from lanky._term_ops import unrefined as _unrefined
from lanky.audit import audit_lines
from lanky.citations import Citation, Premise
from lanky.induction import substitute
from lanky.lean import (
    ELABORATION_OPTIONS,
    ROOT_NAMES,
    LeanStatement,
    UnsupportedTerm,
    codomain_bound,
    lean_identifier,
    number_type,
    proof_exponents,
    render_prop,
    render_term,
    statement_of,
)
from lanky.matching import FamilyValue, _affine, implied, instantiate, same
from lanky.prelude import FinType, FnType, Sort
from lanky.proofs.cases import Shape, _has_sympy, integer_sort, negated, offset_of, pins, shape_of
from lanky.proofs.trace import (
    Asserted,
    ClaimDef,
    Given,
    Leaf,
    LinkStep,
    Node,
    Proof,
    ProofError,
    Question,
    TracedChain,
    shown,
)
from lanky.terms import (
    Add,
    Comparison,
    Elementary,
    Exists,
    Forall,
    LogicalAnd,
    Sum,
    Var,
    conjuncts,
    init_args,
    render,
)

__all__ = [
    "Command",
    "Instance",
    "Measure",
    "Origin",
    "Step",
    "cited_text",
    "compile_proof",
    "measure",
    "nonzero_lines",
    "shift_lines",
]

STEP_HEARTBEATS = 400000
_LEAN_RELATION = {"==": "=", "<=": "≤", "<": "<", ">=": "≥", ">": ">", "!=": "≠"}
_RINGS = {"Int": 1, "_root_.Int": 1, "ℝ": 2, "ℂ": 3}

#: Bounded cache of ``(theorem, goal, vars, hyps, statement, shape)`` without opaque symbols.
_CITED_CACHE: dict[
    tuple[int, str, bool, tuple[int, ...]], tuple[Any, Any, Any, Any, LeanStatement, Shape]
] = {}
_CITED_CACHE_MAX = 256


def _children(node: Any) -> tuple[Any, ...]:
    """Fast child tuple for AST walks without calling ``dataclasses.fields``."""
    if isinstance(node, prim.Variable):
        return ()
    if isinstance(node, prim.Sum | prim.Product | prim.LogicalAnd | prim.LogicalOr):
        return node.children
    if isinstance(node, prim.Comparison):
        return (node.left, node.right)
    if isinstance(node, prim.Quotient):
        return (node.numerator, node.denominator)
    if isinstance(node, prim.Power):
        return (node.base, node.exponent)
    if isinstance(node, prim.Subscript):
        idx = node.index
        return (node.aggregate, *idx) if isinstance(idx, tuple) else (node.aggregate, idx)
    if isinstance(node, prim.Call):
        return (node.function, *node.parameters)
    if isinstance(node, Elementary):
        return (node.argument,)
    if isinstance(node, prim.LogicalNot):
        return (node.child,)
    if isinstance(node, Forall | Exists | Sum):
        return (node.body,) if node.guard is None else (node.body, node.guard)
    if isinstance(node, prim.ExpressionNode):
        return init_args(node)
    return ()


def _subst(term: Any, mapping: Mapping[str, Any]) -> Any:
    return substitute(term, mapping) if mapping else term


def _equations(claim: Any) -> bool:
    return isinstance(claim, prim.LogicalAnd) and all(
        isinstance(part, Comparison) and part.operator == "==" for part in conjuncts(claim)
    )


def _linear(condition: Any) -> bool:
    from lanky.proofs.cases import affine

    return (
        isinstance(condition, prim.Comparison)
        and affine(condition.left) is not None
        and affine(condition.right) is not None
    )


def _node_sig(node: Any) -> Any:
    """Fast structural signature for pre-filtering non-affine ``same()`` checks."""
    if isinstance(node, Elementary):
        return ("elem", node.function)
    if isinstance(node, prim.Sum | prim.Product):
        return (node.mapper_method, len(node.children))
    if isinstance(node, Forall | Exists | Sum):
        return (type(node), len(node.binders), node.guard is not None)
    return getattr(node, "mapper_method", None)


def _is_cyclic_eq(fact: Any) -> bool:
    """Whether ``fact`` is ``lhs == rhs`` where ``lhs`` appears inside ``rhs``."""
    if not (isinstance(fact, prim.Comparison) and fact.operator == "=="):
        return False
    target = fact.left
    is_aff_type = isinstance(
        target, int | Fraction | prim.Variable | prim.Sum | prim.Product
    ) and not isinstance(target, bool)
    target_affine = _affine(target) if is_aff_type else None
    target_spine = None if target_affine is not None else application_spine(target)
    target_sig = _node_sig(target) if target_affine is None and target_spine is None else None
    stack = [fact.right]
    while stack:
        node = stack.pop()
        if node is target:
            return True
        if target_affine is not None:
            if isinstance(
                node, int | Fraction | prim.Variable | prim.Sum | prim.Product
            ) and not isinstance(node, bool):
                if same(target, node):
                    return True
        elif target_spine is not None:
            spine = application_spine(node)
            if (
                spine is not None
                and spine[0] == target_spine[0]
                and len(spine[1]) == len(target_spine[1])
                and same(target, node)
            ):
                return True
        elif target_sig is not None and _node_sig(node) == target_sig:
            if same(target, node):
                return True
        if isinstance(node, tuple):
            stack.extend(node)
        elif isinstance(node, prim.ExpressionNode):
            stack.extend(_children(node))
    return False


# {{{ what an emitted line came from


@dataclass(frozen=True, eq=False)
class Origin:
    """Python source origin attached to an emitted Lean line or span."""

    kind: str
    line: int | None
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(eq=False)
class _Line:
    text: str
    origin: Origin | None = None
    spans: tuple[tuple[int, int, Origin], ...] = ()


def _indented(lines: list[_Line], first: str, rest: str) -> list[_Line]:
    out = []
    shift_first, shift_rest = len(first), len(rest)
    for index, line in enumerate(lines):
        if index == 0:
            prefix, shift = first, shift_first
        else:
            prefix, shift = rest, shift_rest
        spans = (
            tuple((s + shift, e + shift, o) for s, e, o in line.spans) if line.spans else ()
        )
        out.append(_Line(prefix + line.text, line.origin, spans))
    return out


@dataclass(frozen=True, eq=False)
class Instance:
    """One instantiated fact available to a compiled proof step."""

    citation: Citation
    part: int
    values: tuple[Any, ...]
    body: Any
    lean_name: str


@dataclass(frozen=True, eq=False)
class Step:
    """Compiled proof step metadata used by the diagnostic reporter."""

    leaf: Leaf | None
    claim: Any
    instances: tuple[Instance, ...]
    conditions: tuple[tuple[Any, int], ...]
    types: Mapping[str, Any]
    multipliers: tuple[Any, ...] | None = None
    line: int | None = None
    owner: Any = None

    @property
    def where(self) -> int | None:
        if self.line is not None:
            return self.line
        return getattr(self.owner if self.owner is not None else self.leaf, "line", None)

    @property
    def asserted(self) -> Asserted | None:
        return self.owner if isinstance(self.owner, Asserted) else None


@dataclass(frozen=True, eq=False)
class Measure:
    """Termination measure for recursive claim citations."""

    kind: str
    names: tuple[str, ...]
    bound: Any = None
    said: str = ""


@dataclass(eq=False)
class Command:
    """Compiled Lean command for a written proof, with reverse-mapping metadata."""

    source: str
    lines: list[_Line]
    declared: str
    mathlib: bool
    measure: Measure | None
    summary: str
    steps: list[Step]
    cited: list[Any]
    restated: tuple[tuple[str, str, str, Any], ...] = ()
    as_cited: str | None = None
    audited: tuple[str, ...] = ()
    holes: tuple[int, ...] = ()
    outline: list[tuple[int | None, str, str, str, str, str]] = field(default_factory=list)

    @property
    def rests_on(self) -> list[str]:
        found = (getattr(t, "fact_id", None) for t in self.cited)
        return list(dict.fromkeys(ident for ident in found if ident))

    @property
    def hole_lines(self) -> tuple[int, ...]:
        return tuple(
            index + 1
            for index, line in enumerate(self.lines)
            if line.origin is not None and line.origin.kind == "hole"
        )

    def origin_at(self, line: int | None, column: int | None) -> Origin | None:
        """Map a 1-based Lean ``line`` and 0-based ``column`` back to its Python :class:`Origin`."""
        if line is None or not 1 <= line <= len(self.lines):
            return None
        emitted = self.lines[line - 1]
        if column is not None:
            inside = [
                (end - start, origin)
                for start, end, origin in emitted.spans
                if start <= column < end
            ]
            if inside:
                return min(inside, key=lambda pair: pair[0])[1]
        if emitted.origin is not None:
            return emitted.origin
        for above in range(line - 2, -1, -1):
            if self.lines[above].origin is not None:
                return self.lines[above].origin
        return None


# }}}


# {{{ names & statement classification


class _Names:
    def __init__(self, taken: set[str]) -> None:
        self.used = set(taken)

    def fresh(self, stem: str) -> str:
        return fresh_name(stem, self.used)

    def numbered(self, stem: str) -> str:
        return fresh_name(stem, self.used, always_suffix=True)

    def copy(self) -> _Names:
        return _Names(set(self.used))


def _mentioned(term: Any) -> set[str]:
    from lanky.lean import _mentioned as mentioned

    return set(mentioned(term))


def _given_names(theorem: Any, names: _Names) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, prop in theorem.hypotheses:
        parts = conjuncts(prop) or (prop,)
        stem = f"{name}_" if name in ROOT_NAMES or name == "Lanky" else name
        if len(parts) == 1:
            out[name] = [names.fresh(stem)]
        else:
            out[name] = [names.fresh(f"{stem}_{index}") for index in range(1, len(parts) + 1)]
    return out


@dataclass(frozen=True, eq=False)
class _Param:
    binder: bool
    lean: str
    kind: str
    var: str | None = None
    term: Any = None
    given: str | None = None
    cited: Any = None


def _classified(
    statement: LeanStatement, roles: Sequence[tuple[str, str | None, str | None]], names: _Names
) -> tuple[LeanStatement, list[_Param]]:
    from lanky.induction import domain_conditions

    bounds = {hyp: family for family, hyp in statement.codomain_bounds}
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    anchors = statement.anchors or (len(statement.binders),) * len(statement.hypotheses)
    renamed: list[tuple[str, str]] = []
    kinds: list[_Param] = []
    guard_index = 0
    counted: dict[int, int] = {}

    for index, ((name, text), term) in enumerate(zip(statement.hypotheses, terms, strict=True)):
        if term is not None:
            kind, given, lean = roles[guard_index]
            guard_index += 1
            raw_name = lean if kind == "given" and lean is not None else names.fresh("hguard")
            ident = lean_identifier(raw_name)
            renamed.append((ident, text))
            kinds.append(_Param(False, ident, kind, term=term, given=given))
        elif name in bounds:
            family = bounds[name]
            ident = lean_identifier(names.fresh(f"h{family}_bound"))
            renamed.append((ident, text))
            sort = statement.types.get(family)
            kinds.append(
                _Param(
                    False,
                    ident,
                    "bound",
                    var=family,
                    term=codomain_bound(Var(family), sort) if sort is not None else None,
                )
            )
        else:
            anchor = anchors[index]
            var = statement.variables[anchor - 1]
            position = counted.get(anchor, 0)
            counted[anchor] = position + 1
            guards = domain_conditions(Var(var), statement.types[var])
            stem = f"h{var}" if position == 0 else f"h{var}_{position}"
            ident = lean_identifier(names.fresh(stem))
            renamed.append((ident, text))
            kinds.append(
                _Param(
                    False,
                    ident,
                    "domain",
                    var=var,
                    term=guards[position] if position < len(guards) else None,
                )
            )
    named = replace(
        statement,
        hypotheses=tuple(renamed),
        codomain_bounds=tuple(
            (family, renamed[index][0])
            for index, (hyp, _) in enumerate(statement.hypotheses)
            if (family := bounds.get(hyp)) is not None
        ),
    )
    params = [
        kinds[index]
        if is_hyp
        else _Param(True, named.binders[index][0], "binder", var=named.variables[index])
        for is_hyp, index in named._parameters()
    ]
    return named, params


def _with_cited(
    statement: LeanStatement, params: list[_Param], cited: list[tuple[str, str, Any]]
) -> tuple[LeanStatement, list[_Param]]:
    if not cited:
        return statement, params
    anchors = statement.anchors or (len(statement.binders),) * len(statement.hypotheses)
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    added = tuple((lean_identifier(lean), text) for lean, text, _ in cited)
    named = replace(
        statement,
        hypotheses=(*statement.hypotheses, *added),
        hypothesis_terms=(*terms, *(None,) * len(added)),
        anchors=(*anchors, *(len(statement.binders),) * len(added)),
    )
    more = [_Param(False, lean_identifier(lean), "cited", cited=t) for lean, _, t in cited]
    return named, [*params, *more]


def _shape_from_statement(statement: LeanStatement) -> Shape:
    roles = [("guard", None, None)] * sum(
        1 for term in (statement.hypothesis_terms or ()) if term is not None
    )
    _named, params = _classified(statement, roles, _Names(set()))
    binders: list[tuple[Var, Any]] = []
    premises: list[tuple[str, Any]] = []
    for param in params:
        if param.binder:
            binders.append((Var(param.var), statement.types[param.var]))
            premises.append(("value", param.var))
        else:
            premises.append(("proof", param.term))
    inner = shape_of(statement.goal_term)
    return Shape(tuple(binders) + inner.binders, tuple(premises) + inner.premises, inner.body)


def _cached_cited_entry(theorem: Any, mathlib: bool) -> tuple[LeanStatement, Shape, bool]:
    """Return ``(statement, shape, has_opaque)`` for a theorem, cached across proofs."""
    from lanky.opaque_parameters import _PROOF_NAMES, symbols_of
    from lanky.plugins import registry

    name = theorem.__name__
    goal = getattr(theorem, "goal", None)
    variables = getattr(theorem, "variables", None)
    hypotheses = getattr(theorem, "hypotheses", None)
    use_cache = not _PROOF_NAMES.get() and goal is not None
    if use_cache:
        strat_key = tuple(id(s) for s in registry.tactic_strategies)
        key = (id(theorem), name, mathlib, strat_key)
        hit = _CITED_CACHE.get(key)
        if (
            hit is not None
            and hit[0] is theorem
            and hit[1] is goal
            and hit[2] is variables
            and hit[3] is hypotheses
        ):
            return hit[4], hit[5], False
    term = theorem.term
    has_opaque = bool(symbols_of(term))
    if has_opaque:
        use_cache = False
    stmt = statement_of(term, name, mathlib=mathlib)
    shape = _shape_from_statement(stmt)
    if use_cache:
        if len(_CITED_CACHE) >= _CITED_CACHE_MAX:
            _CITED_CACHE.clear()
        _CITED_CACHE[key] = (theorem, goal, variables, hypotheses, stmt, shape)
    return stmt, shape, has_opaque


def cited_text(theorem: Any, mathlib: bool) -> str:
    """Restated Lean proposition for a cited theorem (proved text if recorded, else printed)."""
    from lanky.citations import proved_text

    fid = getattr(theorem, "fact_id", None)
    if fid is not None:
        found = proved_text(fid, getattr(theorem, "term", None))
        if found is not None:
            return found.text
    stmt, _shape, has_opaque = _cached_cited_entry(theorem, mathlib)
    if has_opaque:
        raise UnsupportedTerm(
            f"{theorem.__name__} has no proved text for every interpretation of its opaque "
            "functions; include the cited recurrence in uses= to instantiate its own symbols"
        )
    return stmt.proposition


def _cited_premises(theorem: Any, mathlib: bool, names: _Names | None = None) -> Shape:
    del names
    return _cached_cited_entry(theorem, mathlib)[1]


# }}}


# {{{ the measure


def _upper_bound(name: str, domain: Any, conditions: Sequence[Any]) -> Any:
    from lanky.terms import free_variables

    for condition in conditions:
        if not isinstance(condition, prim.Comparison):
            continue
        left, op, right = condition.left, condition.operator, condition.right
        if isinstance(right, prim.Variable) and right.name == name:
            left, right = right, left
            op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
        if not (isinstance(left, prim.Variable) and left.name == name):
            continue
        if name in free_variables(right):
            continue
        if op == "<=":
            return right
        if op == "<":
            return right - 1
    base = _unrefined(domain)
    return base.bound - 1 if isinstance(base, FinType) else None


def measure(claim: ClaimDef, calls: Sequence[Citation], conditions: Sequence[Any]) -> Measure:
    """Find a termination measure (down, up, or lexicographic) decreasing across ``calls``."""
    params = list(claim.params)
    integer = [name for name, dom in zip(params, claim.domains, strict=True) if integer_sort(dom)]
    changes = [
        {name: offset_of(call.values[params.index(name)], name) for name in integer}
        for call in calls
    ]
    for name in integer:
        if all(ch[name] is not None and ch[name] <= -1 for ch in changes):
            return Measure("down", (name,), said=f"induction on {name}")
    for name in integer:
        if all(ch[name] is not None and ch[name] >= 1 for ch in changes):
            bound = _upper_bound(name, claim.domains[params.index(name)], conditions)
            if bound is not None:
                return Measure(
                    "up", (name,), bound=bound, said=f"induction on {name}, up to {render(bound)}"
                )
    for first in integer:
        for second in integer:
            if first != second and all(
                (ch[first] is not None and ch[first] <= -1)
                or (ch[first] == 0 and ch[second] is not None and ch[second] <= -1)
                for ch in changes
            ):
                return Measure("lex", (first, second), said=f"induction on ({first}, {second})")
    offending = next(
        (
            call
            for call, ch in zip(calls, changes, strict=True)
            if not any(v is not None and v <= -1 for v in ch.values())
        ),
        calls[0],
    )
    at = ", ".join(params)
    if len(integer) == 1:
        which = f"{integer[0]} is not smaller than at ({at})"
    elif len(integer) == 2:
        which = f"neither {integer[0]} nor {integer[1]} is smaller than at ({at})"
    elif integer:
        which = f"none of {', '.join(integer)} is smaller than at ({at})"
    else:
        which = "the claim has no integer variable to be smaller"
    raise ProofError(
        "measure",
        f"{offending.text()} is not at smaller values: {which}",
        offending.line,
        fix=(
            "cite the conclusion where one value is smaller, as a - 2, and stays a natural "
            "number, or loop over a bounded domain with reversed(...) for one that climbs"
        ),
    )


# }}}


# {{{ compiler-synthesized helper tactics (nonzero denominators, power shifts)


@dataclass
class _Scope:
    types: Mapping[str, Any]
    facts: tuple[Any, ...] = ()
    mathlib: bool = True
    shadowed: frozenset[str] = frozenset()
    taken: set[str] = field(default_factory=set)

    def fresh(self, stem: str) -> str:
        name, index = stem, 1
        while name in self.taken or name in self.types:
            name = f"{stem}_{index}"
            index += 1
        self.taken.add(name)
        return name

    def render(
        self,
        term: Any,
        atomic: bool = False,
        types: Mapping[str, Any] | None = None,
        sort: Any = None,
    ) -> str:
        scope = dict(self.types if types is None else types)
        if isinstance(term, FamilyValue):
            inner = dict(scope)
            current = _unrefined(sort)
            for var in term.parameters:
                if not isinstance(current, FnType):
                    break
                inner[var.name] = current.domain
                current = _unrefined(current.codomain)
            with proof_exponents(self.natural):
                text = render_term(term.body, inner, self.mathlib, self.shadowed)
            return f"(fun {' '.join(var.name for var in term.parameters)} => {text})"
        with proof_exponents(self.natural):
            return render_term(term, scope, self.mathlib, self.shadowed, atomic=atomic)

    def natural(self, term: Any) -> bool:
        return implied(Comparison(term, ">=", 0), self.facts, self.types) is True

    def ring(self, *terms: Any) -> str:
        kinds = []
        for term in terms:
            try:
                kinds.append(number_type(term, self.types, mathlib=self.mathlib))
            except Exception:  # noqa: BLE001 - untypable term defaults to Int
                kinds.append("Int")
        for wide in ("ℂ", "ℝ"):
            if wide in kinds:
                return wide
        return kinds[0] if kinds else "Int"


def _denominators(term: Any) -> tuple[Any, ...]:
    found: list[Any] = []
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, FamilyValue):
            stack.append(node.body)
            continue
        if isinstance(node, prim.Quotient):
            found.append(node.denominator)
        if isinstance(node, prim.ExpressionNode):
            stack.extend(_children(node))
        elif isinstance(node, tuple):
            stack.extend(node)
    return tuple(found)


def nonzero_lines(
    terms: Iterable[Any],
    scope: _Scope,
    *,
    _denoms: Callable[[Any], Sequence[Any]] = _denominators,
) -> list[str]:
    """Emit ``try have nz ... ≠ 0`` lines for integer and modulus-squared denominators."""
    if not scope.mathlib:
        return []
    term_list = list(terms)
    ring: str | None = None
    lines: list[str] = []
    seen: list[Any] = []
    for term in term_list:
        for denominator in _denoms(term):
            if isinstance(denominator, int | float) or any(
                denominator is other or same(denominator, other) for other in seen
            ):
                continue
            seen.append(denominator)
            if _is_modulus_squared(denominator):
                inner = scope.render(denominator.argument.children[0], atomic=True)
                name = scope.fresh("nz")
                lines.append(
                    f"try have {name} : Complex.re ({inner} * (starRingEnd ℂ) {inner}) ≠ 0 := by "
                    f"rw [Complex.mul_conj, Complex.ofReal_re]; "
                    f"exact (Complex.normSq_pos.mpr (by assumption)).ne'"
                )
                continue
            try:
                kind = number_type(denominator, scope.types, mathlib=True)
            except Exception:  # noqa: BLE001 - untypable denominator gets nothing
                continue
            if (
                kind != "Int"
                or implied(Comparison(denominator, "!=", 0), scope.facts, scope.types) is not True
            ):
                continue
            if ring is None:
                sides = [side for t in term_list for side in _sides(t)]
                ring = scope.ring(*sides) if sides else "ℝ"
                if ring not in ("ℝ", "ℂ"):
                    ring = "ℝ"
            text = scope.render(denominator)
            name = scope.fresh("nz")
            lines.append(
                f"try have {name} : (({text} : Int) : {ring}) ≠ 0 := by "
                f"exact_mod_cast (show ({text} : Int) ≠ 0 by omega)"
            )
            lines.append(f"try push_cast at {name}")
    return lines


def _sides(term: Any) -> tuple[Any, ...]:
    return (term.left, term.right) if isinstance(term, prim.Comparison) else (term,)


def _is_modulus_squared(term: Any) -> bool:
    if not (isinstance(term, Elementary) and term.function == "real"):
        return False
    inner = term.argument
    if not (isinstance(inner, prim.Product) and len(inner.children) == 2):
        return False
    first, second = inner.children
    return (
        isinstance(second, Elementary)
        and second.function == "conj"
        and (first is second.argument or same(first, second.argument))
    )


def _powers(term: Any) -> tuple[prim.Power, ...]:
    found: list[prim.Power] = []
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Power):
            found.append(node)
        if isinstance(node, prim.ExpressionNode):
            stack.extend(_children(node))
        elif isinstance(node, tuple):
            stack.extend(node)
    return tuple(found)


def shift_lines(
    goal: Any,
    facts: Sequence[Any],
    scope: _Scope,
    *,
    _pows: Callable[[Any], Sequence[prim.Power]] = _powers,
) -> list[str]:
    """Emit ``pow_succ``/``pow_add`` rewrites aligning goal powers with shifted fact exponents."""
    if not scope.mathlib:
        return []
    goal_powers = [
        p
        for p in _pows(goal)
        if isinstance(p.exponent, prim.Variable) and p.exponent.name in scope.types
    ]
    if not goal_powers:
        return []
    fact_powers = [p for fact in facts for p in _pows(fact)]
    if not fact_powers:
        return []
    shifts: dict[str, int] = {}
    for power in goal_powers:
        exponent = power.exponent
        for other in fact_powers:
            if not (other.base is power.base or same(other.base, power.base)):
                continue
            delta = offset_of(other.exponent, exponent.name)
            if delta is None or delta >= 0:
                continue
            offset = -delta
            if not scope.natural(exponent - offset):
                continue
            current = shifts.get(exponent.name)
            if current is None or offset < current:
                shifts[exponent.name] = offset
    lines = []
    for name, offset in sorted(shifts.items()):
        lemma = "pow_succ" if offset == 1 else "pow_add"
        variable = scope.render(Var(name), atomic=True)
        lines.append(
            f"rw [show {variable}.toNat = ({variable} - {offset}).toNat + {offset} by omega, "
            f"{lemma}]"
        )
    return lines


# }}}


# {{{ emitting the proof


@dataclass(eq=False)
class _Context:
    pins: dict[str, Any]
    conditions: list[tuple[Any, int]]
    facts: list[Any]
    guards: tuple[Any, ...] = ()
    questions: list[Question] = field(default_factory=list)
    asserted: list[Instance] = field(default_factory=list)

    def branch(self, question: Question, holds: Any) -> _Context:
        return _Context(
            dict(self.pins),
            [*self.conditions, (holds, question.line)],
            [*self.facts, holds],
            self.guards,
            [*self.questions, replace(question, answer=holds is question.prop)],
            list(self.asserted),
        )


class _Compiler:
    def __init__(self, proof: Proof, mathlib: bool, as_cited: str | None = None) -> None:
        from lanky.opaque_parameters import shared_sources
        from lanky.proofs import hints

        self.proof = proof
        self.as_cited = as_cited
        self.theorem = proof.theorem
        self.mathlib = mathlib
        self.goal = proof.conclusion
        self.renaming: dict[str, Any] = {}
        theorem = proof.theorem
        taken = _mentioned(theorem.term) | {name for name, _ in theorem.variables}
        if proof.claim is not None:
            taken |= set(proof.claim.params)
        self.names = _Names(taken | {"Lanky"})
        self.given = _given_names(theorem, self.names)
        self.local_sources = {
            key: (name, self.names.fresh(name), term)
            for key, name, term in shared_sources(theorem.term, theorem.opaque_premises)
        }
        self.cited: list[tuple[str, str, Any]] = []
        self._cited_lean: dict[int, str] = {}
        for cited in proof.cited:
            if self._local_recurrence(cited) is not None:
                continue
            lean = self.names.fresh(cited.__name__)
            try:
                text = cited_text(cited, mathlib)
            except UnsupportedTerm as exc:
                raise ProofError(
                    "unsupported",
                    f"the proof cites {cited.__name__}, which Lean cannot state: {exc}",
                    None,
                ) from None
            self.cited.append((lean, text, cited))
            self._cited_lean[id(cited)] = lean
        self._premises(list(proof.cited))
        self.steps: list[Step] = []
        self.lines: list[_Line] = []
        self.outline: list[tuple[int | None, str, str, str, str, str]] = []
        self._case = ""
        self._outlining = True
        self.routine = 0
        # Per-compile memo tables
        self._hint_cache = hints.HintCache(hints.default_hint_dir())
        self._shape_cache: dict[int, list[Shape]] = {}
        self._denom_cache: dict[int, tuple[Any, tuple[Any, ...]]] = {}
        self._power_cache: dict[int, tuple[Any, tuple[prim.Power, ...]]] = {}
        self._cyclic_cache: dict[int, tuple[Any, bool]] = {}
        self._norm_str: str | None = None
        self._cleared_str: str | None = None
        self._exp_strs: dict[bool, str] = {}
        self._discharge_fallback: str | None = None
        self._nonneg_discharge: str | None = None

    def _denoms_cached(self, term: Any) -> tuple[Any, ...]:
        key = id(term)
        hit = self._denom_cache.get(key)
        if hit is not None and hit[0] is term:
            return hit[1]
        res = _denominators(term)
        self._denom_cache[key] = (term, res)
        return res

    def _powers_cached(self, term: Any) -> tuple[prim.Power, ...]:
        key = id(term)
        hit = self._power_cache.get(key)
        if hit is not None and hit[0] is term:
            return hit[1]
        res = _powers(term)
        self._power_cache[key] = (term, res)
        return res

    def _cyclic_cached(self, fact: Any) -> bool:
        key = id(fact)
        hit = self._cyclic_cache.get(key)
        if hit is not None and hit[0] is fact:
            return hit[1]
        res = _is_cyclic_eq(fact)
        self._cyclic_cache[key] = (fact, res)
        return res

    def _shapes_of(self, source: Any) -> list[Shape]:
        key = id(source)
        cached = self._shape_cache.get(key)
        if cached is not None:
            return cached
        if isinstance(source, Given):
            shapes = [shape_of(part) for part in source.parts]
        elif self._local_recurrence(source) is not None:
            shapes = [shape_of(source.term)]
        else:
            shapes = [_cited_premises(source, self.mathlib)]
        self._shape_cache[key] = shapes
        return shapes

    def _local_recurrence(self, source: Any) -> str | None:
        if not self.local_sources:
            return None
        from lanky.terms import structurally_equal

        local = self.local_sources.get(getattr(source, "fact_id", None))
        return local[1] if local is not None and structurally_equal(local[2], source.term) else None

    def _premises(self, theorems: list[Any]) -> None:
        from lanky.citations import premises_of

        seen = {getattr(t, "fact_id", None) for t in theorems}
        stack: list[Premise] = []
        for theorem in theorems:
            identifier = getattr(theorem, "fact_id", None)
            if not identifier:
                continue
            try:
                stack.extend(premises_of(identifier, term=getattr(theorem, "term", None)))
            except ValueError as exc:
                raise ProofError(
                    "unsupported", f"the proof cites {theorem.__name__}: {exc}"
                ) from None
        while stack:
            premise = stack.pop(0)
            if premise.fact_id in seen:
                continue
            seen.add(premise.fact_id)
            lean = self.names.fresh(premise.__name__)
            self.cited.append((lean, premise.text, premise))
            self._cited_lean[id(premise)] = lean
            stack.extend(premise.premises)

    # {{{ statements

    def _roles(self, goal_guards: Sequence[Any]) -> list[tuple[str, str | None, str | None]]:
        roles: list[tuple[str, str | None, str | None]] = []
        for name, prop in self.theorem.hypotheses:
            for index, _ in enumerate(conjuncts(prop) or (prop,)):
                roles.append(("given", name, self.given[name][index]))
        roles.extend(("guard", None, None) for _ in goal_guards)
        roles.extend(("given", name, lean) for name, lean, _ in self.local_sources.values())
        return roles

    def main_statement(self) -> tuple[LeanStatement, list[_Param]]:
        theorem = self.theorem
        if not theorem.opaque_premises:
            statement = _cached_cited_entry(theorem, self.mathlib)[0]
        else:
            statement = statement_of(
                theorem.term,
                theorem.__name__,
                mathlib=self.mathlib,
                opaque_premises=theorem.opaque_premises,
            )
        names = self.names.copy() if self.proof.claim is not None else self.names
        named, params = _classified(statement, self._roles(()), names)
        return _with_cited(named, params, self.cited)

    def claim_statement(self) -> tuple[LeanStatement, list[_Param], Any]:
        from lanky.opaque_parameters import _PROOF_NAMES, symbols_of
        from lanky.plugins import registry

        theorem, goal = self.theorem, self.goal
        goal_guards: list[Any] = []
        body = goal
        if isinstance(goal, Forall):
            goal_guards = list(conjuncts(goal.guard))
            body = goal.body
        use_cache = not theorem.opaque_premises and not _PROOF_NAMES.get()
        statement: LeanStatement | None = None
        if use_cache:
            strat_key = tuple(id(s) for s in registry.tactic_strategies)
            key = (id(theorem), f"{theorem.__name__}.claim", self.mathlib, strat_key)
            hit = _CITED_CACHE.get(key)
            if (
                hit is not None
                and hit[0] is theorem
                and hit[1] is goal
                and hit[2] is theorem.variables
                and hit[3] is theorem.hypotheses
            ):
                statement = hit[4]
        if statement is None:
            binders = [(Var(name), sort) for name, sort in theorem.variables]
            if isinstance(goal, Forall):
                binders += list(goal.binders)
            props = [
                part for _, prop in theorem.hypotheses for part in (conjuncts(prop) or (prop,))
            ]
            guard_terms = props + goal_guards
            guard: Any = (
                guard_terms[0]
                if len(guard_terms) == 1
                else (LogicalAnd(tuple(guard_terms)) if guard_terms else None)
            )
            term = Forall(tuple(binders), body, guard)
            if use_cache and symbols_of(term):
                use_cache = False
            statement = statement_of(
                term,
                theorem.__name__,
                mathlib=self.mathlib,
                opaque_premises=theorem.opaque_premises,
            )
            statement = replace(statement, name=f"{statement.name}.claim")
            if use_cache:
                if len(_CITED_CACHE) >= _CITED_CACHE_MAX:
                    _CITED_CACHE.clear()
                _CITED_CACHE[key] = (
                    theorem,
                    goal,
                    theorem.variables,
                    theorem.hypotheses,
                    statement,
                    Shape((), (), None),
                )
        named, params = _classified(statement, self._roles(goal_guards), self.names)
        named, params = _with_cited(named, params, self.cited)
        return named, params, body

    # }}}

    def compile(self) -> Command:
        proof, theorem = self.proof, self.theorem
        main, main_params = self.main_statement()
        self.declared = main.declared_name
        lines: list[_Line] = []
        measured: Measure | None = None
        base = [part for _, prop in theorem.hypotheses for part in conjuncts(prop)]
        goal_guards = list(conjuncts(self.goal.guard)) if isinstance(self.goal, Forall) else []
        context = _Context({}, [], [*base, *goal_guards], tuple(goal_guards))
        if proof.claim is not None:
            claim_stmt, claim_params, body = self.claim_statement()
            self.claim_declared = claim_stmt.declared_name
            self.claim_params = claim_params
            self.types = dict(claim_stmt.types)
            self.shadowed = claim_stmt.shadowed
            conditions = [
                p.term for p in claim_params if p.kind in ("guard", "given") and p.term is not None
            ]
            if (calls := proof.calls):
                measured = measure(proof.claim, calls, conditions)
            tactic = self._node(proof.root, context, body)
            lines.append(_Line(ELABORATION_OPTIONS))
            lines.extend(self._head(claim_stmt, Origin("statement", proof.claim.line)))
            lines.extend(_indented(tactic, "  ", "  "))
            if measured is not None:
                lines.extend(self._termination(measured, Origin("measure", proof.claim.line)))
            lines.extend((_Line(""), _Line(ELABORATION_OPTIONS)))
            lines.extend(self._head(main, Origin("main", proof.claim.line)))
            lines.extend(_indented(self._apply_claim(main, claim_params), "  ", "  "))
        else:
            self.types = dict(main.types)
            self.shadowed = main.shadowed
            intro, body = self._intro(main)
            if isinstance(self.goal, Forall):
                for var, domain in self.goal.binders:
                    self.types[var.name] = domain
            tactic = intro + self._node(proof.root, context, body)
            lines.append(_Line(ELABORATION_OPTIONS))
            lines.extend(self._head(main, Origin("statement", proof.lines[0])))
            lines.extend(_indented(tactic, "  ", "  "))
        audited: tuple[str, ...] = (self.declared,)
        if self.as_cited is not None:
            lines.append(_Line(""))
            lines.extend(self._as_cited(main_params))
            audited = (self.declared, f"{self.declared}.as_cited")
        lines.append(_Line(""))
        lines.extend(
            _Line(line, Origin("audit", proof.lines[0]))
            for line in audit_lines(audited).splitlines()
        )
        return Command(
            source="\n".join(line.text for line in lines) + "\n",
            lines=lines,
            declared=self.declared,
            mathlib=self.mathlib,
            measure=measured,
            summary=self._summary(measured),
            steps=self.steps,
            cited=[t for _, _, t in self.cited],
            restated=tuple(
                (t.__name__, getattr(t, "fact_id", None) or "", text, getattr(t, "term", None))
                for _, text, t in self.cited
            ),
            as_cited=self.as_cited,
            audited=audited,
            holes=tuple(self.proof.holes),
            outline=self.outline,
        )

    def _as_cited(self, main_params: list[_Param]) -> list[_Line]:
        origin = Origin("as_cited", self.proof.lines[0])
        head = f"theorem {self.declared}.as_cited"
        cited = [(lean_identifier(lean), text) for lean, text, _ in self.cited]
        if cited:
            head += " " + " ".join(f"({lean} : {text})" for lean, text in cited)
        own = [p for p in main_params if p.kind != "cited"]
        lines = [_Line(ELABORATION_OPTIONS), _Line(f"{head} :", origin)]
        if not own and not cited:
            return [
                *lines,
                _Line(f"    {self.as_cited} :=", origin),
                _Line(f"  {self.declared}", origin),
            ]
        names = [self.names.fresh(f"x_{i}") for i in range(1, len(own) + 1)]
        lines.append(_Line(f"    {self.as_cited} := by", origin))
        if names:
            lines.append(_Line(f"  intro {' '.join(names)}", origin))
        arguments = " ".join([*names, *(lean for lean, _ in cited)])
        lines.append(_Line(f"  exact {self.declared} {arguments}", origin))
        return lines

    def _summary(self, measured: Measure | None) -> str:
        cases, steps, routine, holes = (
            len(self.proof.leaves),
            len(self.steps),
            self.routine,
            len(self.proof.holes),
        )
        parts = []
        if measured is not None:
            parts.append(measured.said)
        if cases > 1:
            parts.append(f"{cases} cases")
        if steps or not routine:
            parts.append("1 step" if steps == 1 else f"{steps} steps")
        if routine:
            parts.append("1 routine" if routine == 1 else f"{routine} routine")
        if holes:
            parts.append("1 step left open" if holes == 1 else f"{holes} steps left open")
        text = ", ".join(parts)
        used = [t for _, _, t in self.cited if not isinstance(t, Premise)]
        if used:
            here = getattr(self.theorem, "module", None)
            listing = _listing([t.__name__ for t in used])
            modules = {getattr(t, "module", None) for t in used}
            if len(modules) == 1 and next(iter(modules)) not in (None, here):
                listing += f" from {next(iter(modules))}"
            text += f", using {listing}"
        return text

    def _head(self, statement: LeanStatement, origin: Origin) -> list[_Line]:
        head = f"theorem {statement.declared_name}"
        if statement.parameters:
            head = f"{head} {statement.parameters}"
        return [_Line(f"{head} : {statement.goal} := by", origin)]

    def _termination(self, measured: Measure, origin: Origin) -> list[_Line]:
        names = [lean_identifier(name) for name in measured.names]
        if measured.kind == "down":
            return [
                _Line(f"termination_by {names[0]}.toNat", origin),
                _Line("decreasing_by all_goals omega", origin),
            ]
        if measured.kind == "up":
            bound = render_term(measured.bound, self.types, self.mathlib, self.shadowed)
            return [
                _Line(f"termination_by ({bound} - {names[0]}).toNat", origin),
                _Line("decreasing_by all_goals omega", origin),
            ]
        return [_Line(f"termination_by ({names[0]}.toNat, {names[1]}.toNat)", origin)]

    def _intro(self, statement: LeanStatement) -> tuple[list[_Line], Any]:
        from lanky.lean import _goal_intro, dialect

        goal = self.goal
        if not isinstance(goal, Forall):
            return [], goal
        with dialect(self.mathlib):
            names, variables, _guards, _naturals, introduced = _goal_intro(statement)
        self.renaming = {
            var.name: Var(introduced[var.name])
            for var in variables
            if introduced[var.name] != lean_identifier(var.name)
        }
        origin = Origin("statement", self.proof.lines[0])
        return [_Line(f"intro {' '.join(names)}", origin)], _subst(goal.body, self.renaming)

    def _apply_claim(self, main: LeanStatement, claim_params: list[_Param]) -> list[_Line]:
        from lanky.lean import _goal_intro, dialect

        origin = Origin("main", self.proof.claim.line if self.proof.claim else None)
        lines: list[_Line] = []
        introduced: dict[str, str] = {}
        if isinstance(self.goal, Forall):
            with dialect(self.mathlib):
                names, _variables, _guards, _naturals, introduced = _goal_intro(main)
            lines.append(_Line(f"intro {' '.join(names)}", origin))
            taken = {
                *names,
                *(name for name, _ in main.binders),
                *(name for name, _ in main.hypotheses),
            }
            if (more := self._inner_intro(introduced, taken)):
                lines.append(_Line(f"intro {' '.join(more)}", origin))
        arguments = [
            introduced.get(p.var, lean_identifier(p.var))
            if p.binder
            else (p.lean if p.kind in ("given", "cited") else "(by assumption)")
            for p in claim_params
        ]
        lines.append(_Line(f"exact {self.claim_declared} {' '.join(arguments)}".rstrip(), origin))
        return lines

    def _inner_intro(self, introduced: dict[str, str], taken: set[str]) -> list[str]:
        from lanky.lean import domain_guards
        from lanky.surface import levels

        claim = self.proof.claim
        depth = len(claim.levels) if claim is not None and claim.levels else 1
        found = levels(self.theorem.goal)[:depth]
        names: list[str] = []
        scope, used = dict(self.types), set(taken)
        for binders, guard in found[1:]:
            for var, domain in binders:
                lean = fresh_name(lean_identifier(var.name), used)
                introduced[var.name] = lean
                names.append(lean)
                for _ in domain_guards(var, domain, scope, mathlib=self.mathlib):
                    names.append(fresh_name("hd", used))
                scope[var.name] = domain
            for _ in conjuncts(guard):
                names.append(fresh_name("hg", used))
        return names

    # {{{ the tree

    def _subst_ctx(self, term: Any, context: _Context) -> Any:
        if not self.renaming and not context.pins:
            return term
        if not self.renaming:
            return substitute(term, context.pins)
        if not context.pins:
            return substitute(term, self.renaming)
        return substitute(term, {**self.renaming, **context.pins})

    def _render(self, term: Any, context: _Context, atomic: bool = False) -> str:
        return render_term(
            self._subst_ctx(term, context), self.types, self.mathlib, self.shadowed, atomic=atomic
        )

    def _prop(self, prop: Any, context: _Context) -> str:
        return render_prop(self._subst_ctx(prop, context), self.types, self.mathlib, self.shadowed)

    def _node(self, node: Node, context: _Context, claim: Any) -> list[_Line]:
        lines = self._items(node.items, context)
        if node.leaf is not None and node.question is None:
            return lines + self._leaf(node.leaf, context, claim)
        question = node.question
        assert question is not None
        name = self.names.numbered("case")
        origin = Origin("split", question.line, {"condition": question.prop})
        try:
            condition = self._prop(question.prop, context)
        except UnsupportedTerm as exc:
            raise ProofError(
                "unsupported",
                f"Lean cannot state the case split {render(question.prop)}: {exc}",
                question.line,
            ) from None
        lines.append(_Line(f"by_cases {lean_identifier(name)} : {condition}", origin))
        for answer, branch in ((True, node.then), (False, node.otherwise)):
            holds = question.prop if answer else negated(question.prop)
            inner = context.branch(question, holds)
            body = self._pins(holds, inner, question.line)
            if branch is None:
                body.extend((_Line("exfalso", origin), _Line("omega", origin)))
            else:
                self._case = _label_of(inner.questions)
                body.extend(self._node(branch, inner, claim))
            lines.extend(_indented(body, "· ", "  "))
        return lines

    def _pins(self, prop: Any, context: _Context, line: int) -> list[_Line]:
        here = _subst(prop, context.pins)
        local = list(self.proof.claim.params) if self.proof.claim is not None else []
        found = pins(here, self.types, [n for n in local if n not in context.pins])
        out: list[_Line] = []
        origin = Origin("pin", line, {"condition": prop})
        for name, value in found:
            pin = lean_identifier(self.names.numbered("pin"))
            ident = lean_identifier(name)
            text = render_term(value, self.types, self.mathlib, self.shadowed)
            out.append(_Line(f"have {pin} : {ident} = {text} := by omega", origin))
            out.append(_Line(f"subst {ident}", origin))
            context.pins[name] = value
            sub = {name: value}
            context.pins = {k: substitute(t, sub) for k, t in context.pins.items()}
            context.asserted = [
                replace(inst, body=substitute(inst.body, sub)) for inst in context.asserted
            ]
        return out

    def _items(self, items: Sequence[Any], context: _Context) -> list[_Line]:
        lines: list[_Line] = []
        for item in items:
            if isinstance(item, Question):
                lines.extend(self._pins(item.condition, context, item.line))
                context.facts.append(item.condition)
            elif isinstance(item, Asserted):
                lines.extend(self._asserted(item, context))
        return lines

    # }}}

    # {{{ a step asserted

    def _asserted(self, step: Asserted, context: _Context) -> list[_Line]:
        lines: list[_Line] = []
        first_row = True
        for part in step.parts:
            name = self.names.numbered("step")
            origin = Origin("asserted", step.line, {"step": step})
            if isinstance(part, TracedChain):
                try:
                    statement = (
                        f"{self._step_term(part.start, context)} "
                        f"{_LEAN_RELATION[part.relation]} {self._step_term(part.end, context)}"
                    )
                except UnsupportedTerm as exc:
                    raise ProofError(
                        "unsupported", f"Lean cannot state the step: {exc}", step.line
                    ) from None
                lines.append(_Line(f"have {lean_identifier(name)} : {statement} := by", origin))
                before = len(self.steps)
                self._outlining = False
                try:
                    if len(part.links) == 1:
                        left, link = next(part.steps())
                        body = self._link(left, link, step, context)
                    else:
                        body = self._calc(part, step, context)
                finally:
                    self._outlining = True
                self._check_every_fact_fits(step, self.steps[before:])
                lines.extend(_indented(body, "  ", "  "))
                self._outline_assert(step, part, self.steps[before:], first_row)
                prop = part.claim
            else:
                try:
                    statement = self._prop(part, context)
                except UnsupportedTerm as exc:
                    raise ProofError(
                        "unsupported", f"Lean cannot state the step: {exc}", step.line
                    ) from None
                lines.append(_Line(f"have {lean_identifier(name)} : {statement} := by", origin))
                goal = _subst(part, context.pins)
                if step.hole:
                    body = [_Line("sorry", Origin("hole", step.line, {"claim": goal}))]
                    self._outline_row(step.line, render(goal), "", "", "left open (by(...))")
                else:
                    self._outlining = False
                    try:
                        body, made = self._step(goal, step.facts, step, context, step.line)
                    finally:
                        self._outlining = True
                    self._outline_row(
                        step.line, render(goal), "", "", self._reason_text(made.instances)
                    )
                lines.extend(_indented(body, "  ", "  "))
                prop = part
            first_row = False
            pinned = _subst(prop, context.pins)
            context.asserted.append(Instance(Citation(step, None, step.line), 0, (), pinned, name))
            context.facts.append(pinned)
        return lines

    def _check_every_fact_fits(self, step: Asserted, made: Sequence[Step]) -> None:
        used = {id(inst.citation) for each in made for inst in each.instances}
        for citation in step.facts:
            if citation.values is not None or citation.is_claim or id(citation) in used:
                continue
            shapes = self._shapes_of(citation.source)
            if not any(shape.binders for shape in shapes):
                continue
            unknowns = ", ".join(var.name for var, _ in shapes[0].binders)
            raise ProofError(
                "no-point",
                f"{citation.name}: no single point of {citation.name} fits a link of this "
                f"step; write its point, as {citation.name}({unknowns}) with the values meant",
                step.line,
                fix=f"{citation.name}({unknowns})",
            )

    def _outline_assert(
        self, step: Asserted, chain: TracedChain, made: Sequence[Step], first: bool
    ) -> None:
        reason = (
            "left open (by(...))"
            if step.hole
            else self._reason_text([inst for each in made for inst in each.instances])
        )
        for index, (left, link) in enumerate(chain.steps()):
            if index == 0:
                self._outline_row(
                    step.line if first else None,
                    render(left),
                    link.relation,
                    render(link.term),
                    reason,
                )
            else:
                self.outline.append((None, "", render(left), link.relation, render(link.term), ""))

    def _outline_row(
        self, line: int | None, left: str, relation: str, right: str, reason: str
    ) -> None:
        self.outline.append((line, self._case, left, relation, right, reason))
        self._case = ""

    # }}}

    # {{{ a leaf

    def _leaf(self, leaf: Leaf, context: _Context, claim: Any) -> list[_Line]:
        here = _subst(claim, context.pins)
        word = "yield" if leaf.point else "return"
        if leaf.hole:
            self._outline_row(leaf.line, *_sides_of(here), f"left open ({word} by(...))")
            return [_Line("sorry", Origin("hole", leaf.line, {"claim": here}))]
        if (whole := self._asserted_claim(here, context)) is not None:
            return whole
        if leaf.facts is None:
            return self._finished(leaf, context, here)
        gap = self._gap(here, context)
        if gap is None:
            produced, step = self._step(here, leaf.facts, leaf, context, None)
            self._outline_leaf(leaf, here, step)
            return produced
        goal, finish = gap
        name = lean_identifier(self.names.numbered("rest"))
        origin = Origin("step", leaf.line, {"claim": here})
        try:
            statement = self._prop(goal, context)
        except UnsupportedTerm as exc:
            raise ProofError(
                "unsupported", f"Lean cannot state the step: {exc}", leaf.line
            ) from None
        produced, step = self._step(goal, leaf.facts, leaf, context, None)
        self._outline_leaf(leaf, here, step)
        return [
            _Line(f"have {name} : {statement} := by", origin),
            *_indented(produced, "  ", "  "),
            _Line(finish.format(rest=name), origin),
        ]

    def _outline_leaf(self, leaf: Leaf, claim: Any, step: Step) -> None:
        reasons = [i for i in step.instances if not isinstance(i.citation.source, Asserted)]
        self._outline_row(leaf.line, *_sides_of(claim), self._reason_text(reasons))

    def _try_step_term(self, term: Any, context: _Context) -> str | None:
        try:
            return self._step_term(term, context)
        except UnsupportedTerm:
            return None

    def _asserted_claim(self, claim: Any, context: _Context) -> list[_Line] | None:
        if not isinstance(claim, Comparison) or not context.asserted:
            return None
        cl = self._try_step_term(claim.left, context)
        cr = self._try_step_term(claim.right, context)
        if cl is None or cr is None:
            return None
        for instance in reversed(context.asserted):
            body = instance.body
            if not (isinstance(body, Comparison) and body.operator == claim.operator):
                continue
            bl = self._try_step_term(body.left, context)
            br = self._try_step_term(body.right, context)
            name = lean_identifier(instance.lean_name)
            origin = Origin("asserted-end", instance.citation.line, {"claim": claim})
            if bl == cl and br == cr:
                return [_Line(f"exact {name}", origin)]
            if claim.operator == "==" and bl == cr and br == cl:
                return [_Line(f"exact {name}.symm", origin)]
        return None

    def _gap(self, claim: Any, context: _Context) -> tuple[Any, str] | None:
        if not (isinstance(claim, Comparison) and claim.operator == "==") or not context.asserted:
            return None
        cl = self._try_step_term(claim.left, context)
        cr = self._try_step_term(claim.right, context)
        if cl is None or cr is None:
            return None
        for instance in reversed(context.asserted):
            body = instance.body
            if not (isinstance(body, Comparison) and body.operator == "=="):
                continue
            bl = self._try_step_term(body.left, context)
            br = self._try_step_term(body.right, context)
            name = lean_identifier(instance.lean_name)
            if bl == cl:
                return Comparison(body.right, "==", claim.right), f"exact {name}.trans {{rest}}"
            if br == cl:
                return Comparison(body.left, "==", claim.right), f"exact {name}.symm.trans {{rest}}"
            if br == cr:
                return Comparison(claim.left, "==", body.left), f"exact {{rest}}.trans {name}"
            if bl == cr:
                return Comparison(claim.left, "==", body.right), f"exact {{rest}}.trans {name}.symm"
        return None

    def _step(
        self,
        goal: Any,
        facts: Sequence[Citation],
        owner: Any,
        context: _Context,
        line: int | None,
        lenient: bool = False,
    ) -> tuple[list[_Line], Step]:
        lines: list[_Line] = []
        made: list[tuple[int, list[Instance]]] = []
        extra: list[Any] = []
        written: list[tuple[int, Citation]] = []
        alone: list[tuple[int, Citation]] = []
        for index, citation in enumerate(facts):
            (alone if _needs_a_point(citation) else written).append((index, citation))
        for index, citation in (*written, *alone):
            try:
                produced, instances = self._citation(
                    citation, context, goal, link=line is not None, extra=extra
                )
            except ProofError as exc:
                if lenient and exc.kind == "no-point" and citation.values is None:
                    continue
                raise
            lines.extend(produced)
            made.append((index, instances))
            for inst in instances:
                extra.extend(_sides(inst.body))
        instances_in_order = [
            inst for _, group in sorted(made, key=lambda pair: pair[0]) for inst in group
        ]
        step = Step(
            leaf=owner if isinstance(owner, Leaf) else None,
            claim=goal,
            instances=(*instances_in_order, *context.asserted),
            conditions=tuple(context.conditions),
            types=dict(self.types),
            line=line,
            owner=owner,
        )
        step = replace(step, multipliers=self._multipliers(goal, step.instances))
        self.steps.append(step)
        origin = Origin("step", step.where, {"step": step})
        lines.extend(self._closer(step, origin, context))
        if self._outlining and line is not None:
            self._outline_row(line, *_sides_of(goal), self._reason_text(instances_in_order))
        return lines, step

    def _reason_text(self, instances: Sequence[Instance]) -> str:
        reasons = []
        for inst in instances:
            citation = inst.citation
            if isinstance(citation.source, Asserted):
                continue
            at = f"({', '.join(shown(v) for v in inst.values)})"
            if citation.is_claim:
                reasons.append(("the claim", f" at {at}"))
            elif inst.values:
                reasons.append((citation.name, f" at {at}"))
            else:
                reasons.append((citation.name, ""))
        reasons = list(dict.fromkeys(reasons))
        if not reasons:
            return "by algebra"
        if len(reasons) == 1:
            name, at = reasons[0]
            return f"by {name}{',' if at and name != 'the claim' else ''}{at}"
        said = [f"{name}{at}" for name, at in reasons]
        return f"by {', '.join(said[:-1])} and {said[-1]}"

    def _link(
        self,
        left: Any,
        link: LinkStep,
        step: Asserted,
        context: _Context,
        lenient: bool = False,
    ) -> list[_Line]:
        goal = Comparison(
            _subst(left, context.pins), link.relation, _subst(link.term, context.pins)
        )
        if link.hole:
            return [_Line("sorry", Origin("hole", step.line, {"claim": goal}))]
        return self._step(goal, link.facts, step, context, link.line, lenient)[0]

    def _calc(self, chain: TracedChain, step: Asserted, context: _Context) -> list[_Line]:
        origin = Origin("chain", chain.line, {"chain": chain})
        try:
            lines = [_Line(f"calc {self._step_term(chain.start, context)}", origin)]
            heads = [
                f"{'    ' if idx == 0 else '  _ '}{_LEAN_RELATION[link.relation]} "
                f"{self._step_term(link.term, context)} := by"
                for idx, (_left, link) in enumerate(chain.steps())
            ]
        except UnsupportedTerm as exc:
            raise ProofError(
                "unsupported", f"Lean cannot state a term of the chain: {exc}", chain.line
            ) from None
        for head, (left, link) in zip(heads, chain.steps(), strict=True):
            lines.append(_Line(head, Origin("link", link.line, {"chain": chain})))
            body = self._link(left, link, step, context, lenient=True)
            lines.extend(_indented(body, "      ", "      "))
        return lines

    def _ring(self, claim: Any) -> str:
        try:
            return number_type(Add((claim.left, claim.right)), self.types, mathlib=True)
        except Exception:  # noqa: BLE001 - untypable claim defaults to ℝ
            return "ℝ"

    def _scope(self, context: _Context) -> _Scope:
        return _Scope(
            types=self.types,
            facts=tuple(context.facts),
            mathlib=self.mathlib,
            shadowed=self.shadowed,
            taken=self.names.used,
        )

    def _step_term(self, term: Any, context: _Context) -> str:
        scope = self._scope(context)
        here = self._subst_ctx(term, context)
        with proof_exponents(scope.natural):
            return render_term(here, self.types, self.mathlib, self.shadowed)

    def _finished(self, leaf: Leaf, context: _Context, claim: Any) -> list[_Line]:
        origin = Origin(
            "routine",
            leaf.line,
            {"claim": claim, "conditions": context.conditions, "point": leaf.point},
        )
        self.routine += 1
        arms: list[str] = []
        known = list(context.asserted)
        relation = claim.operator if isinstance(claim, Comparison) else None
        if known and self.mathlib and relation == "==":
            multipliers = self._multipliers(claim, tuple(known))
            if multipliers is not None:
                probe = Step(
                    leaf=leaf,
                    claim=claim,
                    instances=tuple(known),
                    conditions=tuple(context.conditions),
                    types=dict(self.types),
                    multipliers=multipliers,
                )
                with proof_exponents(self._scope(context).natural):
                    if (comb := self._combination(probe)) is not None:
                        arms.append(comb)
        arms += ["omega", "(simp_all; done)", "(simp_all <;> omega)", "decide"]
        if self.mathlib:
            arms += [
                "norm_num",
                "(simp; done)",
                "positivity",
                "ring",
                "(field_simp; done)",
                "(field_simp; ring1)",
                "linarith",
                "nlinarith",
                self._exponential(split=True),
                "((repeat' apply And.intro) <;> assumption)",
                "(push_cast; ring)",
            ]
        return [_Line("first", origin), *(_Line(f"  | {arm}", origin) for arm in arms)]

    def _citation(
        self,
        citation: Citation,
        context: _Context,
        claim: Any,
        link: bool = False,
        extra: Sequence[Any] = (),
    ) -> tuple[list[_Line], list[Instance]]:
        source = citation.source
        if isinstance(source, ClaimDef):
            return self._claim_call(citation, context, claim, link, extra)
        shapes = self._shapes_of(source)
        if isinstance(source, Given):
            leans = self.given[source.name]
        elif (local := self._local_recurrence(source)) is not None:
            leans = [local]
        else:
            leans = [self._cited_lean[id(source)]]
        lines: list[_Line] = []
        instances: list[Instance] = []
        for index, (shape, lean) in enumerate(zip(shapes, leans, strict=True)):
            citation = self._in_the_block(citation, source, shape)
            if not shape.binders:
                values: tuple[Any, ...] = ()
            elif citation.values is None:
                values = self._point(citation, shape, context, claim, link, extra)
            elif any(v is None for v in citation.values):
                values = self._rest_of_point(citation, shape, context, claim, link, extra)
            else:
                values = citation.values
            made, inst_lines = self._apply(
                citation, index, shape, lean_identifier(lean), values, context
            )
            lines.extend(inst_lines)
            instances.extend(made)
        return lines, instances

    def _apply(
        self,
        citation: Citation,
        part: int,
        shape: Shape,
        lean: str,
        values: tuple[Any, ...],
        context: _Context,
    ) -> tuple[list[Instance], list[_Line]]:
        at = {var.name: val for (var, _), val in zip(shape.binders, values, strict=True)}
        at_eff = {k: v for k, v in at.items() if not _same_variable(v, k)}
        sorts = {var.name: sort for var, sort in shape.binders}
        pieces: list[tuple[str, Origin | None]] = [(lean, None)]
        casts: list[tuple[str, str]] = []
        guards_pinned: tuple[Any, ...] | None = None
        for kind, item in shape.premises:
            if kind == "value":
                try:
                    text, cast = self._value(at[item], sorts.get(item), context)
                except UnsupportedTerm as exc:
                    raise ProofError(
                        "unsupported",
                        f"Lean cannot state {citation.text()}'s point: {exc}",
                        citation.line,
                    ) from None
                pieces.append((text, None))
                if cast is not None:
                    casts.append(cast)
                continue
            condition = (
                (instantiate(item, at_eff) if at_eff else item) if item is not None else None
            )
            if guards_pinned is None:
                guards_pinned = tuple(_subst(g, context.pins) for g in context.guards)
            origin = Origin(
                "condition",
                citation.line,
                {
                    "citation": citation,
                    "values": values,
                    "condition": condition,
                    "conditions": tuple(context.conditions),
                    "guards": guards_pinned,
                    "facts": tuple(context.facts),
                },
            )
            pieces.append((self._discharge(condition, context), origin))
        body = instantiate(shape.body, at_eff) if at_eff else shape.body
        parts = conjuncts(body) if isinstance(body, prim.LogicalAnd) else (body,)
        names = [self.names.numbered("f") for _ in parts]
        instances = [
            Instance(citation, part, values, _subst(piece, context.pins), name)
            for piece, name in zip(parts, names, strict=True)
        ]
        origin = Origin("cite", citation.line, {"citation": citation, "values": values})
        if casts and len(instances) == 1 and self.mathlib:
            if (restated := self._through_the_cast(instances[0], pieces, casts, origin, context)):
                return instances, restated
        prefix = (
            f"have {lean_identifier(names[0])} := "
            if len(names) == 1
            else f"obtain {_conjunct_pattern(body, iter(names))} := "
        )
        return instances, [_applied(prefix, pieces, origin)]

    def _value(
        self, value: Any, sort: Any, context: _Context
    ) -> tuple[str, tuple[str, str] | None]:
        from lanky.matching import family_scope

        if not isinstance(value, FamilyValue):
            return self._render(value, context, atomic=True), None
        inner, codomain = family_scope(sort, value, self.types)
        hidden = {var.name for var in value.parameters}
        merged = {**self.renaming, **context.pins} if self.renaming else context.pins
        sub = {k: v for k, v in merged.items() if k not in hidden}
        body = _subst(value.body, sub)
        facts = tuple(context.facts)
        with proof_exponents(lambda exp: implied(Comparison(exp, ">=", 0), facts, inner) is True):
            text = render_term(body, inner, self.mathlib, self.shadowed)
        names = " ".join(lean_identifier(var.name) for var in value.parameters)
        ring = _ring_of_sort(codomain)
        cast = None
        if ring is not None and self.mathlib:
            try:
                own = number_type(body, inner, mathlib=True)
            except Exception:  # noqa: BLE001 - untypable body left to Lean
                own = ring
            if _RINGS.get(own, 0) < _RINGS.get(ring, 0):
                text = f"({text} : {ring})"
                cast = (own, ring)
        return f"(fun {names} => {text})", cast

    def _through_the_cast(
        self,
        instance: Instance,
        pieces: Sequence[tuple[str, Origin | None]],
        casts: Sequence[tuple[str, str]],
        origin: Origin,
        context: _Context,
    ) -> list[_Line] | None:
        body = instance.body
        if not isinstance(body, Comparison) or body.operator not in _LEAN_RELATION:
            return None
        own = self._ring(body)
        wide = max((ring for _, ring in casts), key=lambda r: _RINGS.get(r, 0))
        if _RINGS.get(own, 0) >= _RINGS.get(wide, 0):
            return None
        try:
            statement = (
                f"{self._step_term(body.left, context)} {_LEAN_RELATION[body.operator]} "
                f"{self._step_term(body.right, context)}"
            )
        except UnsupportedTerm:
            return None
        cast = lean_identifier(self.names.fresh("cast"))
        name = lean_identifier(instance.lean_name)
        arms = [f"exact_mod_cast {cast}"]
        if body.operator == "==":
            injective = (
                self._qualified("Complex.ofReal_injective")
                if own == "ℝ"
                else f"({self._qualified('Int.cast_injective')} (α := {wide}))"
            )
            arms.append(f"(apply {injective}; push_cast at {cast} ⊢; exact {cast})")
        inner = [
            _applied(f"have {cast} := ", pieces, origin),
            _Line("first", origin),
            *(_Line(f"  | {arm}", origin) for arm in arms),
        ]
        return [_Line(f"have {name} : {statement} := by", origin), *_indented(inner, "  ", "  ")]

    def _is_simple_int_atom(self, term: Any) -> bool:
        if isinstance(term, int) and not isinstance(term, bool):
            return True
        if isinstance(term, prim.Variable):
            sort = self.types.get(term.name)
            return sort is not None and integer_sort(sort)
        return False

    def _discharge(self, condition: Any, context: _Context) -> str:
        del context
        if condition is not None:
            if (
                isinstance(condition, prim.Comparison)
                and self._is_simple_int_atom(condition.left)
                and self._is_simple_int_atom(condition.right)
            ):
                return "(by omega)"
            if self._integer(condition):
                if _linear(condition):
                    return "(by omega)"
                if self._nonneg_discharge is None:
                    nonneg = self._qualified("Int.mul_nonneg")
                    self._nonneg_discharge = (
                        f"(by first | omega | ((repeat' apply {nonneg}) <;> omega))"
                    )
                return self._nonneg_discharge
        if not self.mathlib:
            return "(by first | assumption | omega)"
        if self._discharge_fallback is None:
            mul_conj = self._qualified("Complex.mul_conj")
            normsq = self._qualified("Complex.normSq_pos")
            self._discharge_fallback = (
                "(by first | assumption | omega | linarith | positivity "
                f"| (simp only [{mul_conj}, {self._qualified('Complex.ofReal_re')}]; "
                f"exact ({normsq}.mpr ‹_›).ne') "
                "| ((try ring_nf at *) <;> assumption))"
            )
        return self._discharge_fallback

    def _qualified(self, name: str) -> str:
        from lanky.lean import global_name

        return global_name(name, self.shadowed)

    def _cleared(self) -> str:
        if self._cleared_str is None:
            from lanky.lean import _EXPONENTIAL_LEMMAS

            lemmas = ", ".join(map(self._qualified, _EXPONENTIAL_LEMMAS))
            self._cleared_str = f"(try simp only [{lemmas}]) <;> (try field_simp) <;> ring1"
        return self._cleared_str

    def _conjunct_closer(self, claim: Any, names: list[str], origin: Origin) -> list[_Line]:
        norm = self._norm()
        unique = list(dict.fromkeys(names))[:8]
        arms: list[str] = []
        for name in unique:
            arms.extend((f"exact {name}", f"linear_combination (norm := {norm}) {name}"))
        if self._integer(claim):
            arms.append("omega")
        arms.extend(
            (
                f"linear_combination (norm := {norm})",
                "ring1",
                "(field_simp; ring1)",
                self._exponential(),
                f"(simp [{', '.join(unique)}]; done)" if unique else "(simp; done)",
            )
        )
        holes = ", ".join("?_" for _ in conjuncts(claim))
        return [
            _Line(f"set_option maxHeartbeats {STEP_HEARTBEATS} in", origin),
            _Line(f"refine ⟨{holes}⟩", origin),
            _Line(f"all_goals first | {' | '.join(f'({arm})' for arm in arms)}", origin),
        ]

    def _exponential(self, *, split: bool = False) -> str:
        if split not in self._exp_strs:
            from lanky.lean import _EXPONENTIAL_LEMMAS, exponential_laws

            lemmas = tuple(map(self._qualified, _EXPONENTIAL_LEMMAS))
            self._exp_strs[split] = exponential_laws(lemmas, split=split)
        return self._exp_strs[split]

    def _integer(self, condition: Any) -> bool:
        if isinstance(condition, prim.LogicalAnd | prim.LogicalOr):
            return all(self._integer(child) for child in condition.children)
        if isinstance(condition, prim.LogicalNot):
            return self._integer(condition.child)
        if not isinstance(condition, prim.Comparison):
            return False
        try:
            kind = number_type(Add((condition.left, condition.right)), self.types, self.mathlib)
            return kind.endswith("Int")
        except Exception:  # noqa: BLE001 - untypable comparison is not integer
            return False

    def _in_the_block(self, citation: Citation, source: Any, shape: Shape) -> Citation:
        under = getattr(source, "under", ())
        mine = getattr(self.theorem, "under", ())
        if not under or not all(
            any(entry.condition is other.condition for other in mine) for entry in under
        ):
            return citation
        bound = getattr(source, "bound", ())
        block = {name for name, _ in getattr(source, "variables", ()) if name in bound}
        names = [var.name for var, _ in shape.binders]
        given = list(citation.values) if citation.values is not None else [None] * len(names)
        if len(given) != len(names) or not any(
            val is None and name in block for name, val in zip(names, given, strict=True)
        ):
            return citation
        filled = tuple(
            Var(name) if val is None and name in block else val
            for name, val in zip(names, given, strict=True)
        )
        return replace(citation, values=filled)

    def _rest_of_point(
        self,
        citation: Citation,
        shape: Shape,
        context: _Context,
        claim: Any,
        link: bool,
        extra: Sequence[Any] = (),
    ) -> tuple:
        assert citation.values is not None
        given = list(citation.values)
        known = {
            var.name: val
            for (var, _), val in zip(shape.binders, given, strict=True)
            if val is not None
        }
        missing = [
            (var, dom) for (var, dom), val in zip(shape.binders, given, strict=True) if val is None
        ]
        reduced = Shape(
            tuple(missing),
            tuple(("value", var.name) for var, _ in missing),
            instantiate(shape.body, known),
        )
        found = iter(self._point(citation, reduced, context, claim, link, extra))
        return tuple(next(found) if val is None else val for val in given)

    def _point(
        self,
        citation: Citation,
        shape: Shape,
        context: _Context,
        claim: Any,
        link: bool,
        extra: Sequence[Any] = (),
    ) -> tuple:
        from lanky.induction import Lemma
        from lanky.matching import NoSinglePoint, single_point

        name = citation.name
        unknowns = [var.name for var, _ in shape.binders]
        what = "this step" if link else "this case's claim"
        if not isinstance(shape.body, Comparison):
            spelled = _spelled_point(citation, unknowns)
            raise ProofError(
                "no-point",
                f"{name} says {render(shape.body)}, which lines up with no step; write its "
                f"point, as {spelled} with the values meant",
                citation.line,
                fix=spelled,
            )
        lemma = Lemma(name, shape.binders, shape.premises, shape.body)
        terms = [claim.left, claim.right] if isinstance(claim, Comparison) else [claim]
        seen_ids = {id(t) for t in terms}
        for term in extra:
            if id(term) not in seen_ids:
                seen_ids.add(id(term))
                terms.append(term)
        try:
            return tuple(single_point(lemma, terms, self.types, context.facts, name))
        except NoSinglePoint as exc:
            failed: NoSinglePoint = exc
        except Exception:  # noqa: BLE001 - unmatchable fact fits no point
            failed = NoSinglePoint("", ())
        if not failed.several and _binds_a_family(failed.candidates):
            fix = _spelled_point(citation, None, failed.candidates[0])
            raise ProofError("no-point", f"{name}: {failed}", citation.line, fix=fix)
        if not failed.several:
            spelled = _spelled_point(citation, unknowns)
            raise ProofError(
                "no-point",
                f"{name}: no point of {name} fits a term of {what}, {render(claim)}; write "
                f"its point, as {spelled} with the values meant",
                citation.line,
                fix=spelled,
            )
        fix = _spelled_point(citation, None, failed.candidates[0])
        raise ProofError(
            "no-point",
            f"{name}: no single point of {name} fits {what}, {render(claim)}, since "
            f"{len(failed.candidates)} do; write it, as {fix}",
            citation.line,
            fix=fix,
        )

    def _claim_call(
        self,
        citation: Citation,
        context: _Context,
        goal: Any = None,
        link: bool = False,
        extra: Sequence[Any] = (),
    ) -> tuple[list[_Line], list[Instance]]:
        claim = self.proof.claim
        assert claim is not None and citation.values is not None
        values = dict(zip(claim.params, citation.values, strict=True))
        missing = [name for name, val in values.items() if val is None]
        if missing:
            known = {n: v for n, v in values.items() if v is not None}
            sorts = dict(zip(claim.params, claim.domains, strict=True))
            shape = Shape(
                tuple((Var(n), sorts[n]) for n in missing),
                tuple(("value", n) for n in missing),
                self._claim_body(known),
            )
            found = self._point(citation, shape, context, goal, link, extra)
            values.update(zip(missing, found, strict=True))
            citation = replace(citation, values=tuple(values[n] for n in claim.params))
        changed = {n for n, v in values.items() if not _same_variable(v, n)}
        pieces: list[tuple[str, Origin | None]] = [(self.claim_declared, None)]
        guards_pinned: tuple[Any, ...] | None = None
        for param in self.claim_params:
            if param.binder:
                val = values.get(param.var, Var(param.var))
                pieces.append((self._render(val, context, atomic=True), None))
            elif param.kind == "cited":
                pieces.append((param.lean, None))
            elif param.term is None:
                pieces.append(("(by assumption)", None))
            elif not _mentions(param.term, changed):
                pieces.append((param.lean, None))
            else:
                condition = substitute(param.term, values)
                term = param.term
                negative = (
                    term.right.name
                    if param.kind == "domain"
                    and isinstance(term, prim.Comparison)
                    and term.operator == "<="
                    and _is_zero(term.left)
                    and isinstance(term.right, prim.Variable)
                    else None
                )
                if guards_pinned is None:
                    guards_pinned = tuple(_subst(g, context.pins) for g in context.guards)
                origin = Origin(
                    "condition",
                    citation.line,
                    {
                        "citation": citation,
                        "values": citation.values,
                        "condition": condition,
                        "conditions": tuple(context.conditions),
                        "guards": guards_pinned,
                        "facts": tuple(context.facts),
                        "negative": negative,
                        "claim": True,
                    },
                )
                pieces.append((self._discharge(condition, context), origin))
        name = self.names.numbered("f")
        instance = Instance(
            citation, 0, citation.values, _subst(self._claim_body(values), context.pins), name
        )
        origin = Origin("call", citation.line, {"citation": citation})
        return [_applied(f"have {lean_identifier(name)} := ", pieces, origin)], [instance]

    def _claim_body(self, values: Mapping[str, Any]) -> Any:
        body = self.goal.body if isinstance(self.goal, Forall) else self.goal
        return _subst(body, values)

    # }}}

    # {{{ the step

    def _multipliers(self, claim: Any, instances: Sequence[Instance]) -> tuple[Any, ...] | None:
        if not (isinstance(claim, prim.Comparison) and claim.operator == "=="):
            return None
        equations = [
            idx
            for idx, inst in enumerate(instances)
            if isinstance(inst.body, prim.Comparison) and inst.body.operator == "=="
        ]
        if not equations:
            return None
        from itertools import combinations

        from lanky.proofs import hints, report

        has_sympy = _has_sympy()
        can_search = has_sympy or report.combination is not _ORIGINAL_COMBINATION
        cache = self._hint_cache
        has_cache = bool(cache.directory and os.path.isdir(cache.directory))
        if not can_search and not has_cache:
            return None
        key: str | None = None
        if has_cache or (cache.directory and can_search):
            key = hints.hint_key(claim, [inst.body for inst in instances], self.types)
            if has_cache:
                kept = cache.get(key)
                if kept is not hints.MISSING:
                    return kept
        if not can_search:
            return None
        bodies = [instances[idx].body for idx in equations]
        found = report.combination(claim, bodies, self.types)
        chosen: Sequence[int] = range(len(bodies))
        if found is None and len(bodies) > 1:
            for size in range(1, min(len(bodies), 3)):
                for subset in combinations(range(len(bodies)), size):
                    found = report.combination(claim, [bodies[idx] for idx in subset], self.types)
                    if found is not None:
                        chosen = subset
                        break
                if found is not None:
                    break
        multipliers: tuple[Any, ...] | None = None
        if found is not None:
            full: list[Any] = [0] * len(instances)
            for pos, mult in zip(chosen, found, strict=True):
                full[equations[pos]] = mult
            multipliers = tuple(full)
        if key is not None and (multipliers is not None or has_sympy):
            cache.put(key, multipliers)
        return multipliers

    def _closer(self, step: Step, origin: Origin, context: _Context) -> list[_Line]:
        from lanky.opaque_parameters import names_a_definition

        names = [lean_identifier(inst.lean_name) for inst in step.instances]
        claim = step.claim
        relation = claim.operator if isinstance(claim, Comparison) else None
        lines: list[_Line] = []
        scope = self._scope(context)
        unique_names = list(dict.fromkeys(names))
        if self.mathlib:
            lines.extend(_Line(f"try push_cast at {name}", origin) for name in unique_names)
            bodies = [inst.body for inst in step.instances]
            with proof_exponents(scope.natural):
                added = nonzero_lines(
                    [claim, *bodies, *(step.multipliers or ())], scope, _denoms=self._denoms_cached
                )
                added.extend(shift_lines(claim, bodies, scope, _pows=self._powers_cached))
            lines.extend(_Line(text, origin) for text in added)
        if self.mathlib and _equations(claim):
            return lines + self._conjunct_closer(claim, names, origin)
        arms: list[str] = []
        for name in unique_names[:4]:
            arms.append(f"exact {name}")
            if relation == "==":
                arms.append(f"exact {name}.symm")
        if names and relation == "==":
            joined = ", ".join(unique_names)
            arms.append(f"(rw [{joined}]; done)")
            for name in unique_names[:4]:
                if len(names) > 1:
                    arms.append(f"(rw [{name}]; done)")
                arms.append(f"(rw [← {name}]; done)")
            simplifying = [
                name
                for name, inst in zip(names, step.instances, strict=True)
                if not self._cyclic_cached(inst.body)
            ]
            if simplifying:
                arms.append(f"(simp only [{', '.join(dict.fromkeys(simplifying))}]; done)")
            if self.mathlib:
                arms.append(f"(rw [{joined}] <;> {self._cleared()})")
        if self.mathlib:
            if self._integer(claim):
                arms.append("omega")
            complex_ = self._ring(claim) == "ℂ" if relation else False
            if step.multipliers is not None:
                with proof_exponents(scope.natural):
                    if (comb := self._combination(step)) is not None:
                        arms.append(comb)
            if relation == "==":
                arms.append(f"linear_combination (norm := {self._norm()})")
            if not complex_:
                suffix = f" [{', '.join(names)}]" if names else ""
                arms.extend((f"linarith{suffix}", f"nlinarith{suffix}"))
            if relation in ("<=", "<", ">=", ">", "!="):
                arms.append("positivity")
            if relation == "==":
                arms.extend(("ring1", "(field_simp; ring1)", self._exponential()))
            if names_a_definition(claim):
                arms.append("(simp; done)")
        else:
            cancel = self._qualified("Int.sub_add_cancel")
            arms.extend(("omega", f"(simp only [{cancel}] at *; omega)", "grind"))
        lines.extend(
            (
                _Line(f"set_option maxHeartbeats {STEP_HEARTBEATS} in", origin),
                _Line("first", origin),
                *(_Line(f"  | {arm}", origin) for arm in arms),
            )
        )
        return lines

    def _norm(self) -> str:
        if self._norm_str is None:
            from lanky.lean import combination_norm

            self._norm_str = combination_norm(
                LeanStatement(
                    name="",
                    binders=(),
                    hypotheses=(),
                    goal="",
                    mathlib=True,
                    shadowed=self.shadowed,
                )
            )
        return self._norm_str

    def _combination(self, step: Step) -> str | None:
        from lanky.lean import is_plain_number

        claim = step.claim
        try:
            ring = number_type(Add((claim.left, claim.right)), self.types, mathlib=True)
        except Exception:  # noqa: BLE001 - untypable claim has no combination
            return None
        parts: list[str] = []
        pairs = sorted(
            zip(step.multipliers or (), step.instances, strict=True),
            key=lambda pair: not is_plain_number(pair[0], 1),
        )
        for mult, inst in pairs:
            name = lean_identifier(inst.lean_name)
            if is_plain_number(mult, 0):
                continue
            if is_plain_number(mult, 1):
                term = name
            elif is_plain_number(mult, -1) and parts:
                parts.append(f"- {name}")
                continue
            else:
                try:
                    factor = render_term(mult, self.types, True, self.shadowed)
                except UnsupportedTerm:
                    return None
                term = f"({factor} : {ring}) * {name}"
            parts.append(f"+ {term}" if parts else term)
        return f"linear_combination (norm := {self._norm()}) {' '.join(parts)}" if parts else None

    # }}}


from lanky.proofs.report import combination as _ORIGINAL_COMBINATION  # noqa: E402


def _ring_of_sort(sort: Any) -> str | None:
    base = _unrefined(sort)
    if isinstance(base, FinType):
        return "Int"
    if isinstance(base, Sort):
        return {"Nat": "Int", "Int": "Int", "Real": "ℝ", "Complex": "ℂ"}.get(base.name)
    return None


def _conjunct_pattern(prop: Any, names: Iterator[str]) -> str:
    if isinstance(prop, prim.LogicalAnd):
        return "⟨" + ", ".join(_conjunct_pattern(c, names) for c in prop.children) + "⟩"
    return lean_identifier(next(names))


def _spelled_point(
    citation: Citation, unknowns: Sequence[str] | None, found: Sequence[Any] = ()
) -> str:
    values = list(found) if unknowns is None else [Var(name) for name in unknowns]
    filled = iter(values)
    point = (
        tuple(values)
        if citation.values is None
        else tuple(next(filled, None) if v is None else v for v in citation.values)
    )
    try:
        return replace(citation, values=point).text()
    except Exception:  # noqa: BLE001 - fallback bracket spelling
        return f"{citation.name}[{', '.join(shown(v) for v in values)}]"


def _binds_a_family(points: Sequence[tuple[Any, ...]]) -> bool:
    return any(isinstance(v, FamilyValue) for point in points for v in point)


def _applied(
    prefix: str, pieces: Sequence[tuple[str, Origin | None]], origin: Origin
) -> _Line:
    text, spans = prefix, []
    for index, (piece, piece_origin) in enumerate(pieces):
        if index:
            text += " "
        start = len(text)
        text += piece
        if piece_origin is not None:
            spans.append((start, len(text), piece_origin))
    return _Line(text, origin, tuple(spans))


def _needs_a_point(citation: Citation) -> bool:
    return citation.values is None and not citation.is_claim


def _sides_of(claim: Any) -> tuple[str, str, str]:
    if isinstance(claim, Comparison):
        return render(claim.left), claim.operator, render(claim.right)
    return render(claim), "", ""


def _label_of(questions: Sequence[Question]) -> str:
    split = [q for q in questions if not q.forced]
    if not split:
        return ""
    first = next((idx for idx, q in enumerate(split) if q.answer), None)
    if first is None:
        return "otherwise:"
    return f"if {' and '.join(render(q.condition) for q in split[first:])}:"


def _listing(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _same_variable(value: Any, name: str) -> bool:
    return isinstance(value, prim.Variable) and value.name == name


def _mentions(term: Any, names: set[str]) -> bool:
    from lanky.terms import free_variables

    return bool(free_variables(term) & names)


def compile_proof(proof: Proof, mathlib: bool, as_cited: str | None = None) -> Command:
    """Compile a traced :class:`~lanky.proofs.trace.Proof` into a Lean :class:`Command`."""
    from lanky.opaque_parameters import proof_symbols

    with proof_symbols(proof.theorem) as symbols:
        compiler = _Compiler(proof, mathlib, as_cited)
        compiler.names.used.update(var.name for var in symbols.values())
        return compiler.compile()


def _is_zero(term: Any) -> bool:
    return isinstance(term, int) and not isinstance(term, bool) and term == 0
