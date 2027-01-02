"""Cited-theorem cache, scope tracking, and helper tactics for proof lowering."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from lanky._term_ops import unrefined as _unrefined
from lanky.backends.lean.lower_emit import (  # noqa: F401
    _LEAN_RELATION,
    _ORIGINAL_COMBINATION,
    _RINGS,
    STEP_HEARTBEATS,
    _CompilerEmitMixin,
    _conjunct_pattern,
    _ring_of_sort,
    step_heartbeats,
)
from lanky.backends.lean.printer import (
    ROOT_NAMES,
    LeanStatement,
    UnsupportedTerm,
    codomain_bound,
    lean_identifier,
    number_type,
    proof_exponents,
    render_term,
    statement_of,
)
from lanky.citations import Citation
from lanky.matching import FamilyValue, implied, same
from lanky.prelude import FnType
from lanky.proofs._compile_ir import (  # noqa: F401
    Command,
    Instance,
    Measure,
    Origin,
    Step,
    _applied,
    _binds_a_family,
    _children,
    _Context,
    _denominators,
    _equations,
    _indented,
    _is_cyclic_eq,
    _is_modulus_squared,
    _is_zero,
    _label_of,
    _Line,
    _linear,
    _listing,
    _mentions,
    _Names,
    _needs_a_point,
    _node_sig,
    _Param,
    _powers,
    _same_variable,
    _sides,
    _sides_of,
    _subst,
    _upper_bound,
    measure,
)
from lanky.proofs.cases import Shape, offset_of, shape_of
from lanky.proofs.trace import (
    shown,
)
from lanky.terms import (
    Comparison,
    Power,
    Var,
    conjuncts,
)

if TYPE_CHECKING:
    pass

#: Weak-keyed cache of ``(goal, vars, hyps, strategies, statement, shape)`` without opaque symbols.
_CITED_CACHE: weakref.WeakKeyDictionary[
    Any,
    dict[tuple[str, bool], tuple[Any, Any, Any, tuple[Any, ...], LeanStatement, Shape]],
] = weakref.WeakKeyDictionary()
_CITED_CACHE_MAX = 256


def _same_strategies(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True))


def _cited_cache_get(
    theorem: Any,
    cache_name: str,
    mathlib: bool,
    goal: Any,
    variables: Any,
    hypotheses: Any,
    strategies: tuple[Any, ...],
) -> tuple[LeanStatement, Shape] | None:
    try:
        bucket = _CITED_CACHE.get(theorem)
    except TypeError:
        return None
    if bucket is None:
        return None
    hit = bucket.get((cache_name, mathlib))
    if (
        hit is not None
        and hit[0] is goal
        and hit[1] is variables
        and hit[2] is hypotheses
        and _same_strategies(hit[3], strategies)
    ):
        return hit[4], hit[5]
    return None


def _cited_cache_put(
    theorem: Any,
    cache_name: str,
    mathlib: bool,
    goal: Any,
    variables: Any,
    hypotheses: Any,
    strategies: tuple[Any, ...],
    stmt: LeanStatement,
    shape: Shape,
) -> None:
    try:
        if len(_CITED_CACHE) >= _CITED_CACHE_MAX and theorem not in _CITED_CACHE:
            _CITED_CACHE.clear()
        bucket = _CITED_CACHE.get(theorem)
        if bucket is None:
            bucket = {}
            _CITED_CACHE[theorem] = bucket
        bucket[(cache_name, mathlib)] = (goal, variables, hypotheses, strategies, stmt, shape)
    except TypeError:
        pass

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
    strategies = tuple(registry.tactic_strategies)
    if use_cache:
        hit = _cited_cache_get(theorem, name, mathlib, goal, variables, hypotheses, strategies)
        if hit is not None:
            return hit[0], hit[1], False
    term = theorem.term
    has_opaque = bool(symbols_of(term))
    if has_opaque:
        use_cache = False
    stmt = statement_of(term, name, mathlib=mathlib)
    shape = _shape_from_statement(stmt)
    if use_cache:
        _cited_cache_put(
            theorem, name, mathlib, goal, variables, hypotheses, strategies, stmt, shape
        )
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




def shift_lines(
    goal: Any,
    facts: Sequence[Any],
    scope: _Scope,
    *,
    _pows: Callable[[Any], Sequence[Power]] = _powers,
) -> list[str]:
    """Emit ``pow_succ``/``pow_add`` rewrites aligning goal powers with shifted fact exponents."""
    if not scope.mathlib:
        return []
    goal_powers = [
        p
        for p in _pows(goal)
        if isinstance(p.exponent, Var) and p.exponent.name in scope.types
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




