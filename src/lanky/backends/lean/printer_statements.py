"""Lean theorem statements (:class:`LeanStatement`) and shared statement/tactic helpers."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import fresh_name as _fresh
from lanky.audit import audit_lines
from lanky.backends.lean.printer_checks import check_applications
from lanky.backends.lean.printer_core import (
    _ARROW,
    _QUANT,
    _SHADOWED,
    ROOT_NAMES,
    UnsupportedTerm,
    _analyze,
    _hypothesis_name,
    _in_mathlib,
    _lean_type,
    _names_of,
    _shadowing,
    _unrefined,
    codomain_bound,
    dialect,
    global_name,
    is_natural,
    lean_identifier,
)
from lanky.backends.lean.printer_expr import (
    _domain_guards,
    _render_prop,
    _side_conditions,
    domain_guards,
)
from lanky.prelude import FnType
from lanky.terms import Forall, Var, conjuncts, free_names

# {{{ a term as a Lean theorem

ELABORATION_OPTIONS = "set_option autoImplicit false in"


@dataclass(eq=False)
class LeanStatement:
    """One closed lanky statement arranged as a Lean theorem."""

    name: str
    binders: tuple[tuple[str, str], ...]
    hypotheses: tuple[tuple[str, str], ...]
    goal: str
    goal_term: Any = None
    hypothesis_terms: tuple[Any, ...] = field(default_factory=tuple)
    anchors: tuple[int, ...] = field(default_factory=tuple)
    types: dict[str, Any] = field(default_factory=dict)
    mathlib: bool = False
    variables: tuple[str, ...] = field(default_factory=tuple)
    shadowed: frozenset[str] = frozenset()
    side_conditions: tuple[LeanStatement, ...] = field(default_factory=tuple)
    codomain_bounds: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    citable: bool = False
    restated: tuple[tuple[int, str], ...] = field(default_factory=tuple)

    def qualified(self, name: str) -> str:
        """Root declaration as this statement's source names it."""
        return global_name(name, self.shadowed)

    def _parameters(self) -> list[tuple[bool, int]]:
        anchors = self.anchors or (len(self.binders),) * len(self.hypotheses)
        order: list[tuple[bool, int]] = []
        for position in range(len(self.binders) + 1):
            order += [(True, index) for index, at in enumerate(anchors) if at == position]
            if position < len(self.binders):
                order.append((False, position))
        return order

    @property
    def parameters(self) -> str:
        """The binders and hypotheses as Lean binder syntax."""
        return " ".join(
            "({} : {})".format(*(self.hypotheses if hypothesis else self.binders)[index])
            for hypothesis, index in self._parameters()
        )

    @property
    def proposition(self) -> str:
        """The statement as one closed proposition, binders and all."""
        text = self.goal
        restated = dict(self.restated)
        bounds = {hypothesis for _, hypothesis in self.codomain_bounds}
        for hypothesis, index in reversed(self._parameters()):
            if not hypothesis:
                name, sort = self.binders[index]
                text = f"∀ {name} : {sort}, {text}"
                continue
            name, prop = self.hypotheses[index]
            term = self.hypothesis_terms[index] if self.hypothesis_terms else None
            if index in restated:
                prop = f"({restated[index]})"
            elif term is not None:
                with dialect(self.mathlib), _shadowing(self.shadowed):
                    prop = _render_prop(term, _ARROW + 1, self.types)
            elif name in bounds:
                prop = f"({prop})"
            text = f"{prop} → {text}"
        return text

    @property
    def as_cited(self) -> str:
        """The text a proof that cites this claim restates."""
        return self.proposition

    @property
    def cited_name(self) -> str:
        """The theorem proving :attr:`as_cited`: ``Lanky.name.as_cited``."""
        return f"{self.declared_name}.as_cited"

    @property
    def audited(self) -> tuple[str, ...]:
        """The theorems :meth:`source` declares, in order."""
        return (self.declared_name, self.cited_name) if self.citable else (self.declared_name,)

    @property
    def declared_name(self) -> str:
        """The theorem name in the ``Lanky`` namespace: ``Lanky.name``."""
        return f"Lanky.{self.name}"

    def source(self, tactic: str) -> str:
        """The Lean command proving the statement by ``tactic`` and auditing axioms."""
        head = f"theorem {self.declared_name}"
        if self.parameters:
            head = f"{head} {self.parameters}"
        body = "\n".join("  " + line if line.strip() else line for line in tactic.splitlines())
        text = f"{ELABORATION_OPTIONS}\n{head} : {self.goal} := by\n{body}\n"
        if self.citable:
            text += (
                f"\n{ELABORATION_OPTIONS}\ntheorem {self.cited_name} :\n"
                f"    {self.as_cited} :=\n  {self.declared_name}\n"
            )
        return f"{text}\n{audit_lines(self.audited)}\n"


def _lean_name(name: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in name)
    cleaned = cleaned.strip("_") or "lanky_claim"
    if cleaned[0].isdigit():
        cleaned = f"lanky_{cleaned}"
    return lean_identifier(cleaned)


def statement_of(
    term: Any,
    name: str = "lanky_claim",
    mathlib: bool | None = None,
    *,
    hypotheses: Sequence[str] | None = None,
    opaque_premises: Sequence[tuple[str, str, Any]] = (),
    citable: bool = False,
    restated: Mapping[int, str] | None = None,
) -> LeanStatement:
    """Arrange a closed lanky term as a :class:`LeanStatement`.

    Raises:
        UnsupportedTerm: If any part leaves the dialect, applies a family
            outside its domain, or mentions a free name.
    """
    mentioned, free, has_opaque, has_cut = _analyze(term)
    if has_opaque:
        from lanky.opaque_parameters import parameterize

        term, hypotheses = parameterize(term, opaque_premises, hypotheses)
        mentioned, free, _, has_cut = _analyze(term)
    names = tuple(hypotheses) if hypotheses is not None else None
    if names is not None and len(names) != len(conjuncts(getattr(term, "guard", None))):
        names = None
    roots = (frozenset(mentioned) & ROOT_NAMES) | (frozenset(names or ()) & ROOT_NAMES)
    with dialect(mathlib), _shadowing(roots):
        extra: dict[str, Any] = {}
        in_mathlib = _in_mathlib()
        statement = _statement_of(
            term,
            name,
            names,
            dict(restated or {}),
            extra if in_mathlib else None,
            analyzed=(mentioned, free),
        )
        statement.citable = citable
        if not statement.mathlib:
            return statement
        if has_cut:
            statement.side_conditions = tuple(
                _statement_of(condition, f"{name}_branch_cut_{index}")
                for index, condition in enumerate(_side_conditions(term, {}))
            )
        if extra:
            statement.side_conditions += tuple(
                _statement_of(extra[suffix], f"{name}_{suffix}")
                for suffix in sorted(extra)
            )
        return statement


def _refuse_free_names(term: Any, free: set[str] | None = None) -> None:
    names = sorted(free_names(term) if free is None else free)
    if not names:
        return
    listing = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    raise UnsupportedTerm(
        f"the statement mentions {listing}, which no parameter or binder of it "
        "binds: Lean would read a free name as whatever Lean or Mathlib declares "
        "under it, and otherwise bind it implicitly at a type Lean infers, so a "
        "proof would be of another statement than the one lanky holds"
    )


def _statement_of(
    term: Any,
    name: str,
    names: tuple[str, ...] | None = None,
    restated: Mapping[int, str] | None = None,
    extra_conditions: dict[str, Any] | None = None,
    *,
    analyzed: tuple[set[str], set[str]] | None = None,
) -> LeanStatement:
    lean_name = _lean_name(name)
    mathlib = _in_mathlib()
    shadowed = _SHADOWED.get()
    if analyzed is None:
        mentioned, free, _, _ = _analyze(term)
    else:
        mentioned, free = analyzed
        mentioned = set(mentioned)
    _refuse_free_names(term, free)
    check_applications(term, codomain_bounds=True, extra_conditions=extra_conditions)
    if type(term) is not Forall:
        return LeanStatement(
            lean_name, (), (), _render_prop(term, _QUANT, {}),
            term, mathlib=mathlib, shadowed=shadowed,
        )

    binders: list[tuple[str, str]] = []
    hypotheses: list[tuple[str, str]] = []
    hypothesis_terms: list[Any] = []
    anchors: list[int] = []
    types: dict[str, Any] = {}
    taken = mentioned | set(names or ())
    bounds: list[tuple[str, Any]] = []
    bounded: list[tuple[str, str]] = []
    kept: list[tuple[int, str]] = []

    def bound_families(last: bool) -> None:
        if not bounds:
            return
        for bname, bound in list(bounds):
            if last or _names_of(bound) <= types.keys():
                text = _render_prop(bound, _QUANT, types)
                hypothesis = _hypothesis_name(len(hypotheses), taken)
                hypotheses.append((hypothesis, text))
                hypothesis_terms.append(None)
                anchors.append(len(binders))
                bounded.append((bname, hypothesis))
                bounds.remove((bname, bound))

    for var, domain in term.binders:
        guards = _domain_guards(var, domain, types)
        types[var.name] = domain
        binders.append((lean_identifier(var.name), _lean_type(domain)))
        for guard in guards:
            hypotheses.append((_hypothesis_name(len(hypotheses), taken), guard))
            hypothesis_terms.append(None)
            anchors.append(len(binders))
        if type(_unrefined(domain)) is FnType:
            bound = codomain_bound(var, domain, mentioned)
            if bound is not None:
                taken |= mentioned
                bounds.append((var.name, bound))
        if bounds:
            bound_families(last=False)
    bound_families(last=True)
    restated = dict(restated or {})
    for position, guard in enumerate(conjuncts(term.guard)):
        hypothesis = (
            lean_identifier(names[position])
            if names is not None
            else _hypothesis_name(len(hypotheses), taken)
        )
        if position in restated:
            kept.append((len(hypotheses), restated[position]))
            hypotheses.append((hypothesis, restated[position]))
            hypothesis_terms.append(guard)
            anchors.append(0)
            continue
        hypotheses.append((hypothesis, _render_prop(guard, _QUANT, types)))
        hypothesis_terms.append(guard)
        anchors.append(len(binders))
    return LeanStatement(
        name=lean_name,
        binders=tuple(binders),
        hypotheses=tuple(hypotheses),
        goal=_render_prop(term.body, _QUANT, types),
        goal_term=term.body,
        hypothesis_terms=tuple(hypothesis_terms),
        anchors=tuple(anchors),
        types=types,
        mathlib=mathlib,
        variables=tuple(var.name for var, _ in term.binders),
        shadowed=shadowed,
        codomain_bounds=tuple(bounded),
        restated=tuple(kept),
    )



# {{{ statement helpers shared by core and oracles

COMBINATION_NORM = (
    "(first | ((try push_cast) <;> ring1) | ((try push_cast) <;> ring_nf <;> done) "
    "| ((try push_cast) <;> ring_nf <;> ring_nf <;> done) "
    "| ((try push_cast) <;> field_simp <;> ring1) "
    "| ((try push_cast) <;> ring_nf <;> field_simp <;> ring1) "
    "| ((try simp only [Int.toNat_natCast, div_pow, mul_pow]) <;> (try push_cast) "
    "<;> field_simp <;> ring_nf <;> ring1))"
)


def combination_norm(statement: LeanStatement) -> str:
    """:data:`COMBINATION_NORM` with root names qualified for ``statement``."""
    return COMBINATION_NORM.replace("Int.toNat_natCast", statement.qualified("Int.toNat_natCast"))


def is_plain_number(value: Any, number: int) -> bool:
    """Whether a multiplier is the plain number ``number``."""
    return not isinstance(value, bool | prim.ExpressionNode) and value == number


def hypothesis_names(fact: Any) -> tuple[str, ...] | None:
    """Python names of a claim's hypotheses from ``fact.provenance``, if present."""
    names = fact.provenance.get("hypothesis_names")
    if not isinstance(names, list | tuple) or not all(isinstance(n, str) for n in names):
        return None
    return tuple(names)


def claim_statement(fact: Any, mathlib: bool | None) -> LeanStatement:
    """The citable :class:`LeanStatement` for ``fact``."""
    return statement_of(
        fact.term,
        fact.owner or fact.id,
        mathlib=mathlib,
        hypotheses=hypothesis_names(fact),
        opaque_premises=tuple(p for p in fact.opaque_premises if p[0] in fact.rests_on),
        citable=True,
    )


def default_proof_cache_dir() -> str | None:
    """Proof cache directory from ``LANKY_LEAN_PROOF_CACHE`` or XDG cache, or ``None``."""
    chosen = os.environ.get("LANKY_LEAN_PROOF_CACHE")
    if chosen is not None:
        return None if chosen.strip().lower() in ("", "off", "0", "no") else chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lanky", "proofs")


_PATTERN_NAMES = frozenset({"rfl", "_"})


def _goal_intro(
    statement: LeanStatement,
) -> tuple[list[str], list[Var], list[Any], dict[str, str], dict[str, str]]:
    """Names to ``intro`` for the goal's quantifier, plus binder vars, guards, naturals, renames."""
    goal = statement.goal_term
    if not isinstance(goal, Forall):
        return [], [], [], {}, {}
    hypotheses = {name for name, _ in statement.hypotheses}
    used = {name for name, _ in statement.binders} | hypotheses
    used |= {lean_identifier(var.name) for var, _ in goal.binders}
    names: list[str] = []
    variables: list[Var] = []
    naturals: dict[str, str] = {}
    introduced: dict[str, str] = {}
    guards = list(conjuncts(goal.guard))
    scope = dict(statement.types)
    for position, (var, domain) in enumerate(goal.binders):
        if var.name in _PATTERN_NAMES:
            introduced[var.name] = _fresh("x", used)
        elif lean_identifier(var.name) in hypotheses:
            index = 1
            while lean_identifier(f"{var.name}_{index}") in used:
                index += 1
            introduced[var.name] = lean_identifier(f"{var.name}_{index}")
            used.add(introduced[var.name])
        else:
            introduced[var.name] = lean_identifier(var.name)
        names.append(introduced[var.name])
        variables.append(var)
        conditions = domain_guards(var, domain, scope)
        scope[var.name] = domain
        for index, _ in enumerate(conditions):
            names.append(_fresh("hd", used))
            if index == 0 and is_natural(domain):
                naturals[var.name] = names[-1]
        if position == len(goal.binders) - 1:
            for _ in guards:
                names.append(_fresh("hg", used))
    return names, variables, guards, naturals, introduced


_CLOSERS = "first | omega | (simp_all; done) | (simp_all <;> omega)"
_MATHLIB_CLOSERS = (
    f"{_CLOSERS} | linarith | nlinarith | positivity | (ring_nf; done) "
    "| (push_cast; ring) | (norm_num; done)"
)


def _closers(statement: LeanStatement) -> str:
    return _MATHLIB_CLOSERS if statement.mathlib else _CLOSERS


_EXPONENTIAL_LEMMAS = (
    "neg_one_mul",
    "Real.exp_add",
    "Real.exp_sub",
    "Real.exp_neg",
    "Complex.exp_add",
    "Complex.exp_sub",
    "Complex.exp_neg",
)


def exponential_laws(lemmas: tuple[str, ...] = _EXPONENTIAL_LEMMAS, *, split: bool = False) -> str:
    """Tactic rewriting exponential sums/differences into products/quotients and closing."""
    rewrite = f"simp only [{', '.join(lemmas)}]"
    close = "((try field_simp) <;> ring1)"
    if split:
        return f"({rewrite} <;> (repeat' apply And.intro) <;> (first | trivial | {close}))"
    return f"({rewrite} <;> {close})"


def sum_scripts(
    statement: LeanStatement, until: float | None = None, *, products_only: bool = False
) -> list[str]:
    """Candidate Mathlib scripts exchanging finite sums and comparing summands."""
    if not statement.mathlib:
        return []
    from lanky import sums
    from lanky.outline import Script, SumPlan

    goal = statement.goal_term
    body = goal.body if isinstance(goal, Forall) else goal
    if not (isinstance(body, prim.Comparison) and body.operator == "=="):
        return []
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    taken = sums.mentioned(goal) | set(statement.types)
    left = sums.spread(body.left, taken)
    right = sums.spread(body.right, taken)
    if left is None or right is None or not left.binders:
        return []
    found = sums.orders(left, right, until, products_only=products_only)
    if not found:
        return []
    used = set(names) | {name for name, _ in statement.binders}
    used |= {name for name, _ in statement.hypotheses}
    binders = [_fresh("x", used) for _ in left.binders]
    commute = statement.qualified("Finset.sum_comm")
    congruence = statement.qualified("Finset.sum_congr")
    distribute = ", ".join(statement.qualified(name) for name in sums.DISTRIBUTE)
    head = [f"intro {' '.join(names)}"] if names else []
    head.append(f"try simp only [{distribute}]")
    exponential = exponential_laws(tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS)))
    tail = [
        "all_goals refine "
        + " ".join(f"{congruence} rfl fun {name} _ =>" for name in binders)
        + " ?_",
        f"all_goals first | ring1 | {exponential} | ({_closers(statement)})",
    ]
    scripts = []
    for order in found:
        current = list(range(len(order)))
        exchanges = []
        for place, wanted in enumerate(order):
            at = current.index(wanted)
            for depth in range(at - 1, place - 1, -1):
                current[depth], current[depth + 1] = current[depth + 1], current[depth]
                path = ", ".join(f"2, {name}" for name in binders[:depth])
                enter = f"enter [{path}]; " if path else ""
                exchanges.append(f"all_goals (conv_lhs => {enter}rw [{commute}])")
        plan = SumPlan(goal, left, tuple(order))
        script = "\n".join([*head, *exchanges, *tail])
        scripts.append(Script(script, "by putting the sums in one order", plan))
    return scripts


# }}}
