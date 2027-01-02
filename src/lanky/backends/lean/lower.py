"""Lower traced proofs and backend-independent :mod:`lanky.proof_ir` trees into Lean 4."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from lanky._term_ops import fresh_name
from lanky.audit import audit_lines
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
    ELABORATION_OPTIONS,
    LeanStatement,
    UnsupportedTerm,
    lean_identifier,
    number_type,
    proof_exponents,
    render_prop,
    render_term,
    statement_of,
)
from lanky.citations import Premise
from lanky.induction import substitute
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
from lanky.proofs.cases import Shape, shape_of
from lanky.proofs.trace import (
    Given,
    Proof,
    ProofError,
)
from lanky.terms import (
    Add,
    Comparison,
    Forall,
    LogicalAnd,
    Power,
    Var,
    conjuncts,
)

if TYPE_CHECKING:
    from lanky.proof_ir.types import Justification, ProofNode
from lanky.backends.lean._lower_scope import (  # noqa: F401
    _CITED_CACHE,
    _CITED_CACHE_MAX,
    _cached_cited_entry,
    _cited_cache_get,
    _cited_cache_put,
    _cited_premises,
    _classified,
    _given_names,
    _mentioned,
    _same_strategies,
    _Scope,
    _shape_from_statement,
    _spelled_point,
    _with_cited,
    cited_text,
    nonzero_lines,
    shift_lines,
)

__all__ = [
    "STEP_HEARTBEATS",
    "Command",
    "Instance",
    "Measure",
    "Origin",
    "Step",
    "cited_text",
    "compile_proof",
    "lower_proof_node_to_lean",
    "measure",
    "nonzero_lines",
    "shift_lines",
]

class _Compiler(_CompilerEmitMixin):
    _unsupported_exc = UnsupportedTerm

    @staticmethod
    def _make_scope(*args: Any, **kwargs: Any) -> _Scope:
        return _Scope(*args, **kwargs)

    @staticmethod
    def _spelled_point(*args: Any, **kwargs: Any) -> str:
        return _spelled_point(*args, **kwargs)

    @staticmethod
    def _ident(name: str) -> str:
        return lean_identifier(name)

    @staticmethod
    def _render_term(*args: Any, **kwargs: Any) -> str:
        return render_term(*args, **kwargs)

    @staticmethod
    def _number_type(*args: Any, **kwargs: Any) -> str:
        return number_type(*args, **kwargs)

    @staticmethod
    def _proof_exponents(shown_natural: Any) -> Any:
        return proof_exponents(shown_natural)

    @staticmethod
    def _nonzero_lines(*args: Any, **kwargs: Any) -> list[str]:
        return nonzero_lines(*args, **kwargs)

    @staticmethod
    def _shift_lines(*args: Any, **kwargs: Any) -> list[str]:
        return shift_lines(*args, **kwargs)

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
        self._power_cache: dict[int, tuple[Any, tuple[Power, ...]]] = {}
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

    def _powers_cached(self, term: Any) -> tuple[Power, ...]:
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
        strategies = tuple(registry.tactic_strategies)
        cache_name = f"{theorem.__name__}.claim"
        statement: LeanStatement | None = None
        if use_cache:
            hit = _cited_cache_get(
                theorem,
                cache_name,
                self.mathlib,
                goal,
                theorem.variables,
                theorem.hypotheses,
                strategies,
            )
            if hit is not None:
                statement = hit[0]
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
                _cited_cache_put(
                    theorem,
                    cache_name,
                    self.mathlib,
                    goal,
                    theorem.variables,
                    theorem.hypotheses,
                    strategies,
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


    def _qualified(self, name: str) -> str:
        from lanky.lean import global_name

        return global_name(name, self.shadowed)

    def _cleared(self) -> str:
        if self._cleared_str is None:
            from lanky.lean import _EXPONENTIAL_LEMMAS

            lemmas = ", ".join(map(self._qualified, _EXPONENTIAL_LEMMAS))
            self._cleared_str = f"(try simp only [{lemmas}]) <;> (try field_simp) <;> ring1"
        return self._cleared_str


    def _exponential(self, *, split: bool = False) -> str:
        if split not in self._exp_strs:
            from lanky.lean import _EXPONENTIAL_LEMMAS, exponential_laws

            lemmas = tuple(map(self._qualified, _EXPONENTIAL_LEMMAS))
            self._exp_strs[split] = exponential_laws(lemmas, split=split)
        return self._exp_strs[split]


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
                _Line(f"set_option maxHeartbeats {step_heartbeats()} in", origin),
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




def compile_proof(proof: Proof, mathlib: bool, as_cited: str | None = None) -> Command:
    """Compile a traced :class:`~lanky.proofs.trace.Proof` into a Lean :class:`Command`."""
    from lanky.opaque_parameters import proof_symbols

    with proof_symbols(proof.theorem) as symbols:
        compiler = _Compiler(proof, mathlib, as_cited)
        compiler.names.used.update(var.name for var in symbols.values())
        return compiler.compile()


def _justification_tactic(justification: Justification) -> str:
    """Render a backend-independent :class:`Justification` into a Lean 4 tactic."""
    from lanky.proof_ir.types import (
        AlgebraicIdentity,
        AlgebraicRewrite,
        ExternalOracle,
        Hole,
        IntervalCert,
        LemmaRef,
    )

    if isinstance(justification, Hole):
        return "sorry"
    if isinstance(justification, AlgebraicRewrite):
        lemmas = sorted(justification.proof.lemmas_used)
        comment = f" -- egraph: {', '.join(lemmas)}" if lemmas else ""
        return f"ring{comment}"
    if isinstance(justification, IntervalCert):
        return "norm_num"
    if isinstance(justification, LemmaRef):
        return f"exact {lean_identifier(justification.citation)}"
    if isinstance(justification, ExternalOracle):
        if justification.backend == "lean" and justification.tactic:
            return justification.tactic
        return "first | omega | ring | linarith"
    if isinstance(justification, AlgebraicIdentity):
        if justification.method == "contradiction":
            return "exfalso; omega"
        return "first | omega | ring | linarith"
    return "first | omega | ring | linarith"


def lower_proof_node_to_lean(
    node: ProofNode,
    types: Mapping[str, Any] | None = None,
    *,
    mathlib: bool = False,
    indent: str = "",
) -> list[str]:
    """Lower a backend-independent :class:`~lanky.proof_ir.ProofNode` tree into Lean 4 tactics."""
    from lanky.proof_ir.types import AssertStep, CaseSplit, ChainStep, Discharge, Induction

    env = dict(types or {})
    if isinstance(node, Discharge):
        tactic = _justification_tactic(node.justification)
        return [f"{indent}{line}" for line in tactic.splitlines()]
    if isinstance(node, CaseSplit):
        cond_text = render_prop(node.condition, env, mathlib=mathlib)
        lines = [f"{indent}by_cases hcase : {cond_text}"]
        then_lines = lower_proof_node_to_lean(
            node.then_branch, env, mathlib=mathlib, indent=indent + "  "
        )
        else_lines = lower_proof_node_to_lean(
            node.else_branch, env, mathlib=mathlib, indent=indent + "  "
        )
        lines.append(f"{indent}· {then_lines[0].lstrip()}" if then_lines else f"{indent}· trivial")
        lines.extend(then_lines[1:])
        lines.append(f"{indent}· {else_lines[0].lstrip()}" if else_lines else f"{indent}· trivial")
        lines.extend(else_lines[1:])
        return lines
    if isinstance(node, AssertStep):
        prop_text = render_prop(node.prop, env, mathlib=mathlib)
        label = lean_identifier(node.label) if node.label else "hstep"
        tactic = _justification_tactic(node.justification)
        lines = [f"{indent}have {label} : {prop_text} := by", f"{indent}  {tactic}"]
        lines.extend(lower_proof_node_to_lean(node.rest, env, mathlib=mathlib, indent=indent))
        return lines
    if isinstance(node, ChainStep):
        first = node.links[0]
        start = render_term(first.left, env, mathlib=mathlib)
        lines = [f"{indent}have hchain := by", f"{indent}  calc {start}"]
        for idx, link in enumerate(node.links):
            rel = _LEAN_RELATION[link.relation]
            rhs = render_term(link.right, env, mathlib=mathlib)
            prefix = "    " if idx == 0 else "  _ "
            tactic = _justification_tactic(link.justification)
            lines.append(f"{indent}  {prefix}{rel} {rhs} := by {tactic}")
        lines.extend(lower_proof_node_to_lean(node.rest, env, mathlib=mathlib, indent=indent))
        return lines
    if isinstance(node, Induction):
        var = lean_identifier(node.var)
        lines = [f"{indent}-- induction ({node.direction}) on {', '.join(node.measure)}"]
        if node.base is not None:
            lines.append(f"{indent}-- base case ({var})")
            lines.extend(
                lower_proof_node_to_lean(node.base, env, mathlib=mathlib, indent=indent + "  ")
            )
        lines.append(f"{indent}-- inductive step ({var})")
        lines.extend(
            lower_proof_node_to_lean(node.step, env, mathlib=mathlib, indent=indent + "  ")
        )
        return lines
    raise TypeError(f"Unsupported ProofNode: {type(node)}")


