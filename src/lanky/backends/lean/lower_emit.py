"""Lean 4 step, leaf, calc-chain, citation, and discharge emission mixin."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from lanky._term_ops import unrefined as _unrefined
from lanky.citations import Citation
from lanky.induction import substitute
from lanky.matching import FamilyValue, implied, instantiate
from lanky.prelude import FinType, Sort
from lanky.proofs._compile_ir import (
    Instance,
    Origin,
    Step,
    _applied,
    _binds_a_family,
    _Context,
    _indented,
    _is_zero,
    _label_of,
    _Line,
    _linear,
    _mentions,
    _needs_a_point,
    _same_variable,
    _sides,
    _sides_of,
    _subst,
)
from lanky.proofs.cases import Shape, _has_sympy, integer_sort, negated, pins
from lanky.proofs.trace import (
    Asserted,
    ClaimDef,
    Given,
    Leaf,
    LinkStep,
    Node,
    ProofError,
    Question,
    TracedChain,
    shown,
)
from lanky.terms import (
    Add,
    Comparison,
    Forall,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    Var,
    conjuncts,
    render,
)

#: The heartbeats of a step's own search, twice an attempt's.
STEP_HEARTBEATS = 400000


def step_heartbeats() -> int:
    """:data:`STEP_HEARTBEATS`, or more where ``LANKY_LEAN_HEARTBEATS`` gives an attempt more."""
    from lanky.backends.lean.session import heartbeats

    return max(STEP_HEARTBEATS, 2 * heartbeats())


_LEAN_RELATION = {"==": "=", "<=": "≤", "<": "<", ">=": "≥", ">": ">", "!=": "≠"}
_RINGS = {"Int": 1, "_root_.Int": 1, "ℝ": 2, "ℂ": 3}
_ORIGINAL_COMBINATION = "LANKY_ORIGINAL_COMBINATION"


def _ring_of_sort(sort: Any) -> str | None:
    base = _unrefined(sort)
    if isinstance(base, FinType):
        return "Int"
    if isinstance(base, Sort):
        return {"Nat": "Int", "Int": "Int", "Real": "ℝ", "Complex": "ℂ"}.get(base.name)
    return None


def _conjunct_pattern(prop: Any, names: Iterator[str], ident: Any = str) -> str:
    if isinstance(prop, LogicalAnd):
        return "⟨" + ", ".join(_conjunct_pattern(c, names, ident) for c in prop.children) + "⟩"
    return ident(next(names))


class _CompilerEmitMixin:
    """Mixin emitting Lean proof bodies while delegating Lean primitives to ``_Compiler``."""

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
        except self._unsupported_exc as exc:
            raise ProofError(
                "unsupported",
                f"Lean cannot state the case split {render(question.prop)}: {exc}",
                question.line,
            ) from None
        lines.append(_Line(f"by_cases {self._ident(name)} : {condition}", origin))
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
            pin = self._ident(self.names.numbered("pin"))
            ident = self._ident(name)
            text = self._render_term(value, self.types, self.mathlib, self.shadowed)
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
                except self._unsupported_exc as exc:
                    raise ProofError(
                        "unsupported", f"Lean cannot state the step: {exc}", step.line
                    ) from None
                lines.append(_Line(f"have {self._ident(name)} : {statement} := by", origin))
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
                except self._unsupported_exc as exc:
                    raise ProofError(
                        "unsupported", f"Lean cannot state the step: {exc}", step.line
                    ) from None
                lines.append(_Line(f"have {self._ident(name)} : {statement} := by", origin))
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
        name = self._ident(self.names.numbered("rest"))
        origin = Origin("step", leaf.line, {"claim": here})
        try:
            statement = self._prop(goal, context)
        except self._unsupported_exc as exc:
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
        except self._unsupported_exc:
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
            name = self._ident(instance.lean_name)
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
            name = self._ident(instance.lean_name)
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
        except self._unsupported_exc as exc:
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
            return self._number_type(Add((claim.left, claim.right)), self.types, mathlib=True)
        except Exception:  # noqa: BLE001 - untypable claim defaults to ℝ
            return "ℝ"

    def _scope(self, context: _Context) -> Any:
        return self._make_scope(
            types=self.types,
            facts=tuple(context.facts),
            mathlib=self.mathlib,
            shadowed=self.shadowed,
            taken=self.names.used,
        )

    def _step_term(self, term: Any, context: _Context) -> str:
        scope = self._scope(context)
        here = self._subst_ctx(term, context)
        with self._proof_exponents(scope.natural):
            return self._render_term(here, self.types, self.mathlib, self.shadowed)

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
                with self._proof_exponents(self._scope(context).natural):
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
                citation, index, shape, self._ident(lean), values, context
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
                except self._unsupported_exc as exc:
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
        parts = conjuncts(body) if isinstance(body, LogicalAnd) else (body,)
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
            f"have {self._ident(names[0])} := "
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
        with self._proof_exponents(
            lambda exp: implied(Comparison(exp, ">=", 0), facts, inner) is True
        ):
            text = self._render_term(body, inner, self.mathlib, self.shadowed)
        names = " ".join(self._ident(var.name) for var in value.parameters)
        ring = _ring_of_sort(codomain)
        cast = None
        if ring is not None and self.mathlib:
            try:
                own = self._number_type(body, inner, mathlib=True)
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
        except self._unsupported_exc:
            return None
        cast = self._ident(self.names.fresh("cast"))
        name = self._ident(instance.lean_name)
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
        if isinstance(term, Var):
            sort = self.types.get(term.name)
            return sort is not None and integer_sort(sort)
        return False

    def _discharge(self, condition: Any, context: _Context) -> str:
        del context
        if condition is not None:
            if (
                isinstance(condition, Comparison)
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
            _Line(f"set_option maxHeartbeats {step_heartbeats()} in", origin),
            _Line(f"refine ⟨{holes}⟩", origin),
            _Line(f"all_goals first | {' | '.join(f'({arm})' for arm in arms)}", origin),
        ]


    def _integer(self, condition: Any) -> bool:
        if isinstance(condition, LogicalAnd | LogicalOr):
            return all(self._integer(child) for child in condition.children)
        if isinstance(condition, LogicalNot):
            return self._integer(condition.child)
        if not isinstance(condition, Comparison):
            return False
        try:
            kind = self._number_type(
                Add((condition.left, condition.right)), self.types, self.mathlib
            )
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
            spelled = self._spelled_point(citation, unknowns)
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
            fix = self._spelled_point(citation, None, failed.candidates[0])
            raise ProofError("no-point", f"{name}: {failed}", citation.line, fix=fix)
        if not failed.several:
            spelled = self._spelled_point(citation, unknowns)
            raise ProofError(
                "no-point",
                f"{name}: no point of {name} fits a term of {what}, {render(claim)}; write "
                f"its point, as {spelled} with the values meant",
                citation.line,
                fix=spelled,
            )
        fix = self._spelled_point(citation, None, failed.candidates[0])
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
                    and isinstance(term, Comparison)
                    and term.operator == "<="
                    and _is_zero(term.left)
                    and isinstance(term.right, Var)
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
        return [_applied(f"have {self._ident(name)} := ", pieces, origin)], [instance]

    def _claim_body(self, values: Mapping[str, Any]) -> Any:
        body = self.goal.body if isinstance(self.goal, Forall) else self.goal
        return _subst(body, values)

    # }}}

    # {{{ the step

    def _multipliers(self, claim: Any, instances: Sequence[Instance]) -> tuple[Any, ...] | None:
        if not (isinstance(claim, Comparison) and claim.operator == "=="):
            return None
        equations = [
            idx
            for idx, inst in enumerate(instances)
            if isinstance(inst.body, Comparison) and inst.body.operator == "=="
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

