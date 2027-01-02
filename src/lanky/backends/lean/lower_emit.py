"""Lean 4 step, leaf, calc-chain, citation, and discharge emission mixin."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from lanky.backends.lean._lower_emit_leaf import (  # noqa: F401
    _LEAN_RELATION,
    _ORIGINAL_COMBINATION,
    _RINGS,
    STEP_HEARTBEATS,
    _CompilerLeafMixin,
    _conjunct_pattern,
    _ring_of_sort,
    step_heartbeats,
)
from lanky.citations import Citation
from lanky.induction import substitute
from lanky.proofs._compile_ir import (
    Instance,
    Origin,
    Step,
    _Context,
    _indented,
    _label_of,
    _Line,
    _subst,
)
from lanky.proofs.cases import _has_sympy, negated, pins
from lanky.proofs.trace import (
    Asserted,
    Node,
    ProofError,
    Question,
    TracedChain,
)
from lanky.terms import (
    Comparison,
    render,
)


class _CompilerEmitMixin(_CompilerLeafMixin):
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

