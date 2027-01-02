"""Symbolic per-path tracing of written proof bodies into a case tree (:class:`Proof`)."""

from __future__ import annotations

import ast
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from lanky.citations import Citation
from lanky.proofs._trace_finalize import (  # noqa: F401
    _by_text,
    _case_end,
    _described,
    _earlier,
    _earlier_example,
    _earlier_text,
    _parts,
    _point_text,
    _tree,
    earlier_point,
    flattened,
)
from lanky.proofs._trace_inspect import (  # noqa: F401
    _ACTIVE,
    _assert_at_line,
    _asserts_in,
    _asserts_of,
    _code_instructions,
    _find_assert_at,
    _is_placeholder,
    _lands_on_the_assertion,
    _link_line,
    _loads_assertion_error,
    _module_tree,
    _own_codes,
    _refuse_rewritten_asserts,
    _site_info,
    _source_line,
    _stamp,
    _written_lines_for,
    active,
    body_arguments,
    is_generator,
    namespace,
    running,
    written_lines,
)
from lanky.proofs._trace_ir import (  # noqa: F401
    MAX_PATHS,
    MAX_QUESTIONS,
    MAX_RUNS,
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
    _Called,
    _ClaimRef,
    _Dom,
    _Loop,
    _Open,
    _Path,
    _Reasons,
    _Stopped,
    _takes,
    family_value,
    shown,
)
from lanky.proofs._trace_run import _TracerRunMixin
from lanky.proofs.cases import decide, negated, shape_of
from lanky.terms import (
    SymbolicBoolError,
    Var,
    conjuncts,
    render,
)

__all__ = [
    "MAX_PATHS",
    "MAX_QUESTIONS",
    "MAX_RUNS",
    "Asserted",
    "ClaimDef",
    "Given",
    "Leaf",
    "LinkStep",
    "Node",
    "Proof",
    "ProofError",
    "Question",
    "TracedChain",
    "active",
    "body_arguments",
    "namespace",
    "trace_proof",
    "written_lines",
]

class _Tracer(_TracerRunMixin):
    """Symbolic multi-path executor for one theorem's proof body."""

    def __init__(self, theorem: Any) -> None:
        from lanky.surface import levels

        self.theorem = theorem
        self.fn = theorem.fn
        self.name = getattr(theorem, "qualname", None) or theorem.__name__
        self.codes = _own_codes(self.fn.__code__)
        self.namespace = namespace(theorem)
        self.variables: dict[str, Any] = dict(theorem.variables)
        self.hypotheses: dict[str, Any] = dict(theorem.hypotheses)
        self.goal = theorem.goal
        self.levels = levels(self.goal)
        self.path: _Path | None = None
        self.claim_ref = _ClaimRef(f"{self.name}.conclusion")
        self.loop_line: int | None = None
        self.claim_line: int | None = None
        self.point_depth: int | None = None
        self.point_line: int | None = None
        self.reversed: dict[int, bool] = {}
        self.deepest = 0
        # Cached invariants across runs of this trace
        self._binders = [b for binders, _ in self.levels for b in binders]
        self._types = dict(self.variables)
        for var, domain in self._binders:
            self._types.setdefault(var.name, domain)
        self._base_facts = tuple(
            part for prop in self.hypotheses.values() for part in conjuncts(prop)
        )
        values: dict[str, Any] = {name: Var(name) for name in self.variables}
        values.update({name: Given(name, prop, self) for name, prop in self.hypotheses.items()})
        self._positional, self._named, outer = body_arguments(self.fn, values)
        self._run_globals = {**self.namespace, **outer}
        self._is_gen = is_generator(self.fn)
        self._asserts_by_file: dict[str, tuple[ast.Assert, ...]] = {}
        self._assert_site_cache: dict[tuple[Any, int, int], ast.Assert | None] = {}
        self._render_cache: dict[int, tuple[Any, str]] = {}

    def _render(self, term: Any) -> str:
        key = id(term)
        cached = self._render_cache.get(key)
        if cached is not None and cached[0] is term:
            return cached[1]
        text = render(term)
        self._render_cache[key] = (term, text)
        return text

    def _assert_at(self, code: Any, lasti: int, lineno: int, where: Any) -> ast.Assert | None:
        key = (code, lasti, lineno)
        if key in self._assert_site_cache:
            return self._assert_site_cache[key]
        filename = code.co_filename
        asserts = self._asserts_by_file.get(filename)
        if asserts is None:
            asserts = _asserts_of(filename, _stamp(filename))
            self._asserts_by_file[filename] = asserts
        node = _find_assert_at(asserts, where, lineno)
        self._assert_site_cache[key] = node
        return node

    def ask(self, prop: Any, frame: Any) -> bool:
        if frame is None or frame.f_code not in self.codes:
            raise SymbolicBoolError(
                f"the truth value of {self._render(prop)} was asked for outside the proof's own "
                "code, by a function it calls, by an `in` test or by sorting: in a proof only "
                "an if of the proof's own is a case split, and an assert a step"
            )
        path = self.path
        assert path is not None
        path.asked += 1
        if path.asked > MAX_QUESTIONS:
            raise ProofError(
                "question",
                f"the proof asks the truth value of {self._render(prop)} again and again: a while "
                "loop over a symbolic condition never ends; split the case with if",
                frame.f_lineno,
            )
        code = frame.f_code
        failing, branches, where = _site_info(code, frame.f_lasti)
        node = self._assert_at(code, frame.f_lasti, frame.f_lineno, where)
        if failing is not None:
            return self._assert_question(prop, frame, node, failing)
        if node is not None:
            raise ProofError(
                "assert",
                f"the assert at line {node.lineno} asks for the truth value of "
                f"{self._render(prop)} in a way that is no step: an assert states a comparison, "
                "a chain of them, or several joined by and",
                node.lineno,
            )
        if not branches:
            raise SymbolicBoolError(
                f"the truth value of {self._render(prop)} was asked for by the proof, but not by "
                "an if: and, or and not used as values, and a comparison of tuples, would "
                "keep one side of the question; split the case with if"
            )
        self._close(path)
        key = self._render(prop)
        if key in path.memo:
            return path.memo[key]
        decided = decide(prop, path.facts, self._types)
        if decided is None:
            if path.closed is not None:
                raise ProofError(
                    "yield",
                    f"the point was closed at line {path.closed} by its yield; a case split "
                    "after it splits nothing the point needs: split before the yield",
                    frame.f_lineno,
                )
            index = len(path.branches)
            answer = path.schedule[index] if index < len(path.schedule) else True
            path.branches.append(answer)
            path.branch_asserts.append(path.asserts)
            forced = False
        else:
            answer, forced = decided, True
        path.memo[key] = answer
        question = Question(prop, frame.f_lineno, answer, forced)
        path.questions.append(question)
        path.order.append(question)
        path.facts.append(question.condition)
        path.events.append(("ask", key))
        if not forced:
            path.branch_events.append(len(path.events))
        return answer

    def _assert_question(self, prop: Any, frame: Any, node: Any, failing: bool) -> bool:
        path = self.path
        assert path is not None
        offset = frame.f_lasti
        current = path.open
        if (
            current is None
            or current.code is not frame.f_code
            or current.node is not node
            or offset <= current.offset
        ):
            self._close(path)
            line = node.lineno if node is not None else frame.f_lineno
            if path.state == "after":
                raise ProofError(
                    "assert",
                    f"this step comes after the loop over {self.name}.conclusion.domain, and "
                    "belongs to no point; move it into the loop",
                    line,
                )
            if path.closed is not None:
                raise ProofError(
                    "assert",
                    f"the point was closed at line {path.closed}; a step after it is for "
                    "nothing: assert it before the yield",
                    line,
                )
            current = _Open(path.asserts, frame.f_code, node, line, offset, len(path.branches))
            path.asserts += 1
            path.open = current
        current.offset = offset
        if current.index >= len(path.reasons):
            path.failing = current
            return failing
        holds = prop if not failing else negated(prop)
        current.holds.append((holds, _link_line(current.node, len(current.holds), frame.f_lineno)))
        path.facts.append(holds)
        return not failing

    def _close(self, path: _Path) -> None:
        current = path.open
        if current is None:
            return
        path.open = None
        reasons = path.reasons[current.index]
        parts = _parts(current.holds, reasons, current.line)
        path.order.append(Asserted(current.line, parts, reasons.facts, reasons.hole, current.depth))
        path.events.append(("assert", str(current.line)))

    def number(self, term: Any, frame: Any) -> None:
        if frame is not None and frame.f_code in self.codes:
            text = self._render(term)
            raise SymbolicBoolError(
                f"the truth value of {text} was asked for by the proof, and a number "
                f"is no truth value; compare it, as in if {text} != 0:"
            )

    def cite(self, source: Any, values: tuple, named: Mapping[str, Any], frame: Any) -> Citation:
        line = self._line(frame)
        names = self._binder_names(source)
        called = Citation(source).name
        if len(values) != len(names):
            example = f"{called}[{', '.join(names)}]" if names else None
            suffix = (
                "; it is cited whole, by its name alone"
                if not names
                else f", one per variable of its for, as {example}"
            )
            raise ProofError(
                "cite", _takes(called, names, len(values)) + suffix, line, fix=example or called
            )
        citation = Citation(
            source, tuple(family_value(v) for v in values), line, bracket=True
        )
        if self.path is not None:
            self.path.events.append(("cite", citation.text()))
        return citation

    def cite_theorem(
        self, theorem: Any, values: tuple, named: Mapping[str, Any], frame: Any
    ) -> Citation:
        line = self._line(frame)
        if theorem is self.theorem:
            raise self._self_call(line, values, named)
        from lanky.surface import levels

        inputs = [name for name, _ in getattr(theorem, "variables", ())]
        own = [name for name, _ in getattr(theorem, "own_variables", theorem.variables)]
        bound = set(getattr(theorem, "bound", ()))
        mine = set(getattr(self.theorem, "bound", ()))
        if bound and bound <= mine and len(values) + len(named) <= len(own):
            names = own
            filled = {name: Var(name) for name in inputs if name not in own}
        else:
            names, filled = inputs, {}
        called = getattr(theorem, "__name__", "the claim")
        if len(values) > len(names):
            raise ProofError(
                "cite",
                f"{called} takes {len(names)} input{'' if len(names) == 1 else 's'}, "
                f"{', '.join(names) or 'none'}, and is given {len(values) + len(named)}; a "
                f"point of its conclusion is given after, as {called}(...).conclusion[...]",
                line,
                fix=f"{called}({', '.join(names)})" if names else called,
            )
        given = dict(zip(names, values, strict=False))
        for key, value in named.items():
            if key not in names:
                raise ProofError(
                    "cite",
                    f"{called} has no input {key}: its inputs are {', '.join(names) or 'none'}",
                    line,
                )
            if key in given:
                raise ProofError(
                    "cite", f"{called} is given {key} twice, by its place and by its name", line
                )
            given[key] = value
        missing = [name for name in names if name not in given]
        if missing:
            raise ProofError(
                "cite",
                f"{called} needs a value for {', '.join(missing)}: a claim called for inputs "
                "is given each of them, or cited by its name alone, where lanky finds them",
                line,
                fix=f"{called}({', '.join(names)})",
            )
        given.update(filled)
        point = sum(len(binders) for binders, _ in levels(theorem.goal))
        full = (*(family_value(given[name]) for name in inputs), *(None for _ in range(point)))
        citation = _Called(theorem, full, line, inputs=len(inputs))
        if self.path is not None:
            self.path.events.append(("cite", citation.text()))
        return citation

    def _self_call(
        self, line: int | None, values: tuple = (), named: Mapping[str, Any] | None = None
    ) -> ProofError:
        name = self.name
        given = [shown(v) for v in values] + [f"{k}={shown(v)}" for k, v in (named or {}).items()]
        written = f"{name}({', '.join(given)})"
        binders = [var.name for var, _ in self._binders]
        own = [variable for variable, _ in getattr(self.theorem, "own_variables", ())]
        changed = [
            (var, val)
            for var, val in zip(own, values, strict=False)
            if not (isinstance(val, Var) and val.name == var)
        ]
        inputs = bool(own) and len(values) == len(own) and not changed and not named
        if binders and inputs:
            earlier = [f"{binders[0]} - 1", *binders[1:]]
            fix = f"{name}.conclusion[{', '.join(earlier)}]"
            how = (
                f"{', '.join(own)} {'are' if len(own) > 1 else 'is'} already this proof's "
                f"input{'s' if len(own) > 1 else ''}; an earlier case is the conclusion at an "
                f"earlier point of its domain, in brackets, such as {fix}"
            )
        elif binders and len(values) == len(binders) and not named:
            fix = f"{name}.conclusion[{', '.join(given)}]"
            how = (
                "an earlier case is the conclusion at an earlier point of its domain, in brackets"
            )
        elif changed:
            variable, value = changed[0]
            fix = f"{name}.conclusion[{shown(value)}]"
            how = (
                f"to argue from an earlier case, put {variable} in the conclusion's for, "
                f"-> all(... for {variable} in ...), and cite {fix}"
            )
        else:
            fix = f"{name}.conclusion[n - 1]"
            how = (
                "to argue from an earlier case, put the variable in the conclusion's for and "
                f"cite {fix}"
            )
        where = f"{os.path.basename(self.theorem.path)}:{line}" if line else "its body"
        return ProofError(
            "self-reference",
            f"{written} at {where} calls the claim in its own proof, and a claim does not "
            f"call itself; {how}",
            line,
            fix=fix,
        )

    def condition(self, claim: Any, name: str, frame: Any) -> Any:
        if claim is not self.theorem:
            raise ProofError(
                "cite",
                f"{name} is a condition of {claim.__name__}, which {claim.__name__}'s proof "
                f"assumes; {self.name}'s proof cites {claim.__name__} itself, its conclusion "
                "for inputs it is given",
                self._line(frame),
            )
        return Given(name, self.hypotheses[name], self)

    def _binder_names(self, source: Any) -> list[str]:
        if isinstance(source, Given):
            with_binders = [s for p in source.parts if (s := shape_of(p)).binders]
            return [v.name for v, _ in with_binders[0].binders] if with_binders else []
        term = getattr(source, "term", None)
        return [v.name for v, _ in shape_of(term).binders] if term is not None else []

    def _line(self, frame: Any) -> int | None:
        while frame is not None:
            if frame.f_code in self.codes:
                return frame.f_lineno
            frame = frame.f_back
        return None

    # {{{ finalizing the claim

    def define_claim(self, leaves: list[Leaf]) -> tuple[ClaimDef | None, list[Leaf]]:
        citations = [
            c for leaf in leaves for c in leaf.citations if c.source is self.claim_ref
        ]
        if self.loop_line is None and not citations:
            return None, leaves
        depth = self.point_depth or self.deepest or 1
        looped = self.levels[:depth]
        binders = [b for level, _ in looped for b in level]
        names = [v.name for v, _ in binders]
        shadowing = [n for n in names if n in self.variables or n in self.hypotheses]
        if shadowing:
            raise ProofError(
                "claim",
                f"the conclusion's variable {shadowing[0]} has the name of a parameter of "
                f"{self.name}, so the two cannot be told apart in the proof; rename the "
                "conclusion's",
                self.loop_line or self.claim_line,
            )
        sizes = tuple(len(level) for level, _ in looped)
        directions = tuple(
            -1 if self.reversed.get(idx) else 1 for idx, sz in enumerate(sizes) for _ in range(sz)
        )
        claim = ClaimDef(
            f"{self.name}.conclusion",
            tuple(names),
            tuple(dom for _, dom in binders),
            (),
            self.loop_line or self.claim_line or self.theorem.line,
            sizes,
            directions,
        )
        made: dict[int, Citation] = {}
        for citation in citations:
            values = tuple(citation.values or ())
            if len(values) > len(names):
                outer = claim.written((*values[: len(names)],))
                raise ProofError(
                    "claim",
                    f"{citation.text()} is a point inside {outer}, which this proof closes "
                    f"whole; cite {outer}, where lanky finds the point, or loop over "
                    f"{outer}.domain too",
                    citation.line,
                    fix=outer,
                )
            values = (*values, *(None for _ in range(len(names) - len(values))))
            made[id(citation)] = replace(citation, source=claim, values=values)

        def final(facts: tuple[Citation, ...] | None) -> tuple[Citation, ...] | None:
            return None if facts is None else tuple(made.get(id(c), c) for c in facts)

        def step(asserted: Asserted) -> Asserted:
            facts = final(asserted.facts) or ()
            parts = tuple(
                replace(p, links=tuple(replace(lk, facts=facts) for lk in p.links))
                if isinstance(p, TracedChain)
                else p
                for p in asserted.parts
            )
            return replace(asserted, facts=facts, parts=parts)

        out = [
            replace(
                leaf,
                facts=final(leaf.facts),
                order=tuple(step(i) if isinstance(i, Asserted) else i for i in leaf.order),
            )
            for leaf in leaves
        ]
        return claim, out

    def flat_goal(self) -> Any:
        return flattened(self.goal, self.point_depth or self.deepest or 0)

    # }}}



def trace_proof(theorem: Any) -> Proof:
    """Trace ``theorem``'s written proof body into a :class:`Proof`."""
    lines = written_lines(theorem.fn)
    if lines is None:
        raise ValueError(f"{theorem.__name__} has no written proof")
    _refuse_rewritten_asserts(theorem, lines)
    tracer = _Tracer(theorem)
    leaves: list[Leaf] = []
    pending: list[tuple[list[bool], list[tuple[str, str]] | None, list[_Reasons]]] = [
        ([], None, [])
    ]
    runs = 0
    while pending:
        if len(leaves) >= MAX_PATHS:
            raise ProofError(
                "paths",
                f"the proof has more than {MAX_PATHS} cases; split the claim into lemmas",
                None,
            )
        schedule, expected, reasons = pending.pop()
        while True:
            runs += 1
            if runs > MAX_RUNS:
                raise ProofError(
                    "paths",
                    f"the proof takes more than {MAX_RUNS} runs to trace, one per case and one "
                    "more per assert; split the claim into lemmas",
                    None,
                )
            path = tracer.run(schedule, reasons)
            if path.complete:
                break
            assert path.learned is not None
            reasons = [*reasons, path.learned]
        if expected is not None and path.events[: len(expected)] != expected:
            raise ProofError(
                "paths",
                "the body does not run the same way on every path: it cites, asks or asserts "
                "something else before a split than it did before, and a proof has to give the "
                "same steps each time",
                path.leaf.line if path.leaf else None,
            )
        assert path.leaf is not None
        leaves.append(path.leaf)
        for index in reversed(range(len(schedule), len(path.branches))):
            prefix = path.branches[:index] + [False]
            known = path.reasons[: path.branch_asserts[index]]
            pending.append((prefix, path.events[: path.branch_events[index]], list(known)))
    claim, leaves = tracer.define_claim(leaves)
    return Proof(
        theorem=theorem,
        claim=claim,
        root=_tree(leaves),
        leaves=tuple(leaves),
        lines=lines,
        path=theorem.path,
        goal=tracer.flat_goal() if claim is not None else None,
    )
