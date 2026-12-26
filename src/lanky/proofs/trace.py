"""Symbolic per-path tracing of written proof bodies into a case tree (:class:`Proof`)."""

from __future__ import annotations

import ast
import os
import sys
import types as pytypes
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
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
from lanky.proofs.cases import decide, negated, shape_of
from lanky.surface import By, FormError
from lanky.terms import (
    SymbolicBoolError,
    Var,
    asking_proof_questions,
    conjuncts,
    render,
    structurally_equal,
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

class _Tracer:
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

    # {{{ conclusion domain & loops

    def _current(self) -> tuple[list[str], list[int]]:
        assert self.path is not None
        names: list[str] = []
        directions: list[int] = []
        for loop in self.path.open_loops:
            names.extend(loop.names)
            directions.extend([-1 if loop.reverse else 1] * len(loop.names))
        return names, directions

    def _current_point(self) -> str:
        names, _ = self._current()
        return names[0] if len(names) == 1 else f"({', '.join(names)})"

    def loop(self, conclusion: Any, reverse: bool, frame: Any) -> _Dom:
        path = self.path
        assert path is not None
        line, name, level = self._line(frame), self.name, len(conclusion.point)
        if conclusion.inputs is not None:
            raise ProofError(
                "claim",
                f"inside {name}'s own proof its conclusion is for this proof's inputs, and "
                f"{conclusion.text()} gives it others; a claim does not call itself",
                line,
                fix=f"for ... in {name}.conclusion.domain:",
            )
        opened = path.open_loops
        if level > len(opened):
            outer = conclusion._spelled(len(opened))
            raise ProofError(
                "claim",
                f"{conclusion.text()}.domain is the domain at a point of {outer}.domain, and "
                "no loop is at that point here; loop over the outer domain first",
                line,
                fix=f"for ... in {outer}.domain:",
            )
        if level < len(opened):
            raise ProofError(
                "claim",
                f"the body loops over {conclusion.text()}.domain inside a loop over it; a "
                "proof is one loop over the conclusion's points, each closed with "
                "yield by(...)",
                line,
            )
        for index, values in enumerate(conclusion.point):
            expected = opened[index].names
            if len(values) != len(expected) or not all(
                isinstance(v, Var) and v.name == want
                for v, want in zip(values, expected, strict=False)
            ):
                spelled = f"{name}.conclusion" + "".join(
                    f"[{', '.join(loop.names)}]" for loop in opened[: index + 1]
                )
                raise ProofError(
                    "claim",
                    f"{conclusion.text()}.domain is the domain at another point than the one "
                    f"the loop is at, ({', '.join(expected)}); the inner loop walks the "
                    "conclusion at the point the outer one is at",
                    line,
                    fix=f"for ... in {spelled}.domain:",
                )
        if reverse:
            unbounded = self._unbounded_var(level)
            if unbounded is not None:
                var, domain = unbounded
                raise ProofError(
                    "claim",
                    f"reversed({conclusion.text()}.domain) walks the domain from the top down, "
                    f"and {var.name} in {domain} has no top; reversed fits a bounded domain, "
                    f"as {var.name} in Fin[p] or {var.name} <= p in the conclusion's for",
                    line,
                    fix=f"for ... in {conclusion.text()}.domain:",
                )
        return _Dom(self, level, reverse, line)

    def _unbounded_var(self, level: int) -> tuple[Var, Any] | None:
        from lanky.proofs.compile import _upper_bound

        binders, guard = self.levels[level]
        conditions = [*self._base_facts, *conjuncts(guard)]
        for var, domain in binders:
            if _upper_bound(var.name, domain, conditions) is None:
                return var, domain
        return None

    def enter(self, dom: _Dom) -> Any:
        path = self.path
        assert path is not None
        level = dom.level
        if level == 0 and path.loops:
            raise ProofError(
                "claim",
                f"the body loops over {self.name}.conclusion.domain twice; a proof is one loop "
                "over the conclusion's points, each closed with yield by(...)",
                dom.line,
            )
        self._close(path)
        if path.open_loops:
            outer = path.open_loops[-1]
            if outer.inner:
                raise ProofError(
                    "claim",
                    "the body loops over the domain at this point twice; a proof is one loop "
                    "over each domain's points, each closed with yield by(...)",
                    dom.line,
                )
            if path.closed is not None:
                raise ProofError(
                    "yield",
                    f"the point was closed at line {path.closed} by its yield; a loop after it "
                    "closes nothing it needs",
                    dom.line,
                )
            outer.inner = True
        else:
            path.loops += 1
        if self.reversed.setdefault(level, dom.reverse) != dom.reverse:
            raise ProofError(
                "paths",
                "the loop over this domain runs reversed on one path and not on another; a "
                "proof walks each domain one way",
                dom.line,
            )
        binders, guard = self.levels[level]
        names = tuple(var.name for var, _ in binders)
        path.open_loops.append(_Loop(level, names, dom.reverse, dom.line))
        self.deepest = max(self.deepest, len(path.open_loops))
        path.state = "at"
        if self.loop_line is None:
            self.loop_line = dom.line
        path.facts.extend(conjuncts(guard))
        path.events.append(("point", str(level)))
        variables = [var for var, _ in binders]
        return variables[0] if len(variables) == 1 else tuple(variables)

    def leave(self, dom: _Dom) -> None:
        path = self.path
        assert path is not None
        self._close(path)
        current = path.open_loops[-1] if path.open_loops else None
        if current is None or current.level != dom.level:  # pragma: no cover - Python's own loops
            return
        if not current.inner and path.closed is None:
            raise self._unclosed(path, dom.line)
        path.open_loops.pop()
        if path.open_loops:
            path.closed = path.closed or dom.line
        else:
            path.state = "after"

    def _unclosed(self, path: _Path, line: int | None, word: str = "yield") -> ProofError:
        from lanky.proofs.report import case_text

        loop_line = path.open_loops[-1].line if path.open_loops else None
        kind, end = _case_end(self.fn, path.questions, loop_line)
        case = case_text(
            [(q.condition, q.line) for q in path.questions if not q.forced], self.theorem.path
        )
        if case:
            case = case[0].lower() + case[1:] + ", "
        if kind in ("continue", "break"):
            said = f"{case}{kind} at line {end} ends the case with no closing line"
        elif kind == "return":
            said = f"{case}a bare return at line {end} ends the case with no closing line"
        elif end is not None:
            said = f"{case}the case ends at line {end} with no closing line"
        else:
            said = f"{case}the case ends with no closing line"
        return ProofError(
            "close",
            f"{said}: close it with {word} by() if it follows directly, or give its reasons, "
            f"{word} by(f, g)",
            end if end is not None else line,
            fix=f"{word} by()",
        )

    def conclusion_fact(self, conclusion: Any, line: int | None) -> Citation:
        theorem = conclusion.claim
        if theorem is not self.theorem:
            return self._other_conclusion(conclusion, line)
        path = self.path
        assert path is not None
        name = self.name
        if conclusion.inputs is not None:
            raise ProofError(
                "self-reference",
                f"{conclusion.text()} gives {name} inputs in its own proof, and a claim does "
                "not call itself; inside its proof the conclusion is for this proof's inputs",
                line,
                fix=f"{name}.conclusion[...]",
            )
        if not conclusion.point:
            earlier = f"{name}.conclusion[{_earlier_text(self._next_names())}]"
            raise ProofError(
                "claim",
                f"{name}.conclusion alone is the whole conclusion, the one being proved; cite "
                f"it at an earlier point, as {earlier}",
                line,
                fix=earlier,
            )
        values, written = conclusion.values, conclusion.text()
        if not path.open_loops:
            raise ProofError(
                "claim",
                f"{written} is the conclusion at an earlier point of the loop over "
                f"{name}.conclusion.domain, and it is cited outside that loop; cite it inside "
                f"for {_point_text(self._next_names())} in {name}.conclusion.domain:",
                line,
            )
        names, directions = self._current()
        verdict = _earlier(names, values, directions, path.facts, self._types)
        if verdict == "later":
            message = f"{written} is not filled in yet when the loop is at {self._current_point()}"
            fix = (
                f"cite the conclusion at a point the loop has filled in, as "
                f"{name}.conclusion{_earlier_example(path.open_loops)}"
            )
            loop = path.open_loops[0]
            if len(path.open_loops) == 1 and not loop.reverse and self._unbounded_var(0) is None:
                message += (
                    "; an argument from the point above runs the loop over the bounded "
                    "domain from the top down"
                )
                fix = f"for {', '.join(loop.names)} in reversed({name}.conclusion.domain):"
            raise ProofError("later", message, line, fix=fix)
        if verdict == "same":
            what = (
                f"the point the loop is at, {self._current_point()}, which this step is "
                "filling in"
                if len(values) == len(names)
                else f"a part of the conclusion that holds the point the loop is at, "
                f"{self._current_point()}, which this step is filling in"
            )
            raise ProofError(
                "later",
                f"{written} is {what}",
                line,
                fix=f"cite the conclusion at a point the loop has filled in, as "
                f"{name}.conclusion{_earlier_example(path.open_loops)}",
            )
        if self.claim_line is None:
            self.claim_line = line
        citation = Citation(
            self.claim_ref, tuple(family_value(v) for v in values), line, bracket=True
        )
        path.events.append(("cite", written))
        return citation

    def _next_names(self) -> list[str]:
        return [var.name for var, _ in self.levels[0][0]] if self.levels else ["n"]

    def _other_conclusion(self, conclusion: Any, line: int | None) -> Citation:
        from lanky.surface import levels

        theorem, inputs = conclusion.claim, conclusion.inputs
        if inputs is None and not conclusion.point:
            return Citation(theorem, None, line)
        count = len(getattr(theorem, "variables", ()))
        total = sum(len(binders) for binders, _ in levels(theorem.goal))
        given = tuple(inputs) if inputs is not None else (None,) * count
        point = conclusion.values
        values = (*given, *point, *(None for _ in range(total - len(point))))
        citation = Citation(theorem, tuple(family_value(v) for v in values), line, bracket=True)
        if self.path is not None:
            self.path.events.append(("cite", conclusion.text()))
        return citation

    # }}}

    # {{{ a run

    @contextmanager
    def _tracing(self, path: _Path) -> Iterator[None]:
        self.path = path
        previous = sys.getprofile()

        def profile(frame: Any, event: str, arg: Any) -> None:
            if event == "return" and frame.f_code in self.codes:
                path.returns[frame.f_code] = frame.f_lineno
            if previous is not None:
                previous(frame, event, arg)

        sys.setprofile(profile)
        try:
            with running(self), asking_proof_questions(self):
                yield
        finally:
            sys.setprofile(previous)

    def run(self, schedule: list[bool], reasons: list[_Reasons]) -> _Path:
        path = _Path(list(schedule), list(reasons), facts=list(self._base_facts))
        fn = self.fn
        body = pytypes.FunctionType(
            fn.__code__, dict(self._run_globals), fn.__name__, fn.__defaults__, fn.__closure__
        )
        body.__kwdefaults__ = fn.__kwdefaults__
        with self._tracing(path):
            try:
                if self._is_gen:
                    self._drive(body, path)
                else:
                    result = self._call(lambda: body(*self._positional, **self._named), path)
                    self._returned(result, path)
                self._close(path)
                path.leaf = Leaf(
                    tuple(path.questions),
                    path.leaf_facts,
                    path.leaf_line,
                    tuple(path.order),
                    path.leaf_hole,
                    path.loops > 0,
                )
            except _Stopped:
                path.complete = False
        return path

    def _drive(self, body: Any, path: _Path) -> None:
        generator = self._call(lambda: body(*self._positional, **self._named), path)
        while True:
            try:
                value = self._call(lambda: generator.send(None), path)
            except StopIteration as stop:
                self._ended(stop.value, path)
                return
            frame = generator.gi_frame
            self._yielded(value, path, frame.f_lineno if frame is not None else None)

    def _ended(self, value: Any, path: _Path) -> None:
        line = path.returns.get(self.fn.__code__)
        self._close(path)
        if path.open_loops:
            if value is None and path.closed is None:
                raise self._unclosed(path, line)
            if value is None:
                kind, at = _case_end(self.fn, path.questions, path.open_loops[-1].line)
                word = "break" if kind == "break" else "a bare return"
                at = at if kind == "break" else line
                raise ProofError(
                    "close",
                    f"{word} at line {at} ends the loop over {self.name}.conclusion.domain at its "
                    "first point; drop it, and the loop goes on to its next point",
                    at,
                )
            raise ProofError(
                "loop-return",
                f"return by(...) ends the loop over {self.name}.conclusion.domain at its first "
                "point; in a proof that loops, each case closes with yield by(...)",
                line,
                fix=f"yield {_by_text(value)}",
            )
        if value is not None:
            raise ProofError(
                "mixed",
                "this proof closes its cases with yield and ends with return by(...): one "
                "proof does not mix the two; the cases of a loop close with yield by(...), and "
                "a proof with no loop closes with return by(...)",
                line,
                fix="yield by(...) in the loop, and no return",
            )
        if not path.closings:
            raise self._unclosed(path, line)

    def _call(self, thunk: Any, path: _Path) -> Any:
        from lanky.surface import OutsideAProof

        try:
            return thunk()
        except (ProofError, _Stopped, StopIteration):
            raise
        except AssertionError as exc:
            self._assertion(exc, path)
            raise AssertionError("unreachable") from None  # pragma: no cover
        except FormError as exc:
            raise ProofError(exc.kind, exc.message, self._raised_at(exc), exc.fix) from None
        except OutsideAProof as exc:
            raise ProofError("claim", str(exc), self._raised_at(exc)) from None
        except SymbolicBoolError as exc:
            raise ProofError("question", str(exc), self._raised_at(exc)) from None
        except RecursionError:
            raise ProofError(
                "raised",
                "the proof calls itself without end; an earlier case of the claim is its "
                f"conclusion at an earlier point, {self.name}.conclusion[...]",
                None,
            ) from None
        except NameError as exc:
            if getattr(exc, "name", None) == "by":
                raise ProofError(
                    "raised",
                    "by is one of the words of a proof, and the file does not import it",
                    self._raised_at(exc),
                    fix="from lanky import by",
                ) from None
            raise ProofError(
                "raised", f"the proof raised NameError: {exc}", self._raised_at(exc)
            ) from None
        except Exception as exc:  # noqa: BLE001 - user body exception reported at its line
            raise ProofError(
                "raised", f"the proof raised {type(exc).__name__}: {exc}", self._raised_at(exc)
            ) from None

    def _assertion(self, exc: AssertionError, path: _Path) -> None:
        failing = path.failing
        if failing is None:
            line = self._raised_at(exc)
            raise ProofError(
                "false",
                "this step is false as Python evaluates it, with nothing drawn: "
                f"{_source_line(self.theorem.path, line)}",
                line,
            ) from None
        message = exc.args[0] if exc.args else None
        if message is None:
            given = By((), False)
        elif isinstance(message, By):
            given = message
        else:
            raise ProofError(
                "assert",
                "an assert in a proof gives its reason as by(...), or none for a step by "
                f"algebra alone; this one gives {_described(message)}",
                failing.line,
                fix="assert ..., by(f, g)",
            ) from None
        facts = tuple(self._fact(item, failing.line) for item in given.facts)
        path.learned = _Reasons(facts, given.hole)
        raise _Stopped

    def _raised_at(self, exc: BaseException) -> int | None:
        line, trace = None, exc.__traceback__
        while trace is not None:
            if trace.tb_frame.f_code in self.codes:
                line = trace.tb_lineno
            trace = trace.tb_next
        return line

    def _returned(self, result: Any, path: _Path) -> None:
        line = path.returns.get(self.fn.__code__)
        self._close(path)
        if path.open_loops:
            if result is None:
                raise self._unclosed(path, line)
            raise ProofError(
                "loop-return",
                f"return by(...) leaves the loop over {self.name}.conclusion.domain at its first "
                "point; close each case of the loop with yield by(...)",
                line,
                fix=f"yield {_by_text(result)}",
            )
        if result is None and self._ends_with_the_goal(path):
            path.leaf_line = path.order[-1].line
            path.closings += 1
            return
        if result is None:
            raise self._unclosed(path, line, "return")
        if isinstance(result, By):
            facts = tuple(self._fact(item, line) for item in result.facts)
            path.leaf_facts = facts if facts or result.hole else None
            path.leaf_hole = result.hole
            path.leaf_line = line
            path.closings += 1
            return
        raise self._refused_reason(result, line, "return")

    def _ends_with_the_goal(self, path: _Path) -> bool:
        """Whether the last line asserts what the claim says, which closes the proof."""
        return bool(
            path.events
            and path.events[-1][0] == "assert"
            and path.facts
            and structurally_equal(path.facts[-1], self.goal)
        )

    def _yielded(self, value: Any, path: _Path, line: int | None) -> None:
        self._close(path)
        if not path.open_loops:
            where = (
                f"after the loop over {self.name}.conclusion.domain"
                if path.state == "after"
                else f"outside a loop over {self.name}.conclusion.domain"
            )
            names = _point_text(self._next_names()) if self.levels else "n"
            raise ProofError(
                "yield",
                f"yield by(...) closes the point the loop over {self.name}.conclusion.domain is "
                f"at, and this one is {where}; a claim proved without a loop ends with "
                "return by(...)",
                line,
                fix=f"for {names} in {self.name}.conclusion.domain:"
                if not path.loops and self.levels
                else "return by(...)",
            )
        current = path.open_loops[-1]
        if current.inner:
            raise ProofError(
                "yield",
                f"the point ({', '.join(current.names)}) was closed by the loop over the "
                "conclusion's domain there; a point is closed once",
                line,
            )
        if path.closed is not None:
            raise ProofError(
                "yield",
                f"the point was closed already at line {path.closed}; a point is closed once, "
                "by one yield: split the cases with if and else",
                line,
            )
        depth = len(path.open_loops)
        if self.point_depth is None:
            self.point_depth, self.point_line = depth, line
        elif self.point_depth != depth:
            raise ProofError(
                "yield",
                f"this yield closes the conclusion {depth} for-levels deep, and the one at line "
                f"{self.point_line} {self.point_depth} deep; every case closes the conclusion at "
                "points of one loop",
                line,
            )
        path.closed = line
        path.closings += 1
        path.events.append(("yield", str(line)))
        path.leaf_line = line
        if value is None:
            raise ProofError(
                "close",
                "a bare yield closes the case with nothing said; close it with yield by() if "
                "it follows directly, or give its reasons, yield by(f, g)",
                line,
                fix="yield by()",
            )
        if isinstance(value, By):
            facts = tuple(self._fact(item, line) for item in value.facts)
            path.leaf_facts = facts if facts or value.hole else None
            path.leaf_hole = value.hole
            return
        raise self._refused_reason(value, line, "yield")

    def _refused_reason(self, value: Any, line: int | None, word: str) -> ProofError:
        return ProofError(
            word,
            f"a proof's {word} gives by(...), the reasons for its case; this {word} gives "
            f"{_described(value)}",
            line,
            fix=f"{word} by(...)",
        )

    def _fact(self, item: Any, line: int | None) -> Citation:
        from lanky.conditions import Conditions
        from lanky.surface import Conclusion
        from lanky.theory import Claim

        if isinstance(item, Citation):
            return item
        if isinstance(item, Given):
            return Citation(item, None, line)
        if isinstance(item, Conclusion):
            return self.conclusion_fact(item, line)
        if isinstance(item, Claim):
            if item is self.theorem:
                earlier = f"{self.name}.conclusion[{_earlier_text(self._next_names())}]"
                raise ProofError(
                    "claim",
                    f"{self.name} alone is the whole claim, the one being proved; cite its "
                    f"conclusion at an earlier point, as {earlier}",
                    line,
                    fix=earlier,
                )
            return Citation(item, None, line)
        if isinstance(item, Conditions):
            if item.claim is self.theorem:
                names = ", ".join(name for name, _ in item.assumed_hypotheses) or "none"
                raise ProofError(
                    "cite",
                    f"{self.name}.conditions are all of {self.name}'s conditions; a step cites "
                    f"the ones it uses, by name: {names}",
                    line,
                )
            raise ProofError(
                "cite",
                f"{item.__name__} are the conditions of another claim, which that claim's "
                "proof assumes; cite the claim itself",
                line,
            )
        raise ProofError(
            "return",
            f"by(...) takes facts: a condition, a claim or a conclusion at a point; it is "
            f"given {_described(item)}",
            line,
        )

    # }}}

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
