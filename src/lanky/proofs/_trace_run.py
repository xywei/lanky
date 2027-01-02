"""Conclusion-domain, loop, and native execution mixin for proof tracing."""

from __future__ import annotations

import sys
import types as pytypes
from collections.abc import Iterator
from contextlib import contextmanager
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
from lanky.surface import By, FormError
from lanky.terms import (
    SymbolicBoolError,
    Var,
    asking_proof_questions,
    conjuncts,
    structurally_equal,
)


class _TracerRunMixin:
    """Mixin implementing loop-domain tracing and native proof execution."""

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

