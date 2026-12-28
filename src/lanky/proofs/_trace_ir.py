"""Trace IR dataclasses and internal symbolic-execution state for written proofs."""

from __future__ import annotations

import ast
import inspect
import os
import sys
import types as pytypes
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from lanky.citations import Citation
from lanky.proofs.cases import negated
from lanky.surface import FormError
from lanky.terms import (
    SymbolicBoolError,
    Term,
    Var,
    conjuncts,
    lift,
    render,
)

if TYPE_CHECKING:
    from lanky.proofs.trace import _Tracer

MAX_PATHS = 64
MAX_QUESTIONS = 256
MAX_RUNS = 1024

# {{{ what a trace records


class ProofError(Exception):
    """Written-proof refusal raised before Lean is invoked."""

    def __init__(
        self, kind: str, message: str, line: int | None = None, fix: str | None = None
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.line = line
        self.fix = fix


class Given:
    """A claim hypothesis as cited inside a written proof body."""

    def __init__(self, name: str, prop: Any, tracer: _Tracer | None) -> None:
        self.name = name
        self.prop = prop
        self._tracer = tracer

    @property
    def parts(self) -> tuple[Any, ...]:
        """Conjuncts of a compound condition, or ``(self.prop,)``."""
        return conjuncts(self.prop) or (self.prop,)

    def written(self, values: tuple[Any, ...], bracket: bool = True) -> str:
        """Format the condition applied at ``values`` in bracket notation."""
        del bracket
        return f"{self.name}[{', '.join(shown(v) for v in values)}]"

    def __getitem__(self, point: Any) -> Citation:
        assert self._tracer is not None
        values = point if isinstance(point, tuple) else (point,)
        return self._tracer.cite(self, values, {}, sys._getframe(1))

    def __call__(self, *values: Any, **named: Any) -> Citation:
        given = [shown(v) for v in values] + [f"{k}={shown(v)}" for k, v in named.items()]
        fix = (
            f"{self.name}[...], its values in the order of its for, outermost first"
            if named
            else f"{self.name}[{', '.join(given)}]"
        )
        raise FormError(
            f"brackets give a point of a condition's domain, not {self.name}({', '.join(given)})",
            fix,
        )

    def __bool__(self) -> bool:
        raise SymbolicBoolError(
            f"{self.name} is a fact, and a fact has no truth value to ask for; cite it "
            f"as the reason for a step, as by({self.name})"
        )

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True, eq=False)
class ClaimDef:
    """The conclusion domain looped over and recursively cited by a written proof."""

    name: str
    params: tuple[str, ...]
    domains: tuple[Any, ...]
    generalized: tuple[str, ...]
    line: int
    levels: tuple[int, ...] = ()
    directions: tuple[int, ...] = ()

    def written(self, values: tuple[Any, ...], bracket: bool = True) -> str:
        """Format a citation of the conclusion at ``values``."""
        del bracket
        sizes = self.levels or (len(self.params),)
        out, start = self.name, 0
        for size in sizes:
            part = values[start : start + size]
            start += size
            if all(v is None for v in part):
                break
            out += f"[{', '.join(shown(v) for v in part)}]"
        return out


def shown(value: Any) -> str:
    """Format a citation value in lanky's surface notation."""
    from lanky.matching import FamilyValue

    if isinstance(value, FamilyValue):
        return value.shown()
    if value is None:
        return "_"
    return render(value) if isinstance(value, Term) else repr(value)


def family_value(value: Any) -> Any:
    """Convert a Python function in a citation into a :class:`~lanky.matching.FamilyValue`."""
    from lanky.matching import FamilyValue

    if not isinstance(value, pytypes.FunctionType):
        return value
    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):
        return value
    params = list(signature.parameters.values())
    if not params or any(
        p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params
    ):
        return value
    variables = tuple(Var(p.name) for p in params)
    return FamilyValue(variables, lift(value(*variables)))


@dataclass(frozen=True, eq=False)
class Question:
    """A case split: proposition, source line, path answer, and whether decided by path facts."""

    prop: Any
    line: int
    answer: bool
    forced: bool = False

    @property
    def condition(self) -> Any:
        return self.prop if self.answer else negated(self.prop)


@dataclass(frozen=True, eq=False)
class LinkStep:
    """One comparison link inside an asserted chain."""

    relation: str
    term: Any
    facts: tuple[Citation, ...]
    hole: bool
    line: int | None


@dataclass(frozen=True, eq=False)
class TracedChain:
    """A chained comparison asserted in a proof body."""

    start: Any
    links: tuple[LinkStep, ...]
    name: str | None
    line: int | None

    @property
    def end(self) -> Any:
        return self.links[-1].term

    @property
    def relation(self) -> str:
        from lanky.chains import combined_relation

        return combined_relation(link.relation for link in self.links)

    @property
    def claim(self) -> Any:
        from lanky.terms import Comparison

        return Comparison(self.start, self.relation, self.end)

    def steps(self) -> Iterator[tuple[Any, LinkStep]]:
        left = self.start
        for link in self.links:
            yield left, link
            left = link.term

    @property
    def holes(self) -> tuple[int | None, ...]:
        return tuple(link.line for link in self.links if link.hole)


@dataclass(frozen=True, eq=False)
class Asserted:
    """One ``assert`` step recorded during tracing."""

    line: int
    parts: tuple[Any, ...]
    facts: tuple[Citation, ...]
    hole: bool
    depth: int

    @property
    def name(self) -> str:
        return f"the step at line {self.line}"

    @property
    def chains(self) -> tuple[TracedChain, ...]:
        return tuple(part for part in self.parts if isinstance(part, TracedChain))

    @property
    def props(self) -> tuple[Any, ...]:
        return tuple(part.claim if isinstance(part, TracedChain) else part for part in self.parts)


@dataclass(frozen=True, eq=False)
class Leaf:
    """One completed symbolic execution path through a written proof."""

    questions: tuple[Question, ...]
    facts: tuple[Citation, ...] | None
    line: int | None
    order: tuple[Any, ...] = ()
    hole: bool = False
    point: bool = False

    @property
    def conditions(self) -> list[tuple[Any, int]]:
        return [(q.condition, q.line) for q in self.questions]

    @property
    def steps(self) -> tuple[Asserted, ...]:
        return tuple(item for item in self.order if isinstance(item, Asserted))

    @property
    def citations(self) -> list[Citation]:
        out: list[Citation] = []
        for step in self.steps:
            out.extend(step.facts)
        out.extend(self.facts or ())
        return out

    @property
    def holes(self) -> tuple[int | None, ...]:
        lines = [step.line for step in self.steps if step.hole]
        if self.hole:
            lines.append(self.line)
        return tuple(lines)


@dataclass(eq=False)
class Node:
    """Case-tree node holding pre-split items and either a branch split or a leaf."""

    question: Question | None = None
    then: Node | None = None
    otherwise: Node | None = None
    leaf: Leaf | None = None
    items: list[Any] = field(default_factory=list)


@dataclass(eq=False)
class Proof:
    """Traced written proof ready for compilation and reporting."""

    theorem: Any
    claim: ClaimDef | None
    root: Node
    leaves: tuple[Leaf, ...]
    lines: tuple[int, int]
    path: str
    goal: Any = None

    @property
    def conclusion(self) -> Any:
        return self.goal if self.goal is not None else self.theorem.goal

    @property
    def calls(self) -> list[Citation]:
        out: list[Citation] = []
        seen: set[int] = set()
        for leaf in self.leaves:
            for citation in leaf.citations:
                if citation.is_claim and id(citation) not in seen:
                    seen.add(id(citation))
                    out.append(citation)
        return out

    @property
    def cited(self) -> list[Any]:
        out: list[Any] = []
        seen: set[int] = set()
        for leaf in self.leaves:
            for citation in leaf.citations:
                source = citation.source
                if not isinstance(source, Given | ClaimDef) and id(source) not in seen:
                    seen.add(id(source))
                    out.append(source)
        return out

    @property
    def holes(self) -> list[int]:
        return list(
            dict.fromkeys(line for leaf in self.leaves for line in leaf.holes if line is not None)
        )

    @property
    def where(self) -> str:
        first, last = self.lines
        span = f"{first}-{last}" if last != first else f"{first}"
        return f"{os.path.basename(self.path)}:{span}"


# }}}


# {{{ the trace


@dataclass(frozen=True, eq=False)
class _Reasons:
    facts: tuple[Citation, ...]
    hole: bool


class _Stopped(Exception):  # noqa: N818 - internal signal stopping a run after learning by(...)
    pass


@dataclass(eq=False)
class _Open:
    index: int
    code: Any
    node: ast.Assert | None
    line: int
    offset: int
    depth: int
    holds: list[tuple[Any, int]] = field(default_factory=list)


@dataclass(eq=False)
class _Loop:
    level: int
    names: tuple[str, ...]
    reverse: bool
    line: int | None
    inner: bool = False


@dataclass(eq=False)
class _Path:
    schedule: list[bool]
    reasons: list[_Reasons]
    facts: list[Any] = field(default_factory=list)
    memo: dict[str, bool] = field(default_factory=dict)
    questions: list[Question] = field(default_factory=list)
    branches: list[bool] = field(default_factory=list)
    branch_events: list[int] = field(default_factory=list)
    branch_asserts: list[int] = field(default_factory=list)
    events: list[tuple[str, str]] = field(default_factory=list)
    returns: dict[Any, int] = field(default_factory=dict)
    order: list[Any] = field(default_factory=list)
    asked: int = 0
    asserts: int = 0
    open: _Open | None = None
    learned: _Reasons | None = None
    failing: _Open | None = None
    complete: bool = True
    state: str = "before"
    loops: int = 0
    closed: int | None = None
    open_loops: list[_Loop] = field(default_factory=list)
    closings: int = 0
    leaf_facts: tuple[Citation, ...] | None = None
    leaf_line: int | None = None
    leaf_hole: bool = False
    leaf: Leaf | None = None


def _takes(name: str, names: list[str], given: int) -> str:
    plural = "" if len(names) == 1 else "s"
    variables = f"its variable{plural} {', '.join(names)}" if names else "no variables"
    return f"{name} takes {len(names)} value{plural}, {variables}, and is given {given}"


class _ClaimRef:
    def __init__(self, name: str) -> None:
        self.__name__ = name
        self.name = name

    def written(self, values: tuple[Any, ...], bracket: bool = True) -> str:
        del bracket
        return f"{self.name}[{', '.join(shown(v) for v in values)}]"


@dataclass(frozen=True, eq=False)
class _Called(Citation):
    inputs: int = 0

    @property
    def conclusion(self) -> Any:
        from lanky.surface import Conclusion

        assert self.values is not None
        return Conclusion(self.source, (), inputs=tuple(self.values[: self.inputs]))


class _Dom:
    def __init__(self, tracer: _Tracer, level: int, reverse: bool, line: int | None) -> None:
        self.tracer = tracer
        self.level = level
        self.reverse = reverse
        self.line = line
        self.started = False

    def __iter__(self) -> _Dom:
        return self

    def __next__(self) -> Any:
        if not self.started:
            self.started = True
            return self.tracer.enter(self)
        self.tracer.leave(self)
        raise StopIteration

    def __repr__(self) -> str:
        return f"<the loop over {self.tracer.name}.conclusion.domain at level {self.level}>"


