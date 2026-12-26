"""Backend-independent compiler IR, AST helpers, measure computation, and scopes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

import pymbolic.primitives as prim

from lanky._term_ops import application_spine, fresh_name
from lanky._term_ops import unrefined as _unrefined
from lanky.citations import Citation
from lanky.induction import substitute
from lanky.matching import FamilyValue, _affine, same
from lanky.prelude import FinType, Sort
from lanky.proofs.cases import integer_sort, offset_of
from lanky.proofs.trace import (
    Asserted,
    ClaimDef,
    Leaf,
    ProofError,
    Question,
)
from lanky.terms import (
    Comparison,
    Elementary,
    Exists,
    Forall,
    Sum,
    conjuncts,
    init_args,
    render,
)

STEP_HEARTBEATS = 400000
_LEAN_RELATION = {"==": "=", "<=": "≤", "<": "<", ">=": "≥", ">": ">", "!=": "≠"}
_RINGS = {"Int": 1, "_root_.Int": 1, "ℝ": 2, "ℂ": 3}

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




@dataclass(frozen=True, eq=False)
class _Param:
    binder: bool
    lean: str
    kind: str
    var: str | None = None
    term: Any = None
    given: str | None = None
    cited: Any = None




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




def _ring_of_sort(sort: Any) -> str | None:
    base = _unrefined(sort)
    if isinstance(base, FinType):
        return "Int"
    if isinstance(base, Sort):
        return {"Nat": "Int", "Int": "Int", "Real": "ℝ", "Complex": "ℂ"}.get(base.name)
    return None


def _conjunct_pattern(prop: Any, names: Iterator[str], ident: Any = str) -> str:
    if isinstance(prop, prim.LogicalAnd):
        return "⟨" + ", ".join(_conjunct_pattern(c, names, ident) for c in prop.children) + "⟩"
    return ident(next(names))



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




def _is_zero(term: Any) -> bool:
    return isinstance(term, int) and not isinstance(term, bool) and term == 0
