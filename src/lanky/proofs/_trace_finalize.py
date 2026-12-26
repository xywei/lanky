"""Case-tree construction, earlier-point ordering, and trace finalization helpers."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from lanky.proofs._trace_ir import (
    ClaimDef,
    Leaf,
    LinkStep,
    Node,
    ProofError,
    Question,
    TracedChain,
    _Loop,
    _Reasons,
)
from lanky.proofs.cases import decide, offset_of
from lanky.surface import By, reason_text
from lanky.terms import Forall, Var, conjuncts, render


def flattened(goal: Any, depth: int) -> Any:
    """Flatten the first ``depth`` nested ``Forall`` levels of ``goal`` into one."""
    from lanky.surface import levels
    from lanky.terms import LogicalAnd

    if depth <= 1:
        return goal
    found = levels(goal)[:depth]
    body = goal
    for _ in found:
        body = body.body
    binders = tuple(binder for level, _ in found for binder in level)
    guards = [part for _, guard in found for part in conjuncts(guard)]
    guard: Any = guards[0] if len(guards) == 1 else (LogicalAnd(tuple(guards)) if guards else None)
    return Forall(binders, body, guard)


def _point_text(names: list[str]) -> str:
    return ", ".join(names) if names else "n"


def _earlier_text(names: list[str]) -> str:
    first, *rest = names or ["n"]
    return ", ".join([f"{first} - 1", *rest])


def _case_end(
    fn: Any, questions: Sequence[Question], loop_line: int | None
) -> tuple[str, int | None]:
    try:
        lines, start = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return "end", None
    offset = start - 1
    function = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)), None
    )
    if function is None:
        return "end", None
    statements: list[ast.stmt] = list(function.body)
    if loop_line is not None:
        loop = next(
            (
                n
                for n in ast.walk(function)
                if isinstance(n, ast.For) and n.lineno + offset == loop_line
            ),
            None,
        )
        if loop is None:
            return "end", None
        statements = list(loop.body)
    asked = [(q.line, q.answer) for q in questions]

    def answer_of(node: ast.If) -> bool | None:
        first, last = node.test.lineno + offset, (node.test.end_lineno or node.test.lineno) + offset
        return next((ans for ln, ans in asked if first <= ln <= last), None)

    def walk(block: list[ast.stmt]) -> tuple[str, int | None] | None:
        last: int | None = None
        for stmt in block:
            last = (stmt.end_lineno or stmt.lineno) + offset
            if isinstance(stmt, ast.Continue):
                return "continue", stmt.lineno + offset
            if isinstance(stmt, ast.Break):
                return "break", stmt.lineno + offset
            if isinstance(stmt, ast.Return) and stmt.value is None:
                return "return", stmt.lineno + offset
            if isinstance(stmt, ast.If):
                ans = answer_of(stmt)
                if ans is None:
                    continue
                inner = walk(stmt.body if ans else stmt.orelse)
                if inner is not None and inner[0] != "end":
                    return inner
        return ("end", last) if last is not None else None

    return walk(statements) or ("end", None)


def _parts(holds: list[tuple[Any, int]], reasons: _Reasons, line: int) -> tuple[Any, ...]:
    from lanky.chains import combined_relation
    from lanky.terms import Comparison

    parts: list[Any] = []
    start: Any = None
    links: list[LinkStep] = []
    previous: Any = None

    def flush() -> None:
        nonlocal start, links
        if links:
            parts.append(TracedChain(start, tuple(links), None, line))
        start, links = None, []

    for prop, at in holds:
        if isinstance(prop, Comparison) and prop.operator in ("==", "<=", "<", ">=", ">"):
            follows = bool(
                links
                and previous is not None
                and (prop.left is previous or render(prop.left) == render(previous))
            )
            if follows:
                try:
                    combined_relation([*(link.relation for link in links), prop.operator])
                except ValueError:
                    follows = False
            if not follows:
                flush()
                start = prop.left
            links.append(LinkStep(prop.operator, prop.right, reasons.facts, reasons.hole, at))
            previous = prop.right
            continue
        flush()
        previous = None
        parts.append(prop)
    flush()
    return tuple(parts)


def _earlier(
    names: Sequence[str],
    values: Sequence[Any],
    directions: Sequence[int],
    facts: Sequence[Any] = (),
    types: Mapping[str, Any] | None = None,
) -> str | None:
    from lanky.terms import Comparison

    for name, value, direction in zip(names, values, directions, strict=False):
        if value is None:
            return None
        change = offset_of(value, name)
        if change is None:
            if types is None:
                return None
            before, after = ("<", ">") if direction > 0 else (">", "<")
            if decide(Comparison(value, before, Var(name)), facts, types) is True:
                return None
            if decide(Comparison(value, "==", Var(name)), facts, types) is True:
                continue
            return "later" if decide(Comparison(value, after, Var(name)), facts, types) else None
        if change * direction < 0:
            return None
        if change * direction > 0:
            return "later"
    return "same"


def earlier_point(claim: ClaimDef, values: Sequence[Any]) -> bool:
    """Whether ``claim`` at ``values`` precedes the current loop point."""
    directions = claim.directions or (1,) * len(claim.params)
    return _earlier(claim.params, values, directions) is None and any(
        value is not None and offset_of(value, name) not in (None, 0)
        for name, value in zip(claim.params, values, strict=False)
    )


def _earlier_example(loops: Sequence[_Loop]) -> str:
    out = ""
    for index, loop in enumerate(loops):
        names = list(loop.names)
        if index == len(loops) - 1:
            names[0] = f"{names[0]} + 1" if loop.reverse else f"{names[0]} - 1"
        out += f"[{', '.join(names)}]"
    return out


def _by_text(value: Any) -> str:
    if isinstance(value, By):
        return repr(value)
    items = value if isinstance(value, tuple | list) else (value,)
    return f"by({', '.join(reason_text(item) for item in items)})"


def _described(value: Any) -> str:
    if hasattr(value, "mapper_method"):
        return render(value)
    if isinstance(value, str):
        return f"the text {value!r}"
    return f"a {type(value).__name__}"




def _tree(leaves: list[Leaf]) -> Node:
    root = Node()
    filled: set[int] = set()
    rendered: dict[int, str] = {}

    def text(prop: Any) -> str:
        key = id(prop)
        if key not in rendered:
            rendered[key] = render(prop)
        return rendered[key]

    for leaf in leaves:
        node = root
        fresh = id(node) not in filled
        for item in leaf.order:
            if isinstance(item, Question) and not item.forced:
                filled.add(id(node))
                if node.question is None:
                    node.question = item
                elif node.question.prop is not item.prop and text(node.question.prop) != text(
                    item.prop
                ):
                    raise ProofError(
                        "paths",
                        "the body asks other questions on paths that agree so far; a proof "
                        "has to run the same way on every path up to each split",
                        item.line,
                    )
                if item.answer:
                    node.then = node.then or Node()
                    node = node.then
                else:
                    node.otherwise = node.otherwise or Node()
                    node = node.otherwise
                fresh = id(node) not in filled
            elif fresh:
                node.items.append(item)
        filled.add(id(node))
        node.leaf = leaf
    return root


