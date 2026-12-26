"""Source, AST, bytecode, and execution-frame inspection for proof tracing."""

from __future__ import annotations

import ast
import dis
import functools
import inspect
import linecache
import os
import textwrap
import types as pytypes
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from lanky.proofs._trace_ir import ProofError
from lanky.terms import BUILTIN_OVERRIDES, code_reads

# {{{ whether there is a proof


@functools.lru_cache(maxsize=256)
def _written_lines_for(code: Any, stamp: tuple[int, int]) -> tuple[int, int] | None:
    del stamp
    try:
        lines, start = inspect.getsourcelines(code)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return None
    fn = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)), None
    )
    if fn is None:
        return None
    body = list(fn.body)
    if body and _is_placeholder(body[0], allow_pass=False, allow_ellipsis=False):
        body = body[1:]
    meaningful = [stmt for stmt in body if not _is_placeholder(stmt)]
    if not meaningful:
        return None
    return meaningful[0].lineno + start - 1, (fn.end_lineno or meaningful[-1].lineno) + start - 1


def written_lines(fn: Any) -> tuple[int, int] | None:
    """First and last source line of ``fn``'s proof body, or ``None`` if placeholder-only."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        return _written_lines_for(code, _stamp(code.co_filename))
    try:
        lines, start = inspect.getsourcelines(fn)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return None
    node = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)), None
    )
    if node is None:
        return None
    body = list(node.body)
    if body and _is_placeholder(body[0], allow_pass=False, allow_ellipsis=False):
        body = body[1:]
    meaningful = [stmt for stmt in body if not _is_placeholder(stmt)]
    if not meaningful:
        return None
    return meaningful[0].lineno + start - 1, (node.end_lineno or meaningful[-1].lineno) + start - 1


def _is_placeholder(
    statement: ast.stmt, *, allow_pass: bool = True, allow_ellipsis: bool = True
) -> bool:
    if allow_pass and isinstance(statement, ast.Pass):
        return True
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
        val = statement.value.value
        return isinstance(val, str) or (allow_ellipsis and val is Ellipsis)
    return False


# }}}



# {{{ the namespace and the values a body runs with


_ACTIVE: ContextVar[Any] = ContextVar("lanky_proof_trace", default=None)


def active() -> Any:
    """Current proof tracer or native runner, or ``None``."""
    return _ACTIVE.get()


@contextmanager
def running(runner: Any) -> Iterator[None]:
    """Bind ``runner`` as :func:`active` for the duration of the block."""
    token = _ACTIVE.set(runner)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def namespace(theorem: Any) -> dict[str, Any]:
    """Build the globals dict a theorem's proof body executes in."""
    fn = theorem.fn
    out = dict(getattr(fn, "__globals__", {}))
    snapshot = getattr(theorem, "snapshot", None)
    if snapshot is not None:
        copied = snapshot.namespace
        for code in snapshot.codes:
            for name in code_reads(code).names:
                if name in copied:
                    out[name] = copied[name]
    out.update(BUILTIN_OVERRIDES)
    return out


def body_arguments(
    fn: Any, values: Mapping[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]:
    """Split ``values`` into ``(positional, keyword, outer_globals)`` for ``fn``."""
    code = fn.__code__
    taken = set(code.co_varnames[: code.co_argcount + code.co_kwonlyargcount])
    named: dict[str, Any] = {}
    outer: dict[str, Any] = {}
    for name, value in values.items():
        (named if name in taken else outer)[name] = value
    positional: list[Any] = []
    for name in code.co_varnames[: code.co_posonlyargcount]:
        if name not in named:
            break
        positional.append(named.pop(name))
    return tuple(positional), named, outer


def is_generator(fn: Any) -> bool:
    """Whether ``fn`` is a generator function."""
    return bool(getattr(fn, "__code__", None) and fn.__code__.co_flags & inspect.CO_GENERATOR)


def _own_codes(code: Any) -> frozenset[Any]:
    found = {code}
    stack = [code]
    while stack:
        current = stack.pop()
        for constant in current.co_consts:
            if isinstance(constant, pytypes.CodeType) and constant not in found:
                found.add(constant)
                stack.append(constant)
    return frozenset(found)


# }}}


# {{{ reading the bytecode: an if, an assert


@functools.lru_cache(maxsize=1024)
def _code_instructions(code: Any) -> tuple[tuple[Any, ...], dict[int, int]]:
    listing = tuple(dis.get_instructions(code))
    return listing, {inst.offset: idx for idx, inst in enumerate(listing)}


def _loads_assertion_error(inst: Any) -> bool:
    """Whether ``inst`` starts the failing side of an ``assert``.

    Python 3.14 has no instruction of its own for this. It loads ``AssertionError`` as one of
    a few common constants.
    """
    return inst.opname == "LOAD_ASSERTION_ERROR" or (
        inst.opname == "LOAD_COMMON_CONSTANT" and inst.argrepr == "AssertionError"
    )


def _lands_on_the_assertion(
    listing: tuple[Any, ...], index_of: dict[int, int], index: int | None
) -> bool:
    for _ in range(8):
        if index is None or index >= len(listing):
            return False
        inst = listing[index]
        if _loads_assertion_error(inst):
            return True
        if inst.opname in ("NOP", "POP_TOP", "NOT_TAKEN", "EXTENDED_ARG", "CACHE"):
            index += 1
        elif inst.opname in ("JUMP_FORWARD", "JUMP", "JUMP_NO_INTERRUPT"):
            index = index_of.get(inst.argval)
        else:
            return False
    return False


@functools.lru_cache(maxsize=2048)
def _site_info(code: Any, lasti: int) -> tuple[bool | None, bool, Any]:
    """Return ``(assert_failing_answer, branches_on_if, positions)`` for ``(code, lasti)``."""
    listing, index_of = _code_instructions(code)
    pos = index_of.get(lasti)
    if pos is None:
        return None, False, None
    current = listing[pos]
    if current.opname.startswith("POP_JUMP_IF"):
        jump_idx, jump = pos, current
    elif current.opname == "TO_BOOL" or (
        current.opname == "COMPARE_OP" and str(current.argrepr).startswith("bool(")
    ):
        following = pos + 1
        if following >= len(listing) or not listing[following].opname.startswith("POP_JUMP_IF"):
            return None, False, current.positions
        jump_idx, jump = following, listing[following]
    else:
        return None, False, current.positions
    prev = listing[pos - 1] if pos else None
    branches = prev is None or prev.opname != "COPY"
    failing: bool | None = None
    if jump.opname in ("POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE"):
        taken = index_of.get(jump.argval)
        fall = jump_idx + 1
        on_true, on_false = (taken, fall) if jump.opname == "POP_JUMP_IF_TRUE" else (fall, taken)
        if _lands_on_the_assertion(listing, index_of, on_false):
            failing = False
        elif _lands_on_the_assertion(listing, index_of, on_true):
            failing = True
    return failing, branches, current.positions


@functools.lru_cache(maxsize=128)
def _module_tree(path: str, stamp: tuple[int, int]) -> ast.Module | None:
    del stamp
    lines = linecache.getlines(path)
    if not lines:
        return None
    try:
        return ast.parse("".join(lines), filename=path)
    except SyntaxError:
        return None


def _stamp(path: str) -> tuple[int, int]:
    try:
        status = os.stat(path)
    except OSError:
        return (0, 0)
    return (status.st_mtime_ns, status.st_size)


@functools.lru_cache(maxsize=128)
def _asserts_of(path: str, stamp: tuple[int, int]) -> tuple[ast.Assert, ...]:
    tree = _module_tree(path, stamp)
    if tree is None:
        return ()
    found: list[ast.Assert] = []
    stack: list[list[ast.stmt]] = [tree.body]
    while stack:
        for stmt in stack.pop():
            if isinstance(stmt, ast.Assert):
                found.append(stmt)
                continue
            for attr in ("body", "orelse", "finalbody"):
                child = getattr(stmt, attr, None)
                if child:
                    stack.append(child)
            for handler in getattr(stmt, "handlers", ()) or ():
                if handler.body:
                    stack.append(handler.body)
            for case in getattr(stmt, "cases", ()) or ():
                if case.body:
                    stack.append(case.body)
    return tuple(found)


def _asserts_in(code: Any) -> tuple[ast.Assert, ...]:
    return _asserts_of(code.co_filename, _stamp(code.co_filename))


def _find_assert_at(
    asserts: tuple[ast.Assert, ...], where: Any, line: int
) -> ast.Assert | None:
    best: ast.Assert | None = None
    has_pos = where is not None and where.lineno is not None
    if has_pos:
        start = (where.lineno, where.col_offset or 0)
        end = (where.end_lineno or where.lineno, where.end_col_offset or 0)
    for node in asserts:
        test = node.test
        first, last = test.lineno, test.end_lineno or test.lineno
        if has_pos:
            inside = (first, test.col_offset) <= start and end <= (last, test.end_col_offset or 0)
        else:
            inside = first <= line <= last
        if inside and (best is None or node.lineno >= best.lineno):
            best = node
    return best


def _assert_at_line(code: Any, line: int) -> ast.Assert | None:
    best: ast.Assert | None = None
    for node in _asserts_in(code):
        if node.lineno <= line <= (node.end_lineno or node.lineno) and (
            best is None or node.lineno >= best.lineno
        ):
            best = node
    return best


def _link_line(node: ast.Assert | None, index: int, fallback: int) -> int:
    if node is None:
        return fallback
    test = node.test
    if isinstance(test, ast.Compare) and index < len(test.comparators):
        return test.comparators[index].lineno
    if isinstance(test, ast.BoolOp) and index < len(test.values):
        return test.values[index].lineno
    return node.lineno


# }}}



def _source_line(path: str, line: int | None) -> str:
    if line is None:
        return "the step"
    return linecache.getline(path, line).strip() or f"line {line}"




def _refuse_rewritten_asserts(theorem: Any, lines: tuple[int, int]) -> None:
    globals_ = getattr(theorem.fn, "__globals__", {})
    if "@py_builtins" not in globals_ and "@pytest_ar" not in globals_:
        return
    first, last = lines
    asserts = [n for n in _asserts_in(theorem.fn.__code__) if first <= n.lineno <= last]
    if not asserts:
        return
    raise ProofError(
        "assert",
        "pytest rewrote the asserts of this file, and a proof's asserts are its steps; add "
        "PYTEST_DONT_REWRITE to the module's docstring, or keep the theorem in a file pytest "
        "does not collect as a test",
        asserts[0].lineno,
    )

