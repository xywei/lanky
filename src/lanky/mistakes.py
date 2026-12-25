"""One plain line for the mistakes a first file has: an unknown name, a missing import line."""

from __future__ import annotations

import ast
import difflib
import linecache
import os
import re
import traceback
from collections.abc import Mapping, Sequence
from typing import Any

import pymbolic.primitives as prim

from lanky.visitor import walk_terms

__all__ = [
    "annotation_read_too_early",
    "functions",
    "no_such_function",
    "not_in_lanky",
    "plain",
    "read_too_early",
    "unknown_names",
]

FUTURE = "from __future__ import annotations"


def functions() -> tuple[str, ...]:
    """The functions a claim can apply, by name."""
    from lanky.definitions import Constant, library

    ours = {name for name, value in library().items() if not isinstance(value, Constant)}
    return tuple(sorted(ours | {"exp", "log", "sqrt"}))


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def no_such_function(name: str) -> str:
    """What there is instead of a function lanky does not have."""
    return (
        f"Lanky has no {name}. It has {_listed(functions())}. "
        "A def can combine them."
    )


def not_in_lanky(exc: BaseException, where: str) -> str | None:
    """The line for a name that ``lanky`` does not have, imported or read off the module."""
    if isinstance(exc, ImportError):
        module, name = exc.name, getattr(exc, "name_from", None)
    elif isinstance(exc, AttributeError):
        module, name = getattr(exc.obj, "__name__", None), exc.name
        if type(exc.obj).__name__ not in ("module", "_CallableCheckModule"):
            return None
    else:
        return None
    if not name or module != "lanky":
        return None
    import lanky

    # tan is close to atan, and is not what was meant: a function is never guessed
    others = set(lanky.__all__) - set(functions())
    near = difflib.get_close_matches(name, sorted(others), n=1, cutoff=0.75)
    if near:
        return f"{where}: Lanky has no {name}. Did you mean {near[0]}?"
    return f"{where}: {no_such_function(name)}"


# {{{ a name in a claim that nothing defines


def unknown_names(term: Any) -> str:
    """What to do about the first name of a claim that nothing defines; empty for none."""
    from lanky.terms import Forall, conjuncts
    from lanky.testing import statement_free_names

    outer = isinstance(term, Forall)
    variables = [(var.name, sort) for var, sort in term.binders] if outer else []
    hypotheses = list(conjuncts(term.guard)) if outer else []
    unknown = statement_free_names(variables, hypotheses, term.body if outer else term)
    if not unknown:
        return ""
    sorts = {"real": "Real", "nat": "Nat", "complex": "Complex", "integer": "Int", "R": "Real"}
    called = _called(term)
    first = next((name for name in unknown if name in called or name in sorts), unknown[0])
    if first in called:
        ours = {*functions(), "real", "imag", "conj"}
        if first in ours:
            missing = [name for name in unknown if name in called & ours]
            are = "is" if len(missing) == 1 else "are"
            return (
                f"{_listed(missing)} {are} not imported. "
                f"Write: from lanky import {', '.join(missing)}"
            )
        return no_such_function(first).removesuffix(".")
    if first in sorts:
        return f"{first} is not a type. Write {sorts[first]}"
    if first == "pi":
        return "pi is not imported. Write: from lanky import pi"
    near = difflib.get_close_matches(first, [name for name, _ in variables], n=1)
    return f"{first} is not defined. " + (
        f"Did you mean {near[0]}?" if near else "Make it a parameter, or import it"
    )


def _called(term: Any) -> set[str]:
    """The names a statement applies, as ``atan(x)`` applies ``atan``."""
    return {
        node.function.name
        for node in walk_terms(term)
        if isinstance(node, prim.Call) and isinstance(node.function, prim.Variable)
    }


# }}}


# {{{ an annotation Python read before lanky could


def read_too_early(fn: Any, raw: Mapping[str, Any]) -> str | None:
    """The line for a claim whose variable had another value when Python read its annotations.

    With ``x = 3`` above it, ``def wrong(x: Real) -> x == 3`` says ``3 == 3`` to Python. A
    variable that was symbolic then, as ``n = Dim("n")``, is read as it is meant.
    """
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    node = _definition(code.co_filename, code.co_firstlineno)
    if node is None or node.name != fn.__name__:
        return None
    for name, annotation in _annotations(node).items():
        value = raw.get(name)
        if isinstance(value, str) or name not in raw:
            continue
        kept = {
            getattr(part, "name", None)
            for part in walk_terms(value)
            if isinstance(part, prim.Variable)
        }
        for read in _reads(annotation) & set(_parameters(node)):
            if read not in kept and not _symbolic(fn.__globals__.get(read)):
                return _too_early(code.co_filename, annotation.lineno)
    return None


def _symbolic(value: Any) -> bool:
    from lanky.terms import Dim

    return isinstance(value, prim.ExpressionNode | Dim)


def _too_early(path: str, line: int) -> str:
    return (
        f"{os.path.basename(path)}:{line}: Python read this def before Lanky could. "
        f"Put this line at the top of the file: {FUTURE}"
    )


def annotation_read_too_early(exc: BaseException, fn: Any = None) -> str | None:
    """Return a missing ``from __future__ import annotations`` hint when ``exc`` came from one.

    Catches both eager annotation failures (Python 3.12/3.13) and deferred PEP 649
    ``__annotate__`` failures (Python 3.14+) raised while inspecting or evaluating
    ``fn``'s signature, including interactive or ``exec`` definitions without a file
    on disk.
    """
    if not isinstance(exc, NameError | TypeError):
        return None
    said = _stopped_in_a_signature(exc)
    if said is not None:
        return said
    if fn is None or not isinstance(exc, NameError) or not exc.name:
        return None
    code = getattr(fn, "__code__", None)
    if code is None:
        return None
    nparams = code.co_argcount + code.co_kwonlyargcount
    if exc.name in code.co_varnames[:nparams]:
        return _too_early(code.co_filename, code.co_firstlineno)
    return None


def _stopped_in_a_signature(exc: BaseException) -> str | None:
    """The line for a signature Python could not compute, where only Lanky can read it.

    That is ``x**2 >= 0`` with no ``x`` yet, or ``all(... for i in Fin[n])`` with Python's
    ``all``. Python has the annotations as text once the file has the line, and then no frame
    of the traceback is at them.
    """
    frames = traceback.extract_tb(exc.__traceback__)
    if isinstance(exc, NameError):
        frames = frames[-1:]
    elif not (frames[-1].name == "__next__" and frames[-1].filename == _prelude_path()):
        return None
    for frame in reversed(frames):
        line = frame.lineno or 0
        node = _definition(frame.filename, line)
        if node is None or frame.name == node.name:
            continue
        for annotation in _annotations(node).values():
            if not annotation.lineno <= line <= (annotation.end_lineno or line):
                continue
            if not isinstance(exc, NameError) or exc.name in (
                _reads(annotation) & set(_parameters(node))
            ):
                return _too_early(frame.filename, line)
    return None


def _prelude_path() -> str:
    import lanky.prelude

    return lanky.prelude.__file__


def _tree(path: str) -> ast.Module | None:
    try:
        return ast.parse("".join(linecache.getlines(path)))
    except (SyntaxError, ValueError):
        return None


def _definition(path: str, line: int) -> ast.FunctionDef | None:
    """The innermost ``def`` of the file that ``line`` is in, its decorators included."""
    found = None
    for node in ast.walk(_tree(path) or ast.Module([], [])):
        if isinstance(node, ast.FunctionDef):
            first = min([node.lineno, *(entry.lineno for entry in node.decorator_list)])
            if first <= line <= (node.end_lineno or line) and (
                found is None or node.lineno >= found.lineno
            ):
                found = node
    return found


def _parameters(node: ast.FunctionDef) -> list[str]:
    arguments = node.args
    return [a.arg for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)]


def _annotations(node: ast.FunctionDef) -> dict[str, ast.expr]:
    arguments = node.args
    every = (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
    found = {a.arg: a.annotation for a in every if a.annotation is not None}
    return {**found, "return": node.returns} if node.returns is not None else found


def _reads(annotation: ast.expr) -> set[str]:
    """The names an annotation looks up, but for those a ``for`` in it binds."""
    names = [node for node in ast.walk(annotation) if isinstance(node, ast.Name)]
    bound = {node.id for node in names if isinstance(node.ctx, ast.Store)}
    return {node.id for node in names} - bound


# }}}


def plain(exc: BaseException) -> str | None:
    """One line for a file that could not be imported; ``None`` where only a traceback will do."""
    from lanky.terms import PlainMistake

    frames = traceback.extract_tb(exc.__traceback__)
    if isinstance(exc, PlainMistake):
        if re.match(r"\S+:\d+: ", str(exc)):
            return str(exc)
        ours = os.path.dirname(__file__)
        theirs = [frame for frame in frames if not frame.filename.startswith((ours, "<"))]
        at = f"{os.path.basename(theirs[-1].filename)}:{theirs[-1].lineno}: " if theirs else ""
        return f"{at}{exc}"
    if isinstance(exc, SyntaxError):
        # any other one is said best by Python, which points at the place
        if exc.filename is None or "__future__" not in str(exc.msg):
            return None
        return f"{os.path.basename(exc.filename)}:{exc.lineno}: {exc.msg}"
    if not frames:
        return None
    if isinstance(exc, NameError | TypeError):
        return _stopped_in_a_signature(exc)
    path, line = frames[-1].filename, frames[-1].lineno
    return not_in_lanky(exc, f"{os.path.basename(path)}:{line}")
