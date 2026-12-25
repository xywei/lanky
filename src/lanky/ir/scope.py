"""Symbolic annotation scope, builtin guards, and annotation evaluation."""

from __future__ import annotations

import ast
import builtins
import functools
import inspect
import os
import re
import types
import weakref
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

import pymbolic.primitives as prim
from pymbolic.mapper.evaluator import UnknownVariableError

from lanky._term_ops import override, shown_value
from lanky.ir.errors import (
    MixedDomains,
    NamedNumber,
    NumbersOnly,
    ReadTooEarly,
    SymbolicBoolError,
    UnknownName,
    _prelude_types,
)
from lanky.ir.nodes import Dim, Exists, Forall, Sum, Var, init_args, opaque
from lanky.ir.ops import SymbolicMixin, _reading, code_reads
from lanky.ir.pretty import free_variables
from lanky.ir.trace import _READING, BUILTIN_OVERRIDES, _binding_literals

__all__ = [
    "BuiltinName",
    "EVALUATED_BUILTINS",
    "Scope",
    "evaluate_annotations",
]


# {{{ scope and annotation evaluation


#: The builtins an annotation may call, at concrete arguments, and get what
#: Python computes: functions of their arguments alone, which neither read nor
#: change anything else. The rest (``print``, ``open``, ``eval``, ``input``
#: and so on) are no part of a statement, and calling one is refused rather
#: than run while lanky reads the annotation.
EVALUATED_BUILTINS = frozenset(
    """
    bin bool chr complex dict divmod enumerate float frozenset hex int len list
    max min oct ord pow range reversed round set slice sorted str tuple zip
    """.split()
)


def _holds_symbolic(value: Any) -> bool:
    """Whether ``value`` is a term, or a container that holds one."""
    if isinstance(value, prim.ExpressionNode):
        return True
    if isinstance(value, tuple | list | set | frozenset):
        return any(_holds_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(_holds_symbolic(item) for item in (*value.keys(), *value.values()))
    return False


@contextmanager
def _untraced() -> Iterator[None]:
    """Suspend binder tracing while the block runs, whatever generator is being traced."""
    with override(_READING, ()):
        yield


class BuiltinName(Var):
    """A builtin of Python's that an annotation names and nothing in it binds."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        """The builtin at concrete arguments; refused at symbolic ones."""
        shown = ", ".join(
            [_shown(arg) for arg in args]
            + [f"{key}={_shown(value)}" for key, value in kwargs.items()]
        )
        if self.name not in EVALUATED_BUILTINS:
            raise TypeError(
                f"{self.name}({shown}) calls Python's {self.name}, which is no "
                "part of a statement: lanky evaluates an annotation, and calls "
                "only the builtins that compute a value from their arguments "
                "alone, there and then (EVALUATED_BUILTINS); bind the name as a "
                "parameter if a variable of that name is meant"
            )
        if _holds_symbolic(args) or _holds_symbolic(kwargs):
            raise TypeError(
                f"{self.name}({shown}) applies Python's {self.name} to a "
                "symbolic value, which lanky has no term for: in an annotation "
                "the builtins all, any, sum, abs, max and min build terms, and the others "
                "are Python's at concrete values only. Write what is meant with "
                "terms (lanky.exp, lanky.log and lanky.sqrt among them), or bind "
                f"{self.name} as a parameter if a variable of that name is meant"
            )
        function = getattr(builtins, self.name)
        try:
            with _untraced():
                value = function(*args, **kwargs)
                if isinstance(value, Iterator):
                    # zip, enumerate and reversed do their work as they are
                    # iterated, which is later, while the generator around
                    # them is traced, and a symbolic domain among their
                    # arguments would then bind a binder of its quantifier:
                    # zip(Fin[n], Fin[n]) two independent points where Python
                    # pairs each point with itself, and enumerate(Fin[n]) one
                    # point counted 0. So the work is done here, untraced.
                    value = iter(tuple(value))
                return value
        except SymbolicBoolError as exc:
            raise SymbolicBoolError(
                f"{self.name}({shown}) asks a symbolic proposition for its truth "
                f"value, which Python's {self.name} computes with and lanky has "
                f"no term for: {exc}"
            ) from exc
        except TypeError as exc:
            # a symbolic domain the builtin iterated, which binds nothing here,
            # or arguments Python's builtin does not take
            raise TypeError(f"Python's {self.name} raised at {self.name}({shown}): {exc}") from exc


def _shown(value: Any) -> str:
    """An argument of a builtin, as a message names it: a term rendered, a generator elided."""
    return shown_value(value, elide_generators=True)


class Scope(dict):
    """A mapping in which every unknown name is a symbolic variable."""

    def __missing__(self, name: str) -> Any:
        """Invent a variable for ``name``, remembering it for later lookups."""
        if name.startswith("__") and name.endswith("__"):
            raise KeyError(name)
        var = BuiltinName(name) if _is_builtin(name) else Var(name)
        self[name] = var
        return var


def _is_builtin(name: str) -> bool:
    """Whether ``name`` names one of Python's builtins, which no annotation defines."""
    return not name.startswith("_") and hasattr(builtins, name)


#: The function kept by its name for each typed ``def`` a statement has called.
_KEPT_BY_NAME: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()


def _names_in(code: types.CodeType) -> set[str]:
    """The global names ``code`` and the generators in it look up."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _names_in(constant)
    return names


def _needs_a_number(stop: Exception) -> bool:
    """Whether a body stopped because it was given a term where only a number will do.

    That is a choice (``if x > 0``), a loop (``range(n)``) or a conversion (``int(x)``,
    ``float(x)``). Any other error is a mistake in the body, and is the reader's to see.
    """
    if not isinstance(stop, TypeError) or isinstance(stop, SymbolicBoolError):
        return True
    said = re.fullmatch(
        r"'(\w+)' object cannot be interpreted as an integer|int\(\) argument must .* not '(\w+)'",
        str(stop),
    )
    return said is not None and (said[1] or said[2]) in _term_names(SymbolicMixin)


def _term_names(cls: type) -> set[str]:
    """The names of the classes of terms under ``cls``."""
    return {cls.__name__}.union(*(_term_names(sub) for sub in cls.__subclasses__()))


def _kept_by_name(fn: Any, namespace: Any) -> Any:
    """``fn`` as a statement calls it, or ``None`` where its type hints are not all sorts.

    This is the one rule for a function the user wrote. A formula opens up in a statement.
    A body that needs numbers, such as a loop over the primes up to ``x``, has no term: the
    statement keeps the call by its name. The tester computes it with the body, and to Lean
    it is any function of its type, so nothing is proved from a body Lean has not seen. A
    ``math.sin`` in the body is not such a need, since lanky has the function, and is said.

    Only a function of :mod:`lanky.functions` keeps its name and a meaning for Lean
    (:mod:`lanky.definitions`).
    """
    from lanky.definitions import numbers_only
    from lanky.prelude import Fn, Sort

    if not isinstance(fn, types.FunctionType | functools._lru_cache_wrapper):
        return None
    if fn in _KEPT_BY_NAME:
        return _KEPT_BY_NAME[fn]
    hints = inspect.get_annotations(fn)
    sorts = [namespace.get(hint) if isinstance(hint, str) else hint for hint in hints.values()]
    parameters = tuple(inspect.signature(fn).parameters)
    if (
        not parameters
        or tuple(hints) != (*parameters, "return")
        or not all(isinstance(s, Sort) and s.name in ("Nat", "Int", "Real", "Complex")
                   for s in sorts)
    ):
        _KEPT_BY_NAME[fn] = None
        return None
    symbol = opaque(fn.__name__, len(parameters), evaluate=fn, signature=Fn[tuple(sorts)])

    @functools.wraps(fn)
    def call(*arguments: Any) -> Any:
        if len(arguments) != len(parameters) or not any(
            isinstance(argument, prim.ExpressionNode) for argument in arguments
        ):
            return fn(*arguments)
        try:
            return fn(*arguments)
        except (SymbolicBoolError, UnknownVariableError, TypeError) as stop:
            if not _needs_a_number(stop) or numbers_only(stop, fn, "") is not None:
                raise
            return symbol(*arguments)

    _KEPT_BY_NAME[fn] = call
    return call


_ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


class _Chains(ast.NodeTransformer):
    """Write ``a <= b <= c`` as ``(a <= b) & (b <= c)``, which is what it says.

    Python asks the first link for its truth value, and a symbolic one has none.
    """

    found = False

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        self.generic_visit(node)
        if len(node.ops) < 2 or not all(isinstance(op, _ORDER) for op in node.ops):
            return node
        self.found = True
        terms = [node.left, *node.comparators]
        links = [
            ast.copy_location(ast.Compare(terms[k], [op], [terms[k + 1]]), node)
            for k, op in enumerate(node.ops)
        ]
        whole: ast.expr = links[0]
        for link in links[1:]:
            whole = ast.copy_location(ast.BinOp(whole, ast.BitAnd(), link), node)
        return whole


def _compiled(annotation: str) -> Any:
    """The code of an annotation's text, a chained comparison read as all of its links."""
    code = compile(annotation, "<string>", "eval")
    tree = ast.parse(annotation, "<string>", "eval")
    chains = _Chains()
    tree = chains.visit(tree)
    return compile(tree, "<string>", "eval") if chains.found else code


def evaluate_annotations(
    fn: Any, values: dict[str, Any] | None = None, *, quantified: Collection[str] = (),
) -> dict[str, Any]:
    """Evaluate every annotation of ``fn`` as an expression."""
    raw = inspect.get_annotations(fn, eval_str=False)
    namespace = getattr(fn, "__globals__", {})
    if not all(isinstance(annotation, str) for annotation in raw.values()):
        from lanky.mistakes import read_too_early

        said = read_too_early(fn, raw)
        if said is not None:
            raise ReadTooEarly(said)
    scope = Scope(namespace)
    scope.update({k: v.term for k, v in namespace.items() if isinstance(v, NamedNumber)})
    scope.update(BUILTIN_OVERRIDES)
    parameters = list(inspect.signature(fn).parameters)
    for name in parameters:
        scope[name] = Var(name)
    if values:
        scope.update(values)
    # the names the scope binds over lanky's own, which no module binding reaches
    own = frozenset(parameters).union(values or ())

    out: dict[str, Any] = {}
    for name, annotation in raw.items():
        if not isinstance(annotation, str):
            _refuse_a_dim_sort_annotation(fn, name, annotation, namespace)
            out[name] = _evaluate_eager_annotation(annotation, parameters, values)
            continue
        # eval strips the spaces and tabs a string starts with, and compile
        # does not
        code = _compiled(annotation.lstrip(" \t"))
        _refuse_a_shadowed_override(fn, name, code, namespace, own)
        for used in _names_in(code) - own - BUILTIN_OVERRIDES.keys():
            if kept := _kept_by_name(namespace.get(used), namespace):
                scope[used] = kept
        with _reading(code), (_binding_literals() if name in quantified else nullcontext()):
            try:
                value = eval(code, scope, None)
            except MixedDomains as mixed:
                # Fin[3] walked beside Fin[n] bound: read it again with every
                # literal domain a binder, which is what it says; a reading
                # that cannot be made so is refused as the first was
                with _binding_literals():
                    try:
                        value = eval(code, scope, None)
                    except Exception:  # noqa: BLE001 - the first refusal is the one to name
                        raise mixed from None
            except Exception as exc:
                from lanky.definitions import numbers_only
                from lanky.mistakes import not_in_lanky

                text = annotation.lstrip(" \t")
                said = numbers_only(exc, fn, text, any_name=True)
                if said is not None:
                    raise NumbersOnly(said) from None
                said = not_in_lanky(exc, f"{os.path.basename(fn.__code__.co_filename)}:"
                                    f"{fn.__code__.co_firstlineno}")
                if said is not None:
                    raise UnknownName(said) from None
                raise
        _refuse_a_dim_sort_annotation(fn, name, value, namespace)
        out[name] = value
    return out



def _dim_used_as_sort(annotation: Any) -> Dim | None:
    """Return a :class:`Dim` misused in a sort position of ``annotation``, or ``None``."""
    _fin_type, fn_type, refined, sum_type = _prelude_types()
    if isinstance(annotation, Dim):
        return annotation
    if isinstance(annotation, fn_type):
        return _dim_used_as_sort(annotation.domain) or _dim_used_as_sort(annotation.codomain)
    if isinstance(annotation, refined):
        return _dim_used_as_sort(annotation.base)
    if isinstance(annotation, sum_type):
        for piece in annotation.pieces:
            found = _dim_used_as_sort(piece)
            if found is not None:
                return found
    return None


def _refuse_a_dim_sort_annotation(
    fn: Any, parameter: str, annotation: Any, namespace: Any
) -> None:
    """Refuse a :class:`Dim` misused as a parameter sort annotation."""
    if parameter == "return":
        return
    dim = _dim_used_as_sort(annotation)
    if dim is None and isinstance(annotation, Var) and annotation.name == parameter:
        bound = namespace.get(parameter) if hasattr(namespace, "get") else None
        if isinstance(bound, Dim):
            dim = bound
    if dim is None:
        return
    where = getattr(fn, "__code__", None)
    at = (
        f"{getattr(fn, '__qualname__', fn.__name__)} at "
        f"{os.path.basename(where.co_filename)}:{where.co_firstlineno}: "
        if where is not None
        else ""
    )
    if isinstance(annotation, Dim) or (
        isinstance(annotation, Var) and annotation.name == parameter
    ):
        raise TypeError(
            f"{at}the parameter {parameter} is annotated with Dim({dim.name!r}), "
            "which is a symbolic dimension token and not a sort or a proposition; "
            f"write Fin[{dim.name}] for an index below {dim.name}, or Nat for a natural"
        )
    raise TypeError(
        f"{at}the parameter {parameter} is annotated with {annotation}, which uses "
        f"Dim({dim.name!r}) as a sort; write Fin[{dim.name}] for an index type or "
        "Nat for a natural"
    )


def _substitute_eager(node: Any, subst: dict[str, Any], *, concrete: bool) -> Any:
    """Apply parameter shadowing and ``values`` overrides to an eagerly evaluated annotation."""
    fin_type, fn_type, refined, sum_type = _prelude_types()
    if isinstance(node, fin_type):
        return fin_type(_substitute_eager(node.bound, subst, concrete=concrete))
    if isinstance(node, fn_type):
        return fn_type(
            _substitute_eager(node.domain, subst, concrete=concrete),
            _substitute_eager(node.codomain, subst, concrete=concrete),
        )
    if isinstance(node, refined):
        return refined(
            _substitute_eager(node.base, subst, concrete=concrete),
            tuple(_substitute_eager(prop, subst, concrete=concrete) for prop in node.props),
        )
    if isinstance(node, sum_type):
        return sum_type.of(
            *(_substitute_eager(piece, subst, concrete=concrete) for piece in node.pieces)
        )
    if isinstance(node, prim.ExpressionNode):
        if concrete:
            free = free_variables(node)
            if free and all(name in subst and not _holds_symbolic(subst[name]) for name in free):
                from lanky.ir.eval import evaluate

                return evaluate(node, subst)
        if isinstance(node, prim.Variable):
            return subst.get(node.name, node)
        if isinstance(node, Forall | Exists | Sum):
            inner = dict(subst)
            bound_binders = []
            for var, domain in node.binders:
                bound_binders.append((var, _substitute_eager(domain, inner, concrete=concrete)))
                inner.pop(var.name, None)
            guard = (
                None
                if node.guard is None
                else _substitute_eager(node.guard, inner, concrete=concrete)
            )
            return type(node)(
                tuple(bound_binders),
                _substitute_eager(node.body, inner, concrete=concrete),
                guard,
            )
        rebuilt = tuple(
            tuple(_substitute_eager(item, subst, concrete=concrete) for item in arg)
            if isinstance(arg, tuple)
            else _substitute_eager(arg, subst, concrete=concrete)
            for arg in init_args(node)
        )
        return type(node)(*rebuilt)
    return node


def _evaluate_eager_annotation(
    annotation: Any, parameters: Sequence[str], values: dict[str, Any] | None
) -> Any:
    """Normalize an eagerly evaluated annotation for parameter shadowing and ``values``."""
    subst: dict[str, Any] = {name: Var(name) for name in parameters}
    if values:
        subst.update(values)
    if not subst:
        return annotation
    return _substitute_eager(annotation, subst, concrete=bool(values))


#: What lanky reads each name of :data:`BUILTIN_OVERRIDES` as in an annotation.
_OVERRIDE_MEANING = {
    "all": "universal quantifier",
    "any": "existential quantifier",
    "sum": "sum",
    "abs": "absolute value",
    "max": "maximum",
    "min": "minimum",
}


def _refuse_a_shadowed_override(
    fn: Any, parameter: str, code: Any, namespace: Any, own: frozenset[str] = frozenset()
) -> None:
    """Refuse an annotation that reads a name lanky overrides and its module binds otherwise
    (#100).
    """
    reads = code_reads(code).names
    for name, ours in BUILTIN_OVERRIDES.items():
        if name not in reads or name not in namespace or name in own:
            continue
        bound = namespace[name]
        if bound is ours or bound is getattr(builtins, name):
            continue
        what = "the goal" if parameter == "return" else f"the annotation of {parameter}"
        where = getattr(fn, "__code__", None)
        at = (
            f"{getattr(fn, '__qualname__', fn.__name__)} at "
            f"{os.path.basename(where.co_filename)}:{where.co_firstlineno}: "
            if where is not None
            else ""
        )
        raise TypeError(
            f"{at}{what} calls {name}, which this module binds to {_binding(bound)}, "
            f"and in an annotation lanky reads {name} as its own "
            f"{_OVERRIDE_MEANING[name]}, Python's {name} at concrete values, whatever "
            "the module binds the name to, so the claim lanky reads would not be the "
            f"one Python runs. Leave the builtin {name} unbound in a module of claims, "
            f"or call the module's function under another name, as `import numpy as "
            f"np` and `np.{name}(...)`"
        )


def _binding(value: Any) -> str:
    """What a name is bound to, as a message names it: a function by its qualified name."""
    name = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    module = getattr(value, "__module__", None)
    if isinstance(name, str) and callable(value):
        return f"{module}.{name}" if isinstance(module, str) else name
    shown = repr(value)
    return shown if len(shown) <= 60 else f"a {type(value).__name__}"


# }}}

BuiltinName.__module__ = "lanky.terms"
