"""Helper types, condition-entry utilities, and annotation-refusal checks for ``lanky.theory``."""

from __future__ import annotations

import builtins
import inspect
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lanky.conditions import (
    Assuming,
    with_clause,
    with_line,
)
from lanky.ledger import Fact
from lanky.prelude import FinType, FnType, Refined, SumType

if TYPE_CHECKING:
    pass

def _module_of(fn: Any) -> str:
    """The module a definition's fact id names: the one its file's path gives it."""
    code = getattr(fn, "__code__", None)
    if code is not None:
        from lanky.check import module_name

        derived = module_name(code.co_filename)
    else:
        derived = None
    return derived or getattr(fn, "__module__", "") or ""


def _under_entries(under: Any) -> tuple[Assuming, ...]:
    """Validate and normalize the ``under=`` argument to ``@claim(under=...)``."""
    if under is None:
        raise TypeError(
            "under=None names no condition, which is what a name bound to nothing by "
            "mistake holds; a claim that holds under nothing leaves under= out"
        )
    if isinstance(under, Assuming):
        return (under,)
    if isinstance(under, str | bytes):
        raise TypeError(
            "under= takes a @condition, a claim's .conditions, or a @claim "
            f"(or a tuple/list of them); got {under!r}"
        )
    try:
        items = tuple(under)
    except TypeError:
        raise TypeError(
            "under= takes a @condition, a claim's .conditions, or a @claim "
            f"(or a tuple/list of them); got {under!r}"
        ) from None
    for item in items:
        if not isinstance(item, Assuming):
            raise TypeError(
                "under= takes a @condition, a claim's .conditions, or a @claim; "
                f"{item!r} is none of them"
            )
    return items


def _entries(uses: Any) -> tuple[Any, ...]:
    if uses is None:
        raise TypeError(
            "uses=None names no fact, which is what a name bound to nothing by "
            "mistake holds; a statement that uses nothing leaves uses= out"
        )
    if isinstance(uses, str | Fact) or isinstance(getattr(uses, "fact_id", None), str):
        uses = (uses,)
    try:
        return tuple(uses)
    except TypeError:
        raise TypeError(
            f"uses= names facts: a claim, a Fact or a fact id, or a list of them; "
            f"got {uses!r}"
        ) from None


def fact_ids(uses: Any) -> tuple[str, ...]:
    """The fact ids a ``uses=`` argument names, in order and without repeats."""
    entries = _entries(uses)
    out: list[str] = []
    for entry in entries:
        if isinstance(entry, str):
            name = entry
        elif isinstance(entry, Fact):
            name = entry.id
        elif isinstance(getattr(entry, "fact_id", None), str):
            name = entry.fact_id
        else:
            raise TypeError(
                f"uses= names facts: a claim, a Fact or a fact id; "
                f"{entry!r} is none of them (an object that owns several facts is "
                "named by the id of the one meant)"
            )
        if name not in out:
            out.append(name)
    return tuple(out)


def _as_family(value: Any, sort: Any, name: str) -> Any:
    """A value given for a parameter, with a sequence given for a family read as a table."""
    while isinstance(sort, Refined):
        sort = sort.base
    if not isinstance(sort, FnType):
        return value
    shape = _Shape(name, sort)
    return _as_table(value, sort, shape, name)


@dataclass(frozen=True)
class _Shape:
    """A family parameter, as the messages about a value of the wrong shape name it."""

    name: str
    sort: FnType

    def wanted(self) -> str:
        """What the parameter takes, in a message."""
        count = len(self.sort.indices)
        if count == 1:
            return f"a list, {self.name}=[...], an array with one axis, or a function"
        return (
            f"nested lists, one level per index, {self.name}=[[...], [...]], an array "
            f"with {count} axes, or a function"
        )

    def __str__(self) -> str:
        """``F, a family with 2 indices (Fn[Fin(n), Fin(n), Real])``."""
        count = len(self.sort.indices)
        indices = "one index" if count == 1 else f"{count} indices"
        return f"{self.name}, a family with {indices} ({self.sort})"


def _as_table(value: Any, sort: FnType, shape: _Shape, at: str) -> Any:
    """``value``, the part ``at`` of the parameter, as a family of type ``sort``."""
    if callable(value):
        if callable(getattr(value, "__getitem__", None)):
            return value  # a table, or a family of a plugin's
        return _Function(value, len(sort.indices), at)
    if isinstance(value, (Mapping, str, bytes)) or not _iterable(value):
        raise TypeError(
            f"{at} is {_short(value)}, where {shape}, needs "
            f"{'a family' if at == shape.name else 'a row'}: give {shape.name} as "
            f"{shape.wanted()}"
        )
    inner = sort.codomain
    while isinstance(inner, Refined) and isinstance(inner.base, FnType):
        inner = inner.base
    rows = []
    for index, item in enumerate(value):
        where = f"{at}[{index}]"
        if isinstance(inner, FnType):
            rows.append(_as_table(item, inner, shape, where))
        elif _iterable(item) and not isinstance(item, (str, bytes)):
            raise TypeError(
                f"{where} is {_short(item)}, where {shape}, has an entry: the value "
                f"has more levels than {shape.name} has indices; give {shape.name} as "
                f"{shape.wanted()}"
            )
        else:
            rows.append(item)
    from lanky.testing import Table

    return Table(rows, name=at)


def _iterable(value: Any) -> bool:
    """Whether ``value`` can be iterated: a list, a tuple, an array of one axis or more."""
    if getattr(value, "ndim", 1) == 0:
        return False
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _short(value: Any) -> str:
    """A value as a message names it, cut short."""
    if isinstance(value, Mapping):
        return "a dict"
    text = repr(value)
    return text if len(text) <= 40 else f"{text[:37]}..."


class _Function:
    """A Python function given for a family, applied as the statement writes the entry."""

    def __init__(self, fn: Any, count: int, name: str, given: tuple[Any, ...] = ()) -> None:
        self.fn, self.count, self.name, self.given = fn, count, name, given

    def _at(self, index: Any) -> Any:
        """The function at one more index: a row until every index is given."""
        given = (*self.given, index)
        if len(given) < self.count:
            return _Function(self.fn, self.count, self.name, given)
        if _takes(self.fn, len(given)):
            return self.fn(*given)
        value = self.fn(given[0])
        for later in given[1:]:
            value = value(later) if callable(value) else value[later]
        return value

    def __call__(self, *indices: Any) -> Any:
        """The value at ``indices``: ``f(i)``, ``f(i, j)``, or a row for fewer."""
        from lanky.testing import apply_at

        return apply_at(self._at, indices, self.name)

    def __getitem__(self, index: Any) -> Any:
        """The same as a call: ``f[i, j]`` is ``f(i, j)``."""
        from lanky.testing import apply_at

        return apply_at(self._at, index if isinstance(index, tuple) else (index,), self.name)

    def __repr__(self) -> str:
        """Print as the function, with the indices given so far."""
        return f"{self.fn!r}" + "".join(f"[{index!r}]" for index in self.given)


def _takes(fn: Any, count: int) -> bool:
    """Whether ``fn`` can be called with ``count`` positional arguments, as far as Python says."""
    try:
        inspect.signature(fn).bind(*range(count))
    except TypeError:
        return False
    except ValueError:  # no signature to read, as for some builtins: call it at all of them
        return True
    return True


def _bound_values(under: Any) -> dict[str, Any]:
    """What the ``with`` statements in force bound, by name: a ``Var``, or a proposition."""
    values: dict[str, Any] = {}
    for entry in under:
        for name, value in entry.values:
            values.setdefault(name, value)
    return values


def _condition_parts(under: Any) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """The variables and the hypotheses of what is in force, outermost first, each once."""
    variables: list[tuple[str, Any]] = []
    hypotheses: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for entry in under:
        for name, sort in entry.condition.assumed_variables:
            if name not in seen:
                seen.add(name)
                variables.append((name, sort))
        for name, prop in entry.condition.assumed_hypotheses:
            if name not in seen:
                seen.add(name)
                hypotheses.append((name, prop))
    return variables, hypotheses


def _where(fn: Any) -> str:
    """``line_taylor at layer_potential.py:195``."""
    code = fn.__code__
    name = getattr(fn, "__qualname__", fn.__name__)
    return f"{name} at {os.path.basename(code.co_filename)}:{code.co_firstlineno}"


def _refuse_a_bound_parameter(
    fn: Any, under: Any, *, explicit_under: frozenset[int] = frozenset()
) -> None:
    """Refuse a claim under a condition that declares one of its bound names itself."""
    if not under:
        return
    parameters = inspect.signature(fn).parameters
    for entry in under:
        for name in entry.parts:
            if name in parameters:
                condition = entry.condition
                if id(condition) in explicit_under:
                    raise TypeError(
                        f"{_where(fn)}: {name} is {condition.__name__}'s, which "
                        f"@claim(under={condition.__name__}) assumes for {fn.__name__}; "
                        f"drop the parameter {name}"
                    )
                raise TypeError(
                    f"{_where(fn)}: {name} is {condition.__name__}'s, which with "
                    f"{with_clause(condition)} assumes for every "
                    f"claim in the block; drop the parameter {name}, or define "
                    f"{fn.__name__} outside the block"
                )


def _refuse_a_name_bound_elsewhere(fn: Any, bound: Mapping[str, Any]) -> None:
    """Refuse a claim that reads a name a ``with`` block bound, outside that block."""
    from lanky.conditions import anything_bound, bound_by
    from lanky.terms import code_reads

    if not anything_bound():
        return
    namespace = getattr(fn, "__globals__", {})
    parameters = set(inspect.signature(fn).parameters)
    reads: list[str] = []
    try:
        raw = inspect.get_annotations(fn, eval_str=False)
    except Exception:  # noqa: BLE001 - the reading says what is wrong with them
        raw = {}
    for annotation in raw.values():
        if isinstance(annotation, str):
            try:
                code = compile(annotation.lstrip(" \t"), "<string>", "eval")
            except (SyntaxError, ValueError):
                continue
            reads.extend(code_reads(code).names)
    reads.extend(_global_loads(fn.__code__))
    for name in dict.fromkeys(reads):
        if name in parameters or name in bound or name not in namespace:
            continue
        found = bound_by(namespace, name)
        if found is None:
            continue
        condition, _ = found
        raise TypeError(
            f"{_where(fn)}: {name} belongs to {condition.__name__}; use it inside "
            f"{with_line(condition)}"
        )


def _global_loads(code: Any) -> list[str]:
    """The names ``code`` and the code compiled inside it load from the globals."""
    import dis
    import types

    names: list[str] = []
    stack = [code]
    seen = set()
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for instruction in dis.get_instructions(current):
            if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
                names.append(str(instruction.argval))
        stack.extend(c for c in current.co_consts if isinstance(c, types.CodeType))
    return names


#: What to write in place of a builtin type a parameter is annotated with.
_SORT_HINTS = {
    "int": "write Int from lanky.prelude, or Nat for a natural",
    "float": "write Real from lanky.prelude",
    "complex": "write Complex from lanky.prelude",
    "bool": "write Bool from lanky.prelude",
}


def _refuse_a_builtin_annotation(fn: Any, name: str, annotation: Any) -> None:
    """Raise ``TypeError`` for a parameter or a goal annotated with one of Python's builtins."""
    builtin = _builtin_in(annotation)
    if builtin is None:
        return
    from lanky.terms import BuiltinName, Term, render
    code = fn.__code__
    where = f"{getattr(fn, '__qualname__', fn.__name__)} at {os.path.basename(code.co_filename)}"
    where = f"{where}:{code.co_firstlineno}"
    what = "the goal" if name == "return" else f"the parameter {name}"
    if builtin in _SORT_HINTS:
        advice = _SORT_HINTS[builtin]
    elif isinstance(annotation, BuiltinName | type):
        advice = (
            "annotate a variable with a sort from lanky.prelude (Nat, Int, Real, "
            "Complex, Bool, Fin[n], Fn[A, B]) and a hypothesis or the goal with a "
            "proposition"
        )
    else:
        advice = (
            f"a builtin is Python's where it is called at concrete values; bind "
            f"{builtin} as a parameter if a variable of that name is meant"
        )
    if isinstance(annotation, BuiltinName | type):
        raise TypeError(
            f"{where}: {what} is annotated with {builtin}, which is Python's {builtin} "
            f"and not a lanky sort or a proposition; {advice}"
        )
    shown = render(annotation) if isinstance(annotation, Term) else annotation
    raise TypeError(
        f"{where}: {what} is annotated with {shown}, which names Python's {builtin} "
        f"without calling it, and that is not a lanky sort or a variable of the "
        f"statement; {advice}"
    )


def _builtin_in(annotation: Any) -> str | None:
    """The name of a builtin of Python's that ``annotation`` names without calling it."""
    from lanky.terms import BuiltinName, Exists, Forall, Sum, Term, init_args

    stack = [annotation]
    while stack:
        node = stack.pop()
        if isinstance(node, BuiltinName):
            return node.name
        if isinstance(node, type):
            if getattr(builtins, node.__name__, None) is node:
                return node.__name__
            continue
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(domain for _var, domain in node.binders)
            stack.extend(part for part in (node.body, node.guard) if part is not None)
        elif isinstance(node, Refined):
            stack.append(node.base)
            stack.extend(node.props)
        elif isinstance(node, FinType):
            stack.append(node.bound)
        elif isinstance(node, FnType):
            stack.extend((node.domain, node.codomain))
        elif isinstance(node, SumType):
            stack.extend(node.pieces)
        elif isinstance(node, Term):
            for child in init_args(node):
                stack.extend(child if isinstance(child, tuple) else (child,))
    return None


def _refuse_inside_a_proof(fn: Any) -> None:
    """Refuse ``claim(...)`` inside a running proof: the claim proved is spelled by its name."""
    from lanky.proofs.trace import active

    run = active()
    if run is None or (callable(fn) and hasattr(fn, "__code__")):
        return
    from lanky.surface import FormError

    own = getattr(getattr(run, "theorem", None), "__qualname__", "name")
    raise FormError(
        "claim is the decorator that states a claim; in a proof the claim being proved "
        f"is spelled by its name, and an earlier case of it is {own}.conclusion[...]",
        f"{own}.conclusion[n - 1]",
    )
