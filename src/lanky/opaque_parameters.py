"""Close an opaque function and the explicitly cited recurrences that concern it together."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import pymbolic.primitives as prim

from lanky.prelude import FinType, FnType, Refined
from lanky.terms import (
    Call,
    Forall,
    LogicalAnd,
    OpaqueCall,
    OpaqueFunction,
    Var,
    conjuncts,
    init_args,
    structurally_equal,
)


def _parts(node: Any) -> tuple[Any, ...]:
    if isinstance(node, tuple):
        return node
    if isinstance(node, prim.ExpressionNode | FinType | FnType | Refined):
        return init_args(node)
    return ()


def symbols_of(term: Any) -> tuple[OpaqueFunction, ...]:
    found: dict[OpaqueFunction, None] = {}
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, OpaqueCall):
            found[node.symbol] = None
        stack.extend(reversed(_parts(node)))
    return tuple(found)


def _replace(node: Any, names: dict[OpaqueFunction, Var]) -> Any:
    if isinstance(node, OpaqueCall):
        return Call(names[node.symbol], _replace(node.arguments, names))
    parts = _parts(node)
    new = tuple(_replace(part, names) for part in parts)
    if all(a is b for a, b in zip(parts, new, strict=True)):
        return node
    return new if isinstance(node, tuple) else type(node)(*new)


def cited(uses: Iterable[Any]) -> tuple[tuple[str, str, Any], ...]:
    """Take the named sources at declaration time, before an import releases its registry."""
    from lanky.ledger import Fact
    from lanky.plugins import registry
    from lanky.theory import CitedClaim, fact_ids

    entries = tuple(uses)
    wanted = fact_ids(entries)
    if not wanted:
        return ()
    found: dict[str, tuple[str, str, Any]] = {}
    ambiguous: set[str] = set()
    for obj in (*registry.objects, *entries):
        if isinstance(obj, CitedClaim) and obj.fact_id in wanted:
            key, name, term = obj.fact_id, obj.__name__, obj.term
        elif isinstance(obj, Fact) and obj.id in wanted and obj.is_cited and obj.term is not None:
            key, name, term = obj.id, (obj.owner or "cited").split(".")[-1], obj.term
        else:
            continue
        if key in found and not structurally_equal(found[key][2], term):
            ambiguous.add(key)
        found[key] = (key, name, term)
    return tuple(found[key] for key in wanted if key in found and key not in ambiguous)



def shared_sources(
    term: Any, sources: Sequence[tuple[str, str, Any]]
) -> list[tuple[str, str, Any]]:
    """The named sources that concern one of the statement's own declarations."""
    if not sources:
        return []
    visible = set(symbols_of(term))
    return [source for source in sources if visible.intersection(symbols_of(source[2]))]


def _fresh(stem: str, taken: set[str]) -> str:
    name = stem
    suffix = 0
    while name in taken:
        suffix += 1
        name = f"{stem}_{suffix}"
    taken.add(name)
    return name


_PROOF_NAMES: ContextVar[dict[OpaqueFunction, Var] | None] = ContextVar(
    "lanky_opaque_names", default=None
)


def proof_application(call: OpaqueCall) -> Any:
    from lanky.lean import UnsupportedTerm

    var = (_PROOF_NAMES.get() or {}).get(call.symbol)
    if var is None:
        raise UnsupportedTerm(f"{call.symbol.name} is not bound by this proof")
    return Call(var, call.arguments)


@contextmanager
def proof_symbols(theorem: Any) -> Iterator[dict[OpaqueFunction, Var]]:
    """Use the theorem's fresh names in the terms of its written proof."""
    names: dict[OpaqueFunction, Var] = {}
    parameterize(theorem.term, theorem.opaque_premises, theorem.hypothesis_names, names=names)
    token = _PROOF_NAMES.set(names)
    try:
        yield names
    finally:
        _PROOF_NAMES.reset(token)


def parameterize(
    term: Any,
    sources: Sequence[tuple[str, str, Any]] = (),
    hypotheses: Sequence[str] | None = None,
    *,
    names: dict[OpaqueFunction, Var] | None = None,
) -> tuple[Any, Sequence[str] | None]:
    """Bind each declaration once across the goal and its cited hypotheses, avoiding capture."""
    from lanky.lean import _mentioned

    symbols = symbols_of(term)
    if not symbols:
        return term, hypotheses
    premises = [(name, body) for _key, name, body in shared_sources(term, sources)]
    if not isinstance(term, Forall):
        term = Forall((), term)
    guards = list(conjuncts(term.guard))
    taken = _mentioned(term) | set(hypotheses or ())
    for _name, body in premises:
        taken.update(_mentioned(body))
    ordered = dict.fromkeys((*symbols, *(s for _, body in premises for s in symbols_of(body))))
    if names is None:
        names = dict(_PROOF_NAMES.get() or {})
    taken.update(var.name for var in names.values())
    for symbol in ordered:
        if symbol not in names:
            names[symbol] = Var(_fresh(symbol.name, taken))
    guard_names = None if hypotheses is None else list(hypotheses)
    if premises and guard_names is None:
        guard_names = [_fresh(f"h{index}", taken) for index in range(len(guards))]
    for source_name, body in premises:
        assert guard_names is not None
        guard_names.append(_fresh(source_name, taken))
        guards.append(body)
    guard = LogicalAnd(tuple(guards)) if len(guards) > 1 else next(iter(guards), None)
    bound = tuple((var, symbol.signature) for symbol, var in names.items())
    return Forall(
        (*bound, *_replace(term.binders, names)), _replace(term.body, names), _replace(guard, names)
    ), guard_names
