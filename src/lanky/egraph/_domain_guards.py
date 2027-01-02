"""Pure-Python structural sign and domain guards over E-graph equivalence classes.

Zero eager heavy imports (no ``fractions``, ``numbers``, ``sympy``, ``numpy``,
``pymbolic``, ``lanky.terms``, ``lanky.lean``, or ``lanky.oracles``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from lanky.egraph.types import EClassId, _is_fraction

if TYPE_CHECKING:
    from lanky.egraph.engine import EGraph

__all__ = [
    "_const_sign",
    "_eclass_known_negative",
    "_guard_pos_a",
    "_guard_pos_c",
    "_guard_sqrt_nonneg_ab",
    "eclass_is_nonneg",
    "eclass_is_pos",
]


def _const_sign(val: Any) -> int | None:
    """Return ``1`` (>0), ``-1`` (<0), ``0`` (==0) for numeric constants, else ``None``."""
    if isinstance(val, (bool, complex)) or val is None:
        return None
    if isinstance(val, (int, float)) or _is_fraction(val):
        if val > 0:
            return 1
        if val < 0:
            return -1
        return 0
    return None


def _eclass_known_negative(eg: EGraph, cid: EClassId) -> bool:
    """Return True if ``cid`` contains a negative constant or a variable with negative box bound."""
    root = eg.find(cid)
    nodes = eg._eclasses.get(root, ())
    neg_possible: frozenset[str] = getattr(eg, "_domain_neg_possible", frozenset())
    for node in nodes:
        if node.op == "const":
            sign = _const_sign(node.value)
            if sign is not None and sign < 0:
                return True
        elif node.op == "neg" and len(node.children) == 1:
            for cnode in eg._eclasses.get(eg.find(node.children[0]), ()):
                if cnode.op == "const":
                    sign = _const_sign(cnode.value)
                    if sign is not None and sign > 0:
                        return True
        elif node.op == "var" and isinstance(node.value, str) and node.value in neg_possible:
            return True
    return False


def eclass_is_nonneg(
    eg: EGraph,
    cid: EClassId,
    *,
    nonneg_vars: frozenset[str] = frozenset(),
    _depth: int = 0,
    _seen: frozenset[EClassId] = frozenset(),
) -> bool:
    """Structurally prove ``eclass(cid) >= 0`` inside ``eg`` (bounded depth, pure Python)."""
    if _depth > 6:
        return False
    root = eg.find(cid)
    if root in _seen:
        return False
    next_seen = _seen | {root}
    dom_nn: frozenset[str] = nonneg_vars | getattr(eg, "_domain_nonneg", frozenset())
    dom_pos: frozenset[str] = getattr(eg, "_domain_pos", frozenset())
    for node in eg._eclasses.get(root, ()):
        op = node.op
        if op == "const":
            sign = _const_sign(node.value)
            if sign is not None and sign >= 0:
                return True
        elif op == "var" and isinstance(node.value, str):
            if node.value in dom_nn or node.value in dom_pos:
                return True
        elif op == "abs":
            return True
        elif op == "elementary" and node.value in ("exp", "sqrt"):
            return True
        elif op == "call" and node.value in ("cosh", "hypot"):
            return True
        elif op == "mul" and len(node.children) == 2:
            c0, c1 = eg.find(node.children[0]), eg.find(node.children[1])
            if c0 == c1:
                return True
            if eclass_is_nonneg(
                eg, c0, nonneg_vars=nonneg_vars, _depth=_depth + 1, _seen=next_seen
            ) and eclass_is_nonneg(
                eg, c1, nonneg_vars=nonneg_vars, _depth=_depth + 1, _seen=next_seen
            ):
                return True
        elif op == "pow" and len(node.children) == 2:
            exp_root = eg.find(node.children[1])
            for enode in eg._eclasses.get(exp_root, ()):
                if (
                    enode.op == "const"
                    and isinstance(enode.value, int)
                    and not isinstance(enode.value, bool)
                    and enode.value > 0
                    and enode.value % 2 == 0
                ):
                    return True
            if eclass_is_nonneg(
                eg, node.children[0], nonneg_vars=nonneg_vars, _depth=_depth + 1, _seen=next_seen
            ):
                return True
        elif op == "add" and len(node.children) == 2:
            if eclass_is_nonneg(
                eg, node.children[0], nonneg_vars=nonneg_vars, _depth=_depth + 1, _seen=next_seen
            ) and eclass_is_nonneg(
                eg, node.children[1], nonneg_vars=nonneg_vars, _depth=_depth + 1, _seen=next_seen
            ):
                return True
    return False


def eclass_is_pos(
    eg: EGraph,
    cid: EClassId,
    *,
    pos_vars: frozenset[str] = frozenset(),
    _depth: int = 0,
    _seen: frozenset[EClassId] = frozenset(),
) -> bool:
    """Structurally prove ``eclass(cid) > 0`` inside ``eg`` (bounded depth, pure Python)."""
    if _depth > 6:
        return False
    root = eg.find(cid)
    if root in _seen:
        return False
    next_seen = _seen | {root}
    dom_pos: frozenset[str] = pos_vars | getattr(eg, "_domain_pos", frozenset())
    for node in eg._eclasses.get(root, ()):
        op = node.op
        if op == "const":
            sign = _const_sign(node.value)
            if sign is not None and sign > 0:
                return True
        elif op == "var" and isinstance(node.value, str) and node.value in dom_pos:
            return True
        elif op == "elementary" and node.value == "exp":
            return True
        elif op == "call" and node.value == "cosh":
            return True
        elif op == "add" and len(node.children) == 2:
            c0, c1 = node.children
            if (
                eclass_is_pos(eg, c0, pos_vars=pos_vars, _depth=_depth + 1, _seen=next_seen)
                and eclass_is_nonneg(eg, c1, _depth=_depth + 1, _seen=next_seen)
            ) or (
                eclass_is_nonneg(eg, c0, _depth=_depth + 1, _seen=next_seen)
                and eclass_is_pos(eg, c1, pos_vars=pos_vars, _depth=_depth + 1, _seen=next_seen)
            ):
                return True
        elif op == "mul" and len(node.children) == 2:
            if eclass_is_pos(
                eg, node.children[0], pos_vars=pos_vars, _depth=_depth + 1, _seen=next_seen
            ) and eclass_is_pos(
                eg, node.children[1], pos_vars=pos_vars, _depth=_depth + 1, _seen=next_seen
            ):
                return True
    return False


def _guard_sqrt_nonneg_ab(eg: EGraph, subst: Mapping[str, EClassId]) -> bool:
    """Guard ``sqrt(a) - sqrt(b) <-> (a - b)/(sqrt(a) + sqrt(b))`` by ``a >= 0, b >= 0``."""
    a_cid, b_cid = subst["a"], subst["b"]
    if _eclass_known_negative(eg, a_cid) or _eclass_known_negative(eg, b_cid):
        return False
    if getattr(eg, "_strict_domain_guards", False):
        return eclass_is_nonneg(eg, a_cid) and eclass_is_nonneg(eg, b_cid)
    return True


def _guard_pos_a(eg: EGraph, subst: Mapping[str, EClassId]) -> bool:
    """Guard requiring ``a > 0`` (used for ``atan(b / a) -> atan2(b, a)`` and ``atan2(0, a)``)."""
    return eclass_is_pos(eg, subst["a"])


def _guard_pos_c(eg: EGraph, subst: Mapping[str, EClassId]) -> bool:
    """Guard requiring ``c > 0`` (used for positive scaling of ``atan2(c*b, c*a)``)."""
    return eclass_is_pos(eg, subst["c"])
