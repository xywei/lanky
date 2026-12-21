"""Chains: a calculation in a proof, written as Python writes a chained comparison."""

from __future__ import annotations

from typing import Any

__all__ = [
    "combined_relation",
]

#: Which way each relation goes: up for ``<=`` and ``<``, down for ``>=`` and ``>``.
_DIRECTION = {"==": 0, "<=": 1, "<": 1, ">=": -1, ">": -1}


def combined_relation(relations: Any) -> str:
    """The relation a chain of these links states between its ends."""
    result = "=="
    for relation in relations:
        if relation == "==":
            continue
        if result == "==":
            result = relation
            continue
        if _DIRECTION[relation] != _DIRECTION[result]:
            raise ValueError(f"{result} then {relation}")
        if relation in ("<", ">"):
            result = relation
    return result
