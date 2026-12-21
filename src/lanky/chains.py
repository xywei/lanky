"""Chains: a calculation in a proof, written as Python writes a chained comparison.

The design idea. A textbook writes a calculation as a column: ``R[a, b]``,
then ``= -R[a - 2, b + 2]``, then the next line, with the reasons beside it. A
proof writes the same calculation as an ``assert`` of Python's own chained
comparison, its reasons after it::

    assert R[a, b] == -R[a - 2, b + 2] == -D[a - 2, b + 2] == D[a, b], by(
        recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde
    )

Each comparison is a *link*: the relation and the term it reaches. ``==``,
``<=``, ``<``, ``>=`` and ``>`` mix as they do in Python, and the chain
states the relation they make together between its two ends
(:func:`combined_relation`). The trace reads the links off the questions
Python asks of the comparisons (:mod:`lanky.proofs.trace`), and the compile
makes the chain a ``calc``, each link closed from the facts of the
``by(...)`` that fit it (:mod:`lanky.proofs.compile`).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "combined_relation",
]

#: Which way each relation goes: up for ``<=`` and ``<``, down for ``>=`` and ``>``.
_DIRECTION = {"==": 0, "<=": 1, "<": 1, ">=": -1, ">": -1}


def combined_relation(relations: Any) -> str:
    """The relation a chain of these links states between its ends.

    Equalities keep the relation of the others; ``<=`` and ``<`` give ``<``,
    and so do ``>=`` and ``>`` give ``>``. All equalities give ``==``.

    Raises:
        ValueError: If the links go both ways, ``<=`` and ``>=``.
    """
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
