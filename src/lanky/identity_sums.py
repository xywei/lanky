"""Rearrange a finite sum and contract factors whose rows are an identity matrix."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any

import pymbolic.primitives as prim

from lanky import sums
from lanky.induction import substitute
from lanky.lean import (
    LeanStatement,
    _fresh,
    lean_identifier,
    number_type,
    render_term,
    sum_scripts,
)
from lanky.outline import Script
from lanky.prelude import FinType
from lanky.terms import Comparison, Forall, Sum, Var, free_variables, structurally_equal


@dataclass(frozen=True)
class _Identity:
    diagonal: str
    off_diagonal: str
    row: Var
    column: Var
    domain: FinType
    entry: Any

    def at(self, row: Var, column: Var) -> Any:
        return substitute(self.entry, {self.row.name: row, self.column.name: column})


def _identities(statement: LeanStatement) -> Iterator[_Identity]:
    """Read the two hypotheses asserting value one on and value zero off the diagonal."""
    if len(statement.hypotheses) != len(statement.hypothesis_terms):
        return
    named = [
        (name, hypothesis)
        for (name, _), hypothesis in zip(
            statement.hypotheses, statement.hypothesis_terms, strict=True
        )
        if isinstance(hypothesis, Forall)
        and isinstance(hypothesis.body, prim.Comparison)
        and hypothesis.body.operator == "=="
    ]
    for off_name, off in named:
        if len(off.binders) != 2 or not structurally_equal(off.body.right, 0):
            continue
        (row, domain), (column, other) = off.binders
        if not isinstance(domain, FinType) or domain != other:
            continue
        if not structurally_equal(off.guard, Comparison(row, "!=", column)):
            continue
        for diag_name, diag in named:
            if len(diag.binders) != 1 or diag.guard is not None:
                continue
            ix, size = diag.binders[0]
            if size != domain or not structurally_equal(diag.body.right, 1):
                continue
            diagonal = substitute(off.body.left, {row.name: ix, column.name: ix})
            if structurally_equal(diag.body.left, diagonal):
                yield _Identity(diag_name, off_name, row, column, domain, off.body.left)


def identity_sum_scripts(statement: LeanStatement, until: float | None = None) -> list[str]:
    """Insert identity rows on the short side and reuse the normal sum-exchange proof.

    Each inserted row adds one outer sum and the sums of its coefficient. This
    determines how many fixed indices to expand. The factor search rejects
    expansions whose distributed products differ. Lean checks the reordering,
    membership, and both diagonal hypotheses before removing each inserted row.
    """
    goal = statement.goal_term
    if not statement.mathlib or not isinstance(goal, prim.Comparison) or goal.operator != "==":
        return []
    for identity in _identities(statement):
        taken = sums.mentioned(goal) | sums.mentioned(identity.entry) | set(statement.types)
        left = sums.spread(goal.left, set(taken))
        right = sums.spread(goal.right, set(taken))
        entry = sums.spread(identity.entry, set(taken))
        if left is None or right is None or entry is None or len(left.binders) > sums.MAX_SUMS:
            continue
        count, remainder = divmod(len(left.binders) - len(right.binders), len(entry.binders) + 1)
        if count <= 0 or remainder:
            continue
        free = free_variables(goal.right)
        fixed = [
            Var(name)
            for name, domain in statement.types.items()
            if isinstance(domain, FinType) and domain == identity.domain and name in free
        ]
        cells = tuple(Var(_fresh("cell", taken)) for _ in range(count))
        for rows in combinations(fixed, count):
            if until is not None and time.monotonic() >= until:
                return []
            expanded = goal.right
            for row, cell in reversed(list(zip(rows, cells, strict=True))):
                weight = substitute(expanded, {row.name: cell})
                expanded = Sum(((cell, identity.domain),), identity.at(row, cell) * weight)
            rearranged = replace(statement, goal_term=Comparison(goal.left, "==", expanded))
            scripts = sum_scripts(rearranged, until, products_only=True)
            if scripts:
                return [
                    _contract(statement, identity, rows, expanded, str(script), taken)
                    for script in scripts
                ]
    return []


def _contract(
    statement: LeanStatement,
    identity: _Identity,
    rows: tuple[Var, ...],
    expanded: Any,
    rearrange: str,
    used: set[str],
) -> Script:
    chosen = set(used) | {name for name, _ in statement.hypotheses}
    single, row, col, weight, low, high, member, other, pair = (
        _fresh(stem, chosen)
        for stem in ("single", "row", "col", "weight", "lo", "hi", "member", "other", "bounds")
    )
    scope = {**statement.types, row: identity.domain, col: identity.domain}

    def text(term: Any, atomic: bool = False) -> str:
        return render_term(term, scope, mathlib=True, shadowed=statement.shadowed, atomic=atomic)

    bound = text(identity.domain.bound, atomic=True)
    entry = identity.at(Var(row), Var(col))
    scalar = number_type(entry, scope, mathlib=True)
    interval = f"{statement.qualified('Finset.Ico')} (0 : ℤ) {bound}"
    mem = statement.qualified("Finset.mem_Ico")
    diagonal, off = identity.diagonal, identity.off_diagonal
    steps = [
        f"have {single} ({row} : ℤ) ({low} : 0 ≤ {row}) ({high} : {row} < {bound}) "
        f"({weight} : ℤ → {scalar}) : (∑ {col} ∈ {interval}, {text(entry, True)} "
        f"* {weight} {col}) = {weight} {row} := by",
        f"  rw [{statement.qualified('Finset.sum_eq_single')} {row}]",
        f"  · rw [{diagonal} {row} {low} {high}, _root_.one_mul]",
        f"  · intro {col} {member} {other}",
        f"    have {pair} := {mem}.mp {member}",
        f"    rw [{off} {row} {low} {high} {col} {pair}.1 {pair}.2 (_root_.Ne.symm {other})] "
        "<;> simp",
        f"  · intro {other}",
        f"    exact ({other} ({mem}.mpr ⟨{low}, {high}⟩)).elim",
        "calc",
        f"  _ = {text(expanded)} := by",
        *(f"    {line}" for line in rearrange.splitlines()),
        "  _ = _ := by",
    ]
    contractions = ", ".join(
        f"{single} {lean_identifier(v.name)} (by omega) (by omega)" for v in rows
    )
    steps.append(f"    rw [{contractions}]")
    return Script("\n".join(steps), "by exchanging finite sums and keeping the identity's diagonal")


class IdentitySumStrategy:
    """Built-in ``TacticStrategy`` for contracting identity rows in finite tensor sums."""

    name = "identity-sums"

    def scripts(self, statement: Any, /, *, refuting: bool = False) -> list[Any]:
        if refuting or not getattr(statement, "mathlib", False):
            return []
        return identity_sum_scripts(statement)
