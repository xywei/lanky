"""Core ledger data types: ``Status``, ``Fact``, ``Support``, and ``fact_id``."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

FAITHFUL = "faithful"


def fact_id(
    kind: str,
    owner: str,
    module: str | None = None,
    line: int | None = None,
    detail: str = "",
) -> str:
    """Build a fact id that names a definition rather than only a name."""
    name = f"{module}.{owner}" if module else owner
    at = f"@{line}" if line is not None else ""
    suffix = f":{detail}" if detail else ""
    return f"{kind}:{name}{at}{suffix}"


class Status(enum.Enum):
    """How strongly a :class:`Fact` is established."""

    TESTED = "tested"
    CHECKED = "runtime-checked"
    DECIDED = "decided"
    PROVED = "proved"
    CERTIFIED = "certified"
    ASSUMED = "assumed"
    REFUTED = "refuted"


@dataclass(frozen=True)
class Fact:
    """A single entry in the ledger."""

    id: str
    kind: str
    statement: str
    term: object | None = None
    status: Status = Status.ASSUMED
    decided_by: str | None = None
    provenance: dict = field(default_factory=dict)
    where: str = ""
    owner: str = ""
    rests_on: tuple[str, ...] = ()
    # Source objects are transient during file import. Keep their actual terms alongside
    # the IDs so the prover can state a recurrence over exactly the same opaque function.
    opaque_premises: tuple[tuple[str, str, Any], ...] = field(default=(), compare=False, repr=False)

    def __post_init__(self) -> None:
        """Keep ``rests_on`` a tuple of ids, and refuse anything else in it."""
        rests_on = self.rests_on
        if isinstance(rests_on, str):
            raise TypeError(
                f"{self.id}: rests_on is a tuple of fact ids, and a single id is "
                f"written ({rests_on!r},)"
            )
        rests_on = tuple(rests_on)
        for entry in rests_on:
            if not isinstance(entry, str):
                raise TypeError(
                    f"{self.id}: rests_on names facts by id, a string, and "
                    f"{entry!r} is a {type(entry).__name__}"
                )
        object.__setattr__(self, "rests_on", rests_on)

    @property
    def is_vacuous(self) -> bool:
        """Whether an oracle has shown that nothing is ever at stake in this fact."""
        return bool(self.provenance.get("vacuous"))

    @property
    def is_heuristic(self) -> bool:
        """Whether the oracle that settled this fact is of the ``heuristic`` trust class."""
        return self.provenance.get("trust_class") == "heuristic"

    @property
    def is_cited(self) -> bool:
        """Whether this fact is a claim taken on a source, ``@claim(cite=...)``."""
        return self.kind in ("cited", "axiom")

    @property
    def is_condition(self) -> bool:
        """Whether this fact is a ``@condition``'s row: whether its conditions can hold."""
        return self.kind == "condition"

    @property
    def is_reading(self) -> bool:
        """Whether this fact says that a claim's term computes what its annotations do."""
        return self.kind == FAITHFUL

    def with_status(
        self,
        status: Status,
        decided_by: str | None = None,
        **provenance: Any,
    ) -> Fact:
        """A copy of this fact with a new status and merged provenance."""
        return replace(
            self,
            status=status,
            decided_by=decided_by if decided_by is not None else self.decided_by,
            provenance={**self.provenance, **provenance},
        )

    def to_dict(self) -> dict:
        """A JSON-ready dictionary; the term is rendered to text."""
        from lanky.terms import render

        return {
            "id": self.id,
            "kind": self.kind,
            "statement": self.statement,
            "term": None if self.term is None else render(self.term),
            "status": self.status.value,
            "decided_by": self.decided_by,
            "provenance": self.provenance,
            "where": self.where,
            "owner": self.owner,
            "rests_on": list(self.rests_on),
        }


@dataclass(frozen=True)
class Support:
    """What one fact is worth in a ledger, once what it rests on is counted."""

    effective: Status
    under: tuple[str, ...]
    heuristic: bool = False

    @property
    def text(self) -> str:
        """What the fact is worth as the table prints it: ``decided (heuristic)``, say."""
        return self.effective.value + (" (heuristic)" if self.heuristic else "")


_WHO = {
    "lean": "Lean",
    "cas": "SymPy",
    "polynomials": "exact algebra",
    "egraph": "e-graph",
}
