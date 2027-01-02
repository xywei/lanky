"""What checking each claim cost: seconds, and how much of its budget each checker used.

``lanky check FILE --report json`` prints this account (:data:`SCHEMA`, documented in
docs/check.md). Nothing is measured outside :func:`collecting`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["SCHEMA", "Costs", "collecting", "count", "document", "limits", "read", "spending"]

#: The name and version of the document's form.
SCHEMA = "lanky-cost/1"

#: What lanky's own work is counted under: printing, comparing, ordering the oracles.
OWN = "lanky"

_LOCK = threading.Lock()
_ACTIVE: list[Costs] = []


class _Frame:
    __slots__ = ("checker", "fact", "inner", "started")

    def __init__(self, fact: str | None, checker: str) -> None:
        self.fact = fact
        self.checker = checker
        self.started = time.perf_counter()
        self.inner = 0.0


class Costs:
    """The seconds and counts of one check, by fact and by checker."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        #: fact id -> checker -> its seconds and counts
        self.spent: dict[str, dict[str, dict[str, float]]] = {}
        #: owner -> seconds spent reading the claim into facts
        self.reading: dict[str, float] = {}
        self._frames: list[_Frame] = []

    def _bucket(self, fact: str, checker: str) -> dict[str, float]:
        return self.spent.setdefault(fact, {}).setdefault(checker, {"seconds": 0.0})

    def read(self, facts: list[Any], seconds: float) -> None:
        """Count the ``seconds`` it took to state ``facts``, under the claim they are of."""
        for fact in facts[:1]:
            owner = fact.owner or fact.id
            self.reading[owner] = self.reading.get(owner, 0.0) + seconds

    def account(self, file: str, ledger: Any) -> dict[str, Any]:
        """One file's entry of the document: its claims, the dearest first."""
        claims: dict[str, dict[str, Any]] = {}
        for fact in ledger:
            owner = fact.owner or fact.id
            claim = claims.setdefault(
                owner,
                {
                    "claim": owner,
                    "where": fact.where,
                    "seconds": self.reading.get(owner, 0.0),
                    "reading_seconds": _rounded(self.reading.get(owner, 0.0)),
                    "facts": [],
                },
            )
            checkers = self.spent.get(fact.id, {})
            seconds = sum(used["seconds"] for used in checkers.values())
            claim["seconds"] += seconds
            entry = {
                "id": fact.id,
                "status": fact.status.value,
                "by": fact.decided_by,
                "seconds": _rounded(seconds),
                "checkers": {
                    name: {key: _rounded(value) for key, value in used.items()}
                    for name, used in checkers.items()
                },
            }
            late = [
                *(fact.provenance.get("timed_out") or ()),
                *(fact.provenance.get("vacuity_timed_out") or ()),
            ]
            if late:
                entry["timed_out"] = late
            claim["facts"].append(entry)
        ordered = sorted(claims.values(), key=lambda claim: -claim["seconds"])
        for claim in ordered:
            claim["seconds"] = _rounded(claim["seconds"])
        return {
            "file": file,
            "seconds": _rounded(time.perf_counter() - self.started),
            "claims": ordered,
        }


def _rounded(value: float) -> float:
    return round(value, 4) if isinstance(value, float) else value


@contextmanager
def collecting() -> Iterator[Costs]:
    """Measure the checks made in the block."""
    costs = Costs()
    with _LOCK:
        _ACTIVE.append(costs)
    try:
        yield costs
    finally:
        with _LOCK:
            _ACTIVE.remove(costs)


def read(facts: list[Any], seconds: float) -> None:
    """Count the ``seconds`` it took to state ``facts``, where a check is measured."""
    if _ACTIVE:
        _ACTIVE[-1].read(facts, seconds)


@contextmanager
def spending(checker: str = OWN, fact: str | None = None) -> Iterator[None]:
    """Count the block's seconds under ``checker``, less those of a block inside it.

    Without ``fact`` they are of the fact the enclosing block is about.
    """
    costs = _ACTIVE[-1] if _ACTIVE else None
    if costs is None:
        yield
        return
    with _LOCK:
        outer = costs._frames[-1] if costs._frames else None
        frame = _Frame(fact if fact is not None or outer is None else outer.fact, checker)
        costs._frames.append(frame)
    try:
        yield
    finally:
        whole = time.perf_counter() - frame.started
        with _LOCK:
            costs._frames.remove(frame)
            if outer is not None:
                outer.inner += whole
            if frame.fact is not None:
                costs._bucket(frame.fact, checker)["seconds"] += whole - frame.inner


def count(checker: str, **amounts: int) -> None:
    """Add to what ``checker`` used on the fact being checked: ``count("lean", attempts=1)``."""
    if not _ACTIVE:
        return
    with _LOCK:
        costs = _ACTIVE[-1] if _ACTIVE else None
        if costs is None or not costs._frames or costs._frames[-1].fact is None:
            return
        used = costs._bucket(costs._frames[-1].fact, checker)
        for name, amount in amounts.items():
            used[name] = used.get(name, 0) + amount


def limits() -> dict[str, dict[str, Any]]:
    """The limits this check ran under, of each oracle that has a ``limits()`` to say so."""
    from lanky.plugins import registry

    out: dict[str, dict[str, Any]] = {}
    for oracle in registry.sorted_oracles():
        said = getattr(oracle, "limits", None)
        if callable(said):
            try:
                out[oracle.name] = dict(said())
            except ValueError as exc:  # a limit in the environment that is no number
                out[oracle.name] = {"error": str(exc)}
    return out


def document(files: list[dict[str, Any]]) -> dict[str, Any]:
    """The whole account, as ``--report json`` prints it."""
    return {"schema": SCHEMA, "limits": limits(), "files": files}
