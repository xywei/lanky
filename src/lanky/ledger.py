"""The ledger of facts."""

from __future__ import annotations

import enum
import os
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from lanky.deadline import ON_WRITTEN_PROOF, TIMED_OUT

if TYPE_CHECKING:
    from fractions import Fraction

__all__ = [
    "FAITHFUL",
    "Fact",
    "Ledger",
    "Status",
    "Support",
    "fact_id",
    "sides",
    "statement_lines",
    "wrap",
]

#: The kind of the fact that says a claim's term computes what its annotations
#: compute (see :mod:`lanky.faithful`).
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


#: How much evidence each status represents; ``REFUTED`` is off the ladder.
STATUS_STRENGTH: dict[Status, int] = {
    Status.REFUTED: -1,
    Status.ASSUMED: 0,
    Status.TESTED: 1,
    Status.CHECKED: 2,
    Status.DECIDED: 3,
    Status.PROVED: 4,
    Status.CERTIFIED: 5,
}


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


class Ledger:
    """An ordered collection of facts, keyed by id."""

    def __init__(self, facts: Any = ()) -> None:
        self._facts: dict[str, Fact] = {}
        self._circles: frozenset[str] | None = None
        #: The claims of the file that ``--only`` left out, by name.
        self.left_out: list[str] = []
        for fact in facts:
            self.add(fact)

    def add(self, fact: Fact) -> Fact:
        """Add a fact, or replace the one with the same id, keeping its place."""
        self._facts[fact.id] = fact
        self._circles = None
        return fact

    def __iter__(self) -> Any:
        """Iterate the facts in insertion order."""
        return iter(self._facts.values())

    def __len__(self) -> int:
        """The number of facts."""
        return len(self._facts)

    def __getitem__(self, fact_id: str) -> Fact:
        """The fact with this id."""
        return self._facts[fact_id]

    def __contains__(self, fact_id: object) -> bool:
        """Whether a fact with this id is in the ledger."""
        return fact_id in self._facts

    def by_status(self, status: Status) -> tuple[Fact, ...]:
        """Every fact with this status, in order."""
        return tuple(fact for fact in self if fact.status is status)

    def vacuous(self) -> tuple[Fact, ...]:
        """Every fact shown vacuous (see :attr:`Fact.is_vacuous`), in order."""
        return tuple(fact for fact in self if fact.is_vacuous)

    def duplicated(self) -> tuple[Fact, ...]:
        """Every fact whose id another claim had as well, in order."""
        return tuple(fact for fact in self if fact.provenance.get("duplicate_claims"))

    def counts(self) -> dict[str, int]:
        """How many facts of each status, for a one-line summary."""
        out: dict[str, int] = {}
        for fact in self:
            out[fact.status.value] = out.get(fact.status.value, 0) + 1
        return out

    # {{{ what a fact rests on

    def _reached(self, rests_on: tuple[str, ...]) -> list[str]:
        """Every id reachable from ``rests_on`` along ``rests_on``, each once, in order."""
        reached: list[str] = []
        seen: set[str] = set()
        pending = list(reversed(rests_on))
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            reached.append(current)
            fact = self._facts.get(current)
            if fact is not None:
                pending.extend(reversed(fact.rests_on))
        return reached

    def _on_circles(self) -> frozenset[str]:
        """The ids of the facts that rest, through some chain, on themselves."""
        if self._circles is not None:
            return self._circles
        graph = {
            fact_id: tuple(entry for entry in fact.rests_on if entry in self._facts)
            for fact_id, fact in self._facts.items()
        }
        index: dict[str, int] = {}
        low: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        circles = {fact_id for fact_id, entries in graph.items() if fact_id in entries}
        for root in graph:
            if root in index:
                continue
            index[root] = low[root] = len(index)
            stack.append(root)
            on_stack.add(root)
            work = [(root, iter(graph[root]))]
            while work:
                node, entries = work[-1]
                for entry in entries:
                    if entry not in index:
                        index[entry] = low[entry] = len(index)
                        stack.append(entry)
                        on_stack.add(entry)
                        work.append((entry, iter(graph[entry])))
                        break
                    if entry in on_stack:
                        low[node] = min(low[node], index[entry])
                else:
                    work.pop()
                    if work:
                        parent = work[-1][0]
                        low[parent] = min(low[parent], low[node])
                    if low[node] == index[node]:
                        component = []
                        while True:
                            member = stack.pop()
                            on_stack.discard(member)
                            component.append(member)
                            if member == node:
                                break
                        if len(component) > 1:
                            circles.update(component)
        self._circles = frozenset(circles)
        return self._circles

    def support(self, fact: Fact | str) -> Support:
        """What a fact is worth here, given what it rests on (see :class:`Support`)."""
        if isinstance(fact, str):
            fact = self._facts[fact]
        # A compiler can identify the checks that dominate this execution point.
        # Another claim using the same prerequisite has to supply its own scope.
        passed = frozenset(fact.provenance.get("passed_runtime_checks", ()))

        def scoped_status(entry: Fact) -> Status:
            if (
                entry.status is Status.ASSUMED
                and entry.id in passed
                and entry.provenance.get("runtime_check") is True
            ):
                return Status.CHECKED
            return entry.status

        reached = self._reached(fact.rests_on)
        circles = self._on_circles()
        circular = {current for current in reached if current in circles}
        under: list[str] = []
        weakest, heuristic = scoped_status(fact), fact.is_heuristic
        for current in reached:
            held = self._facts.get(current)
            status = Status.ASSUMED if held is None else scoped_status(held)
            if held is None or status in (Status.ASSUMED, Status.REFUTED) or current in circular:
                under.append(current)
            settled_by_heuristic = held is not None and held.is_heuristic
            if (STATUS_STRENGTH[status], not settled_by_heuristic) < (
                STATUS_STRENGTH[weakest],
                not heuristic,
            ):
                weakest, heuristic = status, settled_by_heuristic
        if circular and STATUS_STRENGTH[weakest] > STATUS_STRENGTH[Status.ASSUMED]:
            weakest, heuristic = Status.ASSUMED, False
        return Support(effective=weakest, under=tuple(under), heuristic=heuristic)

    def _label(self, fact_id: str, owners: Counter, missing: dict[str, str]) -> str:
        """How the table names a fact another one rests on."""
        fact = self._facts.get(fact_id)
        if fact is None:
            return missing.get(fact_id, fact_id)
        if not fact.owner or owners[(fact.is_reading, fact.owner)] != 1:
            # a plugin may name such a fact shortly, ``assume('n % 4 == 0')``
            provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
            label = provenance.get("label")
            return label if isinstance(label, str) and label else fact_id
        return f"{FAITHFUL}:{fact.owner}" if fact.is_reading else fact.owner

    # }}}

    def to_dicts(self) -> list[dict]:
        """Every fact as a JSON-ready dictionary, with what it is worth here."""
        out = []
        for fact in self:
            support = self.support(fact)
            out.append(
                {
                    **fact.to_dict(),
                    "effective": support.effective.value,
                    "effective_heuristic": support.heuristic,
                    "under": list(support.under),
                }
            )
        return out

    def to_json(self, indent: int = 2) -> str:
        """The ledger as JSON text: :meth:`to_dicts`, dumped."""
        import json

        return json.dumps(self.to_dicts(), indent=indent, default=str)

    def _status_cell(
        self, fact: Fact, support: Support, owners: Counter, missing: dict[str, str]
    ) -> str:
        """The status column of one row: the status, its marks, and what it is under."""
        cell = _status_word(fact)
        if fact.is_cited:
            cell += " (cited)"
        if fact.is_heuristic:
            cell += " (heuristic)"
        if fact.is_vacuous:
            cell += " (vacuous)"
        if support.under:
            cell += " under " + ", ".join(
                self._label(entry, owners, missing) for entry in support.under
            )
        return cell

    def render(self, width: int = 100, *, columns: int | None = None) -> str:
        """A fixed-width table: status, decider, location, and statement."""
        facts = list(self)
        if not facts:
            return "ledger is empty"
        locations = _locations(facts)
        owners = Counter((fact.is_reading, fact.owner) for fact in facts)
        supports = [self.support(fact) for fact in facts]
        missing = _missing_claim_labels(
            {entry for support in supports for entry in support.under if entry not in self._facts},
            {self._label(fact.id, owners, {}) for fact in facts},
        )
        weaker = any(
            support.effective is not fact.status or support.heuristic is not fact.is_heuristic
            for fact, support in zip(facts, supports, strict=True)
        )
        cells = [
            (
                self._status_cell(fact, support, owners, missing),
                *((support.text,) if weaker else ()),
                fact.decided_by or "-",
                locations[index] or "-",
                fact.owner or "-",
            )
            for index, (fact, support) in enumerate(zip(facts, supports, strict=True))
        ]
        headers = (
            "status",
            *(("effective",) if weaker else ()),
            "by",
            "where",
            "owner",
            "statement",
        )
        widths = [
            max(len(headers[i]), max(len(row[i]) for row in cells)) for i in range(len(headers) - 1)
        ]
        if columns is not None:
            left = columns - sum(widths) - 2 * len(widths)
            width = min(max(left, NARROWEST), WIDEST)
        statements = [statement_lines(fact, width) for fact in facts]
        widths.append(
            max(len(headers[-1]), max(len(line) for lines in statements for line in lines))
        )
        lines = [
            "  ".join(h.upper().ljust(w) for h, w in zip(headers, widths, strict=True)).rstrip(),
            "  ".join("-" * w for w in widths),
        ]
        indent = sum(widths[:-1]) + 2 * len(widths[:-1])
        for row, (first, *more) in zip(cells, statements, strict=True):
            lines.append(
                "  ".join(
                    cell.ljust(w) for cell, w in zip((*row, first), widths, strict=True)
                ).rstrip()
            )
            lines += [" " * indent + line for line in more]
        counts = Counter(_status_word(fact) for fact in facts)
        summary = ", ".join(f"{n} {name}" for name, n in sorted(counts.items()))
        vacuous = len(self.vacuous())
        if vacuous:
            summary += f"; {vacuous} vacuous"
        lines += ["", f"{len(self)} facts: {summary}"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """The answer in words, a line for each claim (see :meth:`sentence`)."""
        lines = [self.sentence(fact) for fact in self if not fact.is_reading]
        return "\n".join(lines) or "nothing to check"

    def sentence(self, fact: Fact) -> str:
        """One plain line for a fact: it holds and who checked it, or where it breaks."""
        said = self._said(fact)
        if fact.provenance.get("duplicate_claims"):
            said += " Another claim of the same name was not checked."
        return f"{self._name(fact)} {said}{self._late(fact, said)}"

    def _late(self, fact: Fact, said: str) -> str:
        """What a clock stopped on ``fact``, after ``said``; empty for nothing, or a refutation."""
        if fact.status is Status.REFUTED:
            return ""
        entries = list(fact.provenance.get("timed_out") or ())
        if TIMED_OUT in said:  # the line of its written proof says it already
            entries = [entry for entry in entries if not str(entry).endswith(ON_WRITTEN_PROOF)]
        reading = self._facts.get(str(fact.provenance.get("faithful")))
        if reading is not None:
            entries += reading.provenance.get("timed_out") or ()
        line = ""
        if entries:
            line += f" {_named_late(entries)} {TIMED_OUT}."
        vacuity = fact.provenance.get("vacuity_timed_out")
        if vacuity:
            line += f" {_named_late(vacuity)} {TIMED_OUT} on whether its conditions can be met."
        return line

    def _name(self, fact: Fact) -> str:
        """What a line calls a fact: its owner, and its statement where the owner has several."""
        name = _short(fact.owner)
        if not name:
            return _one_line(fact.statement)
        same = [other for other in self if not other.is_reading and _short(other.owner) == name]
        return name if len(same) < 2 else f"{name} ({_one_line(fact.statement)})"

    def _said(self, fact: Fact) -> str:
        """What the line says after the name. It says ``holds`` only for what was proved, or
        decided by a method that cannot be wrong, with all it rests on.
        """
        said = fact.provenance
        if fact.status is Status.REFUTED:
            from lanky.definitions import rounded_pi

            instead = rounded_pi(fact.term)
            if _breaks_at(fact):
                broken = f"is false: {_broken(fact)}."
            else:
                broken = _refused_because(said)
            more = instead or said.get("repair")
            return f"{broken} {more}" if more else broken
        if said.get("unfaithful"):
            reading = self._facts.get(str(said.get("faithful")))
            point = reading.provenance.get("counterexample") if reading is not None else None
            at = f" at {_point(point)}" if isinstance(point, dict) and point else ""
            return f"is not settled: lanky misreads it{at}."
        if fact.is_vacuous:
            return "says nothing: no input meets its conditions."
        if fact.is_cited:
            return "is taken from its source, not proved."
        unmet = said.get("unsatisfied") or said.get("goal_unreached")
        if fact.is_condition:
            met = fact.status is Status.TESTED and not unmet
            return "can be met." if met else "is not met by any input tried here."
        refused = said.get("tactic_refused")
        if isinstance(refused, dict):
            return f"is not proved: {_one_line(refused.get('reason') or 'its script is refused')}."
        who = _WHO.get(str(fact.decided_by), str(fact.decided_by))
        done = {Status.DECIDED: f"{who} decided it"}.get(fact.status, f"{who} proved it")
        proof = said.get("proof")
        proof = proof if isinstance(proof, dict) else {}
        proved = fact.status in (Status.PROVED, Status.CERTIFIED)
        if proof.get("closed") is False and not proved:
            return f"is not proved: {_failed_step(proof)}."
        left_open = ", ".join(map(str, proof.get("holes") or ()))
        if left_open and not proved:
            return f"is not proved: its proof is left open at {left_open}."
        if said.get("semantics_disagreement"):
            point = said.get("semantics_counterexample")
            at = f" at {_point(point)}" if isinstance(point, dict) and point else ""
            return f"is not settled: {done}, but in Python it breaks{at}."
        if fact.is_heuristic:
            if fact.decided_by == "cas":
                return "is not proved: SymPy simplifies it to true."
            return f"is not proved: {who} agrees with it, which is no proof."
        if said.get("semantics_undecided"):
            return "is not settled: Python has no answer at any input tried here."
        open_facts = self._not_established(fact)
        if open_facts:
            return f"is not settled: it rests on {open_facts}."
        if proved or fact.status is Status.DECIDED:
            if said.get("proved_at_release"):
                done += " when this version was made"
            if any(entry.status in (Status.ASSUMED, Status.CHECKED) for entry in self._used(fact)):
                done += ", given what the program checks when it runs"
            if unmet:
                done += ", but no input tried here meets its conditions"
            if proof.get("closed") is False:
                done += f", but not by the proof written here: {_failed_step(proof)}"
            elif left_open:
                done += f", but the proof written here is left open at {left_open}"
            return f"holds: {done}."
        if unmet:
            return "is not proved: no input tried here meets its conditions."
        if fact.status is Status.CHECKED:
            return "is not proved: it is checked when the program runs."
        valid = said.get("valid")
        if fact.status is Status.TESTED and valid:
            points = f"all {valid} points" if valid != 1 else "the one point"
            if said.get("too_long"):
                return f"is not settled: too long to expand here, but true at {points} tried here."
            why = f"{said['release_refused']}, but it is " if said.get("release_refused") else ""
            line = f"is not proved: {why}true at {points} tried here."
            return f"{line} {said['repair']}" if said.get("repair") else line
        if fact.status is Status.TESTED:
            return "is not proved: it was only tried on numbers."
        unknown = _unknown(fact)
        if unknown:
            at = f" ({fact.where})" if fact.where else ""
            return f"is not settled{at}: {unknown}{'' if unknown.endswith('?') else '.'}"
        if proof.get("closed") is None and proof.get("said"):
            return f"is not proved: {_one_line(proof['said'])}."
        return "is not settled: nothing here could prove it or try it."

    def _used(self, fact: Fact) -> list[Fact]:
        """The facts of this ledger that ``fact`` rests on, but for readings and conditions."""
        reached = [self._facts[entry] for entry in self._reached(fact.rests_on) if entry in self]
        return [held for held in reached if not held.is_reading and not held.is_condition]

    def _not_established(self, fact: Fact) -> str:
        """What keeps ``fact`` from holding though its own row is settled; empty for nothing."""
        under = self.support(fact).under
        if any(entry in self and self._facts[entry].is_reading for entry in under):
            return "Lean's reading of it, which could not be compared with Python's here"
        # a fact assumed and not in ``under`` is one the program checks before this one counts
        names = [entry for entry in under if entry not in self._facts]
        names += [
            held.id
            for held in self._used(fact)
            if held.id in under
            or held.is_heuristic
            or held.status not in (*_SETTLED, Status.ASSUMED, Status.CHECKED)
        ]
        if not names:
            return ""
        missing = _missing_claim_labels({name for name in names if name not in self}, set())
        said = _joined(
            [
                self._name(self._facts[name]) if name in self else missing.get(name, name)
                for name in names
            ]
        )
        return f"{said}, which {'is' if len(names) == 1 else 'are'} not proved here"


#: The statuses that let another fact hold.
_SETTLED = (Status.DECIDED, Status.PROVED, Status.CERTIFIED)

#: What a line calls who checked a fact.
_WHO = {
    "lean": "Lean",
    "cas": "SymPy",
    "polynomials": "exact algebra",
    "egraph": "e-graph",
}


def _short(owner: str) -> str:
    """An owner without the function it was defined in."""
    return owner.rsplit("<locals>.", 1)[-1]


def _breaks_at(fact: Fact) -> bool:
    point = fact.provenance.get("counterexample")
    return isinstance(point, dict) and bool(point or sides(fact.term, point))


def _broken(fact: Fact) -> str:
    """Where a refuted fact breaks, with the numbers that break it."""
    point = fact.provenance["counterexample"]
    return sides(fact.term, point) or f"it breaks at {_point(point)}"


#: How long a reason may be before a line keeps only its first sentence.
_REASON = 200


def _refused_because(said: dict) -> str:
    """What the line says of a fact a plugin refuted: its reason, and the witness."""
    import re

    lines = [] if "counterexample" in said else str(said.get("reason") or "").splitlines()
    reason = _one_line(next((line for line in lines if line.strip()), ""))
    reason = re.sub(r"^\w*(Error|Exception): ", "", reason)
    if len(reason) > _REASON:
        reason = re.split(r"(?<=[.;]) ", reason, maxsplit=1)[0]
        if len(reason) > _REASON:
            reason = reason[:_REASON].rsplit(" ", 1)[0] + " ..."
    if not reason.endswith("..."):
        reason = reason.rstrip(".;")
    witness = said.get("witness")
    given = witness is not None and str(witness) not in ("", "()", "[]", "{}")
    numbers = re.findall(r"-?\d+", str(witness))
    if given and not (numbers and set(numbers) <= set(re.findall(r"-?\d+", reason))):
        at = _point(witness) if isinstance(witness, dict) else _one_line(witness)
        reason = f"{reason}, at {at}" if reason else f"it breaks at {at}"
    if not reason:
        return "is false."
    return f"is false: {reason}" + ("" if reason.endswith("...") else ".")


def _unknown(fact: Fact) -> str:
    """What to do about a name in the claim that nothing defines; empty for none."""
    from lanky.mistakes import unknown_names

    if fact.status is not Status.ASSUMED or fact.kind != "claim" or fact.term is None:
        return ""
    try:
        return unknown_names(fact.term)
    except Exception:  # noqa: BLE001 - a line of help is never worth failing a report over
        return ""


def _named_late(entries: list[str]) -> str:
    """The checkers of ``timed_out`` entries, as the start of a sentence."""
    names = dict.fromkeys(str(entry).split(":", 1)[0] for entry in entries)
    line = " and ".join(
        _WHO.get(name, "its reading" if name == "python" else name) for name in names
    )
    return line[:1].upper() + line[1:]


def _failed_step(proof: dict) -> str:
    """The first step of a written proof that fails, with its line and its numbers."""
    failures = [entry for entry in proof.get("failures") or () if isinstance(entry, dict)]
    if not failures:
        return f"its proof at {proof.get('where')} does not hold"
    first = failures[0]
    said = _one_line(first.get("headline") or "its proof does not hold")
    said += f" ({first.get('where') or proof.get('where')})"
    lines = first.get("lines") or ()
    if first.get("kind") in ("false", "raised") and lines:
        said += f". {_one_line(lines[0])}"
    return said.rstrip(".")


def sides(term: Any, point: Any) -> str:
    """The two sides of a claim at the point that breaks it, where it applies a function."""
    from lanky.terms import (
        Comparison,
        Elementary,
        Forall,
        OpaqueCall,
        Term,
        evaluate,
        exact_reading,
        free_variables,
        init_args,
    )
    from lanky.terms import render as shown

    goal = term.body if isinstance(term, Forall) else term
    if not isinstance(goal, Comparison) or not isinstance(point, dict):
        return ""

    def applied(node: Any) -> bool:
        if isinstance(node, tuple):
            return any(map(applied, node))
        return isinstance(node, Elementary | OpaqueCall) or (
            isinstance(node, Term) and applied(init_args(node))
        )

    if not applied(goal):
        return ""
    both = (goal.left, goal.right)
    for reading in (exact_reading, nullcontext):  # a function of the user's may have floats only
        try:
            with reading():
                values = [_middle(evaluate(side, dict(point))) for side in both]
            break
        except Exception:  # noqa: BLE001 - a line of help is never worth failing a report over
            continue
    else:
        return ""
    digits = 6 if _decimal(values[0], 6) != _decimal(values[1], 6) else 17
    if _decimal(values[0], 17) == _decimal(values[1], 17) and goal.operator != "!=":
        return ""  # they differ by less than 17 digits show
    said = " and ".join(
        f"{shown(side)} is {_decimal(value, digits)}"
        for side, value in zip(both, values, strict=True)
        if applied(side) or free_variables(side)
    )
    return f"at {_point(point)}, {said}" if point else said


def _middle(value: Any) -> Fraction:
    """A real number, or the middle of the enclosure the tester has of it."""
    from fractions import Fraction

    from lanky.intervals import Interval

    return Fraction((value.lo + value.hi) / 2 if isinstance(value, Interval) else value)


def _decimal(value: Fraction, digits: int) -> str:
    """``value`` to so many digits, also past those a float has."""
    if digits < 16:
        return f"{float(value):.{digits}g}"
    from decimal import Decimal, localcontext

    with localcontext(prec=digits + 5):
        return f"{Decimal(value.numerator) / Decimal(value.denominator):.{digits}g}"


def _status_word(fact: Fact) -> str:
    """A status as the table and its summary print it."""
    released = fact.status is Status.PROVED and fact.provenance.get("proved_at_release")
    return "proved at release" if released else fact.status.value


def _point(values: dict) -> str:
    """``x = -7/3 and n = 2``: the inputs of a counterexample."""
    return _joined([f"{name} = {value}" for name, value in values.items()])


def _joined(parts: list[str]) -> str:
    """``a, b and c``."""
    return parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"


def _locations(facts: list[Fact]) -> list[str]:
    """The ``where`` column, disambiguated where two files share a basename."""
    by_where: dict[str, set[str]] = {}
    for fact in facts:
        path = fact.provenance.get("path")
        if fact.where and path:
            by_where.setdefault(fact.where, set()).add(str(path))
    out = []
    for fact in facts:
        path = fact.provenance.get("path")
        if path and len(by_where.get(fact.where, ())) > 1:
            parent = os.path.basename(os.path.dirname(str(path)))
            out.append(f"{parent}/{fact.where}" if parent else fact.where)
        else:
            out.append(fact.where)
    return out


def _missing_claim_labels(identifiers: set[str], occupied: set[str]) -> dict[str, str]:
    """Shorten only canonical claim IDs; never guess plugin-specific IDs."""
    import re

    pattern = r"claim:([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)@([1-9][0-9]*)"
    parsed = {
        key: match.groups()
        for key in identifiers
        if (match := re.fullmatch(pattern, key)) is not None
    }
    occupied = occupied | (identifiers - parsed.keys())
    names = Counter(name.rsplit(".", 1)[-1] for name, _line in parsed.values())
    qualified = Counter(name for name, _line in parsed.values())
    result = {}
    for key, (name, line) in parsed.items():
        short = name.rsplit(".", 1)[-1]
        if names[short] == 1 and short not in occupied:
            label = short
        elif qualified[name] == 1 and name not in occupied:
            label = name
        else:
            label = f"{name}@{line}"
        result[key] = label if label not in occupied else key
    return result


def statement_lines(fact: Fact, width: int = 100) -> list[str]:
    """A fact's statement as the table prints it: whole, in lines of ``width`` at most."""
    text = _one_line(fact.statement)
    more = [line for line in (_proof_line(fact), _printer_line(fact)) if line]
    if len(text) <= width:
        return [text, *(line for extra in more for line in wrap(extra, width))]
    parts = _sequent_parts(fact)
    if parts is None:
        lines = wrap(text, width)
    else:
        lines = []
        for part, indent in parts:
            lines += wrap(part, width, indent=indent)
    for extra in more:
        lines += wrap(extra, width)
    return lines


def _printer_line(fact: Fact) -> str | None:
    """``trusts how lanky prints line_taylor, ...``: what a fact's citations trust; or ``None``."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    printed = provenance.get("lean_restated_by_printer")
    if isinstance(printed, str):
        printed = [printed]
    if not isinstance(printed, list | tuple):
        return None
    names = [str(name) for name in dict.fromkeys(printed) if str(name).strip()]
    if not names:
        return None
    said = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"trusts how lanky prints {said}, which Lean did not prove in this check"


def _proof_line(fact: Fact) -> str | None:
    """``by its proof, file.py:41-48: ...``, for a claim its written proof proved."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    proof = provenance.get("proof")
    if not isinstance(proof, dict):
        return None
    summary = proof.get("summary")
    where = proof.get("where") or ""
    if proof.get("closed") == "holes":
        holes = ", ".join(str(hole) for hole in proof.get("holes") or ())
        said = f"its proof, {where}: {summary}" if summary else f"its proof, {where}"
        return f"{said}; left open at {holes}, assumed there" if holes else said
    if proof.get("closed") is not True:
        return None
    return f"by its proof, {where}: {summary}" if summary else f"by its proof, {where}"


def _one_line(text: str) -> str:
    """``text`` with every run of whitespace, newlines included, one space."""
    return " ".join(str(text).split())


def _sequent_parts(fact: Fact) -> list[tuple[str, str]] | None:
    """A theorem's statement a part to a line, with each part's indent; ``None`` for none."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    sequent = provenance.get("sequent")
    if not isinstance(sequent, dict):
        return None
    variables = sequent.get("variables")
    hypotheses = sequent.get("hypotheses")
    goal = sequent.get("goal")
    if not (
        isinstance(variables, str)
        and isinstance(goal, str)
        and isinstance(hypotheses, list | tuple)
        and all(
            isinstance(entry, list | tuple)
            and len(entry) == 2
            and all(isinstance(item, str) for item in entry)
            for entry in hypotheses
        )
    ):
        return None
    head = sequent.get("head")
    if isinstance(head, str) and head:
        # a condition's row: what it says can hold, a part to a line
        parts = [(f"{head}: {_one_line(variables)}" if variables else f"{head}:", "  ")]
        parts += [(f"| {name}: {_one_line(text)}", "    ") for name, text in hypotheses]
        return parts
    under = sequent.get("under")
    own = sequent.get("own")
    if isinstance(under, str) and isinstance(own, dict):
        # a theorem in a with block: the condition by its name, then its own
        # parts, as the file states them
        own_variables = own.get("variables")
        own_hypotheses = own.get("hypotheses")
        if isinstance(own_variables, str) and _named_texts(own_hypotheses):
            head = f"under {_one_line(under)}:"
            if own_variables:
                head += f" {_one_line(own_variables)}"
            parts = [(head, "  ")]
            parts += [(f"| {name}: {_one_line(text)}", "    ") for name, text in own_hypotheses]
            parts.append((f"|- {_one_line(goal)}", "    "))
            return parts
    if not variables and not hypotheses:
        return None
    parts = [(_one_line(variables), "  ")] if variables else []
    parts += [(f"| {name}: {_one_line(text)}", "    ") for name, text in hypotheses]
    parts.append((f"|- {_one_line(goal)}", "    "))
    return parts


def _named_texts(entries: Any) -> bool:
    """Whether ``entries`` is a list of ``[name, text]`` pairs of strings."""
    return isinstance(entries, list | tuple) and all(
        isinstance(entry, list | tuple)
        and len(entry) == 2
        and all(isinstance(item, str) for item in entry)
        for entry in entries
    )


#: The narrowest and the widest the statement column is made to fit a terminal
#: (see :meth:`Ledger.render`).
NARROWEST = 40
WIDEST = 100

#: The words a long statement is broken before, so that a line starts with them.
_CONNECTIVES = frozenset({"and", "or"})

#: The comparisons a long statement may be broken before, outside a guard.
_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})


def wrap(text: str, width: int, indent: str = "  ") -> list[str]:
    """``text`` in lines of ``width`` characters at most, the lines after the first indented."""
    depths, guarded = _structure(text)
    lines: list[str] = []
    lead = ""
    start = 0
    while len(lead) + len(text) - start > width:
        cut = _break_at(text, depths, guarded, start, max(width - len(lead), 1))
        if cut is None:
            break
        lines.append(lead + text[start:cut])
        lead = indent + "  " * depths[cut]
        start = cut + 1
    lines.append(lead + text[start:])
    return lines


def _structure(text: str) -> tuple[list[int], list[bool]]:
    """How many brackets each character of ``text`` is inside, and whether it is in a guard."""
    depths: list[int] = []
    guarded: list[bool] = []
    open_at: set[int] = set()
    depth = 0
    word_start = True
    for position, char in enumerate(text):
        if char in ")]}":
            depth = max(depth - 1, 0)
            open_at = {level for level in open_at if level <= depth}
        if word_start and char != " ":
            word = text[position:].split(" ", 1)[0]
            if word == "where":
                open_at.add(depth)
        depths.append(depth)
        guarded.append(depth in open_at)
        if char in "([{":
            depth += 1
        word_start = char == " "
        if (
            char == "."
            and depth in open_at
            and (position + 1 == len(text) or text[position + 1] == " ")
        ):
            open_at.discard(depth)
    return depths, guarded


def _break_at(
    text: str, depths: list[int], guarded: list[bool], start: int, room: int
) -> int | None:
    """Where to break ``text`` after ``start`` for a line of ``room`` characters; ``None`` for
    none.
    """
    end = len(text)
    spaces = [
        (position, depths[position]) for position in range(start + 1, end) if text[position] == " "
    ]
    fitting = [(p, depth) for p, depth in spaces if p - start <= room]
    if not fitting:
        return spaces[0][0] if spaces else None
    tiers = ((room // 3, room // 6), (room // 3, 0), (room // 6, 0))
    for level in sorted({depth for _, depth in fitting}):
        for floor, widow in tiers:
            candidates = [
                p
                for p, depth in fitting
                if depth == level and p - start >= floor and end - p - 1 >= widow
            ]
            if candidates:
                seams = {p: _seam(text, p, guarded[p]) for p in candidates}
                best = min(seams.values())
                return [p for p in candidates if seams[p] == best][-1]
    return fitting[-1][0]


def _seam(text: str, position: int, guarded: bool = False) -> int:
    """How good a place to break the space at ``position`` is: 0 the best, 2 the worst."""
    before = text[:position].rsplit(" ", 1)[-1]
    after = text[position + 1 :].split(" ", 1)[0]
    if after in _CONNECTIVES:
        return 2 if guarded else 0
    if len(before) > 1 and before.endswith((":", ".")):
        return 0
    if after in _COMPARISONS:
        return 2 if guarded else 1
    return 1 if after in ("where", "for") or before.endswith(",") else 2
