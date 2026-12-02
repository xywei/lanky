"""The ledger of facts.

The design idea. Everything lanky knows is a :class:`Fact`: a statement, a
status saying how strongly it is established, and who established it. A claim
is a fact. A side condition a decision procedure discharged is a fact. An
obligation nobody could establish is a fact too, with status ``ASSUMED``, which
is the point: an unproved obligation is recorded rather than lost.

The statuses are ordered by the strength of the evidence, from a property test
through a decision procedure and a proof to a rechecked certificate, plus two
that are not on that ladder: ``ASSUMED`` (nobody tried, or nobody could) and
``REFUTED`` (someone found a counterexample, which is knowledge as definite as a
proof, and the counterexample lives in the fact's provenance).

One mark sits beside the status rather than in it. A fact whose hypotheses an
oracle has shown inconsistent is *vacuous*, and so is one whose goal is a
universal whose guard an oracle has shown empty wherever the hypotheses hold:
``proved`` is still true of it, and it says nothing, so the table prints
``proved (vacuous)`` and the provenance says who showed it (see
:func:`lanky.check.establish`). A cited claim, ``@claim(cite=...)``, a fact of
kind ``"cited"``, is ``assumed`` on a source rather than for want of an
oracle, and the table prints ``assumed (cited)``. A fact settled by an oracle
of the ``heuristic`` trust class, one whose answer is not guaranteed (see
:data:`lanky.plugins.TRUST_STRENGTH`), prints ``decided (heuristic)``, so that
it is not read as the answer of a decision procedure.

Facts rest on facts. A fact's ``rests_on`` names the ids of the facts it was
established from: the lemmas a claim ``uses``, the cited claims a derivation
cites, the callee postcondition a plugin restates. A status says how strongly
a fact is established *given* those, so a proof from an assumption is worth
no more than the assumption. The ledger reads that off the graph
(:meth:`Ledger.support`): a fact's effective strength is the weakest status
over everything it rests on, directly or through other facts, a heuristic's
being the weaker of two alike, and the assumptions among those are what it is
established *under*. The table prints ``proved under jump, compact``, and an
``EFFECTIVE`` column when some fact is weaker than its own status says.

A claim lanky reads off a function's annotations is followed by a second
fact, of kind ``faithful`` (:data:`FAITHFUL`): that the term the oracles are
handed computes what the annotations compute (:mod:`lanky.faithful`, #91).
It belongs to the claim, and every decision or proof of the claim rests on
it. The table names it ``faithful:owner`` where it names a fact, so that the
claim's owner still names the claim.
"""

from __future__ import annotations

import enum
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "FAITHFUL",
    "Fact",
    "Ledger",
    "Status",
    "Support",
    "fact_id",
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
    """Build a fact id that names a definition rather than only a name.

    A ledger is keyed by id (see :meth:`Ledger.add`), so two claims that share
    an id are one claim and the later one silently replaces the earlier. A
    qualified name alone is not enough to tell two definitions apart: two
    modules checked together may each have a ``scan_monotone``, and a decorator
    used twice in one module gives the same qualified name twice. The module
    name and the definition's line make the id unique per definition, and both
    are short enough to keep it readable; the ledger's table shows ``where`` and
    ``owner`` in their own columns, so the id itself is free to be long.

    The shape is ``kind:module.owner@line:detail``, with any part that is not
    known left out. ``detail`` is for a theory that claims several facts about
    one object, such as one obligation per array access.

    ``module`` is the name the definition's file has under its source root,
    which :func:`lanky.check.module_name` reads off the file's path:
    ``pkg.helpers`` for ``root/pkg/helpers.py``, and ``helpers`` for a
    ``helpers.py`` outside any package. The name a module was imported under
    would not do. ``lanky check helpers.py`` imports the file under a name of
    its own, and a file that does ``from helpers import lemma`` imports it as
    ``helpers``, so one definition would have one id in its own file's ledger
    and another in the ``rests_on`` of every fact that names it. Keyed by the
    path, ``claim:helpers.lemma@12`` is the same id wherever it is written,
    and a plugin that keys its facts the same way (loopty keys a kernel's
    facts by the kernel's definition) names a fact of another file by the id
    that file's ledger holds.
    """
    name = f"{module}.{owner}" if module else owner
    at = f"@{line}" if line is not None else ""
    suffix = f":{detail}" if detail else ""
    return f"{kind}:{name}{at}{suffix}"


class Status(enum.Enum):
    """How strongly a :class:`Fact` is established.

    ``TESTED``
        The statement survived execution as a property test. Evidence, not proof.
    ``CHECKED``
        Every execution reaching the stated point has passed a runtime check.
        This is effective evidence only within the explicitly marked scope.
    ``DECIDED``
        A decision procedure (isl, an SMT solver, Lean's ``decide``) answered
        affirmatively, trusted at that oracle's trust class.
    ``PROVED``
        A proof was found and accepted by the platform, but no reproducible
        artifact was retained.
    ``CERTIFIED``
        A proof was found and a certificate was recorded, so the claim can be
        rechecked independently of lanky.
    ``ASSUMED``
        Taken on faith: an axiom, or an obligation no oracle could establish.
        Tracked so it can never be silently lost.
    ``REFUTED``
        Shown false. The witness is in ``provenance``.
    """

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
    """A single entry in the ledger.

    Attributes:
        id: Stable identifier, unique within one ledger. Re-adding the same id
            replaces the entry, which is how an oracle upgrades a fact.
        kind: What sort of claim this is, such as ``"claim"``, ``"in-bounds"``
            or ``"cast"``. The theory that made the fact chooses the vocabulary.
        statement: The claim rendered as source text, for people to read.
        term: The claim as a term, for oracles to work on. ``None`` when the
            claim has no term form yet.
        status: How strongly the claim is established.
        decided_by: Name of the oracle that established it, or ``None``.
        provenance: How it was checked: tactic script, counterexample, witness
            instances, oracle version, timings. Deliberately untyped.
        where: Source location as ``file:line``.
        owner: Qualified name of the decorated object the claim belongs to.
        rests_on: The ids of the facts this one was established from, in the
            order they were named. The status is the fact's own; what it is
            worth once those are counted is the ledger's question (see
            :meth:`Ledger.support`). A list is kept as a tuple, and a single
            string is refused rather than read as one id per character.
    """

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
        """Whether an oracle has shown that nothing is ever at stake in this fact.

        That is hypotheses nothing satisfies, or a goal whose guard is empty
        wherever they hold; ``provenance["vacuous"]`` says which.
        """
        return bool(self.provenance.get("vacuous"))

    @property
    def is_heuristic(self) -> bool:
        """Whether the oracle that settled this fact is of the ``heuristic`` trust class.

        :func:`lanky.check.establish` records the settling oracle's trust
        class in the provenance as ``trust_class``.
        """
        return self.provenance.get("trust_class") == "heuristic"

    @property
    def is_cited(self) -> bool:
        """Whether this fact is a claim taken on a source, ``@claim(cite=...)``.

        Such a claim is not offered to the oracles: it is ``assumed`` because
        its author takes it on the source in ``provenance["cite"]``, not
        because no oracle could establish it. A plugin's fact of kind
        ``"axiom"``, lanky 0.5's word, is one too.
        """
        return self.kind in ("cited", "axiom")

    @property
    def is_axiom(self) -> bool:
        """The same as :attr:`is_cited`, under lanky 0.5's name, which plugins read."""
        return self.is_cited

    @property
    def is_condition(self) -> bool:
        """Whether this fact is a ``@condition``'s row: whether its conditions can hold."""
        return self.kind == "condition"

    @property
    def is_reading(self) -> bool:
        """Whether this fact says that a claim's term computes what its annotations do.

        That is the ``faithful`` fact :mod:`lanky.faithful` makes for every
        theorem and axiom (#91). It is established when it is made, by
        running the annotations again at drawn points, and no oracle is
        asked about it.
        """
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
        """A JSON-ready dictionary; the term is rendered to text.

        This is the fact on its own. What it is worth given what it rests on
        needs the other facts, and :meth:`Ledger.to_dicts` adds it.
        """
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
    """What one fact is worth in a ledger, once what it rests on is counted.

    Attributes:
        effective: The weakest status over the fact and every fact it rests on,
            directly or through others, in the order of
            :data:`STATUS_STRENGTH`. A fact that rests on nothing is worth its
            own status. ``refuted`` here, on a fact that is not refuted itself,
            means it rests on one that is.
        under: The ids of the assumptions among the facts it rests on, in the
            order they are reached: those ``assumed`` or ``refuted``, those the
            ledger does not hold, and those that rest on themselves. Empty when
            the fact is established from established facts alone.
        heuristic: Whether the weakest of them was settled by a heuristic (see
            :attr:`Fact.is_heuristic`). Of two facts with one status, the one a
            heuristic settled is the weaker, so a proof that rests on a
            lemma a heuristic decided is worth ``decided (heuristic)``, and not
            the ``decided`` of a decision procedure.
    """

    effective: Status
    under: tuple[str, ...]
    heuristic: bool = False

    @property
    def text(self) -> str:
        """What the fact is worth as the table prints it: ``decided (heuristic)``, say."""
        return self.effective.value + (" (heuristic)" if self.heuristic else "")


class Ledger:
    """An ordered collection of facts, keyed by id.

    Order is the order in which facts were first added, which is import order
    of the file being checked, so a rendered ledger reads like the source.
    """

    def __init__(self, facts: Any = ()) -> None:
        self._facts: dict[str, Fact] = {}
        self._circles: frozenset[str] | None = None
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
        """Every fact whose id another claim had as well, in order.

        :meth:`add` replaces a fact of the same id, which is how an oracle
        upgrades one, so a ledger cannot hold two claims of one id.
        :func:`lanky.check.check_path` keeps the first claim of an id and
        records each later one on it, by its statement, as
        ``duplicate_claims`` in its provenance; those are the facts here, and
        ``lanky check`` fails on them (#52).
        """
        return tuple(fact for fact in self if fact.provenance.get("duplicate_claims"))

    def counts(self) -> dict[str, int]:
        """How many facts of each status, for a one-line summary."""
        out: dict[str, int] = {}
        for fact in self:
            out[fact.status.value] = out.get(fact.status.value, 0) + 1
        return out

    # {{{ what a fact rests on

    def _reached(self, rests_on: tuple[str, ...]) -> list[str]:
        """Every id reachable from ``rests_on`` along ``rests_on``, each once, in order.

        Depth first, in the order each fact names its own, so a theorem's
        assumptions come out in the order its ``uses`` lists them. An id the
        ledger does not hold is reached and goes no further; a cycle is walked
        once.
        """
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
        """The ids of the facts that rest, through some chain, on themselves.

        Those are the facts that name themselves, and the facts of every
        strongly connected component of more than one fact in the graph of
        ``rests_on``, found once for the whole ledger (Tarjan's algorithm) and
        kept until a fact is added. Asking each fact whether it reaches itself
        would walk the graph once per fact per fact, which on a long chain
        costs minutes. The walk keeps its own stack rather than recursing, so
        that a long chain does not reach Python's recursion limit either.
        """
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
        """What a fact is worth here, given what it rests on (see :class:`Support`).

        Four things make a fact an assumption of the facts that rest on it. It
        is ``assumed``: an axiom, or an obligation nobody established. It is
        ``refuted``, so whatever was derived from it was derived from something
        false. The ledger does not hold it, which is the case of a claim in
        another file, since each file checked has a ledger of its own, and of
        an id written wrong: nothing here established it, and it counts as
        ``assumed`` (``lanky check`` names such an id under the table). Or it
        rests on itself, through some chain: a circular argument establishes
        nothing, so every fact on the circle, and every fact that rests on
        one, is worth ``assumed`` at most, and a fact on a circle is among its
        own assumptions.

        ``fact`` is a fact or an id; a fact not in the ledger is read against
        the ledger all the same. Of two facts with one status, one settled by
        a heuristic is the weaker (see :attr:`Support.heuristic`).
        """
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
        """How the table names a fact another one rests on.

        By its owner when that names one fact in the ledger, which is the
        readable case of a theorem or an axiom; by the ``label`` in its
        provenance where a plugin gave one, which a kernel's many facts need,
        such as loopty's ``assume('n % 4 == 0')`` for the assumption a
        schedule's casts rest on; and by its id otherwise, which an id the
        ledger does not hold falls back to too, except that a recognized missing
        claim ID has a short, disambiguated display name. Its identity and
        unresolved strength remain unchanged. A claim's ``faithful`` fact
        (:attr:`Fact.is_reading`) is counted apart from the claim it belongs to,
        and named
        ``faithful:owner``, so that ``proved under harmonic`` still names the
        axiom ``harmonic`` and not its reading.
        """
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
        """Every fact as a JSON-ready dictionary, with what it is worth here.

        :meth:`Fact.to_dict`, plus ``effective``, the status the fact is worth
        once what it rests on is counted, ``effective_heuristic``, whether a
        heuristic settled the fact that status is read off, and ``under``, the
        ids of the assumptions it is established under (see :meth:`support`).
        All three are there for every fact, a fact that rests on nothing
        carrying its own status, its own mark and an empty list.
        """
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
        return json.dumps(self.to_dicts(), indent=indent, default=str)

    def _status_cell(
        self, fact: Fact, support: Support, owners: Counter, missing: dict[str, str]
    ) -> str:
        """The status column of one row: the status, its marks, and what it is under."""
        cell = fact.status.value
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
        """A fixed-width table: status, decider, location, and statement.

        ``width`` bounds the statement column; everything else is sized to its
        contents, so the table stays readable in a terminal. Most of a kernel's
        facts fit in 100 characters, and a theorem is broken at its parts
        anyway, so few rows take more than a line. ``columns`` is
        the width of the terminal the table is printed in, when there is one:
        the statement column then takes what the other columns leave of it,
        between :data:`NARROWEST` and :data:`WIDEST` characters, whatever
        ``width`` says. ``lanky check`` passes it when it prints to a terminal
        and not when its output goes to a file or a pipe, so what a transcript
        shows does not depend on the window it was made in.

        A statement is shown whole. One that fits the column is one line, as
        it always was, and a longer one is wrapped under the column (#142),
        not cut: a theorem's statement at its parts (see
        :func:`statement_lines`), a conjunction before its ``and``, and
        otherwise at a space outside every bracket where there is one. The
        row's other cells are on its first line, so a row still starts where
        its status is.

        A fact's location is ``basename:line``, which is short and enough for
        the usual ledger of one file. When two facts from different files share
        a basename the column would be ambiguous, so those rows, and only
        those, grow a parent directory; the full path stays in provenance.

        A vacuous fact's status carries the mark, as in ``proved (vacuous)``,
        and the summary line counts the vacuous facts after the statuses. A
        cited claim's reads ``assumed (cited)``, and a fact a heuristic settled reads
        ``decided (heuristic)``.

        A fact established under assumptions (see :meth:`support`) says so
        after its status, as in ``proved under jump, compact``. When any fact
        is worth less than its own status, because it rests on something
        weaker, the table grows an ``EFFECTIVE`` column after the status with
        what each fact is worth; ``decided (heuristic)`` there is a fact
        resting on one a heuristic decided. A ledger in which nothing rests on
        anything renders as it always did.
        """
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
        summary = ", ".join(f"{n} {name}" for name, n in sorted(self.counts().items()))
        vacuous = len(self.vacuous())
        if vacuous:
            summary += f"; {vacuous} vacuous"
        lines += ["", f"{len(self)} facts: {summary}"]
        return "\n".join(lines)

    def __repr__(self) -> str:
        """Summarize the ledger by status counts."""
        return f"Ledger({len(self)} facts, {self.counts()})"


def _locations(facts: list[Fact]) -> list[str]:
    """The ``where`` column, disambiguated where two files share a basename.

    Two facts collide when they print the same ``basename:line`` but came from
    different files, which ``provenance["path"]`` says. A colliding row is
    printed as ``parent/basename:line``; a fact with no path in its provenance
    cannot be disambiguated and is left as it is.
    """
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
    """Shorten only canonical claim IDs; never guess plugin-specific IDs.

    Keep qualified names and then definition lines where names collide. The
    underlying IDs remain in support and JSON; this is presentation only.
    """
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
    """A fact's statement as the table prints it: whole, in lines of ``width`` at most.

    A statement that fits is one line, its whitespace collapsed. A longer one
    is wrapped (:func:`wrap`), and the lines after the first are indented, so
    that they read as the rest of one statement. A word longer than the
    column stays whole, and its line is longer.

    A theorem's statement is a sequent, ``variables | hypotheses |- goal``,
    whose hypotheses are joined by ``, ``, which also separates the binders
    of a ``forall``: on one line, where one hypothesis ends cannot be told.
    Where it does not fit, it is printed a part to a line, each hypothesis
    under the name its parameter has in the source (the ``sequent`` its
    fact's provenance carries, see :meth:`lanky.theory.Theorem.fact`)::

        D : Fn[Nat, Nat, Real], R : Fn[Nat, Nat, Real]
        | pde: forall a in Nat, b in Nat. D[a + 2, b] + D[a, b + 2] == 0
        | stored: forall a in Nat, b in Nat where a < 2. R[a, b] == D[a, b]
        |- forall a in Nat, b in Nat. R[a, b] == D[a, b]

    A theorem in a ``with`` block of a condition (:mod:`lanky.conditions`)
    names the condition first, with its named conditions, and then its own
    parts, as the file states them::

        under segment (nonzero): a : Fn[Nat, Complex]
        | first_term: alpha*a[1] == beta
        | ode: forall n in Nat where n >= 1. (n + 1)*alpha*a[n + 1] + n*beta*a[n] == 0
        |- forall n in Nat where n >= 1. a[n] == -(-beta / alpha)**n / n

    A claim proved by its written proof (:mod:`lanky.proofs`) says so in one
    more line, where the proof is and what it is::

        by its proof, l2p.py:143-152: induction on a, 2 cases, 2 steps

    And a fact whose Lean cites a theorem that no command of the check
    proved, restating it as lanky prints it rather than as Lean proved it
    (:mod:`lanky.citations`), says what it trusts for that::

        trusts how lanky prints line_taylor, which Lean did not prove in this check
    """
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
    """``trusts how lanky prints line_taylor, ...``: what a fact's citations trust; or ``None``.

    The provenance's ``lean_restated_by_printer`` names the theorems a part
    of the fact's Lean cited with no text their own command proved (one only
    tested, an axiom, one whose proof failed, or one not checked here), so
    that the part restated each as the printer prints it.
    """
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
    """``by its proof, file.py:41-48: ...``, for a claim its written proof proved.

    A proof Lean accepted with steps left open, ``by(...)``, names them:
    ``its proof, file.py:41-48, ...; left open at file.py:44, assumed there``.
    """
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
    """A theorem's statement a part to a line, with each part's indent; ``None`` for none.

    The parts are read off the ``sequent`` in the fact's provenance: the
    variables, ``| name: hypothesis`` for each hypothesis, and ``|- goal``.
    A fact without one, or with one of another shape, is wrapped as text.
    """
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
    """``text`` in lines of ``width`` characters at most, the lines after the first indented.

    Each line is broken at the space :func:`_break_at` picks: outside the
    brackets where it can be, so that ``D[i, a, b + 2]`` and ``Fin(n + 1)``
    stay whole, and where the statement has a seam (:func:`_seam`), before
    an ``and`` that joins two claims or after a label's ``:`` or a
    quantifier's ``.``, and failing that before a guard's ``where``. A line
    after a break inside brackets is indented two more spaces for each
    bracket it is in, so that the guard of a ``forall`` inside a
    conjunction reads as the ``forall``'s and not as the conjunction's::

        (forall i in Fin(nb), a in Nat, b in Nat where a < 2 and a + b <= 10.
            R[i, a, b] == C[i, a, b])
          and (forall i in Fin(nb), a in Nat, b in Nat where a + b + 2 <= 10.
            R[i, a + 2, b] == -R[i, a, b + 2])

    A word longer than a line is kept whole.
    """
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
    """How many brackets each character of ``text`` is inside, and whether it is in a guard.

    A guard runs from a ``where`` to the word that ends in ``.`` at the same
    depth, the ``.`` that ends a quantifier's binders: in ``forall a in Nat
    where a < 2 and a <= p. R[a] == D[a]``, the ``and`` is the guard's, and
    breaking a line before it would read as a conjunction of two claims.
    A bracket that closes ends a guard opened inside it.
    """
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
    """Where to break ``text`` after ``start`` for a line of ``room`` characters; ``None`` for none.

    ``depths`` is how many brackets each character of ``text`` is inside,
    and ``guarded`` whether it is in a guard (:func:`_structure`).
    Of the spaces that leave a line that fits, those outside the most
    brackets are taken, so that ``r]*sum(...`` does not start a line where
    ``== sum(...`` could. Among them, those that leave the line at least a
    third full and a sixth of a line or more to follow, so that a break
    leaves no stub of a line at either end; failing that, a third full;
    failing that, a sixth, before a space inside one more bracket is
    taken. Then the strongest seam among them (:func:`_seam`), and of those
    the last. Where no space leaves a line that fits, the first space is
    taken, and the line is a word longer than the room.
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
    """How good a place to break the space at ``position`` is: 0 the best, 2 the worst.

    0 before ``and`` or ``or`` that join two claims, so that the line after
    starts with it, and after a word that ends in ``:`` (a label: ``|
    pde:``, ``by lemma, ...:``) or in ``.`` (the binders of a ``forall``);
    1 before a guard's ``where``, a comparison's ``==`` or a generator's
    ``for``, and after a ``,``, between two items of a list; 2 anywhere
    else, the ``:`` of ``n : Nat``, and an ``and`` or a comparison inside a
    guard (``guarded``) included.
    """
    before = text[:position].rsplit(" ", 1)[-1]
    after = text[position + 1 :].split(" ", 1)[0]
    if after in _CONNECTIVES:
        return 2 if guarded else 0
    if len(before) > 1 and before.endswith((":", ".")):
        return 0
    if after in _COMPARISONS:
        return 2 if guarded else 1
    return 1 if after in ("where", "for") or before.endswith(",") else 2
