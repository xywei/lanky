"""Obligation part-checking, counterexample verification, and side-condition helpers."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lanky.proof_ir.types import Certificate, Obligation

from lanky import mathlib as mathlib_mode
from lanky.audit import audited, declares
from lanky.backends.lean import session as _lean_session
from lanky.backends.lean.cache import _mathlib_key
from lanky.backends.lean.printer import LeanStatement, UnsupportedTerm
from lanky.backends.lean.session import (
    _ASKING,
    _ASKING_LOCK,
    UNAUDITED,
    LeanSession,
    _jobs,
    _mathlib_jobs,
    _out_of_time,
    _pool_of,
    _spent,
)
from lanky.backends.lean.tactics import (
    _OFF_THE_CUT_CLOSERS,
    _WITNESS,
    SIDE_CONDITION_TACTICS,
    _nonzero,
)
from lanky.citations import restatements
from lanky.deadline import ran_late
from lanky.ledger import Fact, Status
from lanky.obligations import (
    attempts,
    negation_source,
    obligation_of,
    part_statement,
    theorem_name,
)
from lanky.terms import Comparison, Exists, Forall, LogicalOr

# {{{ obligations: a plugin's claim in parts, with its solver's hints


def _side_tactics(condition: LeanStatement) -> tuple[str, ...]:
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        prover = getattr(strategy, "side_condition_proof", None)
        if callable(prover):
            proof = prover(condition.name)
            if proof is not None:
                return (proof,)
    return SIDE_CONDITION_TACTICS


def _side_condition_reason(condition: Any) -> str:
    """Why a statement is declined whose side condition Lean could not prove."""
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        explainer = getattr(strategy, "side_condition_reason", None)
        if callable(explainer):
            reason = explainer(condition)
            if reason:
                return str(reason)
    if "_branch_cut_" not in condition.name:
        return (
            f"Lean could not prove the domain side condition: {condition.proposition}"
        )
    return (
        f"Lean could not prove {condition.proposition}, so the statement "
        "may take a complex logarithm or square root on its branch cut, "
        "where cmath picks a side by the sign of a zero imaginary part "
        "and Lean's complex numbers have no signed zero, or the "
        "logarithm of zero, which has no value in Python"
    )


def _fallback_attempts(part: Any, statement: LeanStatement) -> list[tuple[str, str]]:
    """The scripts a part's ``fallback`` hints make, with its own, ``omega`` alone left out.

    The fallback's hints are added to the part's, not put in their place: a
    part may need an instance of a hypothesis, or the products of unknowns
    its plugin found, which its hints give, and a case split, which only its
    fallback does, in one script.
    """
    from dataclasses import replace as replaced

    from lanky.obligations import Hints

    try:
        more = part.fallback()
    except Exception:  # noqa: BLE001 - a solver's failure is no hint
        return []
    if not more:
        return []
    own = part.hints
    hints = Hints(
        instances=(*own.instances, *more.instances),
        witness=more.witness or own.witness,
        splits=(*own.splits, *more.splits),
        applications=(*own.applications, *more.applications),
        products=(*own.products, *more.products),
        quotients=(*own.quotients, *more.quotients),
        ring=own.ring or more.ring,
    )
    return [
        (how, tactic)
        for how, tactic in attempts(replaced(part, hints=hints, fallback=None), statement)
        if how != "omega"
    ]



#: How many parts a reason names before it counts the rest.
_PARTS_SHOWN = 3


def _missed_text(records: list[dict]) -> str:
    """Why a claim was not proved, in plain words: which parts, and what Lean did.

    ``Lean ran out of time``, or ``Lean proved 3 of its 5 parts, and found no
    proof for u[t, i + 1] read by S0 after u[t + 1, i] is written by S0``. A
    part is named by its label, the plugin's words for it, and at most
    :data:`_PARTS_SHOWN` of them are named. What Lean said stays in each
    part's record, which ``--show-lean`` prints.
    """
    missed = [record for record in records if not record.get("proved")]
    if len(records) == 1:
        return f"Lean {missed[0].get('short') or missed[0].get('reason', '')}"
    by_reason: dict[str, list[str]] = {}
    for record in missed:
        short = record.get("short") or record.get("reason", "")
        by_reason.setdefault(short, []).append(record.get("label") or record["name"])
    said = []
    for short, labels in by_reason.items():
        shown = "; ".join(labels[:_PARTS_SHOWN])
        if len(labels) > _PARTS_SHOWN:
            shown += f"; and {len(labels) - _PARTS_SHOWN} more"
        said.append(f"{short} for {shown}")
    proved = len(records) - len(missed)
    return f"Lean proved {proved} of its {len(records)} parts, and {', and '.join(said)}"


_WITNESS_HOW = re.compile(r"\Aomega, with (?:the witness|a witness in (?P<pieces>\d+) pieces)\Z")


def _how_text(records: list[dict], decider: str | None = None) -> str:
    """What proved the parts, in plain words, and how many each way when there are several.

    ``omega`` when every part was; ``omega, checked at isl's witness`` for a
    part whose script took the witness the solver found, which Lean checked;
    and ``192 parts by omega; 2 parts checked at isl's witness`` for several
    ways. ``decider`` is the solver's name, ``the solver`` when not given.
    """
    whose = f"{decider}'s" if decider else "the solver's"

    def plain(how: str) -> str:
        witness = _WITNESS_HOW.match(how)
        if witness is None:
            return how
        pieces = witness.group("pieces")
        return f"checked at {whose} witness" + (f" in {pieces} pieces" if pieces else "")

    counts: dict[str, int] = {}
    for record in records:
        if record.get("how"):
            counts[record["how"]] = counts.get(record["how"], 0) + 1
    if not counts:
        return "omega"
    if len(counts) == 1:
        (how,) = counts
        return how if _WITNESS_HOW.match(how) is None else f"omega, {plain(how)}"
    said = []
    for how, count in counts.items():
        phrase = plain(how)
        if phrase == how:
            phrase = f"by {how}"
        said.append(f"{count} {'part' if count == 1 else 'parts'} {phrase}")
    return "; ".join(said)


class _Unkept(Exception):
    """An answer the cache does not hold, and no stop record passes over: Lean has to be asked."""


def _condition_sources(
    condition: LeanStatement, index: int, pins: dict[int, str]
) -> list[str]:
    if index in pins:
        return [condition.source(pins[index])]
    scripts = []
    body = condition.goal_term
    while isinstance(body, Forall):
        body = body.body
    if isinstance(body, Comparison) and body.operator == "!=":
        scripts.append(_nonzero(condition))
    if isinstance(body, LogicalOr) and any(
        isinstance(child, Exists) for child in body.children
    ):
        # A pointwise proof on the first arm also works when no witness is
        # readily computed. On the other arm Lean checks the complete witness.
        scripts.append(
            f"intros\nfirst | (right; {_WITNESS}) "
            f"| (left; intros; try norm_num; {_OFF_THE_CUT_CLOSERS}; done)"
        )
    scripts.extend(f"intros\n{tactic}" for tactic in _side_tactics(condition))
    return [condition.source(script) for script in scripts]


def _claim_questions(
    statement: LeanStatement, ladder: list[str], pins: dict[int, str]
) -> list[str]:
    """The declarations Lean may receive, including individually pinned conditions."""
    sources = [
        source
        for index, condition in enumerate(statement.side_conditions)
        for source in _condition_sources(condition, index, pins)
    ]
    return sources + [statement.source(tactic) for tactic in ladder]


#: What an attempt the stop record passes over answers on a check after the
#: one that stopped (:meth:`LeanOracle._part_from_cache`): not answered.
_LEFT_OPEN = "not answered in the time the check that kept it had"


# }}}



class _LeanObligationMixin:
    """Mixin implementing multi-part obligation proving and counterexample confirmation."""

    def _establish_obligation(self, fact: Fact) -> Fact:
        try:
            obligation = obligation_of(fact.term)
        except Exception as exc:  # noqa: BLE001
            obligation = None
            reason = f"the claim could not be stated for Lean ({type(exc).__name__}: {exc})"
        else:
            reason = "the claim is stated with nothing for Lean to check"
        if obligation is not None and obligation.declined:
            reason = obligation.declined
        if obligation is None or obligation.declined or not obligation.parts:
            return self._decline(fact, reason)
        if fact.status is Status.REFUTED and obligation.counterexample is None:
            return fact.with_status(
                fact.status,
                lean_counterexample=(
                    "Lean did not check the refutation: no counterexample to it "
                    "was stated for Lean"
                ),
            )
        available, why = self.availability()
        if not available:
            return self._decline(fact, why)
        counter = obligation.counterexample
        if counter is not None:
            refuted = next((p for p in obligation.parts if p.name == counter.part), None)
            reals = refuted is not None and bool(getattr(refuted, "mathlib", False))
        else:
            reals = any(getattr(part, "mathlib", False) for part in obligation.parts)
        if reals and not self._mathlib():
            reason = (
                "the claim is about real numbers, which core Lean does not have; "
                "where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it"
            )
            return self._decline(fact, reason, lean_needs_mathlib=True)
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return self._decline(fact, str(exc))
        self._ensure_cache()
        owner = fact.owner or fact.id
        directory = self.session.mathlib if reals else None
        version = self._cache_version()
        real_key = self._answer_key(self.session) if reals else None
        records: list[dict] | None = None
        pending = obligation.parts
        cached: list[dict | None] = [None] * len(pending)
        if counter is not None:
            key = real_key if reals else version
            if key is not None:
                found = self._check_counterexample(fact, obligation, owner, None, key, budget)
                if found is not None:
                    return found
        else:
            cached = self._cached_parts(obligation.parts, owner, version, real_key, budget)
            pending = tuple(
                part for part, record in zip(obligation.parts, cached, strict=True)
                if record is None
            )
            if not pending:
                records = [record for record in cached if record is not None]
                if reals:
                    version = mathlib_mode.toolchain(directory) if directory else None
        if records is None:
            if counter is not None:
                core, on_reals = not reals, reals
            else:
                core = any(not getattr(part, "mathlib", False) for part in pending)
                on_reals = any(getattr(part, "mathlib", False) for part in pending)
            sessions = self._part_sessions() if core else []
            if core and not sessions:
                return fact.with_status(
                    fact.status, lean_tried=0, lean_reason=self._pool_error()
                )
            real_count = (
                1 if counter is not None
                else sum(bool(getattr(part, "mathlib", False)) for part in pending)
            )
            if on_reals and not self._ready_mathlib_workers(real_count):
                return fact.with_status(
                    fact.status, lean_tried=0, lean_reason=self.session.error
                )
            until = None if budget is None else time.monotonic() + budget
            if counter is not None:
                checked = self._check_counterexample(
                    fact, obligation, owner, until, budget=budget
                )
                assert checked is not None
                return checked
            fresh = iter(self._check_parts(pending, owner, until, budget))
            records = [next(fresh) if record is None else record for record in cached]
            if reals:
                version = self.session.version or mathlib_mode.toolchain(directory)
            else:
                version = sessions[0].version
        common: dict[str, Any] = {"lean_parts": records, "lean_version": version}
        printed = sorted(
            {
                str(note.get("theorem"))
                for record in records
                for note in record.get("cited", ())
                if note.get("restated") == "by the printer"
            }
        )
        if printed:
            common["lean_restated_by_printer"] = printed
        if obligation.decider:
            common["lean_decider"] = obligation.decider
        if obligation.stated_by:
            common["lean_stated_by"] = obligation.stated_by
        if reals:
            common["lean_mathlib"] = self.session.mathlib_revision or (
                mathlib_mode.revision(directory) if directory else None
            )
        if all(record.get("proved") for record in records):
            source = "\n".join(record["source"] for record in records)
            if reals:
                source = f"import Mathlib\n\n{source}"
            result = fact.with_status(
                Status.PROVED,
                self.name,
                tactic=_how_text(records, obligation.decider),
                lean_source=source,
                **common,
            )
            if obligation.rests_on:
                result = replace(
                    result,
                    rests_on=tuple(dict.fromkeys((*fact.rests_on, *obligation.rests_on))),
                )
            return result
        reason = _missed_text(records)
        if any(record.get("timed_out") for record in records):
            common |= ran_late(fact.provenance, self.name, reason)
        return fact.with_status(
            fact.status, lean_tried=len(records), lean_reason=reason, **common
        )

    def _pool_error(self) -> str:
        if self._pool and self._pool[0].error:
            return self._pool[0].error
        return "no Lean session could be started"

    def _ready_mathlib_workers(self, count: int) -> bool:
        first = self.session
        if not first.ready():
            return False
        pool = _pool_of(first)
        wanted = min(count, _mathlib_jobs())
        active = [first]
        for worker in pool[1:]:
            if len(active) >= wanted or worker.ready():
                active.append(worker)
        pool[:] = active
        while len(pool) < wanted:
            try:
                worker = first.twin()
            except ValueError:
                break
            if not worker.ready():
                break
            pool.append(worker)
        return True

    def _part_sessions(self) -> list[LeanSession]:
        first = self._core_first()
        pool = _pool_of(first)
        if not first.ready():
            return []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def _cache_version(self) -> str | None:
        if self._pool and self._pool[0].server is not None:
            return self._pool[0].version
        pinned = os.environ.get("LANKY_LEAN_VERSION")
        if pinned:
            return pinned
        if _lean_session._RESOLVED != ():
            return _lean_session._RESOLVED  # type: ignore[return-value]
        if self._on_path is None:
            self._on_path = (_lean_session._lean_on_path_version() or "",)
        return self._on_path[0] or None

    def _cached_parts(
        self,
        parts: Any,
        owner: str,
        version: str | None,
        real_key: str | None = None,
        budget: float | None = None,
    ) -> list[dict | None]:
        records = []
        for part in parts:
            mathlib = bool(getattr(part, "mathlib", False))
            key = real_key if mathlib else version
            record = None
            if key is not None:
                record = self._part_from_cache(
                    part, owner, key, budget, self._part_timeout(mathlib)
                )
            records.append(record)
        return records

    def _part_from_cache(
        self, part: Any, owner: str, key: str, budget: float | None, timeout: float
    ) -> dict | None:
        cache = self.proofs
        if cache is None:
            return None
        passed = False

        def kept(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal passed
            found = cache.get(key, source)
            if found is not None:
                return found[0], found[1], True, True
            passed = True
            return False, _LEFT_OPEN, True, False

        questions: list[str] = []
        record = self._check_part(part, owner, None, kept, questions)
        if record is None or not passed:
            return record
        stop = cache.stopped(key, questions, budget, timeout) if questions else None
        if not stop:
            return None
        if record.get("proved"):
            return record
        stored = stop.get("record")
        if not isinstance(stored, dict) or stored.get("proved"):
            return None
        return {**stored, "cached": True}

    def _part_timeout(self, mathlib: bool) -> float:
        if mathlib:
            return self.session.timeout
        if self._pool:
            return self._pool[0].timeout
        session = self.session
        return session.timeout if session.mathlib is None else self.timeout

    def _check_parts(
        self, parts: Any, owner: str, until: float | None, budget: float | None = None
    ) -> list[dict]:
        records: dict[int, dict] = {}
        for mathlib in (True, False):
            indices = [
                index for index, part in enumerate(parts)
                if bool(getattr(part, "mathlib", False)) == mathlib
            ]
            if not indices:
                continue
            if mathlib:
                sessions = _pool_of(self.session)
                for session in sessions[1:]:
                    session.timeout = sessions[0].timeout
            else:
                sessions = self._part_sessions()
            checked = self._check_batch(
                sessions, [parts[index] for index in indices], owner, until, budget
            )
            records.update(zip(indices, checked, strict=True))
        return [records[index] for index in range(len(parts))]

    def _check_batch(
        self, sessions: list[LeanSession], parts: list, owner: str,
        until: float | None, budget: float | None,
    ) -> list[dict]:
        jobs = min(len(parts), _jobs())
        while sessions[0].mathlib is None and len(sessions) < jobs:
            try:
                sessions.append(sessions[0].twin())
            except ValueError:
                break
        jobs = min(jobs, len(sessions))
        if jobs <= 1:
            return [self._checked(sessions[0], part, owner, until, budget) for part in parts]
        import queue
        from concurrent.futures import ThreadPoolExecutor

        free: queue.Queue[LeanSession] = queue.Queue()
        for session in sessions[:jobs]:
            free.put(session)

        def check(part: Any) -> dict:
            session = free.get()
            try:
                return self._checked(session, part, owner, until, budget)
            finally:
                free.put(session)

        with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="lanky-lean") as pool:
            return list(pool.map(check, parts))

    def _checked(
        self,
        session: LeanSession,
        part: Any,
        owner: str,
        until: float | None,
        budget: float | None = None,
    ) -> dict:
        short = False

        def ask(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal short
            answer = self._ask(session, source, until)
            if not answer[3] and _out_of_time(answer[1]):
                short = True
            return answer

        questions: list[str] = []
        record = self._check_part(part, owner, until, ask, questions)
        assert record is not None
        if record.get("timed_out") and _spent(until):
            short = True
        if short and session.error is None and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None and questions:
                self.proofs.stop(key, questions, budget, session.timeout, {"record": record})
        return record

    def _ask(
        self, session: LeanSession, source: str, until: float | None
    ) -> tuple[bool, str, bool, bool]:
        if declares(source) and not audited(source):
            return False, UNAUDITED, False, True
        cache = self.proofs
        version = self._answer_key(session)
        asking = None
        if cache is not None and version is not None:
            kept = cache.get(version, source)
            if kept is not None:
                return kept[0], kept[1], True, True
            asking = cache.key(version, source)
            while asking is not None:
                with _ASKING_LOCK:
                    asked = _ASKING.get(asking)
                    if asked is None:
                        _ASKING[asking] = threading.Event()
                        break
                if not asked.wait(None if until is None else max(0.0, until - time.monotonic())):
                    asking = None
                    break
                kept = cache.get(version, source)
                if kept is not None:
                    return kept[0], kept[1], True, True
        try:
            closed, detail, answered = session.answer(source, until)
            version = self._answer_key(session)
            if answered and cache is not None and version is not None:
                cache.put(version, source, closed, detail)
        finally:
            if asking is not None:
                with _ASKING_LOCK:
                    _ASKING.pop(asking).set()
        return closed, detail, False, answered

    @staticmethod
    def _answer_key(session: LeanSession) -> str | None:
        if session.mathlib is not None:
            imported = getattr(session, "imported", None)
            if imported is not None:
                # what the running Lean imported, whatever the project's files say now
                return imported[0]
            found = _mathlib_key(session.mathlib)
            if found is None and session.version and session.mathlib_revision:
                found = f"{session.version}+mathlib@{session.mathlib_revision}"
            return found
        return session.version

    def _check_part(
        self,
        part: Any,
        owner: str,
        until: float | None,
        ask: Any,
        questions: list[str] | None = None,
    ) -> dict | None:
        record: dict[str, Any] = {"name": part.name, "label": part.label, "proved": False}
        restated = restatements(part, self.proved_texts)
        if restated.notes:
            record["cited"] = list(restated.notes)
        if restated.refused:
            record["reason"] = restated.refused
            record["short"] = (
                "was not asked, since the part restates a cited theorem other than as "
                "Lean proved it"
            )
            return record
        try:
            statement = part_statement(part, theorem_name(owner, part), restated.texts)
        except (UnsupportedTerm, AttributeError, TypeError, ValueError) as exc:
            record["reason"] = f"it has no Lean statement ({exc})"
            record["short"] = f"had no statement of it ({exc})"
            return record
        tried = attempts(part, statement)
        if not tried:
            record["reason"] = (
                "its goal is an existential and no witness was given for it, which "
                "omega does not look for"
            )
            record["short"] = "was given no witness for what it claims exists"
            record["source"] = statement.source("sorry")
            return record
        start = time.monotonic()
        last = ""
        tried = list(tried)
        if questions is not None:
            questions.extend(statement.source(tactic) for _how, tactic in tried)
        asked = False
        while tried:
            how, tactic = tried.pop(0)
            source = statement.source(tactic)
            record["source"] = source
            if _spent(until):
                record["timed_out"] = True
                record["reason"] = "the budget ran out before Lean was asked"
                record["short"] = "ran out of time"
                break
            answer = ask(source)
            if answer is None:
                return None
            closed, detail, cached, answered = answer
            if closed:
                record.update(proved=True, how=how, cached=cached)
                record.pop("reason", None)
                record.pop("short", None)
                record.pop("timed_out", None)
                break
            if not answered:
                record["timed_out"] = True
                record["reason"] = (
                    f"Lean did not answer within the time it was given ({detail})"
                )
                record["short"] = "ran out of time"
                continue
            last = detail
            record.pop("timed_out", None)
            record["reason"] = f"no script closed it; Lean said: {last}"
            record["short"] = "found no proof"
            if not tried and not asked and callable(getattr(part, "fallback", None)):
                asked = True
                tried = _fallback_attempts(part, statement)
                if questions is not None:
                    questions.extend(statement.source(tactic) for _how, tactic in tried)
        record["seconds"] = round(time.monotonic() - start, 3)
        return record

    def _check_counterexample(
        self,
        fact: Fact,
        obligation: Any,
        owner: str,
        until: float | None,
        version: str | None = None,
        budget: float | None = None,
    ) -> Fact | None:
        counter = obligation.counterexample
        where = counter.text or ", ".join(
            f"{k}={v}" for k, v in (*counter.point.items(), *counter.tables.items())
        )
        part = next((p for p in obligation.parts if p.name == counter.part), None)
        if part is None:
            return fact.with_status(
                fact.status,
                lean_counterexample=(
                    f"Lean did not check the counterexample: it is to the part "
                    f"{counter.part}, which the claim does not have"
                ),
            )
        try:
            restated = restatements(part, self.proved_texts)
            if restated.refused:
                raise UnsupportedTerm(restated.refused)
            statement = part_statement(part, theorem_name(owner, part), restated.texts)
            sources = [
                (
                    how,
                    negation_source(part, statement, counter.point, decide, tables=counter.tables),
                )
                for how, decide in (("decide", True), ("omega", False))
            ]
        except (UnsupportedTerm, AttributeError, TypeError, ValueError) as exc:
            return fact.with_status(
                fact.status,
                lean_counterexample=f"Lean did not check the counterexample: {exc}",
            )
        questions = [source for _how, source in sources]
        session: LeanSession | None = None
        short = False
        stop: dict | None | bool = False
        if version is None:
            session = self.session if getattr(part, "mathlib", False) else self._part_sessions()[0]
            version = session.version

            def ask(source: str) -> tuple[bool, str, bool, bool] | None:
                nonlocal short
                assert session is not None
                answer = self._ask(session, source, until)
                if not answer[3] and _out_of_time(answer[1]):
                    short = True
                return answer
        else:
            mathlib = bool(getattr(part, "mathlib", False))
            timeout = self._part_timeout(mathlib)
            key = version
            if mathlib:
                project = self.session.mathlib
                version = mathlib_mode.toolchain(project) if project else None

            def ask(source: str) -> tuple[bool, str, bool, bool] | None:
                nonlocal stop
                cache = self.proofs
                kept = cache.get(key, source) if cache else None
                if kept is not None:
                    return kept[0], kept[1], True, True
                if stop is False:
                    stop = cache.stopped(key, questions, budget, timeout) if cache else None
                if not stop:
                    return None
                return False, _LEFT_OPEN, True, False

        last = ""
        heard = False
        for how, source in sources:
            answer = ask(source)
            if answer is None:
                return None
            closed, detail, _cached, answered = answer
            heard = heard or answered
            if closed:
                return fact.with_status(
                    fact.status,
                    lean_counterexample=(
                        f"Lean confirmed the counterexample: the claim is false at {where}"
                    ),
                    lean_refuted_by=how,
                    lean_refutation=source,
                    lean_version=version,
                )
            last = detail if answered else f"no answer in time ({detail})"
        if isinstance(stop, dict):
            fields = stop.get("fields")
            return fact.with_status(fact.status, **fields) if isinstance(fields, dict) else None
        if not heard:
            outcome: dict[str, Any] = {
                "lean_counterexample": (
                    f"Lean did not check the counterexample at {where}: it ran out of time"
                ),
                "lean_counterexample_detail": last,
                "lean_refutation": sources[-1][1],
                **ran_late(fact.provenance, self.name, "no answer about the counterexample"),
            }
        else:
            outcome = {
                "lean_counterexample": (
                    f"the counterexample and Lean disagree: Lean could not prove the claim "
                    f"false at {where} (--show-lean shows what Lean said)"
                ),
                "lean_counterexample_detail": last,
                "lean_refutation": sources[-1][1],
                "lean_disagrees": True,
            }
        if short and session is not None and session.error is None and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None:
                self.proofs.stop(key, questions, budget, session.timeout, {"fields": outcome})
        return fact.with_status(fact.status, **outcome)

    def prove_obligation(self, obligation: Obligation, /) -> Certificate:
        """Prove or refute an :class:`~lanky.proof_ir.Obligation` into a :class:`Certificate`."""
        from lanky.deadline import TIMED_OUT
        from lanky.ir.pretty import render
        from lanky.proof_ir.lower import obligation_to_term
        from lanky.proof_ir.types import (
            Certificate,
            Discharge,
            EvidenceTier,
            ExternalOracle,
        )

        term = obligation_to_term(obligation)
        owner = obligation.id
        if obligation.origin is not None:
            owner = str(
                obligation.origin.detail.get("owner")
                or obligation.origin.detail.get("name")
                or obligation.id
            )
        fact = Fact(
            id=obligation.id,
            kind="claim",
            statement=render(term),
            term=term,
            owner=owner,
        )
        result = self.establish(fact)
        if result is None:
            return Certificate(
                obligation_id=obligation.id,
                status="declined",
                evidence_tier=None,
                proof=None,
                backend=self.name,
                metadata={
                    "obligation_digest": obligation.digest(),
                    "reason": "Lean oracle returned no result",
                },
            )
        if result.status in (Status.PROVED, Status.CERTIFIED):
            from lanky.backends.lean.witness import mint_witness_from_verified_oracle
            from lanky.proof_ir.lattice import upgrade_to_lean_proved

            tactic = str(result.provenance.get("tactic") or "")
            source = result.provenance.get("lean_source")
            lean_ver = result.provenance.get("lean_version")
            witness = mint_witness_from_verified_oracle(
                str(source or f"-- proved by {self.name} ({tactic})"),
                lean_version=str(lean_ver or getattr(self.session, "version", None) or "lean4"),
                axioms=tuple(result.provenance.get("axioms") or ()),
                obligation_digest=obligation.digest(),
                theorem_name=obligation.id,
            )
            just = ExternalOracle(
                backend=self.name,
                witness=source,
                tactic=tactic,
                detail=str(lean_ver or ""),
            )
            base_cert = Certificate(
                obligation_id=obligation.id,
                status="unproved",
                evidence_tier=None,
                proof=None,
                backend=self.name,
                metadata={"obligation_digest": obligation.digest()},
            )
            return upgrade_to_lean_proved(
                base_cert,
                witness,
                proof=Discharge(justification=just, goal=obligation.goal, origin=obligation.origin),
                backend=self.name,
                extra_metadata={
                    "obligation_digest": obligation.digest(),
                    "tactic": tactic,
                    "lean_version": lean_ver,
                },
            )
        if result.status is Status.REFUTED:
            cex = result.provenance.get("counterexample")
            reason = (
                result.provenance.get("reason")
                or result.provenance.get("lean_reason")
            )
            return Certificate(
                obligation_id=obligation.id,
                status="refuted",
                evidence_tier=EvidenceTier.REFUTED,
                proof=None,
                counterexample=cex if isinstance(cex, dict) else None,
                backend=self.name,
                metadata={
                    "obligation_digest": obligation.digest(),
                    "reason": reason,
                },
            )
        declined = result.provenance.get("lean_declined") or result.provenance.get("declined")
        reason = declined or result.provenance.get("lean_reason") or "Lean did not prove it"
        late = result.provenance.get("timed_out")
        if late:
            reason = f"{TIMED_OUT}: {reason}"
        return Certificate(
            obligation_id=obligation.id,
            status="declined" if declined else "unproved",
            evidence_tier=None,
            proof=None,
            backend=self.name,
            metadata={
                "obligation_digest": obligation.digest(),
                "reason": str(reason),
                **({"timed_out": True} if late else {}),
            },
        )

    def prove_obligations(self, obligations: Sequence[Obligation], /) -> tuple[Certificate, ...]:
        """Batch-prove ``obligations`` sharing availability, proof cache, and REPL session."""
        if not obligations:
            return ()
        available, reason = self.availability()
        if not available:
            from lanky.proof_ir.types import Certificate

            return tuple(
                Certificate(
                    obligation_id=ob.id,
                    status="declined",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": ob.digest(),
                        "reason": reason,
                    },
                )
                for ob in obligations
            )
        self._ensure_cache()
        return tuple(self.prove_obligation(ob) for ob in obligations)

    # }}}

