"""The Lean oracle: kernel-checked proofs via ``lean_interact`` (core Lean and Mathlib).

Prints statements via :mod:`lanky.backends.lean.printer`, runs the tactic ladder
from :mod:`lanky.backends.lean.tactics`, verifies obligations part-by-part
(:mod:`lanky.obligations`), audits axioms, and caches verified answers in
:class:`~lanky.backends.lean.cache.ProofCache`.
"""

from __future__ import annotations

import os
import shutil
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lanky.proof_ir.types import Certificate, Obligation

from lanky import cas as _cas
from lanky import mathlib as mathlib_mode
from lanky.audit import refusal
from lanky.backends.lean import limits as _limits
from lanky.backends.lean import session as _lean_session  # noqa: F401
from lanky.backends.lean._oracle_obligations import (  # noqa: F401
    _LEFT_OPEN,
    _PARTS_SHOWN,
    _WITNESS_HOW,
    _claim_questions,
    _condition_sources,
    _fallback_attempts,
    _how_text,
    _LeanObligationMixin,
    _missed_text,
    _side_condition_reason,
    _side_tactics,
    _Unkept,
)
from lanky.backends.lean.cache import ProofCache, _mathlib_key
from lanky.backends.lean.limits import (  # noqa: F401
    DEFAULT_BUDGET,
    DEFAULT_VACUITY_BUDGET,
    VACUITY_KINDS,
)
from lanky.backends.lean.printer import (
    _EXPONENTIAL_LEMMAS,
    COMBINATION_NORM,
    LeanStatement,
    UnsupportedTerm,
    _goal_intro,
    claim_statement,
    combination_norm,
    default_proof_cache_dir,
    exponential_laws,
    hypothesis_names,
    sum_scripts,
)
from lanky.backends.lean.session import (  # noqa: F401
    _ASKING,
    _ASKING_LOCK,
    _OPENED,
    _SHARED_LOCK,
    BUDGET_SPENT,
    DEFAULT_TIMEOUT,
    UNAUDITED,
    LeanSession,
    _jobs,
    _lean_interact_installed,
    _mathlib_jobs,
    _out_of_time,
    _pool_of,
    _shared_session,
    _spent,
    default_cache_dir,
    heartbeats,
    kill_servers,
    out_of_heartbeats,
)
from lanky.backends.lean.tactics import (  # noqa: F401
    _CANNOT_REFUTE,
    _ELEMENTARY_LEMMAS,
    _OFF_THE_CUT_CLOSERS,
    _WITNESS,
    BASE_TACTICS,
    MATHLIB_TACTICS,
    SIDE_CONDITION_TACTICS,
    _goal_is_false,
    _mathlib_tactics,
    _nonzero,
    _plugin_strategy_scripts,
    _steps,
    conjunction_scripts,
    domain_sum_scripts,
    family_induction_scripts,
    fiber_scripts,
    induction_over_families,
    induction_scripts,
    part_scripts,
    reduction_scripts,
    tactic_ladder,
)
from lanky.citations import Proved, ProvedTexts
from lanky.deadline import TIMED_OUT
from lanky.induction import Finder
from lanky.ledger import Fact, Status
from lanky.obligations import (
    obligation_of,
)
from lanky.outline import found_proof

__all__ = [
    "BASE_TACTICS",
    "BUDGET_SPENT",
    "COMBINATION_NORM",
    "DEFAULT_BUDGET",
    "DEFAULT_TIMEOUT",
    "DEFAULT_VACUITY_BUDGET",
    "MATHLIB_TACTICS",
    "SIDE_CONDITION_TACTICS",
    "UNAUDITED",
    "VACUITY_KINDS",
    "LeanOracle",
    "LeanSession",
    "ProofCache",
    "claim_statement",
    "combination_norm",
    "conjunction_scripts",
    "decline",
    "default_cache_dir",
    "default_proof_cache_dir",
    "domain_sum_scripts",
    "exponential_laws",
    "family_induction_scripts",
    "fiber_scripts",
    "forget_scripts",
    "hypothesis_names",
    "induction_over_families",
    "induction_scripts",
    "kill_servers",
    "part_scripts",
    "reduction_scripts",
    "refused_account",
    "refused_scripts",
    "sum_scripts",
    "tactic_ladder",
    "use_certificate",
    "use_tactic",
]

# Re-exported private helpers kept accessible on the oracle module for compat/tests.
_COMPAT_EXPORTS = (
    _CANNOT_REFUTE,
    _ELEMENTARY_LEMMAS,
    _EXPONENTIAL_LEMMAS,
    _OPENED,
    _goal_intro,
    _goal_is_false,
    _mathlib_tactics,
    _plugin_strategy_scripts,
    _steps,
    shutil,
)


def _sympy_imports() -> bool:
    return _cas.is_available()




# {{{ the oracle


class LeanOracle(_LeanObligationMixin):
    """Establish facts by proving them in Lean (core Lean or Mathlib)."""

    name = "lean"

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        session: LeanSession | None = None,
        budget: float | None = None,
        vacuity_budget: float | None = None,
    ) -> None:
        self.timeout = timeout
        self.budget = budget
        self.vacuity_budget = vacuity_budget
        self._pinned = session
        self._sessions: dict[str | None, LeanSession] = {}
        self.tactics: dict[str, str] = {}
        self.side_tactics: dict[str, dict[int, str]] = {}
        self.certificates: dict[str, Finder] = {}
        self.declines: dict[str, str] = {}
        self.proofs: ProofCache | None = None
        self._on_path: tuple[str] | None = None
        self.proved_texts = ProvedTexts()

    def _decline(self, fact: Fact, reason: str, **extra: Any) -> Fact:
        return fact.with_status(
            fact.status, lean_declined=reason, declined=f"{self.name}: {reason}", **extra
        )

    def _ensure_cache(self) -> ProofCache:
        if self.proofs is None:
            self.proofs = ProofCache(default_proof_cache_dir())
        return self.proofs

    def _cache_key(self, session: LeanSession) -> str | None:
        if session.mathlib is not None:
            return _mathlib_key(session.mathlib)
        return session.version if self._pinned is not None else self._cache_version()

    @property
    def session(self) -> LeanSession:
        """The active :class:`LeanSession` for the current mode."""
        if self._pinned is not None:
            return self._pinned
        project = mathlib_mode.project_directory()
        session = self._sessions.get(project)
        if session is None:
            session = self._sessions[project] = _shared_session(project)
        session.timeout = self.timeout
        return session

    def _core_first(self) -> LeanSession:
        session = self.session
        if session.mathlib is None:
            return session
        core = self._sessions.get(None)
        if core is None:
            core = self._sessions[None] = _shared_session(None)
        core.timeout = self.timeout if session is not self._pinned else session.timeout
        return core

    @property
    def _pool(self) -> list[LeanSession]:
        first = self._core_first()
        pool = first._pool or []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def close(self) -> None:
        """Stop every REPL opened by this oracle."""
        taken = [*self._sessions.values()]
        if self._pinned is not None:
            taken.append(self._pinned)
        for first in dict.fromkeys(taken):
            with _SHARED_LOCK:
                members = list(first._pool or [first])
                if first._pool is not None:
                    del first._pool[1:]
            for session in members:
                session.close()

    @session.setter
    def session(self, session: LeanSession) -> None:
        self._pinned = session

    def trust_class(self) -> str:
        """Lean's kernel checks the proof (``"kernel"``)."""
        return "kernel"

    def availability(self) -> tuple[bool, str]:
        """Whether Lean can be driven here, and the one-line reason if not."""
        if os.environ.get("LANKY_LEAN_DISABLE"):
            return False, "disabled by LANKY_LEAN_DISABLE"
        if shutil.which("lean") is None:
            return False, "lean is not on PATH"
        if not _lean_interact_installed():
            return False, 'lean_interact is not installed (pip install "lanky[lean]")'
        session = self.session
        if session.mathlib is not None:
            return self._mathlib_availability(session)
        if session.error is not None:
            return False, session.error
        if session.server is None:
            version = session.version or self._cache_version()
            built = "untested until the first fact: the REPL is built on demand"
            return True, f"{built}, Lean {version}" if version else built
        return True, f"Lean {session.version}" if session.version else ""

    @staticmethod
    def _mathlib_availability(session: LeanSession) -> tuple[bool, str]:
        assert session.mathlib is not None
        if session.error is not None:
            return False, session.error
        problem = mathlib_mode.problem(session.mathlib)
        if problem is not None:
            return False, problem
        if session.server is None:
            version = mathlib_mode.toolchain(session.mathlib)
            pinned = os.environ.get("LANKY_LEAN_VERSION")
            if pinned and version and pinned.lstrip("v") != version.lstrip("v"):
                return False, (
                    f"LANKY_LEAN_VERSION is {pinned}, but the Mathlib project at "
                    f"{session.mathlib} runs Lean {version}"
                )
            revision = mathlib_mode.revision(session.mathlib)
            tag = revision.split(" (", 1)[0] if revision else None
            lean = f"Lean {version}, " if version else ""
            mathlib = f"Mathlib {tag}" if tag else "Mathlib"
            return True, (
                "untested until the first fact: the REPL is built on demand, "
                f"{lean}with {mathlib} from {session.mathlib}"
            )
        return True, f"Lean {session.version} with Mathlib {session.mathlib_revision}"

    def refused_scripts(self) -> dict[str, dict[str, str]]:
        """Scripts pinned on this oracle via :func:`use_tactic` that the screen refuses."""
        found: dict[str, dict[str, str]] = {}
        for fact_id, script in self.tactics.items():
            said = refused_account(script)
            if said is not None:
                found.setdefault(fact_id, said)
        for fact_id, pins in self.side_tactics.items():
            for script in pins.values():
                said = refused_account(script)
                if said is not None:
                    found.setdefault(fact_id, said)
        return found

    def forget_scripts(self, fact_ids: Any) -> None:
        """Remove scripts pinned for ``fact_ids`` on this oracle."""
        for fact_id in fact_ids:
            self.tactics.pop(fact_id, None)
            self.side_tactics.pop(fact_id, None)

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` lands in the active Lean fragment or offers a Lean obligation."""
        if fact.term is None:
            return False
        if callable(getattr(fact.term, "lean_obligation", None)):
            return True
        try:
            claim_statement(fact, self._mathlib())
        except (UnsupportedTerm, AttributeError, TypeError, ValueError):
            return False
        return True

    def not_taken(self, fact: Fact, /) -> dict[str, Any]:
        """Provenance explaining why :meth:`can_establish` declined ``fact``."""
        if fact.term is None or callable(getattr(fact.term, "lean_obligation", None)):
            return {}
        try:
            claim_statement(fact, self._mathlib())
        except UnsupportedTerm as exc:
            return {"lean_declined": str(exc)}
        except (AttributeError, TypeError, ValueError) as exc:
            return {
                "lean_declined": (
                    f"the Lean printer could not state it ({type(exc).__name__}: {exc})"
                )
            }
        return {}

    def missing(self, fact: Fact, /) -> tuple[str, ...]:
        """Components (``"lean"``, ``"mathlib"``, ``"cas"``) missing to prove ``fact``."""
        settled = (Status.PROVED, Status.CERTIFIED, Status.REFUTED)
        if fact.status in settled or fact.is_reading or fact.is_cited or fact.term is None:
            return ()
        if fact.provenance.get("unfaithful") or fact.id in self.declines:
            return ()
        available, _ = self.availability()
        with_mathlib = mathlib_mode.project_directory() is not None
        if callable(getattr(fact.term, "lean_obligation", None)):
            if available:
                return ("mathlib",) if fact.provenance.get("lean_needs_mathlib") else ()
            try:
                obligation = obligation_of(fact.term)
            except Exception:  # noqa: BLE001
                return ()
            if obligation is None or obligation.declined or not obligation.parts:
                return ()
            reals = any(getattr(part, "mathlib", False) for part in obligation.parts)
            return ("lean", "mathlib") if reals and not with_mathlib else ("lean",)
        stated: dict[bool, LeanStatement] = {}
        for mathlib in (False, True):
            try:
                stated[mathlib] = claim_statement(fact, mathlib)
            except (UnsupportedTerm, AttributeError, TypeError, ValueError):
                continue
        if not stated:
            return ()
        needs: list[str] = []
        if not available:
            needs.append("lean")
        if False not in stated and not with_mathlib:
            needs.append("mathlib")
        if (
            available
            and with_mathlib
            and True in stated
            and not _sympy_imports()
            and induction_over_families(stated[True])
        ):
            needs.append("cas")
        return tuple(needs)

    def remedy(self, piece: str, /) -> str:
        """One-line installation command for a missing piece named by :meth:`missing`."""
        if piece == "lean":
            disabled = bool(os.environ.get("LANKY_LEAN_DISABLE"))
            steps = []
            if disabled or not _lean_interact_installed():
                steps.append('pip install "lanky[lean]"')
            if disabled or shutil.which("lean") is None:
                steps.append(
                    f"Lean {mathlib_mode.MATHLIB_REVISION} from elan "
                    f"(elan default {mathlib_mode.TOOLCHAIN})"
                )
            return ", and ".join(steps)
        if piece == "mathlib":
            return (
                "python -m lanky.mathlib ~/mathlib (about 7 GB), then "
                "export LANKY_LEAN_MATHLIB=~/mathlib"
            )
        if piece == "cas":
            return 'pip install "lanky[cas]"'
        return ""

    def _mathlib(self) -> bool:
        return self.session.mathlib is not None

    def _budget(self, fact: Fact) -> float | None:
        return _limits.seconds_for(self, fact)

    def limits(self) -> dict[str, float | None]:
        """What one claim may use, for ``--report json`` (see :mod:`lanky.costs`)."""
        return _limits.limits_of(self)

    def establish(self, fact: Fact, /) -> Fact | None:
        """Prove ``fact`` via Lean (cache, core routing, tactic ladder, or obligation parts)."""
        self.proved_texts.forget(fact.id)
        declined = self.declines.get(fact.id)
        if declined is not None:
            return self._decline(fact, declined)
        if callable(getattr(fact.term, "lean_obligation", None)):
            return self._establish_obligation(fact)
        session = self.session
        core = self._core_route(fact, session)
        if core is not None:
            proved = self._establish_claim(fact, core)
            if proved.status is Status.PROVED:
                return proved
            self.proved_texts.forget(fact.id)
            if late := proved.provenance.get("timed_out"):
                fact = fact.with_status(fact.status, timed_out=late)
        return self._establish_claim(fact, session)

    def _core_route(self, fact: Fact, session: LeanSession) -> LeanSession | None:
        if session.mathlib is None or session is self._pinned or fact.kind in VACUITY_KINDS:
            return None
        if (
            self.side_tactics.get(fact.id)
            or fact.id in self.certificates
            or fact.id in self.tactics
        ):
            return None
        try:
            from lanky.oracles.known import proof_of as known_proof

            if known_proof(fact) is not None:
                return None
            statement = claim_statement(fact, False)
        except (UnsupportedTerm, ValueError):
            return None
        return None if statement.side_conditions else self._core_first()

    def _establish_claim(self, fact: Fact, session: LeanSession) -> Fact:
        mathlib = session.mathlib is not None
        try:
            statement = claim_statement(fact, mathlib)
        except UnsupportedTerm as exc:
            return self._decline(fact, str(exc))
        available, reason = self.availability()
        if not available:
            return self._decline(fact, reason)
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return self._decline(fact, str(exc))
        until = None if budget is None else time.monotonic() + budget
        self._ensure_cache()
        pins = self.side_tactics.get(fact.id, {})
        for index, script in pins.items():
            said = refused_account(script)
            if said is not None:
                return self._decline(fact, said["reason"], tactic_refused=said)
            if index >= len(statement.side_conditions):
                count = len(statement.side_conditions)
                return self._decline(
                    fact,
                    f"pinned side condition {index} exceeds the statement's {count} conditions",
                )
        override = self.tactics.get(fact.id)
        library = False
        if override is None:
            try:
                from lanky.oracles.known import proof_of as known_proof

                override = known_proof(fact)
            except ValueError as exc:
                return self._decline(fact, str(exc))
            library = override is not None
        if override is not None:
            refused = refusal(override, library=library)
            if refused is not None:
                why, _fix = refused
                if library:
                    return self._decline(
                        fact, f"the library proof kept for it is not sent to Lean: {why}"
                    )
                said = refused_account(override)
                assert said is not None
                return self._decline(fact, said["reason"], tactic_refused=said)
            ladder = [override]
        else:
            try:
                ladder = tactic_ladder(statement, self.certificates.get(fact.id), until)
            except ValueError as exc:
                return self._decline(fact, str(exc))
            if _spent(until):
                fact = _limits.search_cut(fact, budget)
        key = self._cache_key(session)
        if key is not None:
            kept = self._claim_from_cache(fact, statement, ladder, key, budget)
            if kept is not None:
                return kept
        if not session.ready():
            return fact.with_status(fact.status, lean_tried=0, lean_reason=session.error)
        until = None if budget is None else time.monotonic() + budget
        short: list[str] = []
        proved: str | None = None
        outcome: dict[str, Any] | None
        conditions, declined = self._side_conditions(statement, pins, until, short)
        if declined is not None:
            if session.error is not None:
                return fact.with_status(fact.status, lean_tried=0, lean_reason=session.error)
            if _spent(until):
                outcome = {
                    "lean_tried": 0,
                    "lean_budget": budget,
                    "lean_reason": (
                        f"the ladder's budget of {budget:g} s ran out while the statement's "
                        "side conditions were tried"
                    ),
                }
            else:
                outcome = {"lean_declined": declined, "declined": f"{self.name}: {declined}"}
            return self._stopping(fact, session, statement, ladder, budget, short, outcome)
        last = ""
        tried = 0
        exhausted = 0
        for tactic in ladder:
            source = statement.source(tactic)
            if exhausted >= _limits.exhausted_limit(fact):
                break
            if _spent(until):
                short.append(source)
                break
            closed, detail, _cached, answered = self._ask(session, source, until)
            if detail == BUDGET_SPENT:
                short.append(source)
                break
            if not answered and _out_of_time(detail):
                short.append(source)
            tried += 1
            if closed:
                proved = tactic
                break
            last = detail
            exhausted += out_of_heartbeats(detail)
            if session.error is not None:
                break
        if session.error is not None:
            return fact.with_status(fact.status, lean_tried=tried, lean_reason=session.error)
        if proved is not None:
            outcome = None
        elif tried < len(ladder) and exhausted >= _limits.exhausted_limit(fact):
            outcome = _limits.out_of_steps(tried, len(ladder), exhausted, last)
        elif tried < len(ladder):
            spent = (
                f"the ladder's budget of {budget:g} s ran out after {tried} of its "
                f"{len(ladder)} attempts"
            )
            outcome = {
                "lean_tried": tried,
                "lean_budget": budget,
                "lean_reason": f"{spent}; the last: {last}" if last else spent,
            }
        else:
            outcome = {"lean_tried": tried, "lean_reason": last}
        result = self._stopping(fact, session, statement, ladder, budget, short, outcome)
        if proved is None:
            return result
        source = statement.source(proved)
        return self._proved_claim(fact, statement, proved, source, conditions, session.version)

    def written(self, source: str, fact: Fact | None = None) -> tuple[dict | None, str, bool]:
        """Check compiled written proof ``source``; return ``(record, reason, cached)``."""
        available, reason = self.availability()
        if not available:
            return None, reason, False
        try:
            heartbeats()
        except ValueError as exc:
            return None, str(exc), False
        session = self.session
        cache = self._ensure_cache()
        key = self._cache_key(session)
        if key is not None:
            kept = cache.said(key, source)
            if kept is not None:
                return kept, "", True
        if not session.ready():
            return None, session.error or "no Lean session", False
        budget: float | None = None
        if fact is not None:
            try:
                budget = self._budget(fact)
            except ValueError as exc:
                return None, str(exc), False
        until = None if budget is None else time.monotonic() + budget
        record, reason = session.said(source, until)
        if record is not None:
            answered = self._answer_key(session)
            if answered is not None:
                cache.keep_said(answered, source, record)
        return record, reason, False

    def _stopping(
        self,
        fact: Fact,
        session: LeanSession,
        statement: LeanStatement,
        ladder: list[str],
        budget: float | None,
        short: list[str],
        outcome: dict | None,
    ) -> Fact:
        if short and outcome is not None:
            outcome = _limits.stopped_by_the_clock(outcome, len(short), session.timeout)
        if short and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None:
                self.proofs.stop(
                    key,
                    _claim_questions(statement, ladder, self.side_tactics.get(fact.id, {})),
                    budget,
                    session.timeout,
                    {"fields": outcome},
                )
        return _limits.with_outcome(fact, outcome)

    def _proved_claim(
        self,
        fact: Fact,
        statement: LeanStatement,
        tactic: str,
        source: str,
        conditions: list[str],
        version: str | None,
    ) -> Fact:
        extra: dict[str, Any] = {}
        if statement.citable and fact.term is not None:
            kept = self.proved_texts.record(
                Proved(
                    fact.id,
                    statement.declared_name,
                    statement.as_cited,
                    statement.mathlib,
                    fact.term,
                    source=source,
                )
            )
            if kept:
                extra["lean_as_cited"] = statement.as_cited
        if conditions:
            source = "\n".join((*conditions, source))
            extra["lean_side_conditions"] = [
                condition.proposition for condition in statement.side_conditions
            ]
        if statement.mathlib:
            source = f"import Mathlib\n\n{source}"
            directory = self.session.mathlib
            extra["lean_mathlib"] = self.session.mathlib_revision or (
                mathlib_mode.revision(directory) if directory else None
            )
        extra["found_proof"] = found_proof(
            fact, statement, tactic, given=fact.id in self.tactics
        )
        fact = _limits.settled(fact)
        return fact.with_status(
            Status.PROVED,
            self.name,
            tactic=tactic,
            lean_source=source,
            lean_version=version,
            **extra,
        )

    def _claim_from_cache(
        self,
        fact: Fact,
        statement: LeanStatement,
        ladder: list[str],
        key: str,
        budget: float | None = None,
    ) -> Fact | None:
        cache = self.proofs
        if cache is None:
            return None
        questions = _claim_questions(statement, ladder, self.side_tactics.get(fact.id, {}))
        stop: dict | None | bool = False

        def read(source: str) -> tuple[bool, str] | None:
            nonlocal stop
            kept = cache.get(key, source)
            if kept is not None:
                return kept
            if stop is False:
                stop = cache.stopped(key, questions, budget, self.session.timeout)
            if not stop:
                raise _Unkept
            return None

        def stopped() -> Fact | None:
            fields = stop.get("fields") if isinstance(stop, dict) else None
            return _limits.with_outcome(fact, fields) if isinstance(fields, dict) else None

        try:
            conditions: list[str] = []
            pins = self.side_tactics.get(fact.id, {})
            for index, condition in enumerate(statement.side_conditions):
                closing = None
                for source in _condition_sources(condition, index, pins):
                    kept = read(source)
                    if kept is not None and kept[0]:
                        closing = source
                        break
                if closing is None:
                    if stop:
                        return stopped()
                    return self._decline(fact, _side_condition_reason(condition))
                conditions.append(closing)
            last = ""
            exhausted = 0
            for tried, tactic in enumerate(ladder):
                if exhausted >= _limits.exhausted_limit(fact) and not stop:
                    spent = _limits.out_of_steps(tried, len(ladder), exhausted, last)
                    return _limits.with_outcome(fact, spent)
                source = statement.source(tactic)
                kept = read(source)
                if kept is None:
                    continue
                closed, detail = kept
                if closed:
                    version = key
                    if statement.mathlib:
                        directory = self.session.mathlib
                        version = mathlib_mode.toolchain(directory) if directory else None
                    return self._proved_claim(
                        fact, statement, tactic, source, conditions, version
                    )
                last = detail
                exhausted += out_of_heartbeats(detail)
        except _Unkept:
            return None
        if stop:
            return stopped()
        return fact.with_status(fact.status, lean_tried=len(ladder), lean_reason=last)

    def _side_conditions(
        self,
        statement: LeanStatement,
        pins: dict[int, str],
        until: float | None = None,
        short: list[str] | None = None,
    ) -> tuple[list[str], str | None]:
        session = self.session
        proved: list[str] = []
        for index, condition in enumerate(statement.side_conditions):
            closing = None
            for source in _condition_sources(condition, index, pins):
                closed, detail, _cached, answered = self._ask(session, source, until)
                if closed:
                    closing = source
                    break
                if not answered and _out_of_time(detail) and short is not None:
                    short.append(source)
                if session.error is not None:
                    return proved, session.error
                if _spent(until):
                    if short is not None:
                        short.append(source)
                    return proved, BUDGET_SPENT
            if closing is None:
                return proved, _side_condition_reason(condition)
            proved.append(closing)
        return proved, None

    def prove_obligation(self, obligation: Obligation, /) -> Certificate:
        """Prove or refute an :class:`~lanky.proof_ir.Obligation` into a :class:`Certificate`."""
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

    # {{{ obligations


# }}}


def use_tactic(claim: Any, script: str, *, side_condition: int | None = None) -> None:
    """Pin a Lean tactic script for ``claim`` (or one of its side conditions)."""
    if side_condition is not None and (type(side_condition) is not int or side_condition < 0):
        raise ValueError("side_condition must be a zero-based index")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        if side_condition is not None:
            oracle.side_tactics.setdefault(fact_id, {})[side_condition] = script
            continue
        oracle.tactics[fact_id] = script


def refused_account(script: str) -> dict[str, str] | None:
    """Return ``{"reason", "fix"}`` if ``script`` fails the audit screen, else ``None``."""
    refused = refusal(script)
    if refused is None:
        return None
    why, fix = refused
    return {
        "reason": f"the script use_tactic gives it is not sent to Lean, since {why}",
        "fix": fix,
    }


def refused_scripts() -> dict[str, dict[str, str]]:
    """Refused ``use_tactic`` scripts across registered Lean oracles, keyed by fact id."""
    import lanky.oracles  # noqa: F401
    from lanky.plugins import registry

    found: dict[str, dict[str, str]] = {}
    for oracle in registry.oracles:
        if isinstance(oracle, LeanOracle):
            for fact_id, said in oracle.refused_scripts().items():
                found.setdefault(fact_id, said)
    return found


def forget_scripts(fact_ids: Any) -> None:
    """Remove pinned scripts for ``fact_ids`` on every registered Lean oracle."""
    from lanky.plugins import registry

    for oracle in registry.oracles:
        if isinstance(oracle, LeanOracle):
            oracle.forget_scripts(fact_ids)


def use_certificate(claim: Any, finder: Finder) -> None:
    """Register a custom family-induction certificate ``finder`` for ``claim``."""
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.certificates[fact_id] = finder


def decline(claim: Any, reason: str) -> None:
    """Have the Lean oracle decline ``claim`` with ``reason``, leaving it to later oracles."""
    if not isinstance(reason, str) or not reason.strip():
        raise TypeError("decline() needs the reason, which the ledger records")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.declines[fact_id] = reason


def _claim_id(claim: Any) -> str:
    fact_id = getattr(claim, "id", None)
    if fact_id is None and hasattr(claim, "fact"):
        fact_id = claim.fact().id
    return str(claim) if fact_id is None else fact_id


def _lean_oracles() -> list[LeanOracle]:
    import lanky.oracles  # noqa: F401
    from lanky.plugins import registry

    oracles = [oracle for oracle in registry.oracles if isinstance(oracle, LeanOracle)]
    if not oracles:
        raise LookupError("no Lean oracle is registered")
    return oracles
