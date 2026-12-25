"""The Lean oracle: kernel-checked proofs via ``lean_interact`` (core Lean and Mathlib).

Prints statements via :mod:`lanky.backends.lean.printer`, runs the tactic ladder
from :mod:`lanky.backends.lean.tactics`, verifies obligations part-by-part
(:mod:`lanky.obligations`), audits axioms, and caches verified answers in
:class:`~lanky.backends.lean.cache.ProofCache`.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import threading
import time
from dataclasses import replace
from typing import Any

import pymbolic.primitives as prim

from lanky import cas as _cas
from lanky import mathlib as mathlib_mode
from lanky.audit import audited, declares, refusal
from lanky.backends.lean import session as _lean_session
from lanky.backends.lean.cache import ProofCache, _mathlib_key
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
from lanky.backends.lean.session import (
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
    kill_servers,
)
from lanky.backends.lean.tactics import (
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
from lanky.citations import Proved, ProvedTexts, restatements
from lanky.induction import Finder
from lanky.ledger import Fact, Status
from lanky.obligations import (
    attempts,
    negation_source,
    obligation_of,
    part_statement,
    theorem_name,
)
from lanky.oracles.known import proof_of as known_proof
from lanky.outline import found_proof
from lanky.terms import Exists, Forall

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

DEFAULT_BUDGET = 120.0
DEFAULT_VACUITY_BUDGET = 30.0
VACUITY_KINDS = frozenset({"hypotheses", "goal-guard"})


def _sympy_imports() -> bool:
    return _cas.is_available()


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
    if isinstance(body, prim.Comparison) and body.operator == "!=":
        scripts.append(_nonzero(condition))
    if isinstance(body, prim.LogicalOr) and any(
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


# {{{ the oracle


class LeanOracle:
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
        vacuity = fact.kind in VACUITY_KINDS
        given = self.vacuity_budget if vacuity else self.budget
        if given is not None and not math.isfinite(given):
            keyword = "vacuity_budget" if vacuity else "budget"
            raise ValueError(
                f"the oracle's {keyword} is {given!r}, which is not a finite number of seconds"
            )
        if given is None:
            variable = "LANKY_LEAN_VACUITY_BUDGET" if vacuity else "LANKY_LEAN_BUDGET"
            text = os.environ.get(variable)
            if text is None:
                given = DEFAULT_VACUITY_BUDGET if vacuity else DEFAULT_BUDGET
            else:
                try:
                    given = float(text)
                except ValueError:
                    given = math.nan
                if not math.isfinite(given):
                    raise ValueError(
                        f"{variable} is {text!r}, which is not a finite number of seconds"
                    )
        return given if given > 0 else None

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
        for tactic in ladder:
            source = statement.source(tactic)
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
            if session.error is not None:
                break
        if session.error is not None:
            return fact.with_status(fact.status, lean_tried=tried, lean_reason=session.error)
        if proved is not None:
            outcome = None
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
        return fact.with_status(fact.status, **(outcome or {}))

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
            return fact.with_status(fact.status, **fields) if isinstance(fields, dict) else None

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
            for tactic in ladder:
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

    # {{{ obligations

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
        real_key = _mathlib_key(directory) if reals else None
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
        return fact.with_status(
            fact.status, lean_tried=len(records), lean_reason=_missed_text(records), **common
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

    # }}}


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
