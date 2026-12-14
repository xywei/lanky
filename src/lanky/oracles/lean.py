"""The Lean oracle: kernel evidence for a lanky fact.

The design idea. Lean is the platform and lanky is a language hosted on it, so a
fact Lean closes carries the strongest evidence lanky has, the trust class
``kernel``: the proof term was checked by the Lean kernel, not sampled and not
decided by a procedure lanky trusts on its word. The oracle prints the fact's
term with :mod:`lanky.lean`, opens a Lean session through ``lean_interact``, and
tries a fixed ladder of tactic scripts. A script that closes the goal becomes the
fact's provenance, alongside the Lean source, so the claim can be replayed by
hand or rechecked later by ``certify``.

Core Lean 4 by default, no Mathlib: the fragment is what :mod:`lanky.lean` can
print, and the tactics are the ones core Lean ships (``omega``, ``decide``,
``simp``, ``simp_all``, ``obtain``, ``induction``, ``by_cases``). Mathlib mode
is opt-in (see :mod:`lanky.mathlib`): with ``LANKY_LEAN_MATHLIB`` naming a Lake
project, the session imports Mathlib once and elaborates every attempt in that
environment, the statement is printed in the Mathlib dialect, and the ladder
goes on, after the core attempts, to Mathlib's tactics (``norm_num``,
``positivity``, ``ring``, ``field_simp``, ``linarith``, ``nlinarith``), to
an induction for a reduction whose bound a natural parameter sets, to an
induction over families whose step Python finds (:mod:`lanky.induction`),
and to an exchange of finite sums whose order Python finds
(:mod:`lanky.sums`). A fact proved there records the Mathlib revision it was
proved against. A statement
that takes a complex logarithm or square root comes with side conditions, that
each argument stays off the function's branch cut, where Python and Lean read
it differently (see :mod:`lanky.lean`); they are proved before the statement
is tried, and one Lean cannot prove declines the statement. With the variable
unset nothing of this is consulted, and the oracle is the core one.

The ladder is not proof search. It is five cheap attempts and then one strategy
that is derived from the shape of the statement: a statement of the form "for
all ``a`` and ``b`` below a bound, with ``a <= b``, ``f a <= f b``" is proved by
induction on ``b`` with a case split on whether ``a`` has been reached yet, and
that is the shape every scan postcondition has. What makes it a strategy rather
than a hand-written proof of one theorem is that the induction variable, the
variable to split on, and the hypotheses to instantiate are all read off the
term (see :func:`induction_scripts`). The statement is the integer reading of
the lanky one (see :mod:`lanky.lean`), so a natural is an ``Int`` with ``0 ≤ b``
among its hypotheses, and the strategy trades it for a ``Nat`` before it
induces.

A fact the ladder does not close is returned unchanged, with what was tried in
its provenance, so the weaker oracles still run and the ledger still shows the
claim.

What closes a claim is a command with no error, no ``sorry`` and a positive
axiom audit: every command ends with ``#print axioms`` of each theorem it
declares, named from the root, and Lean has to answer that each rests on
nothing beyond Lean's own axioms (:mod:`lanky.audit`). A claim's theorem
names its hypotheses as the file does, ``pde`` and ``stored``
(:func:`claim_statement`), and its command goes on to prove the text a
citation of it restates, ``Lanky.name.as_cited``, which the oracle keeps for
the parts that cite the claim (:mod:`lanky.citations`). A script pinned with
:func:`use_tactic` is screened before it is sent.

A plugin's claim is not printed from its term and sent up the ladder. Its term
offers an obligation (:mod:`lanky.obligations`): the claim in parts, each a
closed lanky term, with the hints the plugin's solver found. Each part is
proved on its own, ``omega`` first and then with its hints, the parts at once
in a pool of core sessions, and every answer of Lean's is kept by the hash of
its source (:class:`ProofCache`); a claim the solver refuted is checked at its
counterexample instead (see :meth:`LeanOracle.establish`).

Availability is a two-step story, because building the Lean REPL is slow the
first time (it clones and ``lake build``s a small project, which needs the
network) and instantaneous afterwards. :meth:`LeanOracle.availability` answers
the cheap question, whether ``lean`` is on the ``PATH`` and ``lean_interact``
imports, so that ``lanky check`` does not pay for a build just to print a
status line. The build happens on the first fact, and if it fails the reason is
remembered and reported from then on: an unavailable oracle is a clean no-op
with a one-line explanation under ``lanky check --verbose``.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from dataclasses import replace
from importlib.util import find_spec
from typing import Any

import pymbolic.primitives as prim

from lanky import mathlib as mathlib_mode
from lanky.audit import audit_failure, audited, declares, refusal
from lanky.citations import Proved, ProvedTexts, restatements
from lanky.deadline import Expired, deadline
from lanky.induction import (
    Case,
    Finder,
    Lemma,
    Use,
    domain_conditions,
    find_certificate,
    lemma_of,
    positive_guard_splits,
    substitute,
    substitute_domain,
)
from lanky.lean import (
    LeanStatement,
    UnsupportedTerm,
    dialect,
    domain_guards,
    is_natural,
    lean_identifier,
    number_type,
    render_term,
    statement_of,
)
from lanky.ledger import Fact, Status
from lanky.obligations import (
    attempts,
    negation_source,
    obligation_of,
    part_statement,
    theorem_name,
)
from lanky.oracles.known import proof_of as known_proof
from lanky.outline import FamilyPlan, Script, SumPlan, found_proof
from lanky.prelude import FinType, FnType, Nat, Refined
from lanky.terms import (
    Add,
    Comparison,
    Elementary,
    Exists,
    Forall,
    Sum,
    Var,
    conjuncts,
    free_variables,
    init_args,
    structurally_equal,
)

__all__ = [
    "COMBINATION_NORM",
    "LeanOracle",
    "LeanSession",
    "ProofCache",
    "UNAUDITED",
    "claim_statement",
    "combination_norm",
    "decline",
    "default_cache_dir",
    "default_proof_cache_dir",
    "family_induction_scripts",
    "hypothesis_names",
    "induction_over_families",
    "induction_scripts",
    "kill_servers",
    "part_scripts",
    "reduction_scripts",
    "sum_scripts",
    "tactic_ladder",
    "use_certificate",
    "use_tactic",
]

#: Seconds one tactic attempt may take before the session is asked to give up.
DEFAULT_TIMEOUT = float(os.environ.get("LANKY_LEAN_TIMEOUT", "60"))

#: Seconds the whole ladder may take over one fact, unless ``LANKY_LEAN_BUDGET``
#: says otherwise (#83): the search for an induction's certificates, the side
#: conditions and every attempt, each attempt given what is left when it is
#: less than its timeout. Two attempts that run to the default timeout.
DEFAULT_BUDGET = 120.0

#: Seconds the ladder may take over a question whether a fact is vacuous,
#: unless ``LANKY_LEAN_VACUITY_BUDGET`` says otherwise: whether its hypotheses
#: are inconsistent, or its goal's guard empty, which a check asks after a
#: proof and whose answer is almost always no (#83).
DEFAULT_VACUITY_BUDGET = 30.0

#: The kinds of the facts that ask whether a claim is vacuous
#: (:func:`lanky.check.hypotheses_fact`, :func:`lanky.check.goal_guard_fact`).
VACUITY_KINDS = frozenset({"hypotheses", "goal-guard"})

#: What :meth:`LeanSession.run` answers for an attempt it did not send, because
#: nothing was left of the budget it was given.
BUDGET_SPENT = "the budget ran out before the attempt was sent"

#: MiB of anonymous memory a REPL may gain over what it held once started
#: before its session starts it again, between two commands, unless
#: ``LANKY_LEAN_SESSION_MEMORY`` says otherwise (``0`` never does). The REPL
#: keeps every command's environment, proof term and info trees until it ends,
#: about 15 MB for a part of a cast, and four sessions checking a file of 900
#: parts grew past 15 GB. A core REPL starts again in under a second, a
#: Mathlib one in the import's six, every few hundred small commands.
DEFAULT_SESSION_MEMORY = 512.0


def _session_memory() -> float:
    """The cap of :data:`DEFAULT_SESSION_MEMORY`, read when it is applied."""
    text = os.environ.get("LANKY_LEAN_SESSION_MEMORY")
    if text:
        try:
            return max(0.0, float(text))
        except ValueError:
            pass
    return DEFAULT_SESSION_MEMORY


def _anonymous_kib(pid: int) -> int | None:
    """``RssAnon`` of a process in KiB, from ``/proc``; ``None`` where there is none."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as status:
            for line in status:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _children(pid: int) -> list[int] | None:
    """The processes ``pid``'s threads started, from ``/proc``; ``None`` where it lists none.

    ``[]`` for a process that is gone. ``None`` when the kernel was built
    without the ``children`` files (``CONFIG_PROC_CHILDREN``).
    """
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return []
    named: list[int] = []
    listed = False
    for thread in threads:
        try:
            with open(f"/proc/{pid}/task/{thread}/children", encoding="ascii") as handle:
                text = handle.read()
        except FileNotFoundError:
            continue
        except OSError:
            listed = True
            continue
        listed = True
        named.extend(int(child) for child in text.split() if child.isdigit())
    if not listed and os.path.isdir(f"/proc/{pid}/task"):
        return None
    return named


def _process_tree(pid: int) -> list[int]:
    """``pid`` and every process under it, read from ``/proc``; ``[pid]`` where it cannot be.

    Each thread's ``children`` file names the processes it started, so the
    walk reads a few files of the REPL's own, the ``lake env`` wrapper and
    the ``repl`` under it, and never the rest of the machine. A kernel without
    those files has the tree walked by psutil, which looks at every process.
    """
    tree = [pid]
    index = 0
    while index < len(tree):
        named = _children(tree[index])
        index += 1
        if named is None:
            try:
                import psutil

                below = psutil.Process(pid).children(recursive=True)
            except Exception:
                return [pid]
            return [pid, *(process.pid for process in below)]
        tree.extend(child for child in named if child not in tree)
    return tree


def _held_memory(server: Any) -> float | None:
    """MiB of anonymous memory the REPL's processes hold; ``None`` where it cannot be read.

    Anonymous memory rather than resident: a Mathlib REPL maps six GB of
    compiled library files, pages the kernel shares between sessions and takes
    back under pressure, while what grows with every command is the
    environments the REPL keeps, which are anonymous. Read from ``/proc``, so
    on Linux only; elsewhere no session is started again for its memory. The
    processes are the REPL's own tree (:func:`_process_tree`): psutil's walk
    looked at every process on the machine at every command, 16 ms on a host
    with 600 processes, where this reads a few files.
    """
    pid = getattr(getattr(server, "_proc", None), "pid", None)
    if pid is None:
        return None
    held = [kib for kib in map(_anonymous_kib, _process_tree(pid)) if kib is not None]
    if not held:
        return None
    return sum(held) / 1024.0


def _spent(until: float | None) -> bool:
    """Whether the budget that ends at ``until``, on :func:`time.monotonic`'s clock, is spent."""
    return until is not None and time.monotonic() >= until


def _out_of_time(detail: str) -> bool:
    """Whether an attempt Lean did not answer went unanswered for want of time.

    The budget was spent before it was sent (:data:`BUDGET_SPENT`), or the
    driver stopped the REPL at the attempt's timeout, which it reports as a
    ``TimeoutError`` (:meth:`LeanSession.answer`). A REPL that could not be
    reached is not out of time, and is asked again by the next check.
    """
    return detail == BUDGET_SPENT or detail.startswith("TimeoutError")


#: The cheap tactics, tried on the goal as printed, before any script is built.
#: The last one is for a goal ``simp_all`` reduces to linear arithmetic over
#: ``Int``: a natural is an ``Int`` with ``0 ≤ n`` as a hypothesis, so a fact
#: such as ``0 < n + 1``, which ``simp`` knows for a ``Nat``, is one for
#: ``omega`` once the hypothesis is in play.
BASE_TACTICS: tuple[str, ...] = ("omega", "decide", "simp", "simp_all", "simp_all <;> omega")

#: What a compound attempt falls back through once the context is set up. Each
#: arm has to close the goal: a ``simp_all`` that only simplifies would end the
#: ``first`` with the goal still open, and the arms after it would never run.
_CLOSERS = "first | omega | (simp_all; done) | (simp_all <;> omega)"

#: The facts about ``exp``, ``log`` and ``sqrt`` that are not in Mathlib's
#: simp set and that a statement over them most often needs: the exponential
#: of a sum or a difference, the square root of a number that is not
#: positive, which is where Mathlib's total ``Real.sqrt`` is ``0``, the
#: exponential of a complex logarithm, and the complex square root unfolded to
#: the power ``z ^ (2⁻¹ : ℂ)`` it is defined as, which is what Mathlib's simp
#: set knows about (``Complex.sqrt z ^ 2`` is ``z``).
_ELEMENTARY_LEMMAS = (
    "Real.exp_add",
    "Complex.exp_add",
    "Real.exp_sub",
    "Complex.exp_sub",
    "Real.sqrt_eq_zero'",
    "Complex.exp_log",
    "Complex.sqrt",
)


#: The laws of the exponential that turn a sum or a difference in its argument
#: into a product or a quotient: what :func:`exponential_laws` rewrites with.
#: ``neg_one_mul`` comes first because the printer writes ``exp(-c)`` as
#: ``Real.exp ((-1) * c)``, which ``Real.exp_neg`` does not match as it stands.
_EXPONENTIAL_LEMMAS = (
    "neg_one_mul",
    "Real.exp_add",
    "Real.exp_sub",
    "Real.exp_neg",
    "Complex.exp_add",
    "Complex.exp_sub",
    "Complex.exp_neg",
)


def exponential_laws(lemmas: tuple[str, ...] = _EXPONENTIAL_LEMMAS, *, split: bool = False) -> str:
    """An identity between products of exponentials: split each one, clear them, and compare.

    ``exp(a - b) * exp(s - a) == exp(s - b)`` is not an identity of ``ring``,
    whose atoms ``exp(a - b)``, ``exp(s - a)`` and ``exp(s - b)`` are three
    unknowns. Rewritten by the laws of the exponential, ``exp(x + y) ==
    exp(x) * exp(y)``, ``exp(x - y) == exp(x) / exp(y)`` and ``exp(-x) == 1 /
    exp(x)``, each is a quotient of the exponentials of the variables, whose
    denominators ``field_simp`` knows are not zero, and what is left is an
    identity of ``ring``. That is the algebra of a softmax over shifted
    scores: moving the offset of a sum, ``exp(a - b) * sum(exp(s[j] - a) ...)``,
    and merging two partial sums at a new offset.

    ``split`` is for a goal that is a conjunction, as a claim about the parts
    of a state is: each conjunct is taken alone after the rewrite, and one
    the rewrite left ``True`` (``m == m``) is closed as it stands. Every arm
    closes its goal or fails.
    """
    rewrite = f"simp only [{', '.join(lemmas)}]"
    close = "((try field_simp) <;> ring1)"
    if split:
        return f"({rewrite} <;> (repeat' apply And.intro) <;> (first | trivial | {close}))"
    return f"({rewrite} <;> {close})"


def _mathlib_tactics(
    lemmas: tuple[str, ...],
    refuting: bool = False,
    exponential: tuple[str, ...] = _EXPONENTIAL_LEMMAS,
) -> tuple[str, ...]:
    """The whole-goal attempts of Mathlib mode, with ``lemmas`` for the elementary functions.

    ``field_simp`` clears the denominators it knows are not zero, from the
    hypotheses, and closes what is left only where that is trivial; followed
    by ``ring``, it closes an identity of rational functions, which is what
    is left of most (#173): sympy's Laplacian of ``log r``, ``(1 - 2*x**2 /
    (x**2 + y**2)) / (x**2 + y**2) + ...`` under ``x**2 + y**2 > 0``, is one.
    It comes after the attempts that close a claim without it, so that a
    claim one of them proves is proved as it was. The last attempt is the
    laws of the exponential (:func:`exponential_laws`), with ``exponential``
    for them, conjunct by conjunct.

    ``refuting`` is for a goal that is ``False`` under binders, the question
    whether a fact is vacuous: ``positivity``, ``ring``, ``field_simp``,
    ``field_simp`` with ``ring``, and ``ring`` after ``push_cast`` close an
    order, an equation or what ``field_simp`` simplifies to one, and none of
    them can show ``False`` from the hypotheses, so they are left out (#83).
    """
    tactics = (
        "norm_num",
        "positivity",
        "ring",
        "field_simp",
        "linarith",
        "nlinarith",
        "(push_cast; ring)",
        "(field_simp; ring)",
        f"simp [{', '.join(lemmas)}]",
        f"simp_all [{', '.join(lemmas)}] <;> linarith",
    )
    if refuting:
        return tuple(tactic for tactic in tactics if tactic not in _CANNOT_REFUTE)
    # an equation of exponentials cannot show False either
    return (*tactics, exponential_laws(exponential, split=True))


#: The whole-goal attempts of Mathlib mode that cannot close ``False`` (see
#: :func:`_mathlib_tactics`).
_CANNOT_REFUTE = frozenset(
    {"positivity", "ring", "field_simp", "(field_simp; ring)", "(push_cast; ring)"}
)


#: The whole-goal attempts Mathlib mode adds after :data:`BASE_TACTICS`. An
#: attempt that leaves a goal open fails as a declaration, so a tactic such as
#: ``norm_num`` that can succeed without closing needs no ``done`` here. A
#: statement with a variable named ``Real`` or ``Complex`` gets them with the
#: lemmas named from the root (see :func:`lanky.lean.global_name`).
MATHLIB_TACTICS: tuple[str, ...] = _mathlib_tactics(_ELEMENTARY_LEMMAS)

#: What closes a side condition once ``norm_num`` has computed the real and
#: imaginary parts of its argument. The condition is a disjunction,
#: ``0 < Complex.re a ∨ Complex.im a ≠ 0``, and ``norm_num`` settles a part
#: that is a constant, which leaves one side of it or nothing: ``x + 1j`` has
#: the imaginary part ``1``. A part that is not constant needs a hypothesis,
#: ``y > 0`` for ``x + y * 1j`` say, so each side is tried with the
#: arithmetic tactics, which read the hypotheses. Every arm closes the goal or
#: fails, so that ``first`` goes on to the next one.
_OFF_THE_CUT_CLOSERS = (
    "first | positivity | linarith | nlinarith "
    "| (left; positivity) | (left; linarith) | (left; nlinarith) "
    "| (right; positivity) | (right; intro; linarith) | (right; intro; nlinarith) "
    "| (right; intro; simp_all; done) | (simp_all; done)"
)

#: The attempts at a side condition (:attr:`lanky.lean.LeanStatement.side_conditions`),
#: each after an ``intros`` that brings any variable and guard the condition
#: quantifies into the context. A side condition says that a complex number is
#: off a branch cut, and is proved from the statement's hypotheses and guards
#: alone, which is what keeps it cheap: two attempts, and a statement whose
#: argument they cannot keep off the cut is declined (see :mod:`lanky.lean`).
SIDE_CONDITION_TACTICS: tuple[str, ...] = (
    f"(try norm_num) <;> {_OFF_THE_CUT_CLOSERS}",
    "simp_all",
)

#: What closes the side goal of a lemma ``simp`` rewrites with, ``a ≠ 0`` for
#: ``Complex.exp_log``, once ``simp`` has taken ``a`` apart into its real and
#: imaginary parts: what is left says that they are not both zero, ``x = 0 →
#: ¬y = 0`` for ``x + y * 1j`` or ``¬x * x + 1 = 0`` for ``x * x + 1``, and
#: the arithmetic tactics show it from the hypotheses (``y > 0``) or from
#: nothing. Every arm closes the goal or fails.
_NONZERO_CLOSERS = (
    "first | positivity | linarith | nlinarith "
    "| (intro; linarith) | (intro; nlinarith) | (intro; positivity)"
)

# A shifted complex number cannot vanish when substituting its only possible
# zero contradicts a norm bound on the original number.
_SHIFT_NONZERO = "intro h; rw [_root_.add_eq_zero_iff_eq_neg] at h; subst_vars; norm_num at *"
_WITNESS = "first " + " ".join(
    f"| (refine ⟨{point}, ?_⟩ <;> norm_num <;> done)" for point in ("1", "0", "-1", "2")
)


def _nonzero(statement: LeanStatement) -> str:
    ext = statement.qualified("Complex.ext_iff")
    return (
        f"first | assumption | ({_SHIFT_NONZERO}; done) "
        f"| (simp [{ext}] <;> {_NONZERO_CLOSERS}; done)"
    )


#: :data:`_CLOSERS`, with Mathlib's closing tactics after the core ones.
_MATHLIB_CLOSERS = (
    f"{_CLOSERS} | linarith | nlinarith | positivity | (ring_nf; done) "
    "| (push_cast; ring) | (norm_num; done)"
)


def _peel_sum(statement: LeanStatement) -> str:
    """Peel the last term off a sum over ``Finset.Ico a (b + 1)``.

    That is how a reduction's bound reads after an induction's step has
    rewritten it. Tried, never required: a goal with no such sum is left as it
    was. The lemmas are named as the statement names root declarations
    (:meth:`lanky.lean.LeanStatement.qualified`).
    """
    insert = statement.qualified("Finset.insert_Ico_right_eq_Ico_add_one")
    return f"try rw [← {insert} (by omega), {statement.qualified('Finset.sum_insert')} (by simp)]"


#: How long importing Mathlib may take when a session starts, in seconds. The
#: first import on a machine reads several gigabytes; later ones are quicker.
MATHLIB_IMPORT_TIMEOUT = float(os.environ.get("LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT", "600"))

#: A command only an environment with Mathlib elaborates, which a Mathlib
#: session runs after ``import Mathlib`` (#138): a sum over a ``Finset`` of
#: real numbers, written with the notation lanky prints its sums with.
MATHLIB_PROBE = "#check (∑ i ∈ Finset.range 2, (i : ℝ))"

#: What a session runs once in each REPL it starts, and sends every command in
#: the environment it leaves (:meth:`LeanSession._environment`): linters only
#: warn, about an unused variable above all, and running them was 15% of a
#: part's time. The text lanky prints is not touched, so ``lean`` replaying
#: the file runs them as it always did, and nothing a proof is taken on
#: changes: an error, a ``sorry`` and the axiom audit are not linters.
QUIET_LINTERS = "set_option linter.all false"

#: Seconds :data:`QUIET_LINTERS` may take, at least: it is part of starting a
#: REPL, as the Mathlib import is, and not an attempt, whose timeout may be a
#: tenth of a second; the REPL answers it in milliseconds.
QUIET_TIMEOUT = 30.0


# {{{ choosing a Lean version


def _sympy_imports() -> bool:
    """Whether sympy, which the induction over families finds its steps with, is installed."""
    try:
        spec = find_spec("sympy")
    except (ImportError, ValueError):  # pragma: no cover - a broken installation
        return False
    return spec is not None and spec.origin is not None


def _lean_interact_installed() -> bool:
    """Whether the driver is really installed, and not a leftover directory.

    An uninstall can leave an empty package directory behind, which Python
    happily reports as a namespace package with no origin. Asking for the origin
    rather than for the spec keeps the oracle from claiming availability it
    cannot back up.
    """
    try:
        spec = find_spec("lean_interact")
    except (ImportError, ValueError):  # pragma: no cover - a broken installation
        return False
    return spec is not None and spec.origin is not None


def _lean_on_path_version() -> str | None:
    """The version of the ``lean`` on the ``PATH``, as a REPL tag such as ``v4.34.0``."""
    if shutil.which("lean") is None:
        return None
    try:
        output = subprocess.run(
            ["lean", "--version"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"(\d+\.\d+\.\d+(?:-\w+)?)", output)
    return f"v{found.group(1)}" if found else None


def _elan_versions() -> list[str]:
    """Every Lean toolchain elan has already installed, newest first.

    A toolchain that is installed costs nothing to use; one that is not costs a
    download of several hundred megabytes, which an oracle should not start
    behind the user's back.
    """
    if shutil.which("elan") is None:
        return []
    try:
        output = subprocess.run(
            ["elan", "toolchain", "list"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    versions = []
    for line in output.splitlines():
        found = re.search(r"lean4:v?(\d+\.\d+\.\d+(?:-\w+)?)", line)
        if found:
            versions.append(f"v{found.group(1)}")
    return sorted(set(versions), key=_version_key, reverse=True)


def _version_key(version: str) -> tuple:
    """Sort ``v4.29.1`` before ``v4.34.0``, and a release before its candidates."""
    found = re.match(r"v?(\d+)\.(\d+)\.(\d+)(?:-(\w+))?", version)
    if not found:
        return (0, 0, 0, 1, "")
    major, minor, patch, suffix = found.groups()
    return (int(major), int(minor), int(patch), 0 if suffix else 1, suffix or "")


#: The version a session settled on, so that later sessions in this process do
#: not pay again for the versions that turned out to have no REPL build.
_RESOLVED: str | None | tuple[()] = ()


def candidate_versions() -> list[str | None]:
    """The Lean versions to try, in order, when opening a session.

    The REPL lanky drives is built against one toolchain, and the toolchains the
    REPL has a build for are not all of them, so the first choice is the Lean on
    the ``PATH``, then any other toolchain elan has, then ``None``, which lets
    ``lean_interact`` pick the newest version it supports and download it.
    Whatever worked once in this process is tried first from then on: ruling a
    version out costs a git fetch, and a check run opens more than one session.
    """
    pinned = os.environ.get("LANKY_LEAN_VERSION")
    if pinned:
        return [pinned]
    candidates: list[str | None] = []
    if _RESOLVED != ():
        candidates.append(_RESOLVED)  # type: ignore[arg-type]
    on_path = _lean_on_path_version()
    if on_path is not None and on_path not in candidates:
        candidates.append(on_path)
    for version in _elan_versions():
        if version not in candidates:
            candidates.append(version)
    if None not in candidates:
        candidates.append(None)
    return candidates


# }}}


# {{{ the session


def _quieten() -> None:
    """Keep the REPL builder's progress chatter out of the ledger.

    ``lean_interact`` logs at warning level about things lanky has already
    decided to tolerate, such as a git pull that failed because the cached REPL
    checkout is a detached tag. ``lanky check`` prints a ledger, so anything
    below an error is noise; ``LANKY_LEAN_VERBOSE`` puts it back.
    """
    if os.environ.get("LANKY_LEAN_VERBOSE"):
        return
    logging.getLogger("lean_interact").setLevel(logging.ERROR)


def default_cache_dir() -> str:
    """Where the built Lean REPL is kept, and why not where the driver puts it.

    ``lean_interact`` defaults to a directory inside its own installed package,
    which means every reinstall of the package throws away a REPL that took a
    minute and a network connection to build. lanky puts it in the user's cache
    directory instead, which survives the virtual environment it was built from:
    ``$LANKY_LEAN_CACHE_DIR`` when it is set, else ``$XDG_CACHE_HOME/lanky`` or
    ``~/.cache/lanky``. The directory is not created here; the driver creates it
    when it first builds anything.
    """
    chosen = os.environ.get("LANKY_LEAN_CACHE_DIR")
    if chosen:
        return chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(base, "lanky", "lean-repl")


#: The file in the REPL cache that a process locks while it sets a REPL up there.
BUILD_LOCK = "build.lock"


@contextlib.contextmanager
def _setting_up(cache_dir: str) -> Iterator[None]:
    """Hold the REPL cache's lock while a REPL is set up in it, so that one process builds it.

    lean_interact builds the REPL with ``lake build`` in the REPL's directory
    in the cache, and locks the checkout but not the build. So processes that
    opened sessions at once in an empty cache, pytest's workers or ``lanky
    check`` runs side by side, built it at once, and some of the builds
    failed (#122). Where the Lean is not pinned, a process whose build failed
    went on to the next Lean on its list (see :func:`candidate_versions`) and
    checked with that one. Now the others wait here while one builds, and
    then find its build.

    The lock is ``flock`` on a file in the cache, which the system lets go of
    when the process ends, however it ends. Where it cannot be had, on Windows
    or on a file system that refuses it, nothing is locked.
    """
    handle = _locked(os.path.join(cache_dir, BUILD_LOCK))
    if handle is None:
        yield
        return
    with handle:  # closing it lets go of the lock
        yield


def _locked(path: str) -> Any:
    """The file at ``path``, open and locked by this process, or ``None`` where it cannot be."""
    try:
        import fcntl

        os.makedirs(os.path.dirname(path), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")  # closed by _setting_up
    except (ImportError, OSError):
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
    except OSError:
        handle.close()
        return None
    except BaseException:  # an interrupt while it waits
        handle.close()
        raise
    return handle


class LeanSession:
    """A Lean REPL, opened on demand and kept for the life of the process.

    Opening one means building the REPL project (minutes, and the network, the
    first time) and then starting a server (a second). Every command lanky sends
    is a whole declaration elaborated in a fresh environment, so attempts cannot
    contaminate each other and a failed tactic leaves nothing behind.

    The REPL driver kills the server when a command runs past its timeout, and
    does not start it again. A session starts it again before the next
    command, so that one slow attempt costs that attempt and not every proof
    after it in the process: the dead server used to answer every later
    command with ``The Lean server is not running``, while the session still
    reported no error and the oracle still reported itself available.

    ``mathlib`` names a Lake project with Mathlib fetched (see
    :mod:`lanky.mathlib`), and makes this a Mathlib session: the REPL runs in
    that project, Mathlib is imported once when the session starts, and every
    command is elaborated in the environment the import left, which is as
    fresh for each attempt as core Lean's empty one. The Lean version is the
    project's, not one chosen from the toolchains installed. A server started
    again after a timeout imports Mathlib again, since the import is part of
    what the session is.

    The REPL keeps every command's environment, proof term and info trees for
    as long as it runs, and has no command that drops one. So a session
    starts its REPL again between two commands once the REPL holds more than
    ``LANKY_LEAN_SESSION_MEMORY`` MiB (:data:`DEFAULT_SESSION_MEMORY`) of
    anonymous memory beyond what it held after starting (:meth:`_recycle`).
    No answer depends on what is dropped: each command is a whole declaration
    elaborated in a fresh environment, or in the environment of the Mathlib
    import, which is made again.
    """

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        cache_dir: str | None = None,
        mathlib: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.cache_dir = cache_dir or default_cache_dir()
        self.mathlib = mathlib
        self.server: Any = None
        self.version: str | None = None
        self.error: str | None = None
        #: The REPL environment Mathlib was imported into, in a Mathlib session.
        self.environment: int | None = None
        #: The Mathlib revision the project pins, in a Mathlib session.
        self.mathlib_revision: str | None = None
        #: The REPL's process group, while the reaper watches it (see :meth:`_watch`).
        self._group: int | None = None
        #: The configuration of a running session this one is a twin of (see
        #: :meth:`twin`), whose REPL it starts again rather than setting one up.
        self._config: Any = None
        #: MiB of anonymous memory the REPL held at its first command after
        #: starting, against which :meth:`_recycle` measures what it gained.
        self._held_at_start: float | None = None
        #: How many times the REPL was started again for its memory.
        self.restarts = 0
        #: The sessions parts are checked in at once, when this is the first of
        #: them: itself and its twins (:func:`_pool_of`).
        self._pool: list[LeanSession] | None = None
        #: The environment a core session sends its commands in, the one
        #: :data:`QUIET_LINTERS` left, once it was asked in the running REPL
        #: (:meth:`_environment`); ``None`` inside the tuple when the REPL gave none.
        self._quiet: tuple[int | None] | None = None

    def twin(self) -> LeanSession:
        """Another session using this running REPL's configuration and project.

        Parts of an obligation are checked at once, a session each (see
        :meth:`LeanOracle.establish`). Setting a REPL up checks its build
        directory with git, which two sessions doing at once in one cache
        could trip over, so a twin is handed this session's configuration
        and starts a server of its own. A Mathlib twin imports its project's
        compiled modules into that server's own environment once.
        """
        if self.server is None:
            raise ValueError("only a running session has a twin")
        other = LeanSession(self.timeout, self.cache_dir, self.mathlib)
        other._config = getattr(self.server, "config", None)
        other.version = self.version
        other.mathlib_revision = self.mathlib_revision
        return other

    def start(self) -> bool:
        """Open the session, remembering the reason if it cannot be opened."""
        if self.server is not None:
            return True
        if self.error is not None:
            return False
        try:
            from lean_interact import LeanREPLConfig, LeanServer
        except ImportError as exc:  # pragma: no cover - guarded by availability()
            self.error = f"lean_interact does not import ({exc})"
            return False
        _quieten()
        if self._config is not None:
            try:
                self.server = LeanServer(self._config)
            except Exception as exc:  # noqa: BLE001 - a server that will not start is a reason
                self.error = f"the Lean REPL did not start ({exc})"
                return False
            return self._open_project_environment()
        options: dict[str, Any] = {}
        if self.cache_dir:
            options["cache_dir"] = self.cache_dir
        if self.mathlib is not None:
            return self._start_with_mathlib(LeanREPLConfig, LeanServer, options)
        reasons = []
        for version in candidate_versions():
            try:
                with _setting_up(self.cache_dir):
                    config = LeanREPLConfig(lean_version=version, **options)
                self.server = LeanServer(config)
            except Exception as exc:  # noqa: BLE001 - every failure is a reason to move on
                reasons.append(f"{version or 'newest supported'}: {exc}")
                continue
            global _RESOLVED
            _RESOLVED = version
            self.version = version or getattr(config, "lean_version", None)
            self._opened()
            return True
        self.error = "no Lean REPL could be built (" + "; ".join(reasons[-2:]) + ")"
        return False

    def _start_with_mathlib(self, config_class: Any, server_class: Any, options: dict) -> bool:
        """Open a Mathlib session: the REPL in the project, and Mathlib imported.

        The project is checked cheaply first (:func:`lanky.mathlib.problem`),
        and a pinned ``LANKY_LEAN_VERSION`` that is not the project's toolchain
        is refused rather than ignored: the REPL runs the project's Lean, and a
        pin that says otherwise is a mistake worth a reason. lean-interact is
        told not to build the project, which for a Mathlib project would mean
        fetching the cache and then building: lanky's setup does the first
        (:func:`lanky.mathlib.main`) and nothing should ever do the second.
        """
        from lean_interact import LocalProject

        assert self.mathlib is not None
        reason = mathlib_mode.problem(self.mathlib)
        if reason is not None:
            self.error = reason
            return False
        directory = os.path.expanduser(self.mathlib)
        try:
            with _setting_up(self.cache_dir):
                config = config_class(
                    project=LocalProject(directory=directory, auto_build=False), **options
                )
        except Exception as exc:  # noqa: BLE001 - every failure is a reason to report
            self.error = f"no Lean REPL could be built for the Mathlib project ({exc})"
            return False
        version = getattr(config, "lean_version", None)
        pinned = os.environ.get("LANKY_LEAN_VERSION")
        if pinned and version and pinned.lstrip("v") != str(version).lstrip("v"):
            self.error = (
                f"LANKY_LEAN_VERSION is {pinned}, but the Mathlib project at "
                f"{self.mathlib} runs Lean {version}"
            )
            return False
        self.version = version
        self.mathlib_revision = mathlib_mode.revision(directory)
        try:
            self.server = server_class(config)
        except Exception as exc:  # noqa: BLE001 - every failure is a reason to report
            self.error = f"the Lean REPL did not start in the Mathlib project ({exc})"
            return False
        return self._open_project_environment()

    def _open_project_environment(self) -> bool:
        """Import the configured project in this server before handing it a proof."""
        if self.mathlib is not None:
            self._watch()
            if not self._import_mathlib():
                self.close()
                return False
        self._opened()
        return True

    def _opened(self) -> None:
        """Have the server stopped on the way out of the process, and by :func:`kill_servers`.

        However the process ends: the REPL's process group is handed to this
        process's reaper first (:meth:`_watch`), whose own handler at exit is
        then registered before the session's, so that the session closes
        first, at an exit that runs anything.
        """
        self._watch()
        atexit.register(self.close)
        _OPENED.add(self)

    def _watch(self) -> None:
        """Hand the running REPL's process group to the reaper, in place of the last one.

        lean-interact starts the REPL in a session of its own, so its process
        group is its pid, and the reaper (see :func:`_reaper`) kills that group
        when this process ends, however it ends. A server that is not the
        leader of a group of its own, and one in this process's group, is not
        handed over: killing the group would kill more than the REPL.
        """
        process = getattr(self.server, "_proc", None)
        pid = getattr(process, "pid", None)
        if pid is not None and pid == self._group:
            return
        self._forget()
        if pid is None:
            return
        try:
            group = os.getpgid(pid)
            own = os.getpgrp()
        except (AttributeError, OSError):
            return
        if group == pid and group != own and _watch_group(group):
            self._group = group

    def _forget(self) -> None:
        """Take this session's REPL group back from the reaper, which then leaves it alone."""
        group, self._group = self._group, None
        if group is not None:
            _forget_group(group)

    def _import_mathlib(self) -> bool:
        """``import Mathlib`` in the running server, keeping the environment it leaves.

        The import is then checked with a command only Mathlib elaborates
        (:data:`MATHLIB_PROBE`). The REPL answers an import that fails with
        an empty environment and no error, so a project whose compiled files
        a ``lake exe cache get`` that stopped half way left damaged started
        a session with no Mathlib in it, and every claim about reals read
        ``not proved by Lean: expected token``, from a ``∑`` that did not
        parse (#138). Lean asked to import Mathlib on its own says why the
        import failed (:func:`_import_failure`), and the session's error, the
        oracle's reason from then on, says that once, with the command that
        fetches the compiled files again::

            Mathlib could not be imported from ~/mathlib: failed to read file
            '.../Batteries/Tactic/Lint/Basic.ir', invalid header; run `lake exe
            cache get!` there

        ``lanky check`` prints it in its ``WITHOUT LEAN`` line, and the claims
        stay ``tested``. An import that takes longer than
        :data:`MATHLIB_IMPORT_TIMEOUT` says so, and how to give it more time.
        A probe the REPL does not answer, one that times out or a REPL that
        stops, is no answer about the import, and the session goes on as it
        does after any command that was not answered.
        """
        from lean_interact import Command

        try:
            response = self.server.run(
                Command(cmd="import Mathlib"), timeout=MATHLIB_IMPORT_TIMEOUT
            )
        except TimeoutError:
            self.error = (
                f"Mathlib could not be imported from {self.mathlib} in "
                f"{MATHLIB_IMPORT_TIMEOUT:g} s; LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT "
                "gives the import more seconds"
            )
            return False
        except Exception as exc:  # noqa: BLE001 - a failed import is a reason, not a crash
            said = self._import_failure() or f"{type(exc).__name__}: {exc}"
            self.error = self._not_imported(said)
            return False
        except BaseException:
            self._interrupted()
            raise
        problems = _problems(response)
        if problems:
            self.error = self._not_imported(problems[0])
            return False
        environment = getattr(response, "env", None)
        try:
            # the import's time: the first command after it may load what it deferred
            probe = self.server.run(
                Command(cmd=MATHLIB_PROBE, env=environment), timeout=MATHLIB_IMPORT_TIMEOUT
            )
        except Exception:  # noqa: BLE001 - a probe the REPL did not answer says nothing
            # of the import, which reported no error: the session goes on, and starts
            # the REPL again before its next command if it has to, as after a timeout
            # (Codex)
            failed = []
        except BaseException:
            self._interrupted()
            raise
        else:
            failed = _problems(probe)
        if failed:
            said = self._import_failure()
            if said is not None:
                self.error = self._not_imported(said)
            else:
                # Lean imports it on its own, and it is not the Mathlib lanky writes for
                self.error = (
                    f"Mathlib from {self.mathlib} does not read what lanky prints: "
                    f"Lean answered `{MATHLIB_PROBE}` with {failed[0]}; "
                    f"`python -m lanky.mathlib {self.mathlib}` sets up the Mathlib "
                    "lanky's statements are written for"
                )
            return False
        self.environment = self._quieted(environment)
        return True

    def _quieted(self, environment: int | None) -> int | None:
        """The environment :data:`QUIET_LINTERS` leaves in ``environment``, or ``environment``.

        An option the REPL does not answer, or answers with an error or with
        no environment, leaves the commands where they were, with the linters on.
        """
        try:
            from lean_interact import Command

            if environment is None:
                command = Command(cmd=QUIET_LINTERS)
            else:
                command = Command(cmd=QUIET_LINTERS, env=environment)
            response = self.server.run(command, timeout=max(self.timeout, QUIET_TIMEOUT))
        except Exception:  # noqa: BLE001 - linters left on are no reason to stop
            return environment
        except BaseException:
            self._interrupted()
            raise
        quiet = getattr(response, "env", None)
        if quiet is None or _problems(response):
            return environment
        return quiet

    def _environment(self) -> int | None:
        """The environment the next command is sent in, ``None`` for a fresh one.

        A Mathlib session's is the one its import left, linters off
        (:meth:`_import_mathlib`). A core session asks :data:`QUIET_LINTERS`
        once in each REPL it starts, and sends every command in the
        environment that leaves, which holds no declaration, so each command
        is still elaborated as in a fresh one.
        """
        if self.mathlib is not None:
            return self.environment
        if self._quiet is None:
            self._quiet = (self._quieted(None),)
        return self._quiet[0]

    def _not_imported(self, said: str) -> str:
        """The session's error for a Mathlib Lean could not import, with what Lean said."""
        return (
            f"Mathlib could not be imported from {self.mathlib}: {said}; "
            "run `lake exe cache get!` there"
        )

    def _import_failure(self) -> str | None:
        """What Lean says of importing this project's Mathlib on its own, if it fails."""
        config = getattr(self.server, "config", None)
        lake = str(getattr(config, "lake_path", None) or "lake")
        assert self.mathlib is not None
        return _import_failure(os.path.expanduser(self.mathlib), lake)

    def _revive(self) -> bool:
        """Start again a server the driver killed; a Mathlib session imports Mathlib again.

        A server that will not start again leaves its reason in :attr:`error`,
        which the oracle reports from then on, as it does a session that
        could not be opened.
        """
        alive = getattr(self.server, "is_alive", None)
        if alive is None or alive():
            return True
        try:
            self.server.start()
        except Exception as exc:  # noqa: BLE001 - a server that will not start is a reason
            self.error = f"the Lean REPL could not be restarted ({exc})"
            return False
        self._quiet = None
        self._watch()
        if self.mathlib is None:
            return True
        return self._import_mathlib()

    def _recycle(self) -> None:
        """Start the REPL again if it has kept more memory than the cap allows.

        Between two commands, so nothing in flight is lost: the server is
        stopped here and :meth:`_revive`, which the caller runs next, starts
        it, importing Mathlib again in a Mathlib session. The first
        measurement after a start is the baseline, so the cap bounds what the
        kept commands hold and not what the import does.
        """
        cap = _session_memory()
        if not cap or self.server is None:
            return
        alive = getattr(self.server, "is_alive", None)
        if alive is not None and not alive():
            self._held_at_start = None
            return
        held = _held_memory(self.server)
        if held is None:
            return
        if self._held_at_start is None:
            self._held_at_start = held
            return
        if held - self._held_at_start <= cap:
            return
        self._held_at_start = None
        self._quiet = None
        self.restarts += 1
        try:
            self.server.kill()
        except Exception:  # noqa: BLE001 - a server that will not die is started again anyway
            pass

    def close(self) -> None:
        """Stop the Lean process, if one is running.

        Letting the interpreter collect the server instead works, but the
        collection happens during shutdown, when the modules the server's own
        finalizer uses may already be gone; closing on purpose keeps that noise
        out of a test run. The reaper is told to forget the REPL first, since
        its process group will be gone, and its number may be another's.
        """
        self._forget()
        self._quiet = None
        server, self.server = self.server, None
        if server is not None:
            try:
                server.kill()
            except Exception:  # noqa: BLE001 - a session being closed cannot fail
                pass

    def _interrupted(self) -> None:
        """Stop a REPL whose command was interrupted, by Ctrl-C above all, so the process can end.

        lean-interact reads the REPL's answer in a thread of its own, which the
        interpreter waits for on its way out, before anything registered to
        run at exit, and which reads until the REPL answers. So a
        ``KeyboardInterrupt`` raised while the REPL was busy unwound
        ``lanky check`` and then left the process waiting until the attempt
        finished, a minute for a tactic bounded by heartbeats and as long as
        an unbounded one takes, with the REPL running for no one (#46). The
        REPL is stopped where the command is interrupted, which ends that
        read, and the next command starts another, as after a timeout.
        """
        self.close()

    def ready(self) -> bool:
        """Open the session, or start again the REPL a timeout killed; whether it is running.

        The oracle asks before it starts a fact's budget, so that starting the
        REPL, which in a Mathlib session imports Mathlib, is not counted
        against the first fact, or against the fact after a timeout. A core
        session sets :data:`QUIET_LINTERS` in the REPL here as well.
        """
        if not (self.start() and self._revive()):
            return False
        self._environment()
        return True

    def run(self, source: str, until: float | None = None) -> tuple[bool, str]:
        """Elaborate one declaration; ``(closed, first diagnostic)``.

        A declaration is closed when Lean reports no error and no ``sorry``:
        the kernel accepted the proof term the tactics built. A command
        interrupted by anything but an error, a ``KeyboardInterrupt`` above
        all, stops the REPL (:meth:`_interrupted`) and is raised again.

        ``until`` is a time on :func:`time.monotonic`'s clock, the end of a
        budget (see :class:`LeanOracle`): the command is given what is left of
        it, when that is less than :attr:`timeout`, and is not sent at all
        when nothing is left. What is left is read after the REPL is started
        again, if a timeout killed it.
        """
        closed, detail, _ = self.answer(source, until)
        return closed, detail

    def answer(self, source: str, until: float | None = None) -> tuple[bool, str, bool]:
        """:meth:`run`, and whether the answer is Lean's own.

        The third value is true when Lean elaborated the declaration and
        accepted it or reported an error in it, which the same source will
        get again from the same Lean, and false when the command was not
        answered: it timed out, the budget was spent, or the REPL could not
        be reached. Only an answer of Lean's own may be kept for next time
        (see :class:`ProofCache`).
        """
        from lean_interact import Command

        if not self.start():
            return False, self.error or "no Lean session", False
        self._recycle()
        if not self._revive():
            return False, self.error or "no Lean session", False
        timeout = self.timeout
        if until is not None:
            left = until - time.monotonic()
            if left <= 0:
                return False, BUDGET_SPENT, False
            timeout = min(timeout, left)
        environment = self._environment()
        if environment is not None:
            command = Command(cmd=source, env=environment)
        else:
            command = Command(cmd=source)
        try:
            response = self.server.run(command, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - a timeout must not stop the ladder
            return False, f"{type(exc).__name__}: {exc}", False
        except BaseException:
            self._interrupted()
            raise
        message = getattr(response, "message", None)
        if message is not None:
            return False, str(message), False
        problems = _errors(response)
        if getattr(response, "sorries", ()):
            problems.append("the proof was accepted with a sorry in it")
        if problems:
            lines = problems[0].strip().splitlines()
            return False, lines[0] if lines else "Lean reported an error with no message", True
        failure = _audit(source, response)
        if failure is not None:
            return False, failure, True
        return True, "", True

    def said(self, source: str, until: float | None = None) -> tuple[dict | None, str]:
        """Everything Lean says of one command, each message with where it is.

        :meth:`answer` keeps the first line of the first error, which is
        enough for a ladder's attempt and not for a written proof, whose
        report names the Python line each failing step came from
        (:mod:`lanky.proofs`): one command holds the whole proof, and Lean
        goes on after an error in one step, so it reports every step that
        fails. The record is ``{"messages": [...], "sorries": [...]}``, each
        message a dict of ``severity``, ``line`` and ``column`` (Lean's: the
        line counted from 1 in the command, the column from 0), ``end_line``,
        ``end_column`` and ``data``, and each ``sorry`` its ``line`` and
        ``column``; ``None`` with the reason when the command was not
        answered, as :meth:`answer` says it.
        """
        from lean_interact import Command

        if not self.start():
            return None, self.error or "no Lean session"
        self._recycle()
        if not self._revive():
            return None, self.error or "no Lean session"
        timeout = self.timeout
        if until is not None:
            left = until - time.monotonic()
            if left <= 0:
                return None, BUDGET_SPENT
            timeout = min(timeout, left)
        environment = self._environment()
        if environment is not None:
            command = Command(cmd=source, env=environment)
        else:
            command = Command(cmd=source)
        try:
            response = self.server.run(command, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - a timeout is a reason, not a crash
            return None, f"{type(exc).__name__}: {exc}"
        except BaseException:
            self._interrupted()
            raise
        message = getattr(response, "message", None)
        if message is not None:
            return None, str(message)
        return {
            "messages": [_message_record(item) for item in getattr(response, "messages", ())],
            "sorries": [
                _position_record(getattr(item, "start_pos", None))
                for item in getattr(response, "sorries", ())
            ],
        }, ""


#: Every session that opened, for :func:`kill_servers`.
_OPENED: weakref.WeakSet[LeanSession] = weakref.WeakSet()

#: The answers being asked of Lean now, by where the cache keeps them
#: (:meth:`ProofCache.key`): a session asked the same, under another name or
#: by another part, waits for the first answer and reads it back
#: (:meth:`LeanOracle._ask`), rather than asking Lean again at the same time.
_ASKING: dict[str, threading.Event] = {}
_ASKING_LOCK = threading.Lock()

# {{{ the sessions of a process

#: The session each Lean an oracle may run, core Lean or a Mathlib project, by
#: ``(project, REPL cache)``: every :class:`LeanOracle` of the process that is
#: not handed a session of its own takes it from here (:func:`_shared_session`),
#: and the pool of sessions an obligation's parts are checked in hangs from it
#: (:func:`_pool_of`). Every module of a test suite made an oracle of its own,
#: each oracle opened a pool of its own, and a suite with four jobs was killed
#: for memory with fourteen REPLs alive; now a process holds at most
#: ``LANKY_LEAN_JOBS`` core REPLs and ``LANKY_LEAN_MATHLIB_JOBS`` Mathlib ones.
#: The oracles check facts one at a time, so no two use a session at once.
_SHARED: dict[tuple[str | None, str], LeanSession] = {}
_SHARED_LOCK = threading.Lock()


def _shared_session(project: str | None) -> LeanSession:
    """The process's session for ``project`` (``None``: core Lean), made the first time.

    One that could not be started is not handed to the next oracle, which
    tries again, as an oracle of its own always did.
    """
    key = (project, default_cache_dir())
    with _SHARED_LOCK:
        session = _SHARED.get(key)
        if session is None or (session.error is not None and session.server is None):
            session = _SHARED[key] = LeanSession(mathlib=project)
        return session


def _pool_of(first: LeanSession) -> list[LeanSession]:
    """The pool ``first`` heads: itself, then the twins made of it."""
    with _SHARED_LOCK:
        if first._pool is None:
            first._pool = [first]
        return first._pool


#: How many Mathlib sessions a process keeps for parts about reals, unless
#: ``LANKY_LEAN_MATHLIB_JOBS`` says otherwise, and never more than
#: ``LANKY_LEAN_JOBS``: each holds half a GB of its own, and imports Mathlib in
#: six seconds, while parts about reals are a few in a hundred and a claim's
#: ladder is one attempt after another.
DEFAULT_MATHLIB_JOBS = 2


def _mathlib_jobs() -> int:
    """How many parts about reals Lean checks at once (:data:`DEFAULT_MATHLIB_JOBS`)."""
    text = os.environ.get("LANKY_LEAN_MATHLIB_JOBS")
    if text:
        try:
            return max(1, min(int(text), _jobs()))
        except ValueError:
            pass
    return max(1, min(DEFAULT_MATHLIB_JOBS, _jobs()))


# }}}


# {{{ the reaper

#: The program the reaper runs (see :func:`_reaper`). It reads process groups
#: from its standard input, a line each, a group to forget written with a
#: minus, and when its input ends it kills the groups it still has. It ignores
#: the signals a terminal or a ``kill`` of lanky's process group sends, so that
#: it is there when the input ends, and needs nothing but the standard library.
_REAPER_PROGRAM = """\
import os, signal, sys
for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"):
    signal.signal(getattr(signal, name), signal.SIG_IGN)
groups = set()
for line in sys.stdin.buffer:
    word = line.strip()
    if word.startswith(b"-"):
        groups.discard(int(word[1:]))
    elif word:
        groups.add(int(word))
for group in groups:
    try:
        os.killpg(group, signal.SIGKILL)
    except OSError:
        pass
"""

#: This process's reaper, the pid of the process that started it, and the
#: groups it has been handed and not told to forget.
_REAPER: subprocess.Popen | None = None
_REAPER_OWNER: int | None = None
_WATCHED: set[int] = set()
_REAPER_LOCK = threading.Lock()


def _reaper() -> subprocess.Popen | None:
    """The process that kills this process's Lean REPLs when this process ends, however it ends.

    lean-interact starts the REPL in a session of its own, and the timeout
    of an attempt is kept by this process, so a process ended by a signal,
    which runs nothing on the way out, used to leave its REPL going on with
    the attempt it was given until the attempt finished (#46): within a
    minute for a tactic bounded by heartbeats, much longer for one that is
    not. That was ``lanky check`` of files with one root, or any program that
    calls :func:`lanky.check.check_path` or the oracle, ended by ``kill``, a
    child of ``lanky check`` sent ``SIGKILL``, and one busy in a long call that
    keeps its ``SIGTERM`` handler from running.

    The reaper is a small Python process, one per lanky process and started
    with the first REPL, that reads a pipe from this one (see
    :data:`_REAPER_PROGRAM`). The kernel closes the pipe when this process
    ends, whatever ends it, ``SIGKILL`` included, and the reaper then kills
    every REPL's process group it was handed and not told to forget. It is in
    a session of its own, so a signal sent to this process's group does not
    end it first. A process forked from this one lets go of this one's
    reaper (see :func:`_after_fork`), starts a reaper of its own for the
    REPLs it starts, and hands it none of this one's. ``None`` off
    POSIX, where there are no process groups to kill, and where the reaper
    cannot be started; the sessions then work as they did.
    """
    global _REAPER, _REAPER_OWNER
    if os.name != "posix":  # pragma: no cover - Windows has no process groups
        return None
    pid = os.getpid()
    if _REAPER_OWNER != pid:
        # a fork of the process that started the reaper: its groups are not ours
        _REAPER, _REAPER_OWNER = None, pid
        _WATCHED.clear()
    if _REAPER is not None and _REAPER.poll() is None:
        return _REAPER
    if not sys.executable:  # pragma: no cover - an embedded interpreter
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", _REAPER_PROGRAM],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:  # pragma: no cover - no interpreter to start
        return None
    _REAPER = process
    atexit.register(_release_reaper, process)
    # a reaper started again after the last one ended is handed what that one had
    if _WATCHED and not _tell(process, "".join(f"{group}\n" for group in _WATCHED)):
        return None
    return process


def _tell(process: subprocess.Popen, text: str) -> bool:
    """Write to the reaper; whether it took it."""
    try:
        assert process.stdin is not None
        process.stdin.write(text.encode("ascii"))
        process.stdin.flush()
    except (OSError, ValueError):
        return False
    return True


def _watch_group(group: int) -> bool:
    """Hand a REPL's process group to the reaper; whether it is watched."""
    with _REAPER_LOCK:
        process = _reaper()
        if process is None or not _tell(process, f"{group}\n"):
            return False
        _WATCHED.add(group)
        return True


def _forget_group(group: int) -> None:
    """Tell the reaper to leave a process group alone: it is being stopped another way."""
    with _REAPER_LOCK:
        if group not in _WATCHED or _REAPER_OWNER != os.getpid():
            return
        _WATCHED.discard(group)
        if _REAPER is not None:
            _tell(_REAPER, f"-{group}\n")


def _after_fork() -> None:
    """In a forked process: let go of the parent's reaper, which the fork would keep waiting.

    A fork inherits the write end of the pipe the reaper reads, and the
    reaper sees the pipe close only when every process that holds it has
    ended, so with the fork still running, a parent ended by ``SIGKILL`` left
    its REPLs running until the fork ended too. The fork's copy of the pipe
    is pointed at ``/dev/null`` (closing the file object could wait on a lock
    a thread of the parent held at the fork, and closing its descriptor
    alone would leave the object to close whatever takes the number next),
    and the fork starts a reaper of its own for the REPLs it starts (see
    :func:`_reaper`). Its lock is a new one, for the same reason.
    """
    global _REAPER_LOCK
    _REAPER_LOCK = threading.Lock()
    process = _REAPER
    if process is None or process.stdin is None:
        return
    try:
        descriptor = process.stdin.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, descriptor, inheritable=False)
        finally:
            os.close(null)
    except (OSError, ValueError):  # pragma: no cover - a pipe already closed
        pass


if hasattr(os, "register_at_fork"):  # pragma: no branch - POSIX
    os.register_at_fork(after_in_child=_after_fork)


def _release_reaper(process: subprocess.Popen) -> None:
    """At an exit that runs anything: close the reaper's input, and wait for it to end.

    The sessions have closed by then and taken their groups back (see
    :meth:`LeanSession._opened`), so it ends without killing anything; a
    session still open has its REPL killed, as the session would have.
    """
    if _REAPER_OWNER != os.getpid():
        return
    try:
        if process.stdin is not None:
            process.stdin.close()
        process.wait(timeout=5)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


# }}}


def kill_servers() -> None:
    """Kill the Lean process of every session in this process, and everything it started.

    A session stops its own when the interpreter exits, but a process ended by
    a signal runs nothing on the way out, and lean-interact starts the REPL in
    a session of its own, which no signal sent to this process or its process
    group reaches. The REPL then goes on with the attempt it was given, however
    long that runs, since the timeout is kept by the process that is gone, and
    ends only when it next reads its input and finds it closed. A process
    about to end of a signal calls this first: a child of ``lanky check``
    does, on ``SIGTERM`` (see :func:`lanky.cli._terminated`). A process that
    ends of a signal it does not handle, ``SIGKILL`` above all, runs nothing,
    and its REPLs are killed by its reaper instead (see :func:`_reaper`),
    once the kernel has closed the pipe the reaper reads; this is the
    quicker way for one that can run something.

    So this is written for a signal handler: it sends ``SIGKILL`` to the
    REPL's process group and returns, waiting for nothing and taking no lock,
    where :meth:`LeanSession.close` waits for the REPL and closes the pipes a
    thread may be reading. A server already reaped is left alone, since its
    process id may be another process's by now. A session whose server was
    killed and that goes on starts it again before its next command, as it
    does after a timeout.
    """
    if os.name == "nt":
        # The driver can launch the REPL through a wrapper such as lake.
        # Terminating just the wrapper leaves its child computing.
        servers = [getattr(session.server, "_proc", None) for session in list(_OPENED)]
        running = [server for server in servers if server is not None and server.poll() is None]
        if running:
            pids = [value for server in running for value in ("/PID", str(server.pid))]
            try:
                subprocess.run(
                    [os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe"),
                     "/T", "/F", *pids],
                    timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            for server in running:
                if server.poll() is None:
                    try:
                        server.kill()
                    except OSError:
                        pass
        return
    for session in list(_OPENED):
        # lean-interact keeps the process it started, ``lake env repl``, there
        process = getattr(session.server, "_proc", None)
        if process is None or getattr(process, "returncode", 0) is not None:
            continue
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError):
            # no process groups here, or the REPL is not the leader of one
            try:
                process.kill()
            except OSError:  # pragma: no cover - ended since it was looked at
                pass
        except OSError:  # pragma: no cover - a group that is not this user's
            pass


def _errors(response: Any) -> list[str]:
    """The error diagnostics in a REPL response."""
    return [
        str(item.data)
        for item in getattr(response, "messages", ())
        if str(getattr(item, "severity", "")).endswith("error")
    ]


def _audit(source: str, response: Any) -> str | None:
    """Why Lean's answer to ``source`` does not pass its axiom audit; ``None`` when it does.

    The theorems audited are the ones lanky's audit at the end of the
    command names (:func:`lanky.audit.audited`), and each needs its positive
    answer among the messages (:func:`lanky.audit.audit_failure`). A command
    with no audit is not audited here: a session runs whatever source it is
    given, and the oracle sends none without one (:meth:`LeanOracle._ask`).
    """
    names = audited(source)
    if not names:
        return None
    messages = [str(getattr(item, "data", "")) for item in getattr(response, "messages", ())]
    return audit_failure(messages, names)


#: What the oracle answers for a command it will not send: one that declares
#: a theorem and does not end with lanky's axiom audit of it.
UNAUDITED = "the command has no axiom audit, so lanky does not send it as a proof"


def _position_record(position: Any) -> dict[str, int | None]:
    """A REPL position as ``{"line": ..., "column": ...}``; ``None`` for each part it lacks."""
    return {
        "line": getattr(position, "line", None),
        "column": getattr(position, "column", None),
    }


def _message_record(item: Any) -> dict[str, Any]:
    """One message of a REPL response as plain data (see :meth:`LeanSession.said`)."""
    start = _position_record(getattr(item, "start_pos", None))
    end = _position_record(getattr(item, "end_pos", None))
    severity = str(getattr(item, "severity", ""))
    return {
        "severity": severity.rsplit(".", 1)[-1],
        "line": start["line"],
        "column": start["column"],
        "end_line": end["line"],
        "end_column": end["column"],
        "data": str(getattr(item, "data", "")),
    }


def _problems(response: Any) -> list[str]:
    """What went wrong with a REPL command: the REPL's own error, or Lean's errors."""
    message = getattr(response, "message", None)
    return [str(message)] if message is not None else _errors(response)


def _import_failure(directory: str, lake: str = "lake") -> str | None:
    """What Lean says when it imports Mathlib on its own in ``directory``; ``None`` for nothing.

    The REPL loses the error of an import that fails (see
    :meth:`LeanSession._import_mathlib`), and Lean run on ``import Mathlib``
    in the project's environment, ``lake env lean --stdin``, reports it:
    ``failed to read file '.../Basic.ir', invalid header``. The first error
    it reports is returned, without the position Lean puts before it.
    ``None`` when it reports none, does not finish in
    :data:`MATHLIB_IMPORT_TIMEOUT`, or cannot be started; the process and
    whatever it started are killed if they have to be.
    """
    try:
        process = subprocess.Popen(
            [lake, "env", "lean", "--stdin"],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except (OSError, ValueError):
        return None

    def kill() -> None:
        killpg = getattr(os, "killpg", None)
        with contextlib.suppress(OSError):
            if killpg is not None:
                killpg(process.pid, signal.SIGKILL)
            else:  # pragma: no cover - Windows, where there is no process group
                process.kill()

    try:
        output, _ = process.communicate("import Mathlib\n", timeout=MATHLIB_IMPORT_TIMEOUT)
    except subprocess.TimeoutExpired:
        kill()
        process.communicate()
        return None
    except BaseException:
        kill()
        raise
    marker = "error: "
    for line in (output or "").splitlines():
        at = line.find(marker)
        if at >= 0 and line[at + len(marker) :].strip():
            return line[at + len(marker) :].strip()
    return None


# }}}


# {{{ tactic scripts derived from the statement


def _fresh(stem: str, used: set[str]) -> str:
    """A name like ``stem`` that nothing in ``used`` already answers to."""
    name = stem
    index = 1
    while name in used:
        name = f"{stem}_{index}"
        index += 1
    used.add(name)
    return name


#: The names ``intro`` and an ``rcases`` pattern read as a pattern rather than
#: as a name: ``rfl`` substitutes the equation it is given, and ``_`` (which the
#: printer writes ``«_»``, the same name) introduces nothing a script can name.
_PATTERN_NAMES = frozenset({"rfl", "_"})


def _goal_intro(
    statement: LeanStatement,
) -> tuple[list[str], list[Var], list[Any], dict[str, str], dict[str, str]]:
    """What ``intro`` must name to strip the goal's own quantifier.

    The printer emits one binder at a time with its guards right after it
    (``∀ a : Int, 0 ≤ a → a < n + 1 → ...``), so the names are a variable, its
    guards, the next variable, its guards, and the generator's own guard comes
    last. Returning the binder variables and the guards as terms as well is
    what lets a strategy decide which variable to induce on, and the fourth
    value names, for each natural variable, the hypothesis ``0 ≤ a`` that makes
    it one, which is what an induction on it has to start from. The names are
    Lean source, so a variable named like a keyword is quoted, as the printer
    quotes it (:func:`lanky.lean.lean_identifier`); the fourth value is keyed
    by the lanky name, and so is the fifth, the name each variable is
    introduced as.

    That is its own name, unless it is one that ``intro`` and ``rcases`` read
    as a pattern (:data:`_PATTERN_NAMES`): ``intro rfl`` substitutes, and fails
    on a variable, so a variable named ``rfl`` is introduced under a fresh
    name, ``x``, and a strategy names it so. Nor is it a variable named like a
    hypothesis of the statement, which keeps its Python name, ``k`` say: the
    variable would hide it from every step after the ``intro``, so it is
    introduced as ``k_1``.

    The guards are rendered to be counted, and rendering a bound such as
    ``Fin[2 ** n]`` needs to know that ``n`` is a natural, so each binder's
    guards are rendered with the statement's own binders and the goal's
    earlier ones in scope, as the printer rendered them.
    """
    goal = statement.goal_term
    if not isinstance(goal, Forall):
        return [], [], [], {}, {}
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    # every binder's name is taken before a guard is named, so that a guard of
    # an earlier binder is never named like a later one, which would shadow it
    used |= {lean_identifier(var.name) for var, _ in goal.binders}
    names: list[str] = []
    variables: list[Var] = []
    naturals: dict[str, str] = {}
    introduced: dict[str, str] = {}
    guards = list(conjuncts(goal.guard))
    scope = dict(statement.types)
    hypotheses = {name for name, _ in statement.hypotheses}
    for position, (var, domain) in enumerate(goal.binders):
        if var.name in _PATTERN_NAMES:
            introduced[var.name] = _fresh("x", used)
        elif lean_identifier(var.name) in hypotheses:
            index = 1
            while lean_identifier(f"{var.name}_{index}") in used:
                index += 1
            introduced[var.name] = lean_identifier(f"{var.name}_{index}")
            used.add(introduced[var.name])
        else:
            introduced[var.name] = lean_identifier(var.name)
        names.append(introduced[var.name])
        variables.append(var)
        conditions = domain_guards(var, domain, scope)
        scope = {**scope, var.name: domain}
        for index, _ in enumerate(conditions):
            names.append(_fresh("hd", used))
            if index == 0 and is_natural(domain):
                naturals[var.name] = names[-1]
        if position == len(goal.binders) - 1:
            for _ in guards:
                names.append(_fresh("hg", used))
    return names, variables, guards, naturals, introduced


def _induction_target(variables: list[Var], guards: list[Any]) -> tuple[Var | None, str | None]:
    """The variable to induce on, and the one to split against.

    A guard ``a <= b`` says that ``b`` is reached from ``a`` by steps, which is
    the recurrence the statement is really about, so ``b`` is the induction
    variable and ``a`` is what the successor case must compare against. With no
    such guard the last binder is induced on and nothing is split.
    """
    names = [var.name for var in variables]
    for guard in guards:
        if not isinstance(guard, prim.Comparison) or guard.operator not in ("<=", "<"):
            continue
        left, right = guard.left, guard.right
        if isinstance(right, Var) and right.name in names and isinstance(left, Var):
            return right, left.name
    return (variables[-1] if variables else None), None


def _bounded_hypotheses(statement: LeanStatement) -> list[tuple[str, int]]:
    """The hypotheses that are themselves bounded quantifiers, and their premises.

    Such a hypothesis is the recurrence (``off (r + 1) = off r + cnt r`` for
    every ``r`` below ``n``), and the successor case of an induction is exactly
    where it has to be instantiated. The count is how many premises follow the
    variable once it is applied: its domain's guards (two for a point of a
    ``Fin``) and its own generator guard. The guards are rendered with the
    statement's binders in scope, as in :func:`_goal_intro`.
    """
    found = []
    for (name, _), term in zip(statement.hypotheses, statement.hypothesis_terms, strict=False):
        if isinstance(term, Forall) and len(term.binders) == 1:
            var, domain = term.binders[0]
            premises = len(domain_guards(var, domain, statement.types))
            found.append((name, premises + len(conjuncts(term.guard))))
    return found


def induction_scripts(statement: LeanStatement) -> list[str]:
    """Tactic scripts that induce on the statement's own recurrence variable.

    Two shapes, the second a weakening of the first: induction with a case split
    on whether the other variable has been reached, and induction without it.
    Every name in them is read off the statement, so the scripts are a strategy
    and not a proof of one theorem.

    The variable is an ``Int`` with ``0 ≤ b`` among its hypotheses, because that
    is how a natural prints (see :mod:`lanky.lean`), and core Lean has no
    induction on an ``Int`` from a lower bound. So the script first trades it
    for the natural it is: ``Int.eq_ofNat_of_zero_le`` gives ``b = ↑b`` for a
    new ``Nat`` that takes the old name, and the induction is on that. In the
    successor case ``↑(k + 1)`` is rewritten to ``↑k + 1``, the form a
    recurrence instantiated at ``k`` produces, so that ``omega`` sees one atom
    where it would otherwise see two. In the base case the variable split
    against lies between ``0`` and ``↑0``, and is substituted away. A variable
    that is not a natural has nothing to trade, and is not induced on.

    A variable is named as it was introduced (see :func:`_goal_intro`), and a
    root declaration as the statement names it, ``_root_.Int`` where a
    variable is named ``Int`` (:meth:`lanky.lean.LeanStatement.qualified`).
    """
    with dialect(statement.mathlib):
        names, variables, guards, naturals, introduced = _goal_intro(statement)
    target, companion = _induction_target(variables, guards)
    if target is None or target.name not in naturals:
        return []
    induced = introduced[target.name]
    if companion is not None:
        companion = introduced[companion]
    closers = _closers(statement)
    peel = [f"  {_peel_sum(statement)}"] if _has_reduction(statement) else []
    integer, natural = statement.qualified("Int"), statement.qualified("Nat")
    used = set(names) | {name for name, _ in statement.binders}
    used |= {name for name, _ in statement.hypotheses}
    step = _fresh("k", used)
    hypothesis = _fresh("ih", used)
    cast = _fresh("hcast", used)
    instantiations = []
    for name, premises in _bounded_hypotheses(statement):
        instance = _fresh("hstep", used)
        instantiations.append(
            f"  first | (have {instance} := {name} {step}{' (by omega)' * premises}) | skip"
        )
    # The induction reverts every hypothesis that mentions the variable, and
    # the hypothesis it gets back takes them as premises again; at most every
    # name introduced after the variable, and the attempts count down from there.
    later = len(names) - names.index(induced) - 1
    applied = _fresh("hih", used)
    apply_ih = " | ".join(
        f"(have {applied} := {hypothesis}{' (by omega)' * count})"
        for count in range(later, -1, -1)
    )
    apply_ih = f"first | {apply_ih} | skip"
    zero = closers
    if companion is not None:
        pinned = _fresh("hzero", used)
        zero = (
            f"first | omega | (have {pinned} : {companion} = ((0 : {natural}) : {integer}) "
            f":= (by omega); subst {pinned}; {closers}) | (simp_all; done) "
            "| (simp_all <;> omega)"
        )
    head = [f"intro {' '.join(names)}"] if names else []
    head += [
        f"obtain ⟨{induced}, rfl⟩ := {statement.qualified('Int.eq_ofNat_of_zero_le')} "
        f"{naturals[target.name]}",
        f"induction {induced} with",
        "| zero =>",
        f"  {zero}",
        f"| succ {step} {hypothesis} =>",
        f"  have {cast} : (({step} + 1 : {natural}) : {integer}) = ({step} : {integer}) + 1 "
        ":= (by omega)",
        f"  try simp only [{cast}] at *",
    ]

    scripts = []
    if companion is not None:
        equality = _fresh("heq", used)
        less = _fresh("hlt", used)
        scripts.append(
            "\n".join(
                [
                    *head,
                    *instantiations,
                    f"  by_cases {less} : ({step} : {integer}) < {companion}",
                    f"  · have {equality} : {companion} = ({step} : {integer}) + 1 := (by omega)",
                    f"    subst {equality}",
                    f"    {closers}",
                    f"  · {apply_ih}",
                    f"    {closers}",
                ]
            )
        )
    scripts.append(
        "\n".join([*head, *instantiations, f"  {apply_ih}", *peel, f"  {closers}"])
    )
    return [Script(script, f"by induction on {target.name}") for script in scripts]


def _closers(statement: LeanStatement) -> str:
    """What an attempt falls back through, with Mathlib's tactics where it is imported."""
    return _MATHLIB_CLOSERS if statement.mathlib else _CLOSERS


def _reductions(term: Any) -> list[Sum]:
    """Every reduction in the body or the guard of ``term``, at any depth."""
    found: list[Sum] = []
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, Sum):
            found.append(node)
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(child for child in (node.body, node.guard) if child is not None)
        elif isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                stack.extend(child if isinstance(child, tuple) else (child,))
    return found


def _has_reduction(statement: LeanStatement) -> bool:
    """Whether a Mathlib statement's goal has a reduction in it to peel."""
    return statement.mathlib and bool(_reductions(statement.goal_term))


def reduction_scripts(statement: LeanStatement) -> list[str]:
    """Induction on a natural parameter that the bound of a reduction mentions.

    Mathlib mode only, and the shape of Gauss's sum: ``2 * sum(i for i in
    Fin[n + 1]) == n * (n + 1)`` has no quantified goal to induce inside, and
    what it recurs on is ``n``, a parameter of the theorem. The parameter is
    traded for the natural it is (as in :func:`induction_scripts`), the step
    rewrites ``↑(k + 1)`` to ``↑k + 1``, so that the bound reads
    ``Finset.Ico 0 (↑k + 1 + 1)``, and :func:`_peel_sum` takes the last term
    off the sum. What is left is the induction hypothesis plus a polynomial
    identity or inequality, which the closers take. The base case peels the
    one term of ``Finset.Ico 0 (↑0 + 1)`` the same way.

    A goal that is itself quantified is left to :func:`induction_scripts`.
    The natural the parameter is traded for takes its name, unless the name is
    one an ``rcases`` pattern reads as a pattern (``rfl``, see
    :data:`_PATTERN_NAMES`), and then a fresh one.
    """
    if not statement.mathlib or isinstance(statement.goal_term, Forall):
        return []
    bounds: set[str] = set()
    for reduction in _reductions(statement.goal_term):
        for _var, domain in reduction.binders:
            while isinstance(domain, Refined):
                domain = domain.base
            if isinstance(domain, FinType):
                bounds |= free_variables(domain.bound)
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    closers = _closers(statement)
    peel = _peel_sum(statement)
    integer, natural = statement.qualified("Int"), statement.qualified("Nat")
    scripts = []
    # a statement built by hand may leave out the lanky names, which are then
    # the printed ones
    variables = statement.variables or tuple(name for name, _ in statement.binders)
    for position, ((printed, _sort), name) in enumerate(
        zip(statement.binders, variables, strict=True)
    ):
        if name not in bounds or not is_natural(statement.types.get(name)):
            continue
        anchors = statement.anchors or (len(statement.binders),) * len(statement.hypotheses)
        own = [
            hypothesis
            for (hypothesis, _), at, term in zip(
                statement.hypotheses,
                anchors,
                statement.hypothesis_terms or (None,) * len(statement.hypotheses),
                strict=True,
            )
            if at == position + 1 and term is None
        ]
        if not own:
            continue
        later = sum(1 for at in anchors if at > position)
        traded = _fresh("x", used) if name in _PATTERN_NAMES else printed
        step = _fresh("k", used)
        hypothesis = _fresh("ih", used)
        cast = _fresh("hcast", used)
        applied = _fresh("hih", used)
        apply_ih = " | ".join(
            f"(have {applied} := {hypothesis}{' (by omega)' * count})"
            for count in range(later, -1, -1)
        )
        script = "\n".join(
            [
                f"obtain ⟨{traded}, rfl⟩ := "
                f"{statement.qualified('Int.eq_ofNat_of_zero_le')} {own[0]}",
                f"induction {traded} with",
                "| zero =>",
                f"  {peel}",
                f"  {closers}",
                f"| succ {step} {hypothesis} =>",
                f"  have {cast} : (({step} + 1 : {natural}) : {integer}) = "
                f"({step} : {integer}) + 1 := (by omega)",
                f"  try simp only [{cast}] at *",
                f"  first | {apply_ih} | skip",
                f"  {peel}",
                f"  {closers}",
            ]
        )
        scripts.append(Script(script, f"by induction on {name}, taking the last term off the sum"))
    return scripts


def sum_scripts(
    statement: LeanStatement, until: float | None = None, *, products_only: bool = False
) -> list[str]:
    """Exchange finite sums: distribute, put the sums in one order, and compare the summands.

    Mathlib mode only, for a goal that is an equation, under any universals,
    between two sides that are sums, products of sums or quotients of a sum
    (see :mod:`lanky.sums`). Python reads both sides as ``simp only`` leaves
    them once it has distributed the products into the sums
    (:func:`lanky.sums.spread`), and finds the order of the left side's sums
    under which its summand is the right side's (:func:`lanky.sums.orders`).
    The script distributes with ``Finset.mul_sum``, ``Finset.sum_mul`` and
    ``Finset.sum_div``, exchanges adjacent sums of the left side with
    ``Finset.sum_comm`` until they are in that order, one exchange per
    ``conv``, and then compares the summands under every sum at once with
    ``Finset.sum_congr`` and ``ring``, or the closers after it, or the laws of
    the exponential (:func:`exponential_laws`), which is how the summands of
    ``exp(a - b) * sum(exp(s[j] - a) ...)`` and ``sum(exp(s[j] - b) ...)``
    agree. One script per
    order Python proposes; Lean checks each, so an order that is wrong costs
    an attempt and never a proof. Sum factorization, ``sum(H[c, r] * G[b, q]
    * F[a, p] * u[p, q, r] for p ... for q ... for r ...)`` against the three
    one-axis passes, is proved this way for every size.

    ``until``, a time on :func:`time.monotonic`'s clock, ends the search for
    the order, which is Python and counts against the claim's budget, as the
    family induction's search does.
    """
    if not statement.mathlib:
        return []
    from lanky import sums

    goal = statement.goal_term
    body = goal.body if isinstance(goal, Forall) else goal
    if not (isinstance(body, prim.Comparison) and body.operator == "=="):
        return []
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    taken = sums.mentioned(goal) | set(statement.types)
    left = sums.spread(body.left, taken)
    right = sums.spread(body.right, taken)
    if left is None or right is None or not left.binders:
        return []
    found = sums.orders(left, right, until, products_only=products_only)
    if not found:
        return []
    used = set(names) | {name for name, _ in statement.binders}
    used |= {name for name, _ in statement.hypotheses}
    binders = [_fresh("x", used) for _ in left.binders]
    commute = statement.qualified("Finset.sum_comm")
    congruence = statement.qualified("Finset.sum_congr")
    distribute = ", ".join(statement.qualified(name) for name in sums.DISTRIBUTE)
    # each step after the first may find the goal closed already: simp and
    # conv close it by rfl once the two sides are one term
    head = [f"intro {' '.join(names)}"] if names else []
    head.append(f"try simp only [{distribute}]")
    exponential = exponential_laws(tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS)))
    tail = [
        "all_goals refine "
        + " ".join(f"{congruence} rfl fun {name} _ =>" for name in binders)
        + " ?_",
        # the laws come before the closers, whose `ring` succeeds without closing
        f"all_goals first | ring1 | {exponential} | ({_closers(statement)})",
    ]
    scripts = []
    for order in found:
        current = list(range(len(order)))
        exchanges = []
        for place, wanted in enumerate(order):
            at = current.index(wanted)
            for depth in range(at - 1, place - 1, -1):
                current[depth], current[depth + 1] = current[depth + 1], current[depth]
                path = ", ".join(f"2, {name}" for name in binders[:depth])
                enter = f"enter [{path}]; " if path else ""
                exchanges.append(f"all_goals (conv_lhs => {enter}rw [{commute}])")
        # the order found, for lanky check --proofs (see lanky.outline)
        plan = SumPlan(goal, left, tuple(order))
        script = "\n".join([*head, *exchanges, *tail])
        scripts.append(Script(script, "by putting the sums in one order", plan))
    return scripts


def _sum_domain(term: Any) -> tuple[list[tuple[Var, Any]], Any, bool]:
    """Nested finite binders, their summand, and whether an extent or guard ties the axes."""
    binders = []
    previous: set[str] = set()
    dependent = False
    while isinstance(term, Sum):
        dependent |= term.guard is not None
        for var, domain in term.binders:
            if isinstance(domain, Refined):
                dependent = True
                domain = domain.base
            if not isinstance(domain, FinType):
                return [], None, False
            dependent |= bool(free_variables(domain.bound) & previous)
            binders.append((var, domain))
            previous.add(var.name)
        term = term.body
    return binders, term, dependent


def domain_sum_scripts(statement: LeanStatement) -> list[str]:
    """Exchange dependent or filtered axes and distribute additions over finite sets."""
    if not statement.mathlib:
        return []
    goal = statement.goal_term
    body = goal.body if isinstance(goal, Forall) else goal
    if not isinstance(body, prim.Comparison) or body.operator != "==":
        return []
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    intro = f"intro {' '.join(names)}\n" if names else ""
    left, lbody, ld = _sum_domain(body.left)
    right, rbody, rd = _sum_domain(body.right)
    scripts = []
    if len(left) == len(right) == 2 and (ld or rd):
        # sum_comm' checks that the two index pairs constitute the same set.
        # Its function is shared, so the proposed exchange must preserve the
        # summand when the bound variables trade places.
        rename = {left[0][0].name: right[1][0], left[1][0].name: right[0][0]}
        if structurally_equal(substitute(lbody, rename), rbody):
            comm = statement.qualified("Finset.sum_comm'")
            membership = ", ".join(
                statement.qualified(name) for name in (
                    "Finset.mem_filter", "Finset.mem_Ico", "add_comm",
                    "and_assoc", "and_left_comm", "and_comm",
                )
            )
            scripts.append(Script(
                f"{intro}refine {comm} fun _ _ => ?_\nsimp only [{membership}]\n"
                "all_goals first | omega | tauto | (simp_all; done)",
                "by checking membership after exchanging the two finite axes",
            ))
    additive = any(
        isinstance(side, prim.Sum) and any(isinstance(child, Sum) for child in side.children)
        for side in (body.left, body.right)
    )
    if not (ld or rd or additive):
        return scripts
    filtered = statement.qualified("Finset.sum_filter")
    add = statement.qualified("Finset.sum_add_distrib")
    congr = statement.qualified("Finset.sum_congr")
    close = (
        f"all_goals repeat' refine {congr} rfl fun _ _ => ?_\n"
        "all_goals try split_ifs\nall_goals first | rfl | (simp_all; done) | omega | ring"
    )
    linear = ", ".join(statement.qualified(name) for name in (
        "Finset.mul_sum", "Finset.sum_mul", "mul_ite", "ite_mul", "mul_zero", "zero_mul",
    ))
    for lemmas in (f"{filtered}, {add}, {linear}", f"{filtered}, ← {add}"):
        scripts.append(Script(f"{intro}try simp only [{lemmas}]\n{close}",
                              "by comparing the contributions of each guarded summand"))
    return scripts


def _application(term: Any) -> tuple[str, tuple[Any, ...]] | None:
    """``term`` as one application of a variable, ``(name, arguments)``; or ``None``."""
    if not isinstance(term, prim.Call | prim.Subscript):
        return None
    found = _applications(term)
    return found[0] if found else None


def _fiber(sum_term: Any, outer: Var) -> tuple[Any, tuple[Var, ...]] | None:
    """A sum over the cells a map sends to ``outer``: its map and its binders.

    ``sum(g for c in Fin[nc] for k in Fin[d] if cell[c, k] == i)`` with
    ``outer`` the ``i``: the map is ``cell[c, k]``, an application whose
    arguments are the sum's binders, each once, and neither it nor the
    summand mentions ``i``. ``None`` for any other sum.
    """
    if not isinstance(sum_term, Sum) or sum_term.guard is None:
        return None
    if not isinstance(sum_term.guard, Comparison) or sum_term.guard.operator != "==":
        return None
    left, right = sum_term.guard.left, sum_term.guard.right
    if isinstance(right, prim.Variable) and right.name == outer.name:
        mapped = left
    elif isinstance(left, prim.Variable) and left.name == outer.name:
        mapped = right
    else:
        return None
    binders = tuple(var for var, _ in sum_term.binders)
    if not all(isinstance(domain, FinType) for _, domain in sum_term.binders):
        return None
    found = _application(mapped)
    if found is None:
        return None
    _name, arguments = found
    names = [argument.name for argument in arguments if isinstance(argument, prim.Variable)]
    if len(names) != len(arguments) or sorted(names) != sorted(v.name for v in binders):
        return None
    mentioned = set(free_variables(sum_term.body)) | set(free_variables(mapped))
    if outer.name in mentioned:
        return None
    return mapped, binders


def _weighted_fiber(term: Any, outer: Var) -> tuple[Any, tuple[Var, ...]] | None:
    """A sum over a fiber of a map, times other factors: its map and its binders.

    ``sum(h[p] for p in Fin[nf] if node[p] == i) * u[i]`` with ``outer`` the
    ``i``: one factor of the product is a sum :func:`_fiber` reads, and the
    others, the weight, may mention ``i``. ``None`` for any other term.
    """
    if not isinstance(term, prim.Product):
        return None
    found = [fiber for fiber in (_fiber(child, outer) for child in term.children) if fiber]
    return found[0] if len(found) == 1 else None


#: What moves a weight into the sums over a fiber and through their ``if``,
#: either side of the product.
_WEIGHT_INWARD = (
    "Finset.sum_mul",
    "Finset.mul_sum",
    "ite_mul",
    "mul_ite",
    "zero_mul",
    "mul_zero",
)


def fiber_scripts(statement: LeanStatement) -> list[str]:
    """Add up the sums over the fibers of a map: the total of what a scatter adds.

    Mathlib mode only, for a goal ``sum(y[i] for i in Fin[nv]) == sum(g for c
    in Fin[nc] for k in Fin[d])``, either way round, where ``y[i]`` is what
    the cells ``cell`` sends to ``i`` add, ``sum(g for c ... for k ... if
    cell[c, k] == i)``, written out or given by a hypothesis ``all(y[i] ==
    ... for i in Fin[nv])``, and ``cell`` is a family whose values are a
    ``Fin[nv]``. That is a scatter-add keeping the total: every cell's value
    lands in exactly one ``y[i]``.

    The sums over the fibers, written out, may also carry a weight at ``i``:
    ``sum(sum(h[p] for p in Fin[nf] if node[p] == i) * u[i] for i in
    Fin[nv]) == sum(h[p] * u[node[p]] for p in Fin[nf])``. That is the
    scatter as the transpose of the gather ``u[node[p]]``, and the total is
    its weight ``1``.

    The script is the proof by hand, with the order of the sums read off the
    statement: rewrite ``y[i]`` with its hypothesis under the sum
    (``Finset.sum_congr``), turn the filter into an ``if``
    (``Finset.sum_filter``), and move a weight inside the sums and the ``if``
    (``Finset.sum_mul``, ``ite_mul``), move the sum over ``i`` inside the
    map's arguments one exchange at a time (``Finset.sum_comm``), each time
    stepping under the outer sum on both sides, add up the ``if`` over ``i``
    (``Finset.sum_ite_eq``), which puts the weight at ``cell[c, k]`` and
    leaves whether ``cell[c, k]`` is a point of ``Fin[nv]``, and show it is
    from the bound the family's type gives
    (:func:`lanky.lean.codomain_bound`). Lean checks every step, so a shape
    read wrongly costs an attempt and never a proof.
    """
    if not statement.mathlib or isinstance(statement.goal_term, Forall):
        return []
    body = statement.goal_term
    if not (isinstance(body, Comparison) and body.operator == "=="):
        return []
    bounds = dict(statement.codomain_bounds)
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    used |= set(statement.types)
    congruence = statement.qualified("Finset.sum_congr")
    member = statement.qualified("Finset.mem_Ico")
    scripts = []
    sides = ((False, (body.left, body.right)), (True, (body.right, body.left)))
    for flip, (outer_side, total) in sides:
        if not isinstance(outer_side, Sum) or outer_side.guard is not None:
            continue
        if len(outer_side.binders) != 1 or not isinstance(outer_side.binders[0][1], FinType):
            continue
        outer = outer_side.binders[0][0]
        head = ["symm"] if flip else []
        fiber = _fiber(outer_side.body, outer)
        weighted = False
        if fiber is None:
            fiber = _weighted_fiber(outer_side.body, outer)
            weighted = fiber is not None
        if fiber is None:
            # y[i], with a hypothesis that says what it is
            applied = _application(outer_side.body)
            if applied is None or len(applied[1]) != 1:
                continue
            family, (argument,) = applied
            if not (isinstance(argument, prim.Variable) and argument.name == outer.name):
                continue
            hypotheses = zip(statement.hypotheses, statement.hypothesis_terms, strict=False)
            for (name, _), term in hypotheses:
                if not (isinstance(term, Forall) and len(term.binders) == 1):
                    continue
                var, domain = term.binders[0]
                eq = term.body
                if term.guard is not None or not isinstance(domain, FinType):
                    continue
                if not (isinstance(eq, Comparison) and eq.operator == "=="):
                    continue
                defined = _application(eq.left)
                if defined is None or defined[0] != family or len(defined[1]) != 1:
                    continue
                (index,) = defined[1]
                if not (isinstance(index, prim.Variable) and index.name == var.name):
                    continue
                fiber = _fiber(eq.right, var)
                if fiber is None:
                    continue
                x, hx = _fresh("x", used), _fresh("hx", used)
                head.append(
                    f"rw [{congruence} rfl fun {x} {hx} => {name} {x} "
                    f"({member}.mp {hx}).1 ({member}.mp {hx}).2]"
                )
                break
            else:
                continue
        mapped, binders = fiber
        family = _application(mapped)[0]
        if family not in bounds or not isinstance(total, Sum):
            continue
        if len(total.binders) != len(binders):
            continue
        names = {
            var.name: (_fresh(f"{var.name}_", used), _fresh(f"h{var.name}_", used))
            for var in binders
        }
        rewrites = ["Finset.sum_filter", *(_WEIGHT_INWARD if weighted else ())]
        names_used = ", ".join(statement.qualified(name) for name in rewrites)
        steps = [*head, f"simp only [{names_used}]"]
        for var in binders:
            point, held = names[var.name]
            steps.append(f"rw [{statement.qualified('Finset.sum_comm')}]")
            steps.append(f"refine {congruence} rfl fun {point} {held} => ?_")
        steps.append(
            f"first | rw [{statement.qualified('Finset.sum_ite_eq')}] "
            f"| rw [{statement.qualified('Finset.sum_ite_eq')}']"
        )
        arguments = " ".join(
            f"{names[argument.name][0]} ({member}.mp {names[argument.name][1]}).1 "
            f"({member}.mp {names[argument.name][1]}).2"
            for argument in _application(mapped)[1]
        )
        steps.append(
            f"rw [if_pos ({member}.mpr ⟨by omega, {bounds[family]} {arguments}⟩)]"
        )
        if weighted:
            # the weight may stand on the other side of the value on the right
            steps.append("all_goals ring1")
        scripts.append(
            Script("\n".join(steps), f"by adding up the sums over the fibers of {family}")
        )
    return scripts


#: Each conjunct of a conjunction, once ``And.intro`` has split it: the
#: closers of Mathlib mode, each one closing its goal or failing.
_CONJUNCT_CLOSERS = (
    "first | ring1 | (simp_all <;> ring1) | (norm_num; done) | linarith | nlinarith "
    "| positivity | ((push_cast; ring1))"
)


def conjunction_scripts(statement: LeanStatement) -> list[str]:
    """Prove a conjunction a conjunct at a time.

    Mathlib mode only, for a goal that is a conjunction at the top: a claim
    over a concrete ``Fin[3]``, ``all(... for j in Fin[3])``, is one, the
    claim at ``j = 0``, ``1`` and ``2``, and ``ring`` proves each equation of
    reals but not the three at once.
    """
    if not statement.mathlib or not isinstance(statement.goal_term, prim.LogicalAnd):
        return []
    script = f"(repeat' apply And.intro) <;> ({_CONJUNCT_CLOSERS})"
    return [Script(script, "a conjunct at a time, by algebra")]


#: How a linear combination is checked once it is moved to one side. The casts
#: are pushed down to the variables first, since the order a step is at is a
#: ``Nat`` inside an ``Int`` inside a ``ℝ``. Then ``ring``; ``ring_nf``, which
#: normalizes the arguments of the families too, where two uses write one
#: point differently (``R k (b + 2)`` and ``R k (2 + b)`` are different atoms
#: to ``ring``), twice where once is not enough (``ring_nf`` that rewrites the
#: bound of one sum, ``B * (t - 1) + B`` to ``B * t``, can leave its terms in
#: another order than those of a sum it found as it is, and a second pass
#: agrees); and ``field_simp`` before ``ring`` where the multipliers or
#: the equations have denominators, on the goal as it is first, whose factored
#: denominators it knows are not zero, and then normalized. The last arm is
#: for a power with the order in its exponent (see :func:`combination_norm`).
COMBINATION_NORM = (
    "(first | ((try push_cast) <;> ring1) | ((try push_cast) <;> ring_nf <;> done) "
    "| ((try push_cast) <;> ring_nf <;> ring_nf <;> done) "
    "| ((try push_cast) <;> field_simp <;> ring1) "
    "| ((try push_cast) <;> ring_nf <;> field_simp <;> ring1) "
    "| ((try simp only [Int.toNat_natCast, div_pow, mul_pow]) <;> (try push_cast) "
    "<;> field_simp <;> ring_nf <;> ring1))"
)


def combination_norm(statement: LeanStatement) -> str:
    """:data:`COMBINATION_NORM`, with its root names as the statement's source names them.

    The last arm is for a step whose terms have a power of a quotient with
    the order in its exponent, ``(-β / α) ^ n.toNat`` over ``ℂ``, and the
    order in a denominator: ``Int.toNat_natCast`` gives the exponent back as
    the natural it is, ``div_pow`` and ``mul_pow`` split the power so that
    ``field_simp`` clears ``α ^ (k + 2)`` (it takes a power with a variable
    exponent whole otherwise, and ``ring_nf`` then leaves ``α⁻¹ ^ k`` it
    cannot cancel), and ``ring_nf`` comes after it, so that it normalizes the
    arguments of the families after the denominators are gone and not the
    denominators ``field_simp`` has to see as products. ``ring1`` ends it, on
    whatever ``ring_nf`` leaves, so that a combination that is wrong fails
    with ``ring``'s message, as it does in the arms before.
    """
    return COMBINATION_NORM.replace(
        "Int.toNat_natCast", statement.qualified("Int.toNat_natCast")
    )


#: What discharges a guard of a hypothesis a certificate applies: the search
#: proposes a use only where the case's bounds show its guards as linear
#: arithmetic over the integers (see :mod:`lanky.induction`), which is
#: ``omega``'s.
_GUARD_DISCHARGER = "(by omega)"

#: The largest step a family induction is tried with: the order the goal is
#: at is ``k + step``, and the cases below it are the base.
_MAX_STEP = 4


def _family_names(statement: LeanStatement) -> frozenset[str]:
    """The statement's binders that are families, whose applications a certificate combines."""
    names = set()
    for name, sort in statement.types.items():
        while isinstance(sort, Refined):
            sort = sort.base
        if isinstance(sort, FnType):
            names.add(name)
    return frozenset(names)


def _applications(term: Any) -> list[tuple[str, tuple[Any, ...]]]:
    """Every chain of applications of a variable in ``term``, as ``(name, arguments)``."""
    found = []
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, prim.Call | prim.Subscript):
            arguments: tuple[Any, ...] = ()
            head: Any = node
            while isinstance(head, prim.Call | prim.Subscript):
                if isinstance(head, prim.Call):
                    arguments = (*head.parameters, *arguments)
                    head = head.function
                else:
                    index = head.index if isinstance(head.index, tuple) else (head.index,)
                    arguments = (*index, *arguments)
                    head = head.aggregate
            if isinstance(head, prim.Variable):
                found.append((head.name, arguments))
            stack.extend(arguments)
            continue
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(part for part in (node.body, node.guard) if part is not None)
        elif isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                stack.extend(child if isinstance(child, tuple) else (child,))
    return found


def _offset(argument: Any) -> tuple[str, int] | None:
    """``("a", 2)`` for the argument ``a + 2``, ``("a", 0)`` for ``a``, and ``None`` otherwise."""
    if isinstance(argument, prim.Variable):
        return argument.name, 0
    if isinstance(argument, prim.Sum):
        names = [child for child in argument.children if isinstance(child, prim.Variable)]
        constants = [
            child
            for child in argument.children
            if isinstance(child, int) and not isinstance(child, bool)
        ]
        if len(names) == 1 and len(names) + len(constants) == len(argument.children):
            return names[0].name, sum(constants)
    return None


def _steps(target: Var, goal: Forall, lemmas: list[Lemma]) -> list[int]:
    """The steps a family induction on ``target`` is tried with, smallest first.

    Read off the hypotheses: where the goal applies a family with the target
    in an argument, a hypothesis that applies the same family there at ``a +
    2`` and at ``a`` relates orders two apart, and the step is ``2``. One is
    always tried.

    And read off the goal's guard: a claim for every order from ``g`` on,
    ``all(c(n) == ... for n in Nat if n >= 1)``, has no equation at the
    orders below ``g``, and its induction hypothesis holds only from ``g``,
    so each step is tried again ``g`` larger. The orders below ``g`` are
    then among the base cases, where the guard is false and ``omega`` says
    so, and the step's induction hypothesis is taken at an order the guard
    admits.
    """
    positions = {
        (name, index)
        for name, arguments in _applications(goal.body)
        for index, argument in enumerate(arguments)
        if target.name in free_variables(argument)
    }
    steps = {1}
    for lemma in lemmas:
        offsets: dict[str, list[int]] = {}
        for name, arguments in _applications(lemma.equation):
            for index, argument in enumerate(arguments):
                found = _offset(argument)
                if (name, index) in positions and found is not None:
                    offsets.setdefault(found[0], []).append(found[1])
        for values in offsets.values():
            spread = max(values) - min(values)
            if 0 < spread <= _MAX_STEP:
                steps.add(spread)
    start = _lowest_order(target, goal.guard)
    if start:
        steps |= {step + start for step in steps if step + start <= _MAX_STEP}
    return sorted(steps)


def _lowest_order(target: Var, guard: Any) -> int:
    """The order a goal's guard starts ``target`` at: ``1`` for ``n >= 1``, else ``0``.

    Only a comparison of the target with an integer literal, among the
    guard's conjuncts, is read: ``n >= g``, ``n > g - 1``, ``g <= n`` and
    ``g - 1 < n``.
    """
    lowest = 0
    for condition in conjuncts(guard):
        if not isinstance(condition, prim.Comparison):
            continue
        left, operator, right = condition.left, condition.operator, condition.right
        if isinstance(right, Var) and right.name == target.name:
            left, right = right, left
            operator = {"<=": ">=", "<": ">", ">=": "<=", ">": "<"}.get(operator, operator)
        if not (isinstance(left, Var) and left.name == target.name):
            continue
        if not isinstance(right, int) or isinstance(right, bool):
            continue
        if operator == ">=":
            lowest = max(lowest, right)
        elif operator == ">":
            lowest = max(lowest, right + 1)
    return lowest


def _guard_excludes(guard: Any, target: Var, value: int) -> bool:
    """Whether the goal's guard is false with ``target`` at ``value``, whatever else holds.

    A conjunct that mentions no other variable once the order is put in is
    evaluated; one that is false makes the case vacuous, closed by ``omega``
    from the guard among the hypotheses.
    """
    from lanky.terms import evaluate

    for condition in conjuncts(guard):
        instance = substitute(condition, {target.name: value})
        if free_variables(instance):
            continue
        try:
            if evaluate(instance, {}) is False:
                return True
        except Exception:  # noqa: BLE001 - a guard that cannot be evaluated excludes nothing
            continue
    return False


def _divides(term: Any, names: set[str]) -> bool:
    """Whether ``term`` divides by something that mentions one of ``names``."""
    if isinstance(term, prim.Quotient) and free_variables(term.denominator) & names:
        return True
    if isinstance(term, tuple):
        return any(_divides(item, names) for item in term)
    if isinstance(term, prim.ExpressionNode):
        return any(_divides(child, names) for child in init_args(term))
    return False


def _bounds_of(domain: Any) -> tuple[Any, Any] | None:
    """A domain's bounds on its variable, as :attr:`lanky.induction.Case.bounds` keeps them."""
    while isinstance(domain, Refined):
        domain = domain.base
    if isinstance(domain, FinType):
        return 0, domain.bound - 1
    if is_natural(domain):
        return 0, None
    return None


def induction_over_families(statement: LeanStatement) -> bool:
    """Whether :func:`family_induction_scripts` searches for a statement's steps.

    It does where the statement is a claim about every order it can induce
    on (:func:`_family_plan`). Whether the search finds the steps is another
    question, which needs sympy (:mod:`lanky.induction`): a statement this
    is false of gets no script with sympy or without it.
    """
    return _family_plan(statement) is not None


def _family_plan(statement: LeanStatement) -> tuple[_FamilyGoal, list[Var]] | None:
    """What a family induction shares, and the orders it may be on; ``None`` for none.

    Mathlib mode, a goal that is a universal of an equation, a family among
    the statement's variables, and no variable of the goal named like one of
    the statement's: a goal variable named like a parameter hides it after
    ``intro``, where the hypotheses still mean the parameter, and the search
    would confuse the two. Then a hypothesis that is an equation under
    universals, for the certificates to combine, and an order to induce on:
    a natural variable of the goal, introduced with the guard that makes it
    one right after it. None of this needs sympy; only the search for each
    case's certificate does.
    """
    if not statement.mathlib:
        return None
    goal = statement.goal_term
    if not isinstance(goal, Forall) or not (
        isinstance(goal.body, prim.Comparison) and goal.body.operator == "=="
    ):
        return None
    families = _family_names(statement)
    if not families:
        return None
    if {var.name for var, _ in goal.binders} & set(statement.types):
        return None
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    lemmas = [
        lemma
        for (name, _), term in zip(statement.hypotheses, terms, strict=False)
        if term is not None
        for lemma in (lemma_of(name, term),)
        if lemma is not None
    ]
    if not lemmas:
        return None
    with dialect(statement.mathlib):
        names, variables, _, naturals, introduced = _goal_intro(statement)
    shared = _FamilyGoal(goal, families, lemmas, names, variables, naturals, introduced)
    orders = [
        target
        for target in variables
        if target.name in naturals and _introduced_as_natural(shared, target)
    ]
    return (shared, orders) if orders else None


def _introduced_as_natural(shared: _FamilyGoal, target: Var) -> bool:
    """Whether ``intro`` names the guard that makes ``target`` a natural right after it."""
    position = shared.names.index(shared.introduced[target.name])
    following = shared.names[position + 1 : position + 2]
    return following == [shared.naturals[target.name]]


def family_induction_scripts(
    statement: LeanStatement, finder: Finder | None = None, until: float | None = None
) -> list[str]:
    """Induction on an order, with each case closed by a certificate a finder gives.

    Mathlib mode only, and the shape of a claim about every order: the goal is
    a universal over naturals whose body is an equation between applications
    of the statement's families, and the hypotheses that are equations, under
    universals of their own, are what may be combined (see
    :mod:`lanky.induction`). The order, a natural variable of the goal, is
    traded for the ``Nat`` it is, as in :func:`induction_scripts`, and induced
    on strongly, with the goal's other variables and guards generalized, the
    earlier ones as well as the later, so the induction hypothesis holds at
    every lower order and at any values of the others. The step size is read
    off the hypotheses (:func:`_steps`). A case below the step is the base,
    closed by one certificate for every order there, or else by one for each
    order, after ``interval_cases``. When a matching hypothesis is guarded
    by a positive sum of natural indices, the zero and positive pieces of
    the base can instead have separate certificates. The order ``k + step`` is
    the step, where
    the induction hypothesis may be used too. Each certificate is checked by
    ``linear_combination``, normalized by :data:`COMBINATION_NORM`, and every
    guard of a hypothesis it applies is discharged by ``omega``.

    ``finder`` is the certificate hook (:data:`lanky.induction.Finder`),
    lanky's search (:func:`lanky.induction.find_certificate`) by default. A
    script is written for each order and step for which it gives a
    certificate for every case, in the order they are tried; lanky's search
    checks its certificates as polynomial identities first, so it gives at
    most one, while a plugin's hook may answer for a step it does not mean
    (:attr:`lanky.induction.Case.step` says which), and Lean is the judge.

    The search is Python, sympy's above all, and runs before any attempt, so
    it is counted in the fact's budget (#83): ``until``, a time on
    :func:`time.monotonic`'s clock, ends it, by an interval timer
    (:func:`lanky.deadline.deadline`) where one can be set, and the scripts
    written before then are kept.
    """
    plan = _family_plan(statement)
    if plan is None:
        return []
    shared, orders = plan
    scripts: list[str] = []
    for target in orders:
        for step in _steps(target, shared.goal, shared.lemmas):
            left = None if until is None else until - time.monotonic()
            if left is not None and left <= 0:
                return scripts
            owner = object()
            try:
                with deadline(left, owner):
                    script = _family_induction(
                        statement, shared, target, step, finder or find_certificate
                    )
            except Expired as exc:
                if exc.owner is not owner:
                    raise
                return scripts
            if script is not None:
                scripts.append(script)
    return scripts


class _FamilyGoal:
    """What every case of one family induction shares, read off the statement once."""

    def __init__(
        self,
        goal: Forall,
        families: frozenset[str],
        lemmas: list[Lemma],
        names: list[str],
        variables: list[Var],
        naturals: dict[str, str],
        introduced: dict[str, str],
    ) -> None:
        self.goal = goal
        self.families = families
        self.lemmas = lemmas
        self.names = names
        self.variables = variables
        self.naturals = naturals
        self.introduced = introduced
        # a variable introduced under another name than its own is written so
        self.renaming = {
            var.name: Var(introduced[var.name])
            for var in variables
            if introduced[var.name] != lean_identifier(var.name)
        }


def _family_induction(
    statement: LeanStatement, shared: _FamilyGoal, target: Var, step: int, finder: Finder
) -> str | None:
    """The script for an induction on ``target`` with this step; ``None`` if a case has none."""
    goal, renaming = shared.goal, shared.renaming
    order = shared.introduced[target.name]
    # the order as the cases name it: the name it is introduced under (see _goal_intro)
    name = renaming.get(target.name, target).name
    position = shared.names.index(order)
    natural_guard = shared.naturals[target.name]
    if shared.names[position + 1] != natural_guard:
        return None
    # Only the order and the guard that makes it a natural are introduced to
    # be traded for a Nat; the rest of the goal stays as the statement binds it,
    # so the induction hypothesis takes the order's other guards, the later
    # variables and the goal's guards in the order they are printed. The
    # earlier variables are reverted before the induction, so the hypothesis
    # holds at any values of them too, and come first.
    earlier = shared.names[:position]
    later = shared.names[position + 2 :]
    used = set(shared.names) | {binder for binder, _ in statement.binders}
    used |= {hypothesis for hypothesis, _ in statement.hypotheses}
    induction_name = _fresh("ih", used)
    below = _fresh("hbase", used)
    successor = _fresh("k", used)
    smaller = _fresh("m", used)
    body = substitute(goal.body, renaming)
    domains = {var.name: domain for var, domain in goal.binders}
    index = [var.name for var, _ in goal.binders].index(target.name)

    # the names every case has in scope, and what is known of their values
    types: dict[str, Any] = dict(statement.types)
    bounds: dict[str, tuple[Any, Any]] = {}
    for variable, sort in statement.types.items():
        found = _bounds_of(sort)
        if found is not None:
            bounds[variable] = found
    for var, domain in goal.binders:
        if var.name == target.name:
            continue
        renamed = renaming.get(var.name, var).name
        types[renamed] = substitute_domain(domain, renaming)
        found = _bounds_of(types[renamed])
        if found is not None:
            bounds[renamed] = found
    # the order's own upper bound, a point of Fin[n] being at most n - 1
    _, highest = _bounds_of(substitute_domain(domains[target.name], renaming)) or (0, None)

    def induction_hypothesis(below_this: Any) -> Lemma | None:
        """The induction hypothesis, at every order below ``below_this``.

        Its premises are in the order Lean's hypothesis takes them: the
        smaller order and that it is smaller, then the earlier variables,
        each with its domain's guards, then the order's own guards beyond
        ``0 ≤ m``, then the later variables with theirs, then the goal's
        guards.
        """
        m = Var(smaller)
        values = {**renaming, target.name: m}
        premises: list[tuple[str, Any]] = [
            ("value", smaller),
            ("proof", Comparison(m, "<", below_this)),
        ]
        binders: list[tuple[Var, Any]] = [(m, Nat)]

        def generalized(var: Var, domain: Any) -> None:
            renamed = renaming.get(var.name, var)
            binders.append((renamed, substitute_domain(domain, values)))
            premises.append(("value", renamed.name))
            premises.extend(
                ("proof", substitute(guard, values)) for guard in domain_conditions(var, domain)
            )

        for var, domain in goal.binders[:index]:
            generalized(var, domain)
        own = domain_conditions(target, domains[target.name])[1:]
        premises.extend(("proof", substitute(guard, values)) for guard in own)
        for var, domain in goal.binders[index + 1 :]:
            generalized(var, domain)
        premises.extend(("proof", substitute(guard, values)) for guard in conjuncts(goal.guard))
        if len(premises) - 2 != len(earlier) + len(later):
            return None
        return Lemma(
            induction_name,
            tuple(binders),
            tuple(premises),
            substitute(goal.body, values),
            conditions=(Comparison(0, "<=", m),),
        )

    # the goal's guards, which every case has as hypotheses: a guard of a
    # lemma is shown from them too (lanky.induction.Case.facts)
    guards = [substitute(guard, renaming) for guard in conjuncts(goal.guard)]

    def case(label: str, value: Any, own: dict[str, Any], inductive: bool) -> Case | None:
        """The case where the order is ``value``; ``own`` maps its new name to its bounds."""
        lemmas = list(shared.lemmas)
        if inductive:
            hypothesis = induction_hypothesis(value)
            if hypothesis is None:
                return None
            lemmas.append(hypothesis)
        return Case(
            name=label,
            goal=substitute(body, {name: value}),
            lemmas=tuple(lemmas),
            variables={**types, **dict.fromkeys(own, Nat)},
            bounds={**bounds, **own},
            families=shared.families,
            step=step,
            order=name,
            facts=tuple(substitute(guard, {name: value}) for guard in guards),
        )

    printing = {**types, name: Nat, successor: Nat}
    # the ring the equation is in, which a multiplier is ascribed: the wider side's
    ring = number_type(Add((body.left, body.right)), printing, mathlib=True)

    # the uses of the last certificate a case was closed with
    certificate: list[Use] = []
    # each case closed, with its certificate, by its name: for lanky check --proofs
    cases_closed: dict[str, tuple[Case, tuple[Use, ...]]] = {}

    def closing(this: Case | None) -> str | None:
        """The ``linear_combination`` that checks the certificate the finder gives for a case."""
        if this is None:
            return None
        try:
            uses = finder(this)
        except Exception:  # noqa: BLE001 - a hook that fails finds nothing
            return None
        if not uses:
            return None
        certificate[:] = uses
        try:
            text = _combination(statement, tuple(uses), this.lemmas, printing, ring)
        except UnsupportedTerm:
            return None
        if text is not None:
            cases_closed[this.name] = (this, tuple(uses))
        return text

    base_case = case("base", Var(name), {name: (0, step - 1)}, inductive=False)
    assert base_case is not None
    base = closing(base_case)
    split_sum = None
    if base is not None:
        base_lines = [base]
    else:
        base_lines = []
        indices = {renaming.get(var.name, var).name for var, _ in goal.binders}
        for total, variables in positive_guard_splits(base_case, indices):
            zeros = dict.fromkeys(variables, 0)
            zero = closing(
                replace(
                    base_case,
                    name="zero",
                    goal=substitute(base_case.goal, zeros),
                    bounds={**base_case.bounds, **dict.fromkeys(variables, (0, 0))},
                    facts=tuple(substitute(fact, zeros) for fact in base_case.facts),
                )
            )
            if zero is None:
                continue
            positive = closing(
                replace(
                    base_case, name="positive", facts=(*base_case.facts, Comparison(total, ">=", 1))
                )
            )
            if positive is None:
                continue
            split_sum = total
            printed = render_term(total, printing, True, statement.shadowed)
            boundary = _fresh("hzero", used)
            base_lines = [f"by_cases {boundary} : ({printed} : {statement.qualified('Int')}) = 0"]
            zero_lines = []
            for variable in variables:
                at = lean_identifier(variable)
                equal = _fresh("hvalue", used)
                zero_lines += [f"have {equal} : {at} = 0 := by omega", f"subst {at}"]
            zero_lines.append(zero)
            base_lines += [f"· {zero_lines[0]}", *(f"  {line}" for line in zero_lines[1:])]
            base_lines.append(f"· {positive}")
            break
    if not base_lines:
        base_lines = [f"interval_cases {order}"]
        for value in range(step):
            if _guard_excludes(goal.guard, target, value):
                # the goal's guard is false here, and among the hypotheses
                base_lines.append("· omega")
                continue
            closed = closing(case(str(value), value, {}, inductive=True))
            if closed is None:
                return None
            base_lines.append(f"· {closed}")
    highest_successor = None if highest is None else highest - step
    successive = closing(
        case("step", Var(successor) + step, {successor: (0, highest_successor)}, inductive=True)
    )
    if successive is None:
        return None
    # The orders the step reaches are naturals cast into the ring, k + 1 to k +
    # step, which the goal or the certificate may divide by; field_simp's own
    # discharger shows only ↑k + 1 is not zero, so the step says so of each.
    nonzero = []
    divides = _divides(body, {name}) or any(
        _divides(use.multiplier, {successor}) for use in certificate
    )
    if ring in ("ℝ", "ℂ") and divides:
        for offset in range(1, step + 1):
            fact = _fresh("hnz", used)
            nonzero.append(
                f"    try have {fact} : (({successor} : {ring}) + {offset}) ≠ 0 := "
                "by first | (norm_cast <;> omega) | norm_cast | positivity"
            )
    lines = [
        f"intro {' '.join([*earlier, order, natural_guard])}",
        f"obtain ⟨{order}, rfl⟩ := {statement.qualified('Int.eq_ofNat_of_zero_le')} "
        f"{natural_guard}",
        f"clear {natural_guard}",
    ]
    if earlier:
        lines.append(f"revert {' '.join(earlier)}")
    lines += [
        f"induction {order} using {statement.qualified('Nat.strong_induction_on')} with",
        f"| _ {order} {induction_name} =>",
    ]
    if earlier or later:
        lines.append(f"  intro {' '.join([*earlier, *later])}")
    lines += [
        f"  by_cases {below} : {order} < {step}",
        f"  · {base_lines[0]}",
        *(f"    {line}" for line in base_lines[1:]),
        f"  · obtain ⟨{successor}, rfl⟩ : ∃ {successor} : {statement.qualified('Nat')}, "
        f"{order} = {successor} + {step} := ⟨{order} - {step}, by omega⟩",
        *nonzero,
        f"    {successive}",
    ]
    # what was found, in the claim's terms, for lanky check --proofs (see lanky.outline)
    if base is not None:
        found_base = ((None, *cases_closed["base"]),)
    elif split_sum is not None:
        found_base = ((None, *cases_closed["zero"]), (None, *cases_closed["positive"]))
    else:
        found_base = tuple(
            (value, *cases_closed[str(value)])
            for value in range(step)
            if str(value) in cases_closed
        )
    plan = FamilyPlan(
        goal=goal,
        target=target,
        order=name,
        step=step,
        lowest=_lowest_order(target, goal.guard),
        successor=successor,
        hypothesis=induction_name,
        renaming=dict(renaming),
        base=found_base,
        inductive=cases_closed["step"],
        split_sum=split_sum,
    )
    return Script("\n".join(lines), f"by induction on {target.name}", plan)


def _combination(
    statement: LeanStatement,
    uses: tuple[Use, ...],
    lemmas: tuple[Lemma, ...],
    types: dict[str, Any],
    ring: str,
) -> str | None:
    """The ``linear_combination`` that checks a certificate; ``None`` if it names no lemma here.

    Each use is its lemma applied to its values, with every guard discharged
    by :data:`_GUARD_DISCHARGER`, and multiplied by its multiplier, which is
    ascribed the ring the goal is in so that Lean elaborates it there.
    """
    by_name = {lemma.name: lemma for lemma in lemmas}
    parts: list[str] = []
    # a use taken once is written first, so the combination does not open with a sign
    for use in sorted(uses, key=lambda use: not _is_number(use.multiplier, 1)):
        lemma = by_name.get(use.lemma)
        if lemma is None or len(use.arguments) != len(lemma.binders):
            return None
        values = dict(zip((var.name for var, _ in lemma.binders), use.arguments, strict=True))
        arguments = [
            render_term(values[item], types, True, statement.shadowed, atomic=True)
            if kind == "value"
            else _GUARD_DISCHARGER
            for kind, item in lemma.premises
        ]
        proof = " ".join([lemma.name, *arguments])
        multiplier = use.multiplier
        if _is_number(multiplier, 1):
            term = proof
        elif _is_number(multiplier, -1) and parts:
            parts.append(f"- {proof}")
            continue
        else:
            factor = render_term(multiplier, types, True, statement.shadowed)
            term = f"({factor} : {ring}) * ({proof})"
        parts.append(f"+ {term}" if parts else term)
    if not parts:
        return None
    return f"linear_combination (norm := {combination_norm(statement)}) {' '.join(parts)}"


def _is_number(value: Any, number: int) -> bool:
    """Whether a multiplier is the plain number ``number``, and not a term that equals it."""
    return not isinstance(value, bool | prim.ExpressionNode) and value == number


def tactic_ladder(
    statement: LeanStatement, finder: Finder | None = None, until: float | None = None
) -> list[str]:
    """Every script the oracle tries, cheapest and most general first.

    A statement printed in the Mathlib dialect gets the core ladder first, as
    it stands but for the closers, and then Mathlib's attempts: the family
    induction (:func:`family_induction_scripts`) and the exchange of finite
    sums (:func:`sum_scripts`), which are written only for a statement of
    their shape, the tactics in :data:`MATHLIB_TACTICS` on the whole goal, and
    :func:`reduction_scripts`.
    One that takes a complex logarithm or square root, which is one with side
    conditions (:attr:`lanky.lean.LeanStatement.side_conditions`), gets two
    more whole-goal attempts. ``Complex.exp_log`` holds for an argument that
    is not zero, and ``simp`` shows one is not by its real and imaginary parts
    (``Complex.ext_iff``), so that ``exp(log(x + 1j)) == x + 1j`` is proved.
    ``simp`` does not read the hypotheses there, so the second attempt is the
    same ``simp`` with a discharger that does, through the arithmetic tactics
    (:data:`_NONZERO_CLOSERS`): ``exp(log(x + y * 1j)) == x + y * 1j`` under
    ``y > 0``, and ``exp(log(x * x + 1 + 0j)) == x * x + 1 + 0j``.

    A goal that is ``False`` under binders, which is what a question whether a
    fact is vacuous asks (:data:`VACUITY_KINDS`), gets only the attempts that
    can show ``False`` from the hypotheses (#83): no induction over a family,
    on a recurrence or on a reduction's bound, none of which has an equation
    to work on, and no whole-goal tactic that closes only an equation or an
    order (:func:`_mathlib_tactics`).

    ``until``, a time on :func:`time.monotonic`'s clock, ends the search for
    the family induction's certificates (:func:`family_induction_scripts`)
    and for the order of the sums (:func:`sum_scripts`), which are Python and
    run here, before any attempt.
    """
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    refuting = _goal_is_false(statement)
    ladder = list(BASE_TACTICS)
    if statement.mathlib:
        if not refuting:
            ladder += conjunction_scripts(statement)
            ladder += family_induction_scripts(statement, finder, until)
            ladder += sum_scripts(statement, until)
            from lanky.identity_sums import identity_sum_scripts

            ladder += identity_sum_scripts(statement, until)
            ladder += fiber_scripts(statement)
            from lanky.radix import radix_scripts

            ladder += radix_scripts(statement)
            ladder += domain_sum_scripts(statement)
        if not refuting and _takes_parts(statement):
            ladder += part_scripts(statement)
        if statement.side_conditions and not refuting:
            goal = statement.goal_term
            if isinstance(goal, Exists):
                ladder.append(_WITNESS)
            if isinstance(goal, prim.Comparison) and goal.operator == "==":
                left = goal.left
                if isinstance(left, Elementary) and left.function == "exp":
                    exp_log = statement.qualified("Complex.exp_log")
                    ladder.append(f"apply {exp_log}\n{_nonzero(statement)}")
                if isinstance(left, prim.Product) and any(
                    isinstance(child, Elementary) and child.function == "sqrt"
                    for child in left.children
                ):
                    sqrt = statement.qualified("Complex.sqrt")
                    lemma = statement.qualified("Complex.cpow_nat_inv_pow")
                    ladder.append(f"rw [← _root_.sq, {sqrt}]\nexact {lemma} _ (n := 2) (by decide)")
        lemmas = tuple(map(statement.qualified, _ELEMENTARY_LEMMAS))
        exponential = tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS))
        ladder += _mathlib_tactics(lemmas, refuting, exponential)
        if statement.side_conditions and not refuting:
            ext = statement.qualified("Complex.ext_iff")
            parts = ", ".join((*lemmas, ext))
            ladder.append(f"simp [{parts}]")
            ladder.append(f"simp (disch := (simp [{ext}] <;> {_NONZERO_CLOSERS})) [{parts}]")
    if names:
        introduction = f"intro {' '.join(names)}"
        ladder += [
            f"{introduction}\n{_closers(statement)}",
            f"{introduction}\nsimp_all\nomega",
        ]
    if not refuting:
        ladder += induction_scripts(statement)
        ladder += reduction_scripts(statement)
    return ladder


def _takes_parts(statement: LeanStatement) -> bool:
    """Whether the statement takes a real part, an imaginary part or a conjugate."""

    def visit(node: Any) -> bool:
        if isinstance(node, tuple | list):
            return any(visit(item) for item in node)
        if isinstance(node, Elementary) and node.function in ("real", "imag", "conj"):
            return True
        if isinstance(node, Forall | Exists):
            return visit(node.body) or (node.guard is not None and visit(node.guard))
        if isinstance(node, prim.ExpressionNode):
            return visit(init_args(node))
        return False

    hypotheses = [term for term in statement.hypothesis_terms if term is not None]
    return visit(statement.goal_term) or visit(hypotheses)


def part_scripts(statement: LeanStatement) -> list[str]:
    """The attempts at an identity that takes a complex number apart.

    ``-beta * conj(alpha) * (1 / real(alpha * conj(alpha))) == -beta /
    alpha`` is a complex division multiplied out by the conjugate, as a
    kernel computes it with one real division. ``alpha * conj(alpha)`` is
    ``normSq alpha`` cast into ``ℂ`` (``Complex.mul_conj``), whose real part
    is itself; ``field_simp`` clears the divisions once it knows that cast is
    not zero, which each hypothesis ``z ≠ 0`` of a complex ``z`` gives
    (``Complex.normSq_pos``); and the conjugate times ``alpha`` is
    ``normSq alpha`` again, which leaves ``ring`` a polynomial identity. The
    second attempt writes ``normSq`` as the sum of the squares of the parts,
    for an identity of real and imaginary parts. Tried before Mathlib's
    whole-goal tactics, none of which takes a conjugate apart; a statement
    that takes no part does not get them.
    """
    norm_sq = statement.qualified("Complex.normSq")
    positive = statement.qualified("Complex.normSq_pos")
    mul_conj = statement.qualified("Complex.mul_conj")
    of_real_re = statement.qualified("Complex.ofReal_re")
    nonzero = []
    for hypothesis in statement.hypothesis_terms:
        for part in conjuncts(hypothesis) if hypothesis is not None else ():
            if not (isinstance(part, Comparison) and part.operator == "!="):
                continue
            sides = (part.left, part.right)
            for side, other in (sides, sides[::-1]):
                # a term's == builds a proposition: a number is asked as one
                if isinstance(other, int | float) and not isinstance(other, bool) and other == 0:
                    try:
                        if number_type(side, statement.types, mathlib=True) == "ℂ":
                            nonzero.append(
                                render_term(
                                    side,
                                    statement.types,
                                    mathlib=statement.mathlib,
                                    shadowed=statement.shadowed,
                                )
                            )
                    except UnsupportedTerm:
                        pass
    # drawn fresh, so that a hypothesis named hz0 is not hidden by the fact named for it
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    lines = [
        f"try have {_fresh(f'hz{k}', used)} : (({norm_sq} ({z}) : ℝ) : ℂ) ≠ 0 := "
        f"by exact_mod_cast ({positive}.mpr (by assumption)).ne'"
        for k, z in enumerate(dict.fromkeys(nonzero))
    ]
    lines += [
        f"simp only [{mul_conj}, {of_real_re}]",
        "push_cast",
        "field_simp",
        f"simp only [← {mul_conj}]",
        "ring",
    ]
    squares = statement.qualified("Complex.normSq_apply")
    rung = "through the conjugate, by algebra"
    return [
        Script("\n".join(lines), rung),
        Script(f"simp only [{mul_conj}, {of_real_re}, {squares}]\nring", rung),
    ]


def _goal_is_false(statement: LeanStatement) -> bool:
    """Whether the statement's goal is ``False``, under any number of universals."""
    goal = statement.goal_term
    while isinstance(goal, Forall):
        goal = goal.body
    return goal is False


# }}}


# {{{ obligations: a plugin's claim in parts, with its solver's hints


def default_proof_cache_dir() -> str | None:
    """Where Lean's answers about obligations are kept; ``None`` when nowhere.

    ``$LANKY_LEAN_PROOF_CACHE`` when it is set, and not kept at all when it is
    ``off``; else ``proofs`` beside the REPL's build, under
    ``$XDG_CACHE_HOME/lanky`` or ``~/.cache/lanky``.
    """
    chosen = os.environ.get("LANKY_LEAN_PROOF_CACHE")
    if chosen is not None:
        return None if chosen.strip().lower() in ("", "off", "0", "no") else chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lanky", "proofs")


def _side_tactics(condition: LeanStatement) -> tuple[str, ...]:
    from lanky.radix import bounds_proof

    proof = bounds_proof(condition.name)
    return (proof,) if proof is not None else SIDE_CONDITION_TACTICS


def _side_condition_reason(condition: Any) -> str:
    """Why a statement is declined whose side condition Lean could not prove."""
    if condition.name.endswith(("_index_bounds_packed", "_index_bounds_unpacked")):
        return (
            "Lean could not prove the flattened indices stay within their declared extents: "
            f"{condition.proposition}"
        )
    return (
        f"Lean could not prove {condition.proposition}, so the statement "
        "may take a complex logarithm or square root on its branch cut, "
        "where cmath picks a side by the sign of a zero imaginary part "
        "and Lean's complex numbers have no signed zero, or the "
        "logarithm of zero, which has no value in Python"
    )


def _mathlib_key(directory: str | None) -> str | None:
    """The key a Mathlib project's answers are kept under, read from its files.

    ``v4.29.1+mathlib@v4.29.1 (5e932f9...)``: the toolchain its REPL runs and
    the Mathlib its manifest pins, both known without starting a session, so
    that a warm check reads them back without one (#118). A Mathlib upgrade
    is a new key, and reads no stale answer. ``None`` when either cannot be
    read.
    """
    if directory is None:
        return None
    version = mathlib_mode.toolchain(directory)
    revision = mathlib_mode.revision(directory)
    if not version or not revision:
        return None
    return f"{version}+mathlib@{revision}"


#: What the declared name is replaced by in the text an answer is kept under
#: (:func:`_unnamed`): a character no Lean source holds.
_DECLARED = "\x00"

#: What, in a command, can read the name of the theorem it declares without
#: spelling it where lanky writes it: ``decl_name%``, a name quoted with
#: backquotes, and meta-programming, which can ask the elaborator what it is
#: declaring. A text holding any of them is kept under its name
#: (:func:`_unnamed`).
_READS_NAMES = re.compile(
    r"decl_name%|`|getDeclName|Lean\.Elab|Lean\.Meta|#eval"
    r"|(?<![\w'!?.])(?:run_tac|run_cmd|run_elab|run_meta|by_elab|elab|elab_rules|macro"
    r"|macro_rules|syntax|initialize)(?![\w'!?])"
)


def _unnamed(source: str) -> tuple[str, re.Pattern | None]:
    """``source`` with the theorem it declares renamed :data:`_DECLARED`, and the pattern.

    The name is the first one the axiom audit asks about (:func:`lanky.audit.audited`),
    and it is renamed only where lanky writes it: the theorem's header, the
    header of the ``as_cited`` theorem a citable claim declares under it and
    the proof of that from the theorem, ``:=`` and the name on a line of its
    own, and the axiom audit. Then the text is decided by Lean as it was:
    nothing in core Lean or Mathlib lives under ``Lanky``, every command is
    elaborated on its own, and nothing else in it can tell the name.

    A text that could is kept as it is, with ``None``: one that names the
    theorem anywhere else, by its full name, by its last component (which
    inside the theorem names it too) or quoted as ``Lanky.«f»``; one that
    reads the name some other way (:data:`_READS_NAMES`), as a statement
    that ``decl_name%`` is ``Lanky.f`` does, which Lean proves of ``Lanky.f``
    and refutes of ``Lanky.g``; one that holds
    :data:`_DECLARED` already; and one that declares nothing. A longer name
    that starts with the declared one, ``Lanky.f_x`` beside ``Lanky.f``, is
    another name, and is part of the text.
    """
    if _DECLARED in source or not declares(source) or _READS_NAMES.search(source):
        return source, None
    names = audited(source)
    if not names:
        return source, None
    name = names[0]
    quoted = re.escape(name)
    own = re.compile(
        rf"^(theorem ){quoted}(?=(?:\.as_cited)?\s)"
        rf"|^(#print axioms _root_\.){quoted}(?=(?:\.as_cited)?$)"
        rf"|(?<=:=\n)(  ){quoted}$",
        re.MULTILINE,
    )
    text = own.sub(lambda match: "".join(filter(None, match.groups())) + _DECLARED, source)
    last = re.escape(name.rsplit(".", 1)[-1].replace("«", "").replace("»", ""))
    unquoted = text.replace("«", " ").replace("»", " ")
    if re.search(rf"(?<![\w'!?]){last}(?![\w'!?])", unquoted):
        # named somewhere lanky does not write it
        return source, None
    pattern = re.compile(r"(?<![\w'!?.])(_root_\.)?" + quoted + r"(?![\w'!?])")
    return text, pattern


def _kept_under(source: str) -> tuple[str, str, re.Pattern | None] | None:
    """What an answer to ``source`` is hashed under, the text its record keeps, and the pattern.

    A text with its name taken out (:func:`_unnamed`) is hashed under
    ``unnamed`` and the text, so that no text kept as it is lands on its
    record; ``None`` for a text holding :data:`_DECLARED`, of which nothing is
    kept, since it could read a record kept under another part's name.
    """
    if _DECLARED in source:
        return None
    text, pattern = _unnamed(source)
    return (f"unnamed\n{text}" if pattern is not None else text), text, pattern


class ProofCache:
    """Lean's answers to the declarations an obligation sends, kept by their source.

    A file checked again sends Lean the same declarations, since a kernel's
    statements change only when the kernel does, and an obligation of a few
    dozen parts is seconds of Lean each time. So each answer that is Lean's
    own (:meth:`LeanSession.answer`), a proof accepted or an error reported,
    is kept under the hash of the Lean version and the declaration's source,
    and read back instead of asked again. A timeout, a spent budget and a
    REPL that could not be reached are not kept as answers, since asked again
    they may be answered. A part read back says so (``cached`` in its
    record), and its source is the one ``--show-lean`` prints and ``lean``
    replays.

    What a question came to when its time ran out is kept apart, as where it
    stopped (:meth:`stop`). A claim whose ladder its budget cut short, or a
    part an attempt at which timed out, is left open by the check, and the
    check after it, which reads every kept answer for nothing and so has the
    whole budget for the attempts that were never answered, used to start
    Lean for them (#134). With the record, a check given no more time than
    the one that stopped (:meth:`stopped`) leaves the question open as that
    check did, in its words, and starts no Lean; a check given more time, a
    larger budget or timeout, asks Lean again. Only a kept answer ever
    proves anything: the record says what was not answered, and why.

    An answer is kept under the declaration's text with the declared name
    taken out (:func:`_unnamed`), so two parts that state the same thing under
    two names, a third of a large kernel's, are asked once, and Lean's words
    come back about the theorem that was asked. Everything else in the text
    is in the key, the statement, every hypothesis and the script, and the
    record keeps that text and is read only for the same one.
    """

    def __init__(self, directory: str | None) -> None:
        self.directory = directory

    def _path(self, version: str | None, source: str) -> str | None:
        if not self.directory:
            return None
        import hashlib

        key = hashlib.sha256(f"{version}\n{source}".encode()).hexdigest()
        return os.path.join(self.directory, key[:2], f"{key}.json")

    @staticmethod
    def _questions(questions: list[str]) -> str:
        """The text a stop record is kept under: every declaration of the question, in order."""
        import json

        return "stopped\n" + json.dumps(questions)

    def stopped(
        self, version: str | None, questions: list[str], budget: float | None, timeout: float
    ) -> dict | None:
        """What a check left open of ``questions`` when its time ran out, or ``None``.

        ``questions`` are the declarations of one question in the order they
        are asked, a claim's side conditions and ladder or a part's attempts,
        and the record is found only for the same ones under the same Lean
        (:meth:`stop`). It is ``None`` too when this check has more time
        than the one that stopped: a larger budget, ``None`` being none at
        all, or a larger timeout for each attempt.
        """
        path = self._path(version, self._questions(questions))
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                import json

                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("questions") != questions:
            return None
        kept_budget, kept_timeout = record.get("budget"), record.get("timeout")
        if not isinstance(kept_timeout, int | float) or timeout > kept_timeout:
            return None
        if kept_budget is not None and (budget is None or budget > kept_budget):
            return None
        outcome = record.get("outcome")
        return outcome if isinstance(outcome, dict) else None

    def stop(
        self,
        version: str | None,
        questions: list[str],
        budget: float | None,
        timeout: float,
        outcome: dict,
    ) -> None:
        """Keep what a check came to on ``questions`` when its time ran out (see :meth:`stopped`).

        ``budget`` and ``timeout`` are the time it had, and ``outcome`` what
        it said, which a check with no more time says again.
        """
        self._write(
            version,
            self._questions(questions),
            {
                "version": version,
                "questions": questions,
                "budget": budget,
                "timeout": timeout,
                "outcome": outcome,
            },
        )

    def key(self, version: str | None, source: str) -> str | None:
        """Where the answer to ``source`` is kept, the same for one answer; ``None`` for none."""
        kept = _kept_under(source)
        return None if kept is None else self._path(version, kept[0])

    def get(self, version: str | None, source: str) -> tuple[bool, str] | None:
        """The answer kept for ``source`` under ``version``, or ``None``."""
        kept = _kept_under(source)
        if kept is None:
            return None
        hashed, text, name = kept
        path = self._path(version, hashed)
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                import json

                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("source") != text:
            return None
        detail = str(record.get("detail", ""))
        if name is not None:
            # Lean's words, about the theorem asked
            detail = detail.replace(_DECLARED, audited(source)[0])
        return bool(record.get("closed")), detail

    def put(self, version: str | None, source: str, closed: bool, detail: str) -> None:
        """Keep Lean's answer; a cache that cannot be written is no cache."""
        kept = _kept_under(source)
        if kept is None:
            return
        hashed, text, name = kept
        if name is not None:
            detail = name.sub(lambda match: (match.group(1) or "") + _DECLARED, detail)
        self._write(
            version,
            hashed,
            {"version": version, "source": text, "closed": closed, "detail": detail},
        )

    def said(self, version: str | None, source: str) -> dict | None:
        """Everything Lean said of a command, kept for ``source`` (:meth:`LeanSession.said`)."""
        path = self._path(version, f"said\n{source}")
        if path is None:
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                import json

                record = json.load(handle)
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("source") != source:
            return None
        if not isinstance(record.get("messages"), list):
            return None
        return record

    def keep_said(self, version: str | None, source: str, record: dict) -> None:
        """Keep what Lean said of a command, as :meth:`said` reads it back."""
        self._write(
            version, f"said\n{source}", {**record, "version": version, "source": source}
        )

    def _write(self, version: str | None, text: str, record: dict) -> None:
        """Write ``record`` where ``text`` is kept under ``version``, whole or not at all."""
        path = self._path(version, text)
        if path is None:
            return
        import json
        import tempfile

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fd, scratch = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
        except OSError:
            return
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, default=str)
            os.replace(scratch, path)
        except (OSError, TypeError, ValueError):
            with contextlib.suppress(OSError):
                os.remove(scratch)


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


def _jobs() -> int:
    """How many parts of an obligation Lean checks at once: ``LANKY_LEAN_JOBS``, or up to 4."""
    text = os.environ.get("LANKY_LEAN_JOBS")
    if text:
        try:
            return max(1, int(text))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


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


def hypothesis_names(fact: Fact) -> tuple[str, ...] | None:
    """The Python names of a claim's hypotheses, one per conjunct of its guard, if it has them.

    A theorem records them as ``hypothesis_names`` in its fact's provenance
    (:attr:`lanky.theory.Theorem.hypothesis_names`), and so may a plugin's
    claim. ``None`` for a claim that records none, whose hypotheses Lean
    calls ``h0``, ``h1``, ...
    """
    names = fact.provenance.get("hypothesis_names")
    if not isinstance(names, list | tuple) or not all(isinstance(n, str) for n in names):
        return None
    return tuple(names)


def claim_statement(fact: Fact, mathlib: bool | None) -> LeanStatement:
    """The statement a claim's command proves: its term, as Lean, in ``mathlib``'s dialect.

    Its hypotheses are named as the file names them (:func:`hypothesis_names`),
    and the command proves the claim's ``as_cited`` text after it, which a
    proof or a plugin's part that cites the claim restates
    (:mod:`lanky.citations`).

    Raises:
        UnsupportedTerm: If the printer declines the claim's term.
    """
    return statement_of(
        fact.term,
        fact.owner or fact.id,
        mathlib=mathlib,
        hypotheses=hypothesis_names(fact),
        opaque_premises=tuple(p for p in fact.opaque_premises if p[0] in fact.rests_on),
        citable=True,
    )


class LeanOracle:
    """Establish facts by proving them in Lean, with core Lean or with Mathlib.

    A per-fact tactic override is possible through :attr:`tactics`, keyed by
    fact id, for the statement whose proof the ladder cannot find: it is an
    escape hatch and not the intended path, and the ledger records which script
    closed the goal either way.

    Which Lean is driven is read from ``LANKY_LEAN_MATHLIB`` when a session is
    wanted, not when the oracle is built, because the registered oracle is
    built when lanky is imported: unset, it is core Lean, exactly as it has
    always been, and set, it is a session in the Mathlib project the variable
    names (see :mod:`lanky.mathlib`). Each mode keeps its own session. An
    oracle given a ``session`` uses that one, in whichever mode it was made.

    Each attempt has its timeout, and the ladder as a whole has a budget
    (#83): a statement no attempt fits used to pay for every attempt, each up
    to the timeout, and in Mathlib mode that was minutes. The budget is
    ``budget`` seconds for a claim (``LANKY_LEAN_BUDGET``, by default
    :data:`DEFAULT_BUDGET`), and ``vacuity_budget`` for a question whether a
    fact is vacuous (``LANKY_LEAN_VACUITY_BUDGET``, by default
    :data:`DEFAULT_VACUITY_BUDGET`), whose answer is almost always no. It
    counts the search for an induction's certificates, the side conditions
    and the attempts, and starts once the REPL is running, so that starting
    it, which imports Mathlib, is counted against no fact. An attempt is
    given what is left of it where that is less than its timeout, and when
    nothing is left the ladder stops, and the fact says after how many of its
    attempts. ``0`` is no budget.
    """

    name = "lean"

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        session: LeanSession | None = None,
        budget: float | None = None,
        vacuity_budget: float | None = None,
    ) -> None:
        self.timeout = timeout
        #: Seconds for the ladder of a claim; ``None`` reads ``LANKY_LEAN_BUDGET``.
        self.budget = budget
        #: Seconds for the ladder of a question whether a fact is vacuous;
        #: ``None`` reads ``LANKY_LEAN_VACUITY_BUDGET``.
        self.vacuity_budget = vacuity_budget
        self._pinned = session
        self._sessions: dict[str | None, LeanSession] = {}
        #: ``fact id -> tactic script``, consulted before the ladder.
        self.tactics: dict[str, str] = {}
        self.side_tactics: dict[str, dict[int, str]] = {}
        #: ``fact id -> certificate hook``, asked by the family induction in
        #: place of lanky's search (see :func:`use_certificate`).
        self.certificates: dict[str, Finder] = {}
        #: ``fact id -> reason``, for the facts this oracle leaves to the
        #: oracles after it without trying them (see :func:`decline`).
        self.declines: dict[str, str] = {}
        #: Where Lean's answers about obligations are kept (:class:`ProofCache`);
        #: read from the environment when the first obligation is checked.
        self.proofs: ProofCache | None = None
        #: The version of the ``lean`` on the ``PATH``, asked once, which keys
        #: the cache before a session has started (:meth:`_cache_version`).
        self._on_path: tuple[str] | None = None
        #: The ``as_cited`` text of every claim this oracle proved, by fact
        #: id, which a part that cites the claim restates (:mod:`lanky.citations`).
        self.proved_texts = ProvedTexts()

    @property
    def session(self) -> LeanSession:
        """The session for the mode in effect, taken the first time it is asked for.

        It is the process's (:func:`_shared_session`), which every oracle not
        handed one shares, and asks with its own timeout.
        """
        if self._pinned is not None:
            return self._pinned
        project = mathlib_mode.project_directory()
        session = self._sessions.get(project)
        if session is None:
            session = self._sessions[project] = _shared_session(project)
        session.timeout = self.timeout
        return session

    def _core_first(self) -> LeanSession:
        """The first session of the core pool: the oracle's own, or core Lean's for Mathlib's.

        A part is integer arithmetic, and a twin of a Mathlib session would
        import Mathlib again for every part.
        """
        session = self.session
        if session.mathlib is None:
            return session
        core = self._sessions.get(None)
        if core is None:
            core = self._sessions[None] = _shared_session(None)
        if session is not self._pinned:
            core.timeout = self.timeout
        else:
            core.timeout = session.timeout
        return core

    @property
    def _pool(self) -> list[LeanSession]:
        """The core sessions an obligation's parts are checked in, at once; empty before any.

        The first is set up, and the others are its twins
        (:meth:`LeanSession.twin`). Shared with every oracle that shares the
        first, and each asks with its own timeout.
        """
        first = self._core_first()
        pool = first._pool or []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def close(self) -> None:
        """Stop every REPL this oracle took: its sessions, and the twins of each.

        They are the process's (:func:`_shared_session`), and the next oracle
        that asks starts them again; a pool keeps its first session. A test
        module's oracle is closed by its fixture, so the REPLs it opened do
        not outlive it.
        """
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
        """Pin a session, as passing one to the constructor does.

        ``session`` was a plain attribute before Mathlib mode, and code that
        assigns one keeps working: the oracle uses it whatever the variable says.
        """
        self._pinned = session

    def trust_class(self) -> str:
        """Lean's kernel checks the proof, the strongest evidence lanky has."""
        return "kernel"

    def availability(self) -> tuple[bool, str]:
        """Whether Lean can be driven from here, and the one-line reason if not.

        The question asked here is the cheap one, and the reason says so: until
        a fact has been offered, nothing has tried to build the REPL, so the
        honest answer is "available, untested". It names the Lean the REPL
        would run, which is known without one (#152): ``LANKY_LEAN_VERSION``
        when it pins one, else the ``lean`` on the ``PATH``, asked once, as the
        proof cache's key is (:meth:`_cache_version`). Whether the REPL can
        actually be built is discovered on the first fact and remembered, and
        from then on this line names either the Lean version in use or the
        reason there is none. In Mathlib mode the project is looked at too,
        which is cheap: the Lean is the project's toolchain, the line names the
        Mathlib it pins, and the full revision once the session is open.
        """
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
        """:meth:`availability` for a Mathlib session.

        A ``LANKY_LEAN_VERSION`` that is not the project's toolchain is the
        reason the session will refuse to start (:meth:`LeanSession.start`),
        and is said here already, rather than a Lean the REPL will not run.
        """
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
            # the tag alone: the commit it stands for is in the open session's line
            tag = revision.split(" (", 1)[0] if revision else None
            lean = f"Lean {version}, " if version else ""
            mathlib = f"Mathlib {tag}" if tag else "Mathlib"
            return True, (
                "untested until the first fact: the REPL is built on demand, "
                f"{lean}with {mathlib} from {session.mathlib}"
            )
        return True, f"Lean {session.version} with Mathlib {session.mathlib_revision}"

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether the fact's statement lands in the fragment the session can read.

        Honesty here is what makes the ladder of oracles work: a reduction or a
        real-valued claim is declined at once by core Lean and reaches the
        property tester with nothing wasted. In Mathlib mode both are printed
        (see :mod:`lanky.lean`), and what is still declined is declined the
        same way.
        """
        if fact.term is None:
            return False
        if callable(getattr(fact.term, "lean_obligation", None)):
            # a plugin's claim, stated for Lean when Lean is asked (lanky.obligations)
            return True
        try:
            claim_statement(fact, self._mathlib())
        except (UnsupportedTerm, AttributeError, TypeError, ValueError):
            return False
        return True

    def not_taken(self, fact: Fact, /) -> dict[str, Any]:
        """Why :meth:`can_establish` said no to ``fact``, as provenance for it (#132).

        A claim whose statement the printer declines in the session's
        dialect, core Lean's or Mathlib's, is not offered to Lean, and its
        row reads ``tested`` or ``assumed`` with nothing saying that Lean was
        not asked, or why: ``flattening`` in ``examples/sum_factorization.py``
        applies a family at ``i // n**2`` of a variable ``n``, which the
        printer declines, and the reason was in the example's docstring
        alone. The check records what this gives (:func:`lanky.check.establish`):
        the printer's reason as ``lean_declined``, which ``lanky check
        --verbose`` prints as Lean's reason for not being asked
        (:func:`lanky.cli.report_unproved`) and ``--show-lean`` beside a
        statement it can print. A printer that fails on the statement
        otherwise is named with what it raised. Nothing for a fact with no
        term, or a plugin's claim, which Lean always takes.
        """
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
        """What this machine lacks for Lean to be asked to prove ``fact``; ``()`` for nothing.

        ``lanky check`` says it under the table, with the command that
        installs each (:func:`lanky.cli.report_missing`), so that a row
        left ``assumed`` or ``decided`` where Lean would have proved it does
        not read as a claim nothing can prove. The pieces come in the order
        they are installed:

        ``"lean"``
            Lean cannot be driven from here (:meth:`availability`), and
            ``fact`` is one it would be asked about and has something to
            check in: a statement the printer states in either dialect, or a
            plugin's claim whose obligation has parts (:mod:`lanky.obligations`;
            one the plugin states for its own solver only is not counted,
            since Lean would not prove it either).
        ``"mathlib"``
            ``fact`` is a statement only Lean with Mathlib can state, and no
            Mathlib project is set (``LANKY_LEAN_MATHLIB``): the printer
            declines it in core Lean and states it with Mathlib, or a part of
            a plugin's claim is about real numbers (:attr:`Part.mathlib
            <lanky.obligations.Part.mathlib>`).
        ``"cas"``
            Lean has Mathlib and did not prove ``fact``, an induction over
            families (:func:`induction_over_families`), and sympy, which finds
            the steps Lean checks (:mod:`lanky.induction`), does not import.

        A fact proved, certified or refuted lacks nothing, and so do a
        claim's reading, an axiom, a fact with no term, a claim whose reading
        is refuted (``unfaithful``, offered to no oracle) and one Lean is
        told to decline (:attr:`declines`), which Lean is not asked about.
        ``LANKY_LEAN_DISABLE`` is read as a machine without Lean,
        so that a CI job that sets it prints what such a machine prints.
        What a fact lacks is read from its statement and not from the
        machine, but for whether Lean and Mathlib are there, so the same
        rows are named with Lean as without it.
        """
        settled = (Status.PROVED, Status.CERTIFIED, Status.REFUTED)
        if fact.status in settled or fact.is_reading or fact.is_axiom or fact.term is None:
            return ()
        if fact.provenance.get("unfaithful") or fact.id in self.declines:
            return ()
        available, _ = self.availability()
        with_mathlib = mathlib_mode.project_directory() is not None
        if callable(getattr(fact.term, "lean_obligation", None)):
            if available:
                # Lean was asked, and said whether it needs Mathlib
                return ("mathlib",) if fact.provenance.get("lean_needs_mathlib") else ()
            try:
                obligation = obligation_of(fact.term)
            except Exception:  # noqa: BLE001 - a plugin's failure is said when Lean is asked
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
        """The command that installs a piece :meth:`missing` names; empty when there is none.

        ``"lean"`` is the extra and the toolchain, whichever of the two is
        not there, and both where ``LANKY_LEAN_DISABLE`` is set, which reads
        as a machine with neither; a Lean that is installed and could not be
        started has no command, and its reason, which :meth:`availability`
        gives, says why.
        """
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
        """Whether the session in effect has Mathlib."""
        return self.session.mathlib is not None

    def _budget(self, fact: Fact) -> float | None:
        """The seconds the ladder may take over ``fact``; ``None`` for no budget.

        Read when the fact is offered, so that a variable set after lanky is
        imported counts.

        Raises:
            ValueError: If the variable, or the budget the oracle was made
                with, is not a finite number, ``nan`` and ``inf`` included,
                which :meth:`establish` declines the fact for, saying so: a
                budget that is no number would be no budget, and the ladder
                would run unbounded where a bound was asked for.
        """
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
        """Try the ladder; ``PROVED`` on success, the fact unchanged otherwise.

        A statement the printer declines, or a Lean that cannot be driven, is
        returned with the reason as ``lean_declined`` and as the standard
        ``declined`` (see :func:`lanky.cli.decline_lines`). :meth:`can_establish`
        asks the printer first, so a check reaches this only when the two are
        called apart. So is a statement whose side conditions Lean cannot
        prove (:meth:`_side_conditions`), which are tried before the ladder.

        A proof records its tactic, the Lean version, and as ``lean_source``
        the file that replays it: the side conditions' theorems first, if the
        statement has any, then the statement's, after ``import Mathlib`` in
        Mathlib mode. The propositions the side conditions proved are listed
        as ``lean_side_conditions``.

        A fact of :mod:`lanky.known` is not sent up the ladder: its proof is
        the one the library's table keeps (:mod:`lanky.oracles.known`),
        screened for raw text first, as a script :func:`use_tactic` pins is
        tried alone. A table proof the screen refuses declines the fact, with
        the reason.

        Lean's answer to each attempt is kept in the :class:`ProofCache`, as
        an obligation's are, and a claim every answer of which is kept is
        read back without starting a session (#118): the ladder is Python's,
        the same each time for the same statement, and the key is the Lean
        version a session would run, known without one (:meth:`_cache_version`,
        and a Mathlib project's toolchain and revision). A claim on which the
        budget ran out, or an attempt timed out, keeps where it stopped as
        well (:meth:`_stopping`), so that the check after it, given no more
        time, reads the same row back without a session (#134).
        """
        # a text kept from an earlier proof of this claim is kept again only if it is proved again
        self.proved_texts.forget(fact.id)
        declined = self.declines.get(fact.id)
        if declined is not None:
            return fact.with_status(
                fact.status, lean_declined=declined, declined=f"{self.name}: {declined}"
            )
        if callable(getattr(fact.term, "lean_obligation", None)):
            return self._establish_obligation(fact)
        session = self.session
        core = self._core_route(fact, session)
        if core is not None:
            proved = self._establish_claim(fact, core)
            if proved.status is Status.PROVED:
                return proved
            # not proved by core Lean: Mathlib's ladder, as it always was
            self.proved_texts.forget(fact.id)
        return self._establish_claim(fact, session)

    def _core_route(self, fact: Fact, session: LeanSession) -> LeanSession | None:
        """The core session a claim is tried in first when Mathlib is set, or ``None``.

        A claim of integer arithmetic, one core Lean states, was proved in a
        Mathlib session when Mathlib was set, and elaborating it among
        Mathlib's lemmas cost three times what core Lean takes. Such a claim
        is tried in core Lean first, in core Lean's dialect, and its answers
        are kept under core Lean's version, as on a machine without Mathlib;
        one core Lean does not prove goes up Mathlib's ladder as before, so
        nothing Mathlib proves is lost. Not routed: an oracle handed a
        session (that Lean answers), a question whether a claim is vacuous
        (almost always no, and asked of every claim), a claim given a script
        (:func:`use_tactic`), a certificate hook, or a proof from
        :mod:`lanky.known`, which are written for the dialect they name, and
        a statement with side conditions. The ``as_cited`` text a core proof
        keeps is core Lean's, which Mathlib reads the same: ``Int`` is ``ℤ``;
        floor division and remainder by a positive literal print as ``/`` and
        ``%`` (with ``: ℤ`` in Mathlib), which round down for a positive
        divisor, and by anything else as ``Int.fdiv`` and ``Int.fmod`` in both.
        """
        if session.mathlib is None or session is self._pinned or fact.kind in VACUITY_KINDS:
            return None
        pinned = self.side_tactics.get(fact.id) or fact.id in self.certificates
        if pinned or fact.id in self.tactics:
            return None
        try:
            if known_proof(fact) is not None:
                return None
            statement = claim_statement(fact, False)
        except (UnsupportedTerm, ValueError):
            return None
        if statement.side_conditions:
            return None
        return self._core_first()

    def _establish_claim(self, fact: Fact, session: LeanSession) -> Fact:
        """:meth:`establish` for a claim of lanky's own, in ``session``'s dialect."""
        mathlib = session.mathlib is not None
        try:
            statement = claim_statement(fact, mathlib)
        except UnsupportedTerm as exc:
            return fact.with_status(
                fact.status, lean_declined=str(exc), declined=f"{self.name}: {exc}"
            )
        available, reason = self.availability()
        if not available:
            return fact.with_status(
                fact.status, lean_declined=reason, declined=f"{self.name}: {reason}"
            )
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return fact.with_status(
                fact.status, lean_declined=str(exc), declined=f"{self.name}: {exc}"
            )
        until = None if budget is None else time.monotonic() + budget
        if self.proofs is None:
            self.proofs = ProofCache(default_proof_cache_dir())
        # the ladder is Python's, and the same whether Lean is asked or the cache
        pins = self.side_tactics.get(fact.id, {})
        for index, script in pins.items():
            said = refused_account(script)
            if said is not None:
                return fact.with_status(
                    fact.status, lean_declined=said["reason"],
                    declined=f"{self.name}: {said['reason']}", tactic_refused=said,
                )
            if index >= len(statement.side_conditions):
                count = len(statement.side_conditions)
                reason = f"pinned side condition {index} exceeds the statement's {count} conditions"
                return fact.with_status(
                    fact.status, lean_declined=reason, declined=f"{self.name}: {reason}"
                )
        override = self.tactics.get(fact.id)
        library = False
        if override is None:
            # a fact of lanky.known is proved by its proof in the table
            try:
                override = known_proof(fact)
            except ValueError as exc:
                return fact.with_status(
                    fact.status, lean_declined=str(exc), declined=f"{self.name}: {exc}"
                )
            library = override is not None
        if override is not None:
            refused = refusal(override, library=library)
            if refused is not None:
                why, fix = refused
                if library:
                    reason = f"the proof lanky.known keeps for it is not sent to Lean: {why}"
                    return fact.with_status(
                        fact.status, lean_declined=reason, declined=f"{self.name}: {reason}"
                    )
                # a script use_tactic gave: lanky check names it, with the fix (report_refused)
                said = refused_account(override)
                assert said is not None
                return fact.with_status(
                    fact.status,
                    lean_declined=said["reason"],
                    declined=f"{self.name}: {said['reason']}",
                    tactic_refused=said,
                )
            ladder = [override]
        else:
            ladder = tactic_ladder(statement, self.certificates.get(fact.id), until)
        if mathlib:
            key = _mathlib_key(session.mathlib)
        elif self._pinned is not None:
            # a session handed to the oracle is the Lean that answers
            key = session.version
        else:
            key = self._cache_version()
        if key is not None:
            kept = self._claim_from_cache(fact, statement, ladder, key, budget)
            if kept is not None:
                return kept
        if not session.ready():
            return fact.with_status(fact.status, lean_tried=0, lean_reason=session.error)
        # the budget is Lean's, from now: starting the REPL, or importing
        # Mathlib, does not count against it (LeanSession.ready)
        until = None if budget is None else time.monotonic() + budget
        # the attempts that went unanswered for want of time (#134)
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
        """What Lean says of a written proof's command: ``(record, reason, cached)``.

        A theorem whose body is a proof is checked in one Lean command
        (:mod:`lanky.proofs`), sent here through this oracle's session, in
        the dialect it runs, under its budget for a claim (``fact`` gives
        it, as for the ladder), and kept in the proof cache by its source
        with every message and where it is (:meth:`ProofCache.said`), so a
        warm check starts no Lean. ``record`` is what
        :meth:`LeanSession.said` gives, and ``None`` when Lean did not
        answer: Lean is not available here, the REPL could not start, or
        the command ran past its time, which ``reason`` then says.
        ``cached`` says whether the record was read back.
        """
        available, reason = self.availability()
        if not available:
            return None, reason, False
        session = self.session
        if self.proofs is None:
            self.proofs = ProofCache(default_proof_cache_dir())
        if session.mathlib is not None:
            key = _mathlib_key(session.mathlib)
        elif self._pinned is not None:
            key = session.version
        else:
            key = self._cache_version()
        if key is not None:
            kept = self.proofs.said(key, source)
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
                self.proofs.keep_said(answered, source, record)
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
        """``fact`` with ``outcome``, kept as where the claim stopped when its time ran out.

        ``short`` holds the attempts that went unanswered for want of time,
        none when Lean answered every attempt it was asked, which the cache
        holds. Otherwise the cache keeps ``outcome`` as what the claim came to
        with this much time (:meth:`ProofCache.stop`), so that a check after
        this one reads it back without Lean (:meth:`_claim_from_cache`).
        ``None`` is a claim proved after an attempt that timed out: the proof
        is a kept answer, and the record only says which attempts were not.
        """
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
        """``fact`` proved by ``tactic``, with the file that replays the proof.

        A claim's command proved its ``as_cited`` text too
        (:attr:`lanky.lean.LeanStatement.as_cited`), which is kept, for the
        parts that cite the claim (:mod:`lanky.citations`), and recorded as
        ``lean_as_cited``.
        """
        extra: dict[str, Any] = {}
        if statement.citable and fact.term is not None:
            # kept only as the text the command that closed states, which on a
            # warm check is the command the proof cache kept the answer for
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
            # the file that replays it, which the REPL command, run in the
            # environment the import left, could not spell
            source = f"import Mathlib\n\n{source}"
            directory = self.session.mathlib
            extra["lean_mathlib"] = self.session.mathlib_revision or (
                mathlib_mode.revision(directory) if directory else None
            )
        # the proof said back in the claim's terms, for lanky check --proofs and --steps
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
        """``fact`` as the kept answers settle it, or ``None`` if Lean has to be asked (#118).

        The side conditions and the ladder are walked as :meth:`establish`
        walks them, each attempt's answer read from the cache under ``key``:
        the first attempt that closed proves the claim, and every attempt
        kept as failed leaves it as Lean left it. An attempt the cache does
        not hold, or a side condition no kept attempt proved, sends the
        claim to Lean.

        Unless a check given as much time as this one, ``budget`` and the
        session's timeout, ran out of it on this claim, and the cache keeps
        where it stopped (:meth:`ProofCache.stopped`, #134): the attempts the
        cache does not hold are then the ones that check left unanswered, and
        are passed over, and a claim no kept answer proves is left as that
        check left it, in its words.
        """
        cache = self.proofs
        if cache is None:
            return None
        questions = _claim_questions(statement, ladder, self.side_tactics.get(fact.id, {}))
        stop: dict | None | bool = False

        def read(source: str) -> tuple[bool, str] | None:
            """The kept answer; ``None`` for one the stop record passes over."""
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
            """The claim as the check that stopped left it, if it was left open."""
            fields = stop.get("fields") if isinstance(stop, dict) else None
            if not isinstance(fields, dict):
                # it was proved by an answer the cache no longer holds
                return None
            return fact.with_status(fact.status, **fields)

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
                    # every attempt kept as failed: the decline Lean gave
                    reason = _side_condition_reason(condition)
                    return fact.with_status(
                        fact.status, lean_declined=reason, declined=f"{self.name}: {reason}"
                    )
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
        """Prove a statement's side conditions, before the statement itself is tried.

        A side condition is what makes the printed statement mean in Lean what
        the lanky one means in Python: that the argument of a complex logarithm
        or square root is off its branch cut (see :mod:`lanky.lean`). Each is
        tried with :data:`SIDE_CONDITION_TACTICS`. The sources that proved them
        come back, to be kept with the proof, or, at the first one no attempt
        closes, why the statement is declined: a proof of it would be a proof
        of what Lean reads on the cut, which is not what Python computes there.
        ``until`` is the end of the fact's budget, which they count against,
        and an attempt that went unanswered for want of time is added to
        ``short`` (see :meth:`_stopping`).
        """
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
        """Check the claim a plugin states for Lean (:mod:`lanky.obligations`).

        Every part is proved on its own, ``omega`` first and then with the
        part's hints, the parts at once in a pool of sessions
        (``LANKY_LEAN_JOBS``, up to four), each attempt within the oracle's
        timeout and all of them within the fact's budget, as the ladder's
        are. When every part is proved the fact is ``proved`` by ``lean``,
        resting besides on what the obligation names as its hypotheses, and
        its provenance has the file that replays the proof (``lean_source``),
        a record of each part (``lean_parts``: how it was proved, in how many
        seconds, and whether the answer was read from the
        :class:`ProofCache`), and the solver that decided it and found the
        hints (``lean_decider``). When a part is not, the fact is returned as
        it was handed, with ``lean_reason`` naming the parts and why, and the
        oracles after Lean decide it as they would have: a fact the plugin's
        solver decides is ``decided`` with the reason Lean did not prove it.

        A claim the solver refuted comes with its counterexample, and is not
        offered to Lean as a claim: Lean proves the part false at the point
        instead, and the fact keeps its status with ``lean_counterexample``
        saying whether Lean confirmed it, and ``lean_refuted_by`` how, when it
        did (see :meth:`_check_counterexample`).
        A fact already ``refuted`` whose obligation has no counterexample is
        not offered either, and keeps its status: Lean only ever checks a
        refutation, and never turns one into a proof.

        The :class:`ProofCache` is read first, and no session is started when
        it answers for every part (#118): a file checked again sends the same
        declarations, so a warm check reads every answer back, and starting
        the REPL to ask nothing was most of what a warm check cost. The cache
        is keyed by the Lean version as well as the source, and the version
        is the one the session would run (:meth:`_cache_version`), read
        without starting it; a part about reals is kept under the Mathlib
        project's toolchain and revision, read from its files
        (:func:`_mathlib_key`). A part with an attempt the cache does not hold
        sends the whole obligation to the sessions, which read the cache in
        their turn.
        """
        try:
            obligation = obligation_of(fact.term)
        except Exception as exc:  # noqa: BLE001 - a plugin's failure declines one fact
            obligation = None
            reason = f"the claim could not be stated for Lean ({type(exc).__name__}: {exc})"
        else:
            reason = "the claim is stated with nothing for Lean to check"
        if obligation is not None and obligation.declined:
            reason = obligation.declined
        if obligation is None or obligation.declined or not obligation.parts:
            return fact.with_status(
                fact.status, lean_declined=reason, declined=f"{self.name}: {reason}"
            )
        if fact.status is Status.REFUTED and obligation.counterexample is None:
            # a refuted claim is checked at its counterexample, never proved: a
            # proof of its parts would read proved where the solver refuted it
            return fact.with_status(
                fact.status,
                lean_counterexample=(
                    "Lean did not check the refutation: no counterexample to it "
                    "was stated for Lean"
                ),
            )
        available, why = self.availability()
        if not available:
            return fact.with_status(fact.status, lean_declined=why, declined=f"{self.name}: {why}")
        counter = obligation.counterexample
        if counter is not None:
            # Only the part named by the counterexample is checked.
            refuted = next((p for p in obligation.parts if p.name == counter.part), None)
            reals = refuted is not None and bool(getattr(refuted, "mathlib", False))
        else:
            reals = any(getattr(part, "mathlib", False) for part in obligation.parts)
        if reals and not self._mathlib():
            reason = (
                "the claim is about real numbers, which core Lean does not have; "
                "where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it"
            )
            return fact.with_status(
                fact.status,
                lean_declined=reason,
                lean_needs_mathlib=True,
                declined=f"{self.name}: {reason}",
            )
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return fact.with_status(
                fact.status, lean_declined=str(exc), declined=f"{self.name}: {exc}"
            )
        if self.proofs is None:
            self.proofs = ProofCache(default_proof_cache_dir())
        owner = fact.owner or fact.id
        # a part about reals is kept under the Mathlib project's key, the
        # others under the core version, both known without a session
        directory = self.session.mathlib if reals else None
        version = self._cache_version()
        real_key = _mathlib_key(directory) if reals else None
        records: list[dict] | None = None
        pending = obligation.parts
        cached: list[dict | None] = [None] * len(pending)
        if counter is not None:
            # every answer from the cache, or none: no session is started
            # (#118); one about reals is kept under the Mathlib project's key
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
            # the core pool only for a part of core Lean's, or a counterexample to one
            if counter is not None:
                core = not reals
                on_reals = reals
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
                # Mathlib is imported before the budget starts, not inside it
                return fact.with_status(
                    fact.status, lean_tried=0, lean_reason=self.session.error
                )
            until = None if budget is None else time.monotonic() + budget
            if counter is not None:
                checked = self._check_counterexample(
                    fact, obligation, owner, until, budget=budget
                )
                assert checked is not None  # a session answers or says why not
                return checked
            fresh = iter(self._check_parts(pending, owner, until, budget))
            records = [next(fresh) if record is None else record for record in cached]
            if reals:
                version = self.session.version or mathlib_mode.toolchain(directory)
            else:
                version = sessions[0].version
        common: dict[str, Any] = {
            "lean_parts": records,
            "lean_version": version,
        }
        printed = sorted(
            {
                str(note.get("theorem"))
                for record in records
                for note in record.get("cited", ())
                if note.get("restated") == "by the printer"
            }
        )
        if printed:
            # cited claims with no text Lean proved, restated as they always were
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
                # the file that replays it imports Mathlib first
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
        said = _missed_text(records)
        return fact.with_status(fact.status, lean_tried=len(records), lean_reason=said, **common)

    def _pool_error(self) -> str:
        """Why the first session of the pool did not start."""
        if self._pool and self._pool[0].error:
            return self._pool[0].error
        return "no Lean session could be started"

    def _ready_mathlib_workers(self, count: int) -> bool:
        """Import Mathlib before the proof budget starts, bounded by the job limit."""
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
        """The pool's sessions, the first of them running; empty when it will not start.

        The first is the oracle's own session when that is a core one, and
        core Lean's session of the process when the oracle runs Mathlib
        (:meth:`_core_first`).
        """
        first = self._core_first()
        pool = _pool_of(first)
        if not first.ready():
            return []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def _cache_version(self) -> str | None:
        """The Lean version the parts' answers are kept under, known without a session.

        The version of the pool's running session, once there is one; before
        that, the version a session would start with: ``LANKY_LEAN_VERSION``
        when it pins one, the version an earlier session of this process
        settled on, or the version of the ``lean`` on the ``PATH``, which is
        what :func:`candidate_versions` tries first (#118). ``None`` when
        none of them names a version, and the cache is then read by the
        sessions alone. An answer kept under a version is one that version of
        Lean gave, whichever version this process ends up running, so
        reading it back is sound even where a session would fall back on
        another toolchain.
        """
        if self._pool and self._pool[0].server is not None:
            return self._pool[0].version
        pinned = os.environ.get("LANKY_LEAN_VERSION")
        if pinned:
            return pinned
        if _RESOLVED != ():
            return _RESOLVED  # type: ignore[return-value]
        if self._on_path is None:
            self._on_path = (_lean_on_path_version() or "",)
        return self._on_path[0] or None

    def _cached_parts(
        self,
        parts: Any,
        owner: str,
        version: str | None,
        real_key: str | None = None,
        budget: float | None = None,
    ) -> list[dict | None]:
        """Each cached part's record, with a ``None`` for each part that needs Lean.

        A part about reals is read under ``real_key``, the Mathlib project's
        (:func:`_mathlib_key`), the others under ``version``. ``budget`` is
        the obligation's, for a part the cache keeps where it stopped
        (:meth:`_part_from_cache`).
        """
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
        """One part's record read from the cache under ``key``, or ``None`` if it needs Lean.

        As for a claim (:meth:`_claim_from_cache`, #134): an attempt the cache
        does not hold needs Lean, unless the cache keeps where a check with
        no less time stopped on this part (:meth:`ProofCache.stopped`). The
        attempts it left unanswered are then passed over, and a part no kept
        answer proves gets the record that check gave it.

        The record is looked for once the part's attempts are read, under
        the attempts the check reached (:meth:`_check_part`): the attempts
        its fallback adds are among them when the last of the part's own was
        answered and failed, and then the check that stopped reached them
        too, since it had the same answers. A plugin whose fallback now gives other hints
        finds no record, and Lean is asked them (#155).
        """
        cache = self.proofs
        if cache is None:
            return None
        passed = False

        def kept(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal passed
            found = cache.get(key, source)
            if found is not None:
                return found[0], found[1], True, True
            # passed over for now; without a record, Lean has to be asked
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
            # it was proved by an answer the cache no longer holds
            return None
        return {**stored, "cached": True}

    def _part_timeout(self, mathlib: bool) -> float:
        """The timeout of each attempt at a part, as the session that checks it has it.

        A part about reals is checked in the oracle's Mathlib session, and the
        others in the core pool (:meth:`_part_sessions`), whose first session
        is the oracle's own when that is a core one.
        """
        if mathlib:
            return self.session.timeout
        if self._pool:
            return self._pool[0].timeout
        session = self.session
        return session.timeout if session.mathlib is None else self.timeout

    def _check_parts(
        self, parts: Any, owner: str, until: float | None, budget: float | None = None
    ) -> list[dict]:
        """Check every part, in a pool of sessions; one record per part, in order.

        A part about reals (:attr:`lanky.obligations.Part.mathlib`) is
        checked in a pool of sessions of the configured Mathlib project, and
        the others in the core pool. The two batches share one deadline and
        at most one batch runs at a time. ``budget`` is the obligation's,
        which ``until`` ends, for a part whose time ran out (:meth:`_checked`).
        """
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
        """Check parts in one environment, with an exclusive session for each active worker."""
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
        """:meth:`_check_part` in ``session``, the cache read first.

        A part an attempt at which went unanswered for want of time, or whose
        budget ran out before every attempt was asked, is kept as where it
        stopped (:meth:`ProofCache.stop`), with its record, so that a check
        after this one gives it the same record without Lean
        (:meth:`_part_from_cache`, #134).
        """
        short = False

        def ask(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal short
            answer = self._ask(session, source, until)
            if not answer[3] and _out_of_time(answer[1]):
                short = True
            return answer

        questions: list[str] = []
        record = self._check_part(part, owner, until, ask, questions)
        assert record is not None  # a session answers every attempt, or says why not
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
        """``(closed, detail, cached, answered)`` for one declaration, the cache first.

        A Mathlib session's answers are kept under its Lean version and the
        Mathlib revision it imported, apart from core Lean's. An answer of a
        session whose version is not known is not kept, nor read: the key
        would say nothing of which Lean gave it. A command that declares a
        theorem and has no axiom audit is not sent (:data:`UNAUDITED`).
        """

        if declares(source) and not audited(source):
            # every command the oracle sends audits what it declares (lanky.audit)
            return False, UNAUDITED, False, True
        cache = self.proofs
        version = self._answer_key(session)
        asking = None
        if cache is not None and version is not None:
            kept = cache.get(version, source)
            if kept is not None:
                return kept[0], kept[1], True, True
            # a part another session is asking the same of: its answer, once it is kept
            asking = cache.key(version, source)
            while asking is not None:
                with _ASKING_LOCK:
                    asked = _ASKING.get(asking)
                    if asked is None:
                        _ASKING[asking] = threading.Event()
                        break
                if not asked.wait(None if until is None else max(0.0, until - time.monotonic())):
                    # this part's budget ran out first: the session says so, as for any part
                    asking = None
                    break
                kept = cache.get(version, source)
                if kept is not None:
                    return kept[0], kept[1], True, True
        try:
            closed, detail, answered = session.answer(source, until)
            # the session may have started for this answer, and only now know it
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
        """The key ``session``'s answers are kept under in the cache (see :meth:`_ask`)."""
        if session.mathlib is not None:
            found = _mathlib_key(session.mathlib)
            if found is None and session.version and session.mathlib_revision:
                found = f"{session.version}+mathlib@{session.mathlib_revision}"
            # a Mathlib whose revision is not known keys nothing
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
        """Prove one part: its record, with how it was proved or why it was not.

        The record holds the part's ``name`` and ``label``, ``proved``, the
        ``source`` of the declaration that proved it (the last one tried when
        none did), ``how``, ``seconds`` and ``cached``, and otherwise
        ``reason`` and, when Lean ran out of time rather than answering,
        ``timed_out``.

        ``ask`` answers one declaration's source as :meth:`_ask` does, or
        gives ``None`` when it cannot; the part then has no record, and
        ``None`` comes back.

        ``questions``, when given, gets the declaration of every attempt the
        check reached, in order: the part's own, and those its fallback adds
        once it is asked for. A stop record of the part is kept under them
        (:meth:`_checked`), and so the fallback is asked for no more often
        than the check asks for it (#155).
        """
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
                # what the solver finds only when asked: a case split, say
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
        """Prove the refuted part false at the solver's counterexample.

        By ``decide``, which evaluates the instantiated statement in the
        kernel, and then by ``omega``. The fact keeps its status: the plugin's
        solver refutes it, and ``lean_counterexample`` says in plain words what
        Lean made of the counterexample, ``lean_refuted_by`` by what it proved
        the claim false, and ``lean_refutation`` holds the theorem. One Lean
        cannot prove false there is no counterexample to the printed
        statement, a disagreement between the solver and Lean that the
        ledger names (``lean_disagrees``, with what Lean said in
        ``lean_counterexample_detail``).

        With ``version``, the answers are read from the cache alone, as they
        were kept under that key, the Lean version or, for a part about
        reals, the Mathlib project's (:func:`_mathlib_key`), and ``None``
        comes back when one Lean has to be asked for is not there (#118);
        without it, the session the part is checked in is asked, the cache
        first. A check that ran out of time on it keeps where it stopped, as
        a part does (:meth:`_checked`), and a check after it with no more
        time, the obligation's ``budget`` and the session's timeout, reads
        that back (#134), with Mathlib as without it (#155).
        """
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
            # a part about reals is the Mathlib session's, as _check_parts has it
            if getattr(part, "mathlib", False):
                session = self.session
            else:
                session = self._part_sessions()[0]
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
                # the key names the project's Mathlib too; the version is its toolchain's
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
            # left as the check that ran out of time left it
            fields = stop.get("fields")
            return fact.with_status(fact.status, **fields) if isinstance(fields, dict) else None
        if not heard:
            # Lean gave no verdict, which is no disagreement (Codex)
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
    """Pin the tactic script for one claim, bypassing the ladder.

    Set ``side_condition`` to a zero-based index to pin that condition's
    script. Every other condition and the main theorem use their own proofs.

    The escape hatch for a statement the ladder cannot find a proof of. It takes
    a :class:`~lanky.theory.Theorem`, a :class:`~lanky.ledger.Fact` or a fact id,
    and applies to every Lean oracle in the registry, so a file can pin a script
    next to the theorem it belongs to::

        use_tactic(
            scan_monotone,
            "intro a ha0 ha b hb0 hb hab\n"
            "obtain ⟨b, rfl⟩ := Int.eq_ofNat_of_zero_le hb0\n"
            "induction b with ...",
        )

    The script proves the statement as it is printed, which is the integer
    reading (see :mod:`lanky.lean`): a natural is an ``Int`` followed by its
    ``0 ≤ b``, which is why the script above trades ``b`` for a ``Nat`` before
    inducing. Its hypotheses have the names of the theorem's parameters. The
    ledger still records which script closed the goal, so a pinned proof is
    as visible as a found one.

    The script is the proof that follows ``:= by``, and lanky writes every
    command around it, the axiom audit that ends it among them
    (:mod:`lanky.audit`). So a script with anything a proof never needs, a
    ``#`` command such as ``#exit``, ``native_decide``, ``set_option``, a
    ``namespace`` or a declaration, is never sent to Lean. Importing the file
    still works, as ``python file.py`` must: ``lanky check`` reads the claim
    as the other oracles leave it, names the script under the table with
    what to write instead, and fails, as a broken written proof does::

        REFUSED scan_monotone at gauss.py:39: the script use_tactic gives it is not
        sent to Lean, since it has #exit, a Lean command.
          Fix: take #exit out; lanky writes every command around the script, and
          lanky check --show-lean prints them.
    """
    if side_condition is not None and (type(side_condition) is not int or side_condition < 0):
        raise ValueError("side_condition must be a zero-based index")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        if side_condition is not None:
            oracle.side_tactics.setdefault(fact_id, {})[side_condition] = script
            continue
        # screened where it is used: lanky check says why in the ledger, and
        # forgets a refused script after the check (refused_scripts)
        oracle.tactics[fact_id] = script


def refused_account(script: str) -> dict[str, str] | None:
    """Why the screen keeps a script ``use_tactic`` gave from Lean, and the fix; ``None`` if not.

    ``{"reason": "the script use_tactic gives it is not sent to Lean, since it
    has #exit, a Lean command", "fix": "take #exit out; ..."}``, as the
    provenance keeps it (``tactic_refused``) and ``lanky check`` prints it
    (:func:`lanky.cli.report_refused`).
    """
    refused = refusal(script)
    if refused is None:
        return None
    why, fix = refused
    reason = f"the script use_tactic gives it is not sent to Lean, since {why}"
    return {"reason": reason, "fix": fix}


def refused_scripts() -> dict[str, dict[str, str]]:
    """Each script ``use_tactic`` gave the registered Lean oracles that the screen refuses.

    By fact id, as :func:`refused_account` says it. :func:`lanky.check.check_path`
    reads them once the file is imported, records each in its claim's row
    whether or not Lean is here to be asked, and then forgets them
    (:func:`forget_scripts`), so that a script taken out of the file, or
    corrected, is not still refused when the file is checked again in the
    same process.
    """
    import lanky.oracles  # noqa: F401 - importing registers the built-in oracles
    from lanky.plugins import registry

    found: dict[str, dict[str, str]] = {}
    for oracle in registry.oracles:
        if not isinstance(oracle, LeanOracle):
            continue
        for fact_id, script in oracle.tactics.items():
            said = refused_account(script)
            if said is not None:
                found.setdefault(fact_id, said)
        for fact_id, pins in oracle.side_tactics.items():
            for script in pins.values():
                said = refused_account(script)
                if said is not None:
                    found.setdefault(fact_id, said)
    return found


def forget_scripts(fact_ids: Any) -> None:
    """Take the scripts pinned for ``fact_ids`` off every registered Lean oracle."""
    from lanky.plugins import registry

    for oracle in registry.oracles:
        if isinstance(oracle, LeanOracle):
            for fact_id in fact_ids:
                oracle.tactics.pop(fact_id, None)
                oracle.side_tactics.pop(fact_id, None)


def use_certificate(claim: Any, finder: Finder) -> None:
    """Have the family induction ask ``finder`` for one claim's certificates.

    The certificate hook (see :mod:`lanky.induction`). A claim about every
    order is proved by :func:`family_induction_scripts`, whose cases are each
    closed by a linear combination of the hypotheses, and lanky's search
    (:func:`lanky.induction.find_certificate`) finds the combination where it
    can. A plugin that knows it, the multipliers a PDE's coefficients give,
    say, hands it over here: ``finder`` takes a :class:`~lanky.induction.Case`
    and returns the :class:`~lanky.induction.Use` of each lemma, or ``None``.
    Lean checks whatever it returns, so a wrong certificate costs an attempt
    and never a wrong proof.

    ``claim`` is named as for :func:`use_tactic`, and the finder applies to
    every Lean oracle in the registry.
    """
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.certificates[fact_id] = finder


def decline(claim: Any, reason: str) -> None:
    """Have the Lean oracle leave one claim to the oracles after it, saying why.

    For a claim that is some other oracle's to settle, such as the row of a
    demonstration that shows what a computer algebra system decides, where a
    proof would take Lean minutes and be beside the point (#71). The fact is
    returned with ``reason`` as its ``declined`` entry, as for one the printer
    declines, and the oracles after Lean are asked as they always are.

    ``claim`` is named as for :func:`use_tactic`, and the decline applies to
    every Lean oracle in the registry.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise TypeError("decline() needs the reason, which the ledger records")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.declines[fact_id] = reason


def _claim_id(claim: Any) -> str:
    """The fact id a theorem, a fact or an id names."""
    fact_id = getattr(claim, "id", None)
    if fact_id is None and hasattr(claim, "fact"):
        fact_id = claim.fact().id
    return str(claim) if fact_id is None else fact_id


def _lean_oracles() -> list[LeanOracle]:
    """Every Lean oracle in the registry; ``LookupError`` when there is none."""
    import lanky.oracles  # noqa: F401 - importing registers the built-in oracles
    from lanky.plugins import registry

    oracles = [oracle for oracle in registry.oracles if isinstance(oracle, LeanOracle)]
    if not oracles:
        raise LookupError("no Lean oracle is registered")
    return oracles
