"""Terminal ledger-reporting and formatting helpers for ``lanky check``.

This private module holds the formatting and reporting routines that render
post-table diagnostics under a checked :class:`~lanky.ledger.Ledger` (Lean
proof summaries, missing-dependency notices, decline/refutation/raised blocks,
written-proof diagnostics, ``--show-lean``, ``--proofs``, ``--steps``, and
``--strict`` filtering). :mod:`lanky.cli` re-exports the public and legacy
names so existing callers and plugins continue to import from ``lanky.cli``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from lanky.ledger import Fact, Ledger, Status
from lanky.outline import proof_lines, step_lines
from lanky.plugins import oracle_availability, registry

__all__ = [
    "decline_lines",
    "refutation_lines",
    "report_citations",
    "report_declines",
    "report_duplicates",
    "report_hypotheses",
    "report_known",
    "report_lean",
    "report_missing",
    "report_proofs",
    "report_proved",
    "report_raised",
    "report_refused",
    "report_steps",
    "report_unproved",
    "report_unresolved",
    "report_written",
]


def _strict_unproved(ledger: Ledger) -> list[Fact]:
    """Facts that fail ``lanky check --strict`` (assumed or unproved)."""
    unproved: list[Fact] = []
    for fact in ledger:
        if fact.status is Status.REFUTED:
            continue
        if fact.is_reading or fact.is_condition:
            if fact.status is Status.ASSUMED:
                unproved.append(fact)
        elif fact.status not in (Status.PROVED, Status.CERTIFIED):
            unproved.append(fact)
    return unproved


def _count(number: int, noun: str) -> str:
    """``one claim``, ``2 claims``."""
    return f"one {noun}" if number == 1 else f"{number} {noun}s"


def report_duplicates(ledger: Ledger) -> bool:
    """Name each definition that made several claims with one id; whether there was one.

    The claims a definition makes all have its id, and a ledger holds one
    fact per id, so :func:`lanky.check.check_path` checks the first claim
    and records the others on it, unchecked (#52). Each such definition
    gets a ``DUPLICATE`` block: the id, the claim in the table, and the
    claims that were not checked, by their statements, and then what to
    do about it. A definition that owns several facts, as a plugin's
    kernel owns one per obligation, gets one block, with the id and the
    claims of each fact under it. It fails the check, since a claim nobody
    checked could be false, and a refuted one used to be dropped this way
    without a word.
    """
    duplicated = ledger.duplicated()
    by_owner: dict[str, list[Fact]] = {}
    for fact in duplicated:
        by_owner.setdefault(fact.owner, []).append(fact)
    for owner, facts in by_owner.items():
        first = facts[0]
        print()
        if len(facts) == 1:
            claims = len(first.provenance["duplicate_claims"]) + 1
            print(
                f"DUPLICATE {owner} at {first.where}: {claims} claims have the id "
                f"{first.id}"
            )
            indent = "  "
        else:
            print(
                f"DUPLICATE {owner} at {first.where}: several claims have each of "
                f"the {len(facts)} ids below"
            )
            indent = "    "
        for fact in facts:
            if len(facts) > 1:
                print(f"  {fact.id}")
            print(f"{indent}checked, in the table: {fact.statement}")
            for statement in fact.provenance["duplicate_claims"]:
                print(f"{indent}not checked: {statement}")
        print(
            "  each claim needs an id of its own: a definition of its own, or a "
            "__qualname__ of its own before it is decorated"
        )
    return bool(duplicated)


def report_citations(ledger: Ledger) -> None:
    """Name each axiom under the table, with the citation it is taken on.

    A cited claim is ``assumed`` on its author's word that a reference
    says what it says, so the citation is what a reader of its row needs,
    and it used to be in the JSON alone. The lines come right under the
    table, one per cited claim in the table's order, because they explain
    rows of it: the ``assumed (cited)`` ones, and every ``under`` that
    names one. A refuted cited claim keeps its line, since the reference is where to look
    for what was copied down wrong. A citation of several lines is
    indented under its first.
    """
    cited = [fact for fact in ledger if fact.is_axiom and fact.provenance.get("cite")]
    if not cited:
        return
    print()
    for fact in cited:
        first, *rest = str(fact.provenance["cite"]).splitlines() or [""]
        print(f"CITED {fact.owner} at {fact.where}: {first}")
        for line in rest:
            print(f"  {line}")


def report_declines(ledger: Ledger) -> None:
    """Say why an oracle declined each fact left ``assumed``, when it said.

    A ``DECLINED`` line names the fact, and the reason the oracle recorded
    as ``declined`` is indented under it (see :func:`decline_lines`).
    Only a fact that ends ``assumed`` gets one: a fact a weaker oracle
    went on to establish or refute has its status to explain it, and an
    axiom is ``assumed`` on its citation, which its ``CITED`` line gives.
    The lines come right after those, in the table's order, since they
    explain ``assumed`` rows too. Nothing here fails the check: an
    assumed fact is a claim nobody established, not a broken one.

    A claim's reading of its annotations (:mod:`lanky.faithful`) that
    could not be checked gets a line only where something rests on it,
    a pass or a proof of the claim. Otherwise the claim is an axiom, or
    is ``assumed`` itself, and its ``CITED`` or ``DECLINED`` line says
    why it is worth nothing; a reading of a boundary no draw can be made
    of said it once more for every axiom about one.
    """
    resting = {entry for fact in ledger for entry in fact.rests_on}
    declined = [
        fact
        for fact in ledger
        if fact.status is Status.ASSUMED
        and not fact.is_axiom
        and (not fact.is_reading or fact.id in resting)
        and decline_lines(fact)
        # a script use_tactic gave that was not sent has a REFUSED line, with the fix
        and not isinstance(fact.provenance.get("tactic_refused"), dict)
    ]
    if not declined:
        return
    print()
    for fact in declined:
        print(f"DECLINED {fact.owner} at {fact.where}: {fact.statement}")
        for line in decline_lines(fact):
            print(f"  {line}")


def report_hypotheses(ledger: Ledger) -> bool:
    """Print what is known about hypotheses no draw satisfied; whether any are vacuous.

    A fact an oracle showed vacuous gets a ``VACUOUS`` block, and fails the
    check. One whose hypotheses no draw satisfied and no oracle could show
    inconsistent gets a ``WARNING`` line with the tester's reason under it,
    and does not: the sampler may simply not reach where they hold. So
    does one whose goal is a universal whose guard held at no valid draw,
    when no oracle could show the guard empty: the guard may hold only
    where the sampler does not look. And so does a ``tested`` fact with a
    ``reason``, which says that the pass rests on thin evidence (#55, see
    :func:`lanky.testing.thin_pass_reason`): the status stands, and the
    reason, which is the explanation in words wherever it is recorded,
    says how far it goes.
    """
    for fact in ledger:
        if fact.is_vacuous:
            continue
        unsatisfied = fact.provenance.get("unsatisfied")
        if unsatisfied:
            print()
            print(f"WARNING {fact.owner} at {fact.where}: {unsatisfied}")
            print("  no oracle could show them inconsistent, so the claim may be vacuous")
            _print_detail(fact)
        unreached = fact.provenance.get("goal_unreached")
        if unreached:
            print()
            print(f"WARNING {fact.owner} at {fact.where}: {unreached}")
            print("  no oracle could show it empty, so the goal may be vacuous")
        thin = fact.provenance.get("reason") if fact.status is Status.TESTED else None
        if _recorded(thin):
            first, *rest = str(thin).splitlines() or [""]
            print()
            print(f"WARNING {fact.owner} at {fact.where}: {first}")
            for line in rest:
                print(f"  {line}")
    vacuous = ledger.vacuous()
    for fact in vacuous:
        print()
        print(f"VACUOUS {fact.owner} at {fact.where}: {fact.statement}")
        print(f"  {fact.provenance['vacuous']}, so the goal is never at stake")
        for key in ("unsatisfied", "untestable", "goal_unreached"):
            sampled = fact.provenance.get(key)
            if sampled:
                print(f"  {sampled}")
                break
        _print_detail(fact)
    return bool(vacuous)


def report_unresolved(ledger: Ledger) -> None:
    """Name, under the fact that rests on it, each id no fact in the ledger has.

    Such an id counts as an assumption in what the fact is worth (see
    :meth:`lanky.ledger.Ledger.support`), and the table lists it after
    ``under``, where it reads like any other assumption. It is either
    written wrong, a ``uses=`` string that names nothing, or the id of a
    fact of another file, since each file checked has a ledger of its own;
    lanky cannot tell which, so it says which id it is and leaves the exit
    code alone, because naming a fact of another file is not a mistake.
    The id printed is the one that file's ledger holds the fact under,
    because an id is read off the path of the file that defines it and not
    off the name that file was imported under (see
    :func:`lanky.check.module_name`).
    """
    for fact in ledger:
        missing = [entry for entry in dict.fromkeys(fact.rests_on) if entry not in ledger]
        if not missing:
            continue
        print()
        print(
            f"UNRESOLVED {fact.owner} at {fact.where}: rests on "
            f"{', '.join(missing)}, which this ledger does not hold"
        )
        print(
            "  counted as an assumption; a fact of another file is in that "
            "file's ledger, not this one"
        )


def _print_detail(fact: Any) -> None:
    """The reason a draw could not be completed, when the tester recorded one."""
    detail = fact.provenance.get("unsatisfied_detail")
    if detail:
        print(f"  {detail}")


def report_proved(ledger: Ledger) -> None:
    """Say in a line what ``proved lean`` means for the facts a solver decided.

    A plugin's fact Lean proved part by part (:mod:`lanky.obligations`) was
    decided by the plugin's solver too, and the row says only ``lean``. The
    line says, per solver, how many of the facts it decided Lean proved;
    how many it did not prove, which the ``NOT PROVED`` lines name; how
    many the plugin has no statement of for Lean yet, which ``--verbose``
    names; and what a proof means here: Lean proved the plugin's own
    statement of the claim, not the solver's result, and the solver's hints
    were checked and not trusted. Nothing is printed for a ledger with no
    such fact::

        LEAN proved 2 of the 5 facts isl decided; 3 are not stated for Lean yet
        (--verbose says why). Lean's statements are loopty's, from its own
        description, not isl's results, and isl's hints were checked, not
        trusted. --show-lean prints the Lean.

    A claim about real numbers that Lean was not asked, core Lean having no
    reals, is counted apart, with where Lean checks it::

        LEAN proved all 11 facts isl decided; 2 more are about real numbers,
        which Lean checks where Mathlib is (LANKY_LEAN_MATHLIB). ...

    The ``WITHOUT MATHLIB`` line under it names them, with the command that
    sets Mathlib up (:func:`report_missing`); with no fact a solver decided,
    it is the only line about them.
    """
    settled = (Status.PROVED, Status.CERTIFIED, Status.REFUTED)
    by_decider: dict[str, list[Fact]] = {}
    direct: list[Fact] = []
    for fact in ledger:
        if fact.provenance.get("lean_parts"):
            decider = fact.provenance.get("lean_decider")
            if decider:
                by_decider.setdefault(str(decider), []).append(fact)
            elif callable(getattr(fact.term, "lean_obligation", None)):
                direct.append(fact)
    reals = sum(
        1
        for fact in ledger
        if fact.provenance.get("lean_needs_mathlib") and fact.status not in settled
    )
    if direct:
        proved = sum(fact.status is Status.PROVED for fact in direct)
        print()
        print(
            f"LEAN checked {_count(len(direct), 'directly stated plugin obligation')}. "
            f"Proofs succeeded for {proved} of {len(direct)}. "
            "--show-lean prints the checked statements."
        )
    if not by_decider:
        # the claims about real numbers are named under WITHOUT MATHLIB
        return
    unstated: dict[str, int] = {}
    for fact in ledger:
        if (
            fact.decided_by in by_decider
            and not fact.provenance.get("lean_parts")
            and not fact.provenance.get("lean_needs_mathlib")
            and fact.status not in settled
            and _recorded(fact.provenance.get("lean_declined"))
        ):
            unstated[fact.decided_by] = unstated.get(fact.decided_by, 0) + 1
    print()
    for position, (decider, facts) in enumerate(by_decider.items()):
        proved = sum(fact.status in (Status.PROVED, Status.CERTIFIED) for fact in facts)
        missed = len(facts) - proved
        more = unstated.get(decider, 0)
        total = len(facts) + more
        if proved == total:
            head = (
                f"LEAN proved all {total} facts {decider} decided"
                if total > 1
                else f"LEAN proved the one fact {decider} decided"
            )
        else:
            head = f"LEAN proved {proved} of the {total} facts {decider} decided"
        clauses = []
        if missed:
            clauses.append(f"{missed} {'is' if missed == 1 else 'are'} NOT PROVED below")
        if more:
            clauses.append(
                f"{more} {'is' if more == 1 else 'are'} not stated for Lean yet "
                "(--verbose says why)"
            )
        if reals and position == 0:
            clauses.append(
                f"{reals} more {'is' if reals == 1 else 'are'} about real numbers, "
                "which Lean checks where Mathlib is (LANKY_LEAN_MATHLIB)"
            )
        authors = sorted(
            {
                str(fact.provenance["lean_stated_by"])
                for fact in facts
                if fact.provenance.get("lean_stated_by")
            }
        )
        named = " and ".join(authors) or "the plugin"
        whose = f"{named}'" if named.endswith("s") else f"{named}'s"
        print(
            "; ".join([head, *clauses])
            + f". Lean's statements are {whose}, from its own description, not "
            f"{decider}'s results, and {decider}'s hints were checked, not trusted. "
            "--show-lean prints the Lean."
        )


#: Why the rows that need each piece an oracle may say this machine lacks are
#: not proved, for its line (see :func:`report_missing`); a piece not named
#: here gets the line without a reason.
_WHY_MISSING: dict[str, tuple[str, str]] = {
    "mathlib": ("only Lean with Mathlib can state it", "only Lean with Mathlib can state them"),
    "cas": (
        "it is an induction whose steps sympy finds and Lean checks",
        "each is an induction whose steps sympy finds and Lean checks",
    ),
}

#: What each piece is called in the heading of its line.
_PIECE_NAMES = {"lean": "LEAN", "mathlib": "MATHLIB", "cas": "SYMPY"}


def report_missing(ledger: Ledger) -> None:
    """Say, a line for each, what this machine lacks for Lean to prove the rows it did not.

    Without Lean a theorem reads ``assumed`` or ``tested`` and a fact isl
    decided reads ``decided``, which says how far each is established here
    and not that Lean, installed, would prove it. An oracle that can tell
    what it lacks for a fact (:meth:`lanky.oracles.lean.LeanOracle.missing`)
    is asked about each row, and each piece some row lacks gets one line,
    in the order the oracle names them: the rows, by the names of the
    claims and a count of the rest, why they are not proved, and the
    command that installs the piece (its ``remedy``)::

        WITHOUT LEAN: compressed_taylor, on_every_triangle and 40 more rows
        are not proved. To have Lean prove what it can: pip install
        "lanky[lean]", and Lean v4.29.1 from elan (elan default
        leanprover/lean4:v4.29.1).

    Where the piece is installed and does not work, a Lean whose REPL could
    not be built, say, there is no command to give, and the line says why
    instead, as ``--verbose`` does: ``WITHOUT LEAN (<the reason>): ...``.
    The line depends on what is installed and not on why it is not, so a
    machine without Lean and a CI job with ``LANKY_LEAN_DISABLE`` print the
    same one.

    ``lanky check`` prints it under the ``LEAN`` line (:func:`report_proved`),
    and so can a plugin's verb that prints a ledger. Nothing is printed when
    nothing is lacking.
    """
    lacking: dict[str, tuple[Any, list[Fact]]] = {}
    for oracle in registry.sorted_oracles():
        if not callable(getattr(oracle, "missing", None)):
            continue
        for fact in ledger:
            if fact.is_condition:
                continue  # a condition is assumed, and never proved by anyone
            try:
                pieces = oracle.missing(fact)
            except Exception:  # noqa: BLE001 - a line under the table must not stop the check
                continue
            for piece in pieces:
                lacking.setdefault(piece, (oracle, []))[1].append(fact)
    if not lacking:
        return
    print()
    for piece, (oracle, facts) in lacking.items():
        rows, many = _rows_named(facts)
        heading = f"WITHOUT {_PIECE_NAMES.get(piece, piece.upper())}"
        try:
            remedy = oracle.remedy(piece) if callable(getattr(oracle, "remedy", None)) else ""
        except Exception:  # noqa: BLE001 - as above
            remedy = ""
        if not remedy:
            # installed and not working: the reason is what there is to say
            _, reason = oracle_availability(oracle)
            if reason:
                heading += f" ({reason})"
        line = f"{heading}: {rows} {'are' if many else 'is'} not proved"
        why = _WHY_MISSING.get(piece)
        if why is not None:
            line += f", since {why[many]}"
        line += "."
        if remedy:
            what = "what it can" if piece == "lean" else ("them" if many else "it")
            line += f" To have Lean prove {what}: {remedy}."
        print(line)


def _rows_named(facts: list[Fact]) -> tuple[str, bool]:
    """The rows of a ``WITHOUT`` line in words, and whether they are more than one.

    A claim of lanky's, a theorem, is named by its owner, up to three of
    them, and the other rows are counted: ``compressed_taylor,
    on_every_triangle and 41 more rows``. A plugin's facts, a kernel's
    many, are counted and not named.
    """

    def claim(fact: Fact) -> bool:
        return bool(fact.owner) and not callable(getattr(fact.term, "lean_obligation", None))

    named = list(dict.fromkeys(fact.owner for fact in facts if claim(fact)))[:3]
    rest = sum(1 for fact in facts if not (claim(fact) and fact.owner in named))
    if not named:
        return (f"{rest} rows" if rest > 1 else "one row"), rest > 1
    if rest:
        named.append(f"{rest} more row{'s' if rest > 1 else ''}")
    words = named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
    return words, len(named) > 1


#: What the oracle that gave a fact its status did, for a ``NOT PROVED`` line.
_SETTLED_BY = {Status.DECIDED: "decided", Status.TESTED: "tested"}


def report_unproved(ledger: Ledger, *, verbose: bool = False) -> None:
    """Name each fact Lean was asked to prove from a plugin's statement and did not.

    ``lanky check`` prints it under the table, and so can a plugin's verb that
    prints a ledger (``loopty run`` does).

    A plugin with a decision procedure states its claims for Lean too
    (:mod:`lanky.obligations`), and Lean proves them part by part: a
    fact Lean proved reads ``proved lean``, and one it did not keeps the
    decision procedure's ``decided``. That is either a part ``omega``
    could not close, which is a disagreement between the two worth a
    look, or one Lean did not finish in its time; a ``NOT PROVED`` line
    names the fact, the parts and why, and says who decided it. A claim
    the plugin could not state for Lean, a kind of fact it has no
    statement for, is named too under ``--verbose``.

    So is a claim of lanky's own whose statement Lean's printer declines,
    which Lean is not asked about (#132): its row reads ``tested`` or
    ``assumed``, and the line says who tested it and what the printer could
    not state (``lean_declined``, see
    :meth:`lanky.oracles.lean.LeanOracle.not_taken`)::

        NOT PROVED flattening at sum_factorization.py:143: <the statement>
          property-test tested it; Lean was not asked: <the printer's reason>

    A fact left ``assumed`` whose ``DECLINED`` line gives Lean's reason
    already is not named again.
    """
    lines: list[tuple[Fact, str]] = []
    for fact in ledger:
        if fact.status in (Status.PROVED, Status.CERTIFIED, Status.REFUTED):
            continue
        reason = fact.provenance.get("lean_reason")
        if fact.provenance.get("lean_parts") and _recorded(reason):
            who = f"{fact.decided_by} decided it; " if fact.decided_by else ""
            lines.append((fact, f"{who}{reason} (--show-lean shows what Lean said)"))
            continue
        declined = fact.provenance.get("lean_declined")
        if not verbose or not _recorded(declined) or fact.is_reading or fact.is_axiom:
            continue
        if fact.status is Status.ASSUMED and str(declined) in "\n".join(decline_lines(fact)):
            continue
        how = _SETTLED_BY.get(fact.status)
        who = f"{fact.decided_by} {how} it; " if fact.decided_by and how else ""
        lines.append((fact, f"{who}Lean was not asked: {declined}"))
    if not lines:
        return
    print()
    for fact, reason in lines:
        print(f"NOT PROVED {fact.owner} at {fact.where}: {fact.statement}")
        for line in str(reason).splitlines():
            print(f"  {line}")


def report_refused(ledger: Ledger) -> bool:
    """Name each script ``use_tactic`` gave that the screen kept from Lean; whether any was.

    A script is the proof that follows ``:= by``, and one with anything a
    proof never needs (a ``#`` command, ``set_option``, a declaration) is not
    sent (:func:`lanky.audit.refusal`). Importing the file still works, and
    the claim reads as the other oracles leave it; here the script is named,
    with what was found and what to write instead::

        REFUSED scan_monotone at gauss.py:39: the script use_tactic gives it is
        not sent to Lean, since it has #exit, a Lean command.
          Fix: take #exit out; lanky writes every command around the script, and
          lanky check --show-lean prints them.

    It fails the check, as a written proof that does not hold does: the
    script is the proof the file gives, and it was not checked. The check
    records it in the claim's row (``tactic_refused``) on a machine without
    Lean too, where no oracle was asked (:func:`lanky.check.check_path`).
    """
    refused = [
        (fact, fact.provenance["tactic_refused"])
        for fact in ledger
        if isinstance(fact.provenance.get("tactic_refused"), dict)
    ]
    if not refused:
        return False
    print()
    for fact, said in refused:
        print(f"REFUSED {fact.owner} at {fact.where}: {said.get('reason')}.")
        if _recorded(said.get("fix")):
            print(f"  Fix: {said['fix']}.")
    return True


def report_written(ledger: Ledger) -> bool:
    """Report each written proof that fails, or was not checked; whether one fails.

    A theorem's body that is a proof is checked by Lean (:mod:`lanky.proofs`).
    One that fails gets a block at the line of the body that fails, in
    lanky's notation, with the fix where one can be named::

        UNPROVED every_box at every_box.py:30: a step of its proof does not follow.

          every_box.py:52    yield by(recurrence, every_box.conclusion[i, a - 2, b + 3], pde)

          When a + b != 0 and a >= 2 (every_box.py:48, 50), the step needs
          R[i, a, b] == D[i, a, b]
          ...
          Fix: every_box.conclusion[i, a - 2, b + 2] makes the step follow (checked).

    A claim lanky proved alone keeps its row, proved by lanky's own proof,
    and the block says so instead: ``WARNING every_box at every_box.py:30:
    your proof fails at every_box.py:52; lanky proved the claim without it``.
    Either fails the check, since a broken proof is a failing test. A proof
    not checked, on a machine without Lean, or without Mathlib for a claim
    only Mathlib states, gets a ``NOT CHECKED`` line, which does not, and so
    does a proof Lean accepted with steps left open, ``by(...)``, whose
    ``LEFT OPEN`` line names them.
    """
    broken = False
    for fact in ledger:
        proof = fact.provenance.get("proof") if isinstance(fact.provenance, dict) else None
        if not isinstance(proof, dict):
            continue
        if proof.get("closed") is None and _recorded(proof.get("reason")):
            print()
            if _recorded(proof.get("said")):
                print(f"NOT CHECKED {fact.owner} at {fact.where}: {proof['said']}.")
            else:
                print(
                    f"NOT CHECKED {fact.owner} at {fact.where}: its proof, {proof.get('where')}, "
                    f"was not checked: {proof['reason']}"
                )
            continue
        if proof.get("closed") == "holes":
            holes = ", ".join(str(hole) for hole in proof.get("holes") or ())
            print()
            print(
                f"LEFT OPEN {fact.owner} at {fact.where}: its proof, {proof.get('where')}, "
                f"holds but for the steps left open at {holes} (by(...)); until they are "
                "written, the claim reads as the other oracles leave it"
            )
            continue
        if proof.get("closed") is not False:
            continue
        broken = True
        failures = [item for item in proof.get("failures") or () if isinstance(item, dict)]
        first = failures[0] if failures else {}
        print()
        if fact.status in (Status.PROVED, Status.CERTIFIED):
            at = first.get("where") or proof.get("where")
            print(
                f"WARNING {fact.owner} at {fact.where}: your proof fails at {at}; "
                "lanky proved the claim without it"
            )
        else:
            headline = first.get("headline") or "its proof does not hold"
            more = f" (and {len(failures) - 1} more)" if len(failures) > 1 else ""
            print(f"UNPROVED {fact.owner} at {fact.where}: {headline}{more}.")
        for failure in failures:
            print()
            if failure.get("where") and failure.get("source"):
                print(f"  {failure['where']}    {failure['source']}")
                print()
            for line in failure.get("lines") or ():
                print(f"  {line}")
            if failure.get("fix"):
                fix = failure["fix"]
                print(f"  Fix: {fix}{'' if fix.endswith(':') else '.'}")
    return broken


def report_known(ledger: Ledger) -> None:
    """Name the facts of :mod:`lanky.known` that fit a claim Lean did not prove alone.

    A theorem whose row reads ``tested`` because Lean's search found no proof
    is often one known fact away from a proof: ``log(abs(alpha)) ==
    log(real(alpha * conj(alpha))) / 2`` needs the modulus squared. So
    ``lanky check`` names the facts whose shape occurs in the claim
    (:func:`lanky.suggest.suggestions`), each with the term it fits and its
    values there, and the import that brings them into a proof::

        NOT PROVED log_of_the_modulus at log_of_the_modulus.py:41: <the statement>
          Lean found no proof alone. What lanky knows of its shape:
            modulus_squared rewrites real(z*conj(z)); here real(alpha*conj(alpha)), at z = alpha
          A proof cites them by name: from lanky.known import modulus_squared

    Only a claim Lean was asked about and did not prove gets the line, and
    only when some fact fits: a claim no Lean could state reads ``tested``
    for another reason, which the ``WITHOUT`` lines give. A fact of
    :mod:`lanky.known` is not suggested for itself. The line does not fail the
    check, and a suggestion that cannot be made is left out without a word:
    it is help, and nothing rests on it.
    """
    found: list[tuple[Fact, list[Any]]] = []
    settled = (Status.PROVED, Status.CERTIFIED, Status.REFUTED)
    for fact in ledger:
        if fact.kind != "claim" or fact.status in settled or fact.term is None:
            continue
        if not fact.provenance.get("lean_tried") or fact.provenance.get("lean_parts"):
            continue
        own = fact.owner if fact.id.startswith("claim:lanky.known.") else None
        try:
            from lanky.suggest import suggestions

            fitting = suggestions(fact.term, exclude=(own,) if own else ())
        except Exception:  # noqa: BLE001 - a suggestion is help, and its failure no one's
            continue
        if fitting:
            found.append((fact, fitting))
    if not found:
        return
    print()
    for fact, fitting in found:
        print(f"NOT PROVED {fact.owner} at {fact.where}: {fact.statement}")
        print("  Lean found no proof alone. What lanky knows of its shape:")
        for suggestion in fitting:
            print(f"    {suggestion.text}")
        names = ", ".join(dict.fromkeys(suggestion.name for suggestion in fitting))
        print(f"  A proof cites them by name: from lanky.known import {names}")


def report_raised(ledger: Ledger) -> None:
    """Name each fact an oracle raised over, with the oracle and the exception (#137).

    An oracle that raises is passed over, and the fact records it as
    ``raised`` (see :func:`lanky.check.establish`). The row then reads what
    the other oracles found, ``tested`` where Lean would have proved it,
    and nothing else said that Lean was asked: a bug in one of Lean's
    strategies read as a claim Lean had not been offered. A ``RAISED`` line
    names the fact, each exception is indented under it, and the last line
    says what it means and where to look::

        RAISED scatter_total at scatter.py:40: <the statement>
          lean raised AttributeError: 'Var' object has no attribute 'free_variables'
          the oracle failed, not the claim: the row says what the other oracles
          found, and lanky check --verbose prints where it raised

    ``lanky check`` prints it under the ``DECLINED`` lines, and so can a
    plugin's verb that prints a ledger. It does not fail the check: the
    claim is as established as its row says.
    """
    raised = [fact for fact in ledger if _recorded(fact.provenance.get("raised"))]
    if not raised:
        return
    print()
    for fact in raised:
        print(f"RAISED {fact.owner} at {fact.where}: {fact.statement}")
        entries = fact.provenance["raised"]
        for entry in entries if isinstance(entries, list | tuple) else [entries]:
            for line in str(entry).splitlines():
                print(f"  {line}")
        print(
            "  the oracle failed, not the claim: the row says what the other oracles "
            "found, and lanky check --verbose prints where it raised"
        )


def report_lean(ledger: Ledger, text: str = "") -> None:
    """``--show-lean``: the Lean of every row that has some, last.

    ``lanky check`` prints it, and so can a plugin's verb that prints a
    ledger (``loopty run --show-lean`` does).

    For a row Lean proved, the file that replays the proof
    (``lean_source``); for a claim a plugin stated in parts and Lean did
    not prove, each part as it was last tried, with whether it was
    proved; for a refutation whose counterexample Lean checked, the
    theorem that the claim is false there; and for a claim of lanky's
    own Lean did not prove, its statement, without a proof. A row with
    no Lean form is left out. ``text`` keeps the rows whose owner, id or
    statement contains it. The status words of Lean appear here and
    nowhere else, which is where a reader who wants them looks.

    A theorem is named after its claim's owner, and a part's after the part
    as well, so the facts of one owner whose parts have one name declared
    theorems of one name: loopty's stencil printed ``theorem
    Lanky.jacobi_in_bounds`` once for each of its three accesses, which a
    reader could not tell apart by name and Lean would not take in one file
    (#120). Each theorem is shown under a name of its own in the ledger
    (:func:`_named_apart`): the first keeps its name, and a later one is
    shown with ``_2``, ``_3`` and on after it, counted over every row of the
    ledger whatever ``text`` keeps, so that a theorem has one name in every
    view of one ledger. Only the display changes, as for a long theorem
    shown one parameter to a line (:func:`_wrapped`): the provenance keeps
    the source Lean was given, and the proof cache the answers to it.
    """
    rows = [(fact, _lean_lines(fact)) for fact in ledger]
    shown = [(fact, body) for fact, body in rows if body]
    named = _named_apart([body for _fact, body in shown])
    blocks: list[list[str]] = []
    for (fact, _body), body in zip(shown, named, strict=True):
        fields = (fact.owner, fact.id, fact.statement)
        if text and not any(text in str(field) for field in fields):
            continue
        blocks.append([f"LEAN {fact.owner} at {fact.where}: {fact.statement}", *body])
    if not blocks:
        print()
        among = f" among those matching {text!r}" if text else ""
        print(f"LEAN no row has a Lean form{among}")
        return
    for block in blocks:
        print()
        print("\n".join(block))


def report_proofs(ledger: Ledger, text: str = "") -> None:
    """``--proofs``: the proof lanky found for each proved theorem, as a Python body where it can.

    The body is in the surface a written proof uses, in the theorem's own
    names, and pastes under the theorem's docstring: for an induction over
    families, ``for a, b in name.conclusion.domain:`` with a case per base and the facts each
    case rests on, at the points the search found, written as the user
    writes them; for an exchange of sums, the chain through the left side
    with its sums put in order. For a proof by any other rung of the
    ladder, the rung is named. ``text`` keeps the theorems whose name, id
    or statement contains it. See :mod:`lanky.outline`.
    """
    _report_found(ledger, text, "PROOF", proof_lines)


def report_steps(ledger: Ledger, text: str = "") -> None:
    """``--steps``: the outline of the proof lanky found for each proved theorem.

    In lanky's notation, with the points the search found: for an induction,
    each case as a chain of equations from the claim's left side to its
    right, each link with the fact it follows from and the point, and the
    multiplier where it is not ``1`` or ``-1``. lanky builds the outline
    itself; nothing is read back from Lean. ``text`` keeps the theorems as
    for :func:`report_proofs`.
    """
    _report_found(ledger, text, "STEPS", step_lines)


def _report_found(ledger: Ledger, text: str, word: str, lines_of: Any) -> None:
    """Print ``lines_of`` each proved theorem whose name, id or statement contains ``text``."""
    blocks = []
    for fact in ledger:
        if fact.kind != "claim":
            continue
        proof = fact.provenance.get("proof")
        written = word == "STEPS" and isinstance(proof, dict) and proof.get("outline")
        if fact.status not in (Status.PROVED, Status.CERTIFIED) and not written:
            continue
        fields = (fact.owner, fact.id, fact.statement)
        if text and not any(text in str(field) for field in fields):
            continue
        blocks.append(lines_of(fact))
    if not blocks:
        print()
        among = f" among those matching {text!r}" if text else ""
        print(f"{word} no claim was proved{among}")
        return
    for block in blocks:
        print()
        print("\n".join(block))


def _recorded(value: Any) -> bool:
    """Whether a provenance entry says something: present, and not empty.

    Asked with ``is None`` and ``len`` rather than truthiness, because an entry
    can be a lanky term, whose truth value is not a question Python may ask.
    """
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return True


def refutation_lines(fact: Fact) -> list[str]:
    """The lines ``lanky check`` prints under a fact's ``REFUTED`` line.

    Three provenance keys are standard, whichever oracle or plugin refuted the
    fact, and each is printed when it says something. ``counterexample`` is
    the assignment of the statement's variables that makes it false, as the
    property tester records it. ``witness`` is the object that refutes it
    when that is not an assignment: loopty's isl oracle records the cell that
    escapes an array, or the pair of statement instances a schedule runs out
    of order. ``reason`` is the explanation in words, and comes last, because
    a reason usually talks about the counterexample or the witness above it; a
    refutation with neither (loopty's fact about a body it cannot trace) is
    explained by the reason alone. When none of the three is there, a line
    says so, so that a bare ``REFUTED`` is never read as having been explained
    somewhere.

    The keys are read the same way for every plugin, and lanky knows one
    more of its own: ``lean_counterexample``, which says whether Lean proved
    the claim false at a solver's counterexample (see
    :meth:`lanky.oracles.lean.LeanOracle.establish`), and comes last. A
    plugin's own keys, such as loopty's ``witness_text``, stay in the JSON
    with the rest of the provenance. A value that prints as several lines
    comes back as several, so that each is indented under the ``REFUTED``
    line and not only the first.

    An empty counterexample or witness is not printed. A closed statement such
    as ``-> 1 == 2`` carries an empty counterexample on purpose, because no
    assignment is what makes it false, and it used to be printed as
    ``counterexample: {}`` above the reason, a line that says nothing; the
    reason is what explains it. The JSON ledger keeps the empty
    counterexample, as it keeps every field.
    """
    provenance = fact.provenance
    lines: list[str] = []
    for key in ("counterexample", "witness"):
        value = provenance.get(key)
        if _recorded(value):
            lines.extend(f"{key}: {value}".splitlines())
    reason = provenance.get("reason")
    if _recorded(reason):
        lines.extend(str(reason).splitlines())
    if not lines:
        lines.append("no witness recorded")
    suggestion = provenance.get("suggestion")
    if isinstance(suggestion, str):
        suggestion = [suggestion]
    if isinstance(suggestion, list | tuple):
        lines.extend(str(line) for line in suggestion if str(line).strip())
    checked = provenance.get("lean_counterexample")
    if _recorded(checked):
        lines.extend(str(checked).splitlines())
    return lines


def _indented(text: str) -> list[str]:
    """Lean source as lines indented under a header, blank lines kept blank.

    A theorem whose parameters run past a line is shown one parameter to a
    line (:func:`_wrapped`), which is the same declaration to Lean.
    """
    return [
        f"    {line}" if line.strip() else ""
        for line in _wrapped(str(text).rstrip()).splitlines()
    ]


def _wrapped(source: str, width: int = 100) -> str:
    """``source`` with each long ``theorem`` line broken before each parameter.

    A parameter is a bracketed group at the top level of the line, ``(h3 : i
    > 0)``; the statement after the last one, from `` : ``, goes on a line of
    its own. Only the display changes: the provenance keeps the source Lean
    was given, and either replays.
    """
    out: list[str] = []
    for line in source.splitlines():
        name_end = line.find(" ", len("theorem "))
        if (
            not line.startswith("theorem ")
            or len(line) <= width
            or line.startswith(" : ", name_end)
        ):
            # short enough, or a statement with no parameter to break before
            out.append(line)
            continue
        pieces: list[str] = []
        depth = 0
        start = 0
        index = 0
        while index < len(line):
            character = line[index]
            if depth == 0 and line.startswith(" : ", index) and pieces:
                break
            if character in "([{":
                if depth == 0 and line[start:index].strip():
                    pieces.append(line[start:index].rstrip())
                    start = index
                depth += 1
            elif character in ")]}":
                depth -= 1
                if depth == 0:
                    pieces.append(line[start : index + 1].strip())
                    start = index + 1
            index += 1
        rest = line[start:].strip()
        head, *params = pieces
        out.append(head)
        out.extend(f"    {param}" for param in params)
        if rest:
            out.append(f"    {rest}")
    return "\n".join(out)


#: A line of shown Lean that declares a theorem: the indent and keyword, and the name.
_DECLARATION = re.compile(r"^(\s*theorem\s+)(\S+)")


def _named_apart(bodies: list[list[str]]) -> list[list[str]]:
    """``--show-lean``'s rows with every theorem declared under a name of its own (#120).

    ``bodies`` are the rows' lines (:func:`_lean_lines`), in the ledger's
    order. A theorem whose name a row before it declared is renamed to the
    name with the first of ``_2``, ``_3``, and on, that no row declares and
    no rename took: ``Lanky.jacobi_in_bounds`` becomes
    ``Lanky.jacobi_in_bounds_2``, and a quoted name ``Lanky.«fun»`` becomes
    ``Lanky.«fun_2»``. A row names its own theorems besides declaring them,
    in the axiom audit that ends each command (``#print axioms
    _root_.Lanky.name``) and in the ``as_cited`` theorem proved from the
    claim's, ``Lanky.name.as_cited``, so a rename is made everywhere in the
    row: the name itself, and the names under it, ``Lanky.name_2.as_cited``.
    """
    declared = {
        match.group(2)
        for body in bodies
        for line in body
        if (match := _DECLARATION.match(line)) is not None
    }
    taken: set[str] = set()
    out: list[list[str]] = []
    for body in bodies:
        renames: dict[str, str] = {}
        for line in body:
            match = _DECLARATION.match(line)
            if match is None:
                continue
            name = match.group(2)
            if any(name.startswith(f"{old}.") for old in renames):
                # a theorem under a renamed one, which moves with it
                continue
            if name in taken:
                index = 2
                while (renamed := _numbered(name, index)) in declared | taken:
                    index += 1
                renames[name] = renamed
                name = renamed
            taken.add(name)
        out.append([_renamed(line, renames) for line in body] if renames else list(body))
    return out


#: A character a Lean name goes on with, after or before one it contains.
_NAME_CHARACTER = r"[\w'!?«»]"


def _renamed(line: str, renames: dict[str, str]) -> str:
    """``line`` with each name ``renames`` renames, and each name under it, renamed.

    ``Lanky.x`` is renamed where it is the whole name or the start of one,
    ``Lanky.x.as_cited``, named from the root or not, ``_root_.Lanky.x``,
    and not where it is part of another, ``Lanky.x_branch_cut_0`` or
    ``Decoy.Lanky.x``.
    """
    for old, new in renames.items():
        pattern = (
            rf"(?<![\w.'!?«»])(?P<root>_root_\.)?{re.escape(old)}(?!{_NAME_CHARACTER})"
        )
        line = re.sub(
            pattern, lambda match, new=new: f"{match.group('root') or ''}{new}", line
        )
    return line


def _numbered(name: str, index: int) -> str:
    """``name`` with ``_index`` after its last component, inside the quotes of a quoted one."""
    if name.endswith("»"):
        return f"{name[:-1]}_{index}»"
    return f"{name}_{index}"


def _proof_lean_messages(proof: Mapping[str, Any]) -> list[str]:
    """Format Lean diagnostic messages recorded on a failed written proof."""
    raw = proof.get("messages")
    if not isinstance(raw, list | tuple) or not raw:
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, Mapping):
            severity = item.get("severity")
            if severity is not None and severity != "error":
                continue
            data = str(item.get("data") or "").strip()
            if not data:
                continue
            line = item.get("line")
            col = item.get("column")
            loc = ""
            if line is not None:
                loc = f" (line {line}:{col})" if col is not None else f" (line {line})"
            msg_lines = data.splitlines()
            out.append(f"  Lean error{loc}: {msg_lines[0]}")
            for extra in msg_lines[1:]:
                out.append(f"    {extra}")
        else:
            data = str(item).strip()
            if not data:
                continue
            msg_lines = data.splitlines()
            out.append(f"  Lean error: {msg_lines[0]}")
            for extra in msg_lines[1:]:
                out.append(f"    {extra}")
    return out


def _lean_lines(fact: Fact) -> list[str]:
    """What ``--show-lean`` prints under one row; empty for a row with no Lean form.

    See :func:`report_lean`. A claim with a written proof
    (:mod:`lanky.proofs`) shows that proof's command too, after what proved
    the row, when it is not the same, with whether Lean accepted it and any
    Lean error messages recorded when Lean rejected it.
    """
    lines = _row_lean_lines(fact)
    proof = fact.provenance.get("proof") if isinstance(fact.provenance, dict) else None
    if not isinstance(proof, dict):
        return lines
    has_source = _recorded(proof.get("lean_source"))
    messages = [] if proof.get("closed") else _proof_lean_messages(proof)
    if not has_source and not messages:
        return lines
    if has_source and proof["lean_source"] == fact.provenance.get("lean_source") and lines:
        return lines
    state = "accepted by Lean" if proof.get("closed") else "not accepted by Lean"
    out = [*lines, f"  its written proof, {proof.get('where')}, {state}", *messages]
    if has_source:
        out.extend(_indented(proof["lean_source"]))
    return out


def _cached_line(parts: Any) -> list[str]:
    """How many of a row's parts the proof cache answered, in a line; none when it answered none.

    ``2 of its 3 parts were read from the proof cache, Lean's answers kept by
    their text``: each such answer is one Lean gave the same declaration
    before (:class:`lanky.oracles.lean.ProofCache`).
    """
    if not isinstance(parts, list) or not parts:
        return []
    cached = sum(1 for record in parts if isinstance(record, dict) and record.get("cached"))
    if not cached:
        return []
    kept = "read from the proof cache, Lean's answers kept by their statement"
    if len(parts) == 1:
        return [f"  its one part was {kept}"]
    return [f"  {cached} of its {len(parts)} parts were {kept}"]


def _row_lean_lines(fact: Fact) -> list[str]:
    """What ``--show-lean`` prints for a row's own Lean (see :func:`_lean_lines`)."""
    provenance = fact.provenance
    source = provenance.get("lean_source")
    if fact.status in (Status.PROVED, Status.CERTIFIED) and _recorded(source):
        tactic = provenance.get("tactic")
        parts = provenance.get("lean_parts")
        how = f" ({tactic})" if parts and _recorded(tactic) else ""
        return [f"  proved by Lean{how}", *_cached_line(parts), *_indented(source)]
    parts = provenance.get("lean_parts")
    if _recorded(parts):
        lines: list[str] = []
        for record in parts:
            state = "proved" if record.get("proved") else f"not proved: {record.get('reason', '')}"
            label = f" ({record['label']})" if record.get("label") else ""
            lines.append(f"  part {record.get('name')}{label}: {state}")
            if record.get("source"):
                lines.extend(_indented(record["source"]))
        return lines
    refutation = provenance.get("lean_refutation")
    if _recorded(refutation):
        how = provenance.get("lean_refuted_by")
        head = str(provenance.get("lean_counterexample", ""))
        lines = [f"  {head} (by {how})" if _recorded(how) else f"  {head}"]
        said = provenance.get("lean_counterexample_detail")
        if _recorded(said):
            lines.append(f"  Lean said: {said}")
        return [*lines, *_indented(refutation)]
    term = fact.term
    if term is None or callable(getattr(term, "lean_obligation", None)):
        return []
    from lanky.lean import claim_statement

    statement = None
    for mathlib in (False, True):
        # core Lean first, and Mathlib's dialect for a claim only it can state,
        # a real or complex one the Mathlib oracle tried (Codex)
        try:
            statement = claim_statement(fact, mathlib)
        except Exception:  # noqa: BLE001 - a statement the printer declines has no Lean form
            continue
        break
    if statement is None:
        return []
    why = provenance.get("lean_reason") or provenance.get("lean_declined")
    if not _recorded(why):
        # Lean raised over the claim itself (#137), and not over a question
        # asked about it, which is why it was not proved
        entries = provenance.get("raised") or ()
        entries = entries if isinstance(entries, list | tuple) else [entries]
        why = next(
            (
                str(entry)
                for entry in entries
                if str(entry).startswith("lean raised ") and ", while it " not in str(entry)
            ),
            None,
        )
    said = f": {why}" if _recorded(why) else ""
    return [f"  not proved by Lean{said}", *_indented(statement.source("sorry"))]


def decline_lines(fact: Fact) -> list[str]:
    """The lines ``lanky check`` prints under a fact's ``DECLINED`` line; empty for none.

    ``declined`` is the standard provenance key for a decline, read the same
    way whichever oracle or plugin recorded it, as ``reason`` is for a
    refutation (see :func:`refutation_lines`). An oracle that looks at a
    fact it was willing to try (its ``can_establish`` said yes) and finds it
    outside what it decides returns it with its status unchanged and the
    reason as ``declined``, best prefixed by its own name: the pytential
    demonstration's rule engine records ``layer-rules: the identity
    coefficient -1/2*eta mentions eta, so the verdict depends on its value``.
    An oracle that is not willing to try a kind of claim says no in
    ``can_establish`` and records nothing. A reason of several lines comes
    back as several, and a list or tuple of reasons, one per oracle, as one
    line each; an empty one is not printed.
    """
    declined = fact.provenance.get("declined")
    if not _recorded(declined):
        return []
    reasons = declined if isinstance(declined, list | tuple) else [declined]
    return [line for reason in reasons for line in str(reason).splitlines() if line.strip()]
