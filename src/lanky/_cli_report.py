"""Terminal ledger-reporting and formatting helpers for ``lanky check``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from lanky.deadline import TIMED_OUT
from lanky.definitions import rounded_pi
from lanky.ledger import Fact, Ledger, Status, sides
from lanky.outline import proof_lines, step_lines
from lanky.plugins import DiagnosticOracle, oracle_availability, registry

__all__ = [
    "decline_lines",
    "export_lean_certificate",
    "left_open",
    "open_step_lines",
    "refutation_lines",
    "report_citations",
    "report_declines",
    "report_duplicates",
    "report_hypotheses",
    "report_known",
    "report_lean",
    "report_missing",
    "report_open_steps",
    "report_proofs",
    "report_proved",
    "report_raised",
    "report_refused",
    "report_steps",
    "report_timed_out",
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
        elif fact.status not in (Status.PROVED, Status.CERTIFIED) or left_open(fact):
            unproved.append(fact)
    return unproved


def left_open(fact: Fact) -> list[str]:
    """The lines at which a claim's written proof leaves a step open, ``by(...)``."""
    proof = fact.provenance.get("proof") if isinstance(fact.provenance, dict) else None
    return [str(hole) for hole in proof.get("holes") or ()] if isinstance(proof, dict) else []


def report_open_steps(ledger: Ledger) -> bool:
    """For each step left open, what it needs, what is known there and a line to paste.

    Not for a claim that is false: no line finishes its proof.
    """
    steps = [
        (fact, step)
        for fact in ledger
        if left_open(fact) and fact.status is not Status.REFUTED
        for step in fact.provenance["proof"].get("open_steps") or ()
    ]
    for fact, step in steps:
        print()
        print("\n".join(open_step_lines(fact, step)))
    for fact in ledger:
        raised = left_open(fact) and fact.provenance["proof"].get("open_steps_raised")
        if raised:
            print()
            print(f"LEFT OPEN in {fact.owner}: lanky cannot say what the step needs: {raised}")
    return bool(steps)


def open_step_lines(fact: Fact, step: Mapping[str, Any]) -> list[str]:
    """The block ``lanky check`` prints for one step left open."""
    lines = [f"LEFT OPEN at {step['where']}, in {fact.owner}:", "", f"    {step['source']}", ""]
    when = step.get("when") or ()
    if when:
        cases = " and ".join(str(said) for said, _ in when)
        places = ", ".join(dict.fromkeys(str(where) for _, where in when))
        lines.append(f"  It is to show, when {cases} ({places}):")
    else:
        lines.append("  It is to show:")
    lines += [f"    {step['goal']}", ""]
    known = step.get("known") or ()
    if known:
        width = max(len(str(name)) for name, _ in known)
        lines.append("  Known here:")
        lines += [f"    {str(name):<{width}}  {said}" for name, said in known]
        lines.append("")
    if step.get("enough"):
        lines.append("  Paste this in its place. By sympy's algebra it is enough; check it again:")
    else:
        lines.append("  A line to start from. Keep the facts it needs, and add what is missing:")
    lines.append(f"    {step['paste']}")
    return lines


def _count(number: int, noun: str) -> str:
    """``one claim``, ``2 claims``."""
    return f"one {noun}" if number == 1 else f"{number} {noun}s"


def report_duplicates(ledger: Ledger) -> bool:
    """Name each definition that made several claims with one id; whether there was one."""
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
    """Name each axiom under the table, with the citation it is taken on."""
    cited = [fact for fact in ledger if fact.is_cited and fact.provenance.get("cite")]
    if not cited:
        return
    print()
    for fact in cited:
        first, *rest = str(fact.provenance["cite"]).splitlines() or [""]
        print(f"CITED {fact.owner} at {fact.where}: {first}")
        for line in rest:
            print(f"  {line}")


def report_declines(ledger: Ledger) -> None:
    """Say why an oracle declined each fact left ``assumed``, when it said."""
    resting = {entry for fact in ledger for entry in fact.rests_on}
    declined = [
        fact
        for fact in ledger
        if fact.status is Status.ASSUMED
        and not fact.is_cited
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


def report_timed_out(ledger: Ledger) -> None:
    """Name what a clock stopped: another machine may answer, so it is no verdict."""
    late = [
        (fact, entries)
        for fact in ledger
        if fact.status is not Status.REFUTED
        and (
            entries := [
                *(fact.provenance.get("timed_out") or ()),
                *(fact.provenance.get("vacuity_timed_out") or ()),
            ]
        )
    ]
    if late:
        print()
    for fact, entries in late:
        print(f"{TIMED_OUT.upper()} {fact.owner} at {fact.where}: {fact.statement}")
        for entry in entries:
            print(f"  {entry}")


def report_hypotheses(ledger: Ledger) -> bool:
    """Print what is known about hypotheses no draw satisfied; whether any are vacuous."""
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
    """Name, under the fact that rests on it, each id no fact in the ledger has."""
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
    """Say in a line what ``proved lean`` means for the facts a solver decided."""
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
    """Say, a line for each, what this machine lacks for Lean to prove the rows it did not."""
    lacking: dict[str, tuple[Any, list[Fact]]] = {}
    for oracle in registry.sorted_oracles():
        if not isinstance(oracle, DiagnosticOracle):
            continue
        for fact in ledger:
            if fact.is_condition:
                continue  # a condition is assumed, and never proved by anyone
            if fact.kind == "claim" and fact.status is Status.DECIDED and not fact.is_heuristic:
                continue  # it holds, and Lean would add nothing to that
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
            remedy = oracle.remedy(piece)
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
    """The rows of a ``WITHOUT`` line in words, and whether they are more than one."""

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
    """Name each fact Lean was asked to prove from a plugin's statement and did not."""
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
        if not verbose or not _recorded(declined) or fact.is_reading or fact.is_cited:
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
    """Name each script ``use_tactic`` gave that the screen kept from Lean; whether any was."""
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
    """Report each written proof that fails, or was not checked; whether one fails."""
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
    """Name the facts of :mod:`lanky.known` that fit a claim Lean did not prove alone."""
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
    """Name each fact an oracle raised over, with the oracle and the exception (#137)."""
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
    """``--show-lean``: the Lean of every row that has some, last."""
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
    """``--proofs``: the proof lanky found for each proved theorem, as a Python body where it
    can.
    """
    _report_found(ledger, text, "PROOF", proof_lines)


def report_steps(ledger: Ledger, text: str = "") -> None:
    """``--steps``: the outline of the proof lanky found for each proved theorem."""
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
    """Whether a provenance entry says something: present, and not empty."""
    if value is None:
        return False
    try:
        return len(value) > 0
    except TypeError:
        return True


def refutation_lines(fact: Fact) -> list[str]:
    """The lines ``lanky check`` prints under a fact's ``REFUTED`` line."""
    provenance = fact.provenance
    lines: list[str] = []
    for key in ("counterexample", "witness"):
        value = provenance.get(key)
        if _recorded(value):
            lines.extend(f"{key}: {value}".splitlines())
    reason = provenance.get("reason")
    if _recorded(reason):
        lines.extend(str(reason).splitlines())
    said = sides(fact.term, provenance.get("counterexample")), rounded_pi(fact.term)
    lines.extend(line for line in said if line)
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
    """Lean source as lines indented under a header, blank lines kept blank."""
    return [
        f"    {line}" if line.strip() else ""
        for line in _wrapped(str(text).rstrip()).splitlines()
    ]


def _wrapped(source: str, width: int = 100) -> str:
    """``source`` with each long ``theorem`` line broken before each parameter."""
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
    """``--show-lean``'s rows with every theorem declared under a name of its own (#120)."""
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
    """``line`` with each name ``renames`` renames, and each name under it, renamed."""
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
    """What ``--show-lean`` prints under one row; empty for a row with no Lean form."""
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
    """How many of a row's parts the proof cache answered, in a line; none when it answered none."""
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
    """The lines ``lanky check`` prints under a fact's ``DECLINED`` line; empty for none."""
    declined = fact.provenance.get("declined")
    if not _recorded(declined):
        return []
    reasons = declined if isinstance(declined, list | tuple) else [declined]
    return [line for reason in reasons for line in str(reason).splitlines() if line.strip()]


def export_lean_certificate(
    certificate: Any,
    obligation: Any,
    output_path: Any = None,
    *,
    check_in_lean: bool = False,
    theorem_name: str | None = None,
) -> str:
    """Delegate ``lanky export-lean`` to ``lanky.backends.lean.replay.export_lean_certificate``."""
    from lanky.backends.lean.replay import export_lean_certificate as _export_lean_certificate

    return _export_lean_certificate(
        certificate,
        obligation,
        output_path,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
    )
