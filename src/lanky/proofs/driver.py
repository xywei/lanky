"""Written-proof driver: ordering, native checks, Lean compilation, vacuity, and reporting."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from lanky import costs
from lanky._term_ops import unrefined
from lanky.citations import Citation
from lanky.deadline import ON_WRITTEN_PROOF, TIMED_OUT, ran_late
from lanky.ledger import Fact, Ledger, Status
from lanky.proofs.compile import Command, compile_proof
from lanky.proofs.report import CLOSED_WITH_HOLES, Failure, failure_of, fix_for, read, verdict
from lanky.proofs.trace import Proof, ProofError, _tree, trace_proof, written_lines
from lanky.terms import Term, Var

__all__ = [
    "Proof",
    "ProofError",
    "check_written_proofs",
    "compile_proof",
    "prove",
    "trace_proof",
    "written_lines",
]


def check_written_proofs(ledger: Ledger, objects: Any, verbose: bool = False) -> None:
    """Check the written proof of every claim among ``objects`` present in ``ledger``."""
    from lanky.citations import proved_texts
    from lanky.theory import CitedClaim, Claim

    pending: dict[str, Any] = {}
    for obj in objects:
        if (
            isinstance(obj, Claim)
            and not isinstance(obj, CitedClaim)
            and obj.fact_id in ledger
            and written_lines(obj.fn) is not None
        ):
            pending.setdefault(obj.fact_id, obj)
    if not pending:
        return
    oracle = _lean_oracle()
    texts = getattr(oracle, "proved_texts", None)
    if texts is not None:
        texts.stale({fact.id: fact.term for fact in ledger if fact.term is not None})
    with proved_texts(texts if texts is not None else {}):
        done: set[str] = set()
        for identifier in list(pending):
            _check_in_order(identifier, pending, done, (), ledger, verbose)
    _restate_from_proved(ledger, oracle, verbose)


def _check_in_order(
    identifier: str,
    pending: dict[str, Any],
    done: set[str],
    path: tuple[str, ...],
    ledger: Ledger,
    verbose: bool,
) -> None:
    if identifier in done:
        return
    theorem = pending[identifier]
    started = time.monotonic()
    proof: Proof | None = None
    try:
        proof = trace_proof(theorem)
    except Exception:  # noqa: BLE001 - prove() reports trace failures at their line
        proof = None
    if proof is not None:
        for cited in proof.cited:
            cited_id = getattr(cited, "fact_id", None)
            if cited_id is None:
                continue
            if cited_id in pending and cited_id not in done:
                if cited_id in path or cited_id == identifier:
                    circle = (*path, identifier)
                    circle = circle[circle.index(cited_id) :]
                    names = " -> ".join(pending[item].__name__ for item in (*circle, cited_id))
                    failure = Failure(
                        "cite",
                        None,
                        "the proofs cite each other in a circle",
                        (f"The proofs cite each other in a circle: {names}.",),
                        "prove one of them without the other",
                    )
                    for item in circle:
                        done.add(item)
                        ledger.add(
                            _failed(
                                ledger[item],
                                _where(pending[item]),
                                None,
                                [failure],
                                pending[item].path,
                            )
                        )
                    return
                _check_in_order(cited_id, pending, done, (*path, identifier), ledger, verbose)
                if identifier in done:
                    return
            elif cited_id not in ledger:
                _establish_foreign(cited, ledger, verbose)
    done.add(identifier)
    fact = ledger[identifier]
    try:
        with costs.spending(fact=identifier):
            checked = prove(theorem, fact, traced=proof)
    except Exception as exc:  # noqa: BLE001 - internal error does not judge the proof
        if verbose:
            import traceback

            traceback.print_exc()
        checked = _not_checked(
            fact,
            _where(theorem),
            f"lanky raised {type(exc).__name__} while it checked the proof: {exc} "
            "(--verbose prints where)",
        )
    ledger.add(checked)
    if verbose:
        said = checked.provenance.get("proof") or {}
        state = {
            True: "Lean accepted it",
            False: "it fails",
            "holes": "Lean accepted it, with steps left open",
        }.get(said.get("closed"), f"not checked: {said.get('reason')}")
        summary = said.get("summary") or ""
        print(
            f"  its proof, {said.get('where')}: {summary}"
            f"{'; ' if summary else ''}{state} ({time.monotonic() - started:.1f} s)"
        )


def _establish_foreign(theorem: Any, ledger: Ledger, verbose: bool) -> None:
    from lanky.check import establish
    from lanky.plugins import registry

    module = getattr(theorem, "module", None) or ""
    for theory in registry.theories:
        for fact in theory.facts(theorem):
            if fact.id in ledger:
                continue
            if verbose:
                print(f"{module} {fact.owner}: {fact.statement} (cited from {module})")
            established = establish(fact, verbose=verbose)
            marked = established.with_status(established.status, module=module)
            ledger.add(replace(marked, where=module or marked.where))


def _restated_notes(fact: Fact, field: str) -> set[Any]:
    return {
        note.get(field)
        for record in fact.provenance.get("lean_parts") or ()
        if isinstance(record, dict)
        for note in record.get("cited", ())
        if note.get("restated") == "by the printer"
    }


def _restate_from_proved(ledger: Ledger, oracle: Any, verbose: bool) -> None:
    if oracle is None or getattr(oracle, "proved_texts", None) is None:
        return
    from lanky.check import _rest_on_the_reading

    for fact in list(ledger):
        if not fact.provenance.get("lean_restated_by_printer") or not callable(
            getattr(fact.term, "lean_obligation", None)
        ):
            continue
        cited = _restated_notes(fact, "fact")
        if not any(ident in oracle.proved_texts for ident in cited if ident):
            continue
        if verbose:
            print(f"  {fact.owner}: {fact.statement} (asked again, from the texts proved since)")
        try:
            with costs.spending(oracle.name, fact=fact.id):
                again = oracle.establish(fact)
        except Exception:  # noqa: BLE001 - previous answer stands
            continue
        if again is None or again.status is Status.ASSUMED:
            continue
        if again.status in (Status.PROVED, Status.CERTIFIED) or fact.status is Status.ASSUMED:
            again = again.with_status(again.status, trust_class=oracle.trust_class())
            still = _restated_notes(again, "theorem")
            provenance = dict(again.provenance)
            if still:
                provenance["lean_restated_by_printer"] = sorted(str(name) for name in still)
            else:
                provenance.pop("lean_restated_by_printer", None)
            ledger.add(_rest_on_the_reading(replace(again, provenance=provenance)))


def _lean_oracle() -> Any:
    """Return the registered written-proof Lean oracle, or ``None``."""
    from lanky.plugins import WrittenProofOracle, registry

    for oracle in registry.oracles:
        if getattr(oracle, "name", None) == "lean" and isinstance(oracle, WrittenProofOracle):
            return oracle
    return next((o for o in registry.oracles if isinstance(o, WrittenProofOracle)), None)


def prove(theorem: Any, fact: Fact, traced: Proof | None = None) -> Fact:
    """Check ``theorem``'s written proof and attach the ``proof`` provenance entry to ``fact``."""
    if written_lines(theorem.fn) is None:
        return fact
    if traced is None:
        try:
            traced = trace_proof(theorem)
        except ProofError:
            traced = None  # _prove says why, at its line
    return _with_open_steps(_prove(theorem, fact, traced), traced)


def _with_open_steps(fact: Fact, proof: Proof | None) -> Fact:
    """``fact``, with the steps its proof leaves open, whether or not Lean was here to ask."""
    account = fact.provenance.get("proof")
    if proof is None or not proof.holes or not isinstance(account, dict):
        return fact
    from lanky.proofs.holes import open_steps

    base = os.path.basename(proof.path)
    left = {"holes": [f"{base}:{line}" for line in proof.holes], "open_steps": []}
    try:
        left["open_steps"] = open_steps(proof)
    except Exception as exc:  # noqa: BLE001 - the step stays open, and is named
        left["open_steps_raised"] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
    return fact.with_status(fact.status, proof={**account, **left})


def _prove(theorem: Any, fact: Fact, traced: Proof | None) -> Fact:
    where = _where(theorem)
    if fact.status is Status.REFUTED or fact.provenance.get("unfaithful"):
        why = (
            "the claim is refuted"
            if fact.status is Status.REFUTED
            else "its term is not what the annotations compute"
        )
        return _not_checked(fact, where, why)
    try:
        proof = traced if traced is not None else trace_proof(theorem)
    except ProofError as exc:
        return _failed(fact, where, None, [failure_of(exc)], theorem.path)
    from lanky.proofs.native import native_run

    refuted, ran = native_run(theorem)
    if refuted is not None:
        return _failed(fact, where, None, [refuted], theorem.path)
    oracle = _lean_oracle()
    if oracle is None:
        return _without_lean(fact, where, proof, "Lean", "no Lean oracle is registered", ran)
    available, reason = oracle.availability()
    if not available:
        return _without_lean(
            fact, where, proof, "Lean", f"Lean is not available here ({reason})", ran
        )
    mathlib = oracle.session.mathlib is not None
    from lanky.lean import UnsupportedTerm, claim_statement

    try:
        as_cited = claim_statement(fact, mathlib).as_cited
    except UnsupportedTerm:
        as_cited = None
    try:
        command = compile_proof(proof, mathlib, as_cited)
    except UnsupportedTerm as exc:
        if not mathlib:
            return _without_lean(
                fact, where, proof, "Mathlib",
                "only Lean with Mathlib can state it (LANKY_LEAN_MATHLIB)", ran,
            )
        return _not_checked(fact, where, f"Lean cannot state it: {exc}")
    except ProofError as exc:
        if exc.kind == "unsupported" and not mathlib:
            return _without_lean(
                fact, where, proof, "Mathlib",
                "only Lean with Mathlib can state it (LANKY_LEAN_MATHLIB)", ran,
            )
        return _failed(fact, where, None, [failure_of(exc)], theorem.path)
    texts = getattr(oracle, "proved_texts", None)
    mismatch = texts.mismatch(command.restated) if texts is not None else ""
    if mismatch:
        failure = Failure(
            "cite",
            None,
            "a theorem its proof cites is restated other than as Lean proved it",
            (f"{mismatch[0].upper()}{mismatch[1:]}.",),
            "check the file again, so that the cited theorem's text is proved anew",
        )
        return _failed(fact, where, command, [failure], theorem.path)
    with costs.spending(oracle.name):
        record, said, _cached = oracle.written(command.source, fact)
    if record is None:
        if said.startswith("TimeoutError") or "budget" in said:
            failure = Failure(
                "time",
                None,
                f"Lean {TIMED_OUT} on the proof",
                (),
                "split a step in two, or cite the facts it needs; "
                "LANKY_LEAN_BUDGET gives it more seconds",
            )
            fact = fact.with_status(
                fact.status, **ran_late(fact.provenance, oracle.name, ON_WRITTEN_PROOF)
            )
            return _failed(fact, where, command, [failure], theorem.path)
        return _not_checked(fact, where, said or "Lean did not answer")
    said_verdict, failures = verdict(proof, command, record)
    if said_verdict in ("closed", CLOSED_WITH_HOLES):
        inconsistent = _inconsistent_citations(fact, proof, mathlib, command)
        if inconsistent is not None:
            return _failed(fact, where, command, [inconsistent], theorem.path)
    if said_verdict == "closed":
        return _closed(fact, where, proof, command, oracle)
    if said_verdict == CLOSED_WITH_HOLES:
        return _holes(fact, where, proof, command)
    failures = [_checked_fix(f, proof, command, oracle, fact) for f in failures]
    return _failed(fact, where, command, failures, theorem.path, record=record)


def _inconsistent_citations(
    fact: Fact, proof: Proof, mathlib: bool, command: Command | None = None
) -> Failure | None:
    from lanky.check import _stronger_than_a_heuristic
    from lanky.citations import proved_text

    theorems = list(proof.cited)
    printed = [
        t
        for t in theorems
        if getattr(t, "term", None) is not None
        and proved_text(getattr(t, "fact_id", None), t.term) is None
    ]
    if not printed:
        return None
    found, line = None, None
    for question, where in _vacuity_questions(fact, proof, theorems, mathlib, command):
        found = _stronger_than_a_heuristic(question)
        if found is not None:
            line = where
            break
    if found is None:
        return None
    oracle, result = found
    names = [t.__name__ for t in printed]
    one = len(names) == 1
    said = names[0] if one else f"{', '.join(names[:-1])} and {names[-1]}"
    if line is None:
        line = next(
            (
                c.line
                for leaf in proof.leaves
                for c in leaf.citations
                if c.name in names and c.line is not None
            ),
            None,
        )
    return Failure(
        "cite",
        line,
        f"the {'theorem' if one else 'theorems'} its proof cites without a proved text "
        f"{'proves' if one else 'prove'} False",
        (
            f"{said}, as lanky states {'it' if one else 'them'} for Lean, "
            f"{'proves' if one else 'prove'} False ({result.status.value} by {oracle}): "
            f"a proof that cites {'it' if one else 'them'} could prove anything.",
        ),
        f"prove {said} first, so that a citation restates what Lean proved, or correct "
        f"{'its statement' if one else 'their statements'}",
    )


def _vacuity_questions(
    fact: Fact, proof: Proof, theorems: list[Any], mathlib: bool, command: Command | None = None
) -> list[tuple[Fact, int | None]]:
    from lanky.citations import satisfiable, vacuity_question
    from lanky.matching import FamilyValue
    from lanky.terms import Forall, conjuncts, free_variables

    taken = _taken_at(proof, command)
    numbers = [
        (fid, vals)
        for leaf in proof.leaves
        for fid, vals in taken.get(id(leaf), ())
        if all(_a_number(v) for v in vals)
    ]
    out: list[tuple[Fact, int | None]] = []
    first = vacuity_question(fact.owner, theorems, fact.where, numbers, mathlib)
    if first is not None:
        out.append((first, None))
    sorts: dict[str, Any] = dict(proof.theorem.variables)
    goal = proof.conclusion
    guards: list[Any] = []
    if isinstance(goal, Forall):
        guards = list(conjuncts(goal.guard))
        for var, domain in goal.binders:
            sorts.setdefault(var.name, domain)
    if proof.claim is not None:
        sorts.update(zip(proof.claim.params, proof.claim.domains, strict=True))
    base = os.path.basename(proof.path)
    seen: set[int] = set()
    for leaf in proof.leaves:
        points = [
            (fid, vals)
            for fid, vals in taken.get(id(leaf), ())
            if not all(_a_number(v) for v in vals)
        ]
        if not points or id(leaf) in seen:
            continue
        seen.add(id(leaf))
        conditions = [*guards, *(cond for cond, _ in leaf.conditions)]
        try:
            needed: set[str] = set()
            for _fid, vals in points:
                for val in vals:
                    if isinstance(val, FamilyValue):
                        own = {v.name for v in val.parameters}
                        needed |= set(free_variables(val.body)) - own
                    elif isinstance(val, Term):
                        needed |= set(free_variables(val))
            for cond in conditions:
                needed |= set(free_variables(cond))
        except Exception:  # noqa: BLE001 - unreadable case is skipped
            continue
        names = _closed_under_sorts(needed, sorts)
        if names is None:
            continue
        variables = [(Var(name), sorts[name]) for name in sorts if name in names]
        case = f"in the case at {base}:{leaf.line}" if leaf.line is not None else "in a case"
        if not satisfiable(variables, conditions) and _ruled_out(fact, variables, conditions, case):
            continue
        question = vacuity_question(
            fact.owner, theorems, fact.where, points, mathlib,
            variables=variables, conditions=conditions, case=case,
        )
        if question is not None:
            out.append((question, leaf.line))
    return out


def _taken_at(proof: Proof, command: Command | None) -> dict[int, list[tuple[str, tuple]]]:
    taken: dict[int, list[tuple[str, tuple]]] = {}
    for leaf in proof.leaves:
        for citation in leaf.citations:
            fid = getattr(citation.source, "fact_id", None)
            if fid is not None and citation.values is not None:
                taken.setdefault(id(leaf), []).append((fid, tuple(citation.values)))
    for step in command.steps if command is not None else ():
        owners = _leaves_of(proof, step)
        for inst in step.instances:
            fid = getattr(inst.citation.source, "fact_id", None)
            if fid is None or inst.citation.values is not None:
                continue
            for leaf in owners:
                taken.setdefault(id(leaf), []).append((fid, tuple(inst.values)))
    return taken


def _leaves_of(proof: Proof, step: Any) -> list[Any]:
    from lanky.proofs.trace import Asserted

    owner = getattr(step, "owner", None)
    if isinstance(owner, Asserted):
        return [
            leaf for leaf in proof.leaves if any(item.line == owner.line for item in leaf.steps)
        ]
    return [step.leaf] if step.leaf is not None else []


def _ruled_out(fact: Fact, variables: list[Any], conditions: list[Any], case: str) -> bool:
    from lanky.check import _stronger_than_a_heuristic
    from lanky.terms import Forall, LogicalAnd

    if not conditions:
        return False
    guard = conditions[0] if len(conditions) == 1 else LogicalAnd(tuple(conditions))
    suffix = re.sub(r"[^0-9A-Za-z]+", "-", case).strip("-")
    question = Fact(
        id=f"{fact.owner}:case@{suffix}",
        kind="hypotheses",
        statement=f"the conditions of {fact.owner}'s proof {case} are inconsistent",
        term=Forall(tuple(variables), False, guard),
        where=fact.where,
        owner=fact.owner,
    )
    try:
        return _stronger_than_a_heuristic(question) is not None
    except Exception:  # noqa: BLE001 - unreadable question shows nothing
        return False


def _a_number(value: Any) -> bool:
    import numbers

    return isinstance(value, numbers.Number) and not isinstance(value, bool)


def _closed_under_sorts(needed: set[str], sorts: dict[str, Any]) -> set[str] | None:
    from lanky.prelude import FinType, FnType
    from lanky.terms import free_variables

    names: set[str] = set()
    stack = list(needed)
    while stack:
        name = stack.pop()
        if name in names:
            continue
        if name not in sorts:
            return None
        names.add(name)
        pending = [sorts[name]]
        while pending:
            sort = unrefined(pending.pop())
            if isinstance(sort, FinType):
                if isinstance(sort.bound, Term):
                    stack.extend(free_variables(sort.bound))
            elif isinstance(sort, FnType):
                pending.extend((sort.domain, sort.codomain))
    return names


def _where(theorem: Any) -> str:
    lines = written_lines(theorem.fn)
    base = os.path.basename(theorem.path)
    if lines is None:
        return base
    first, last = lines
    return f"{base}:{first}-{last}" if last != first else f"{base}:{first}"


def _source(command: Command) -> str:
    return f"import Mathlib\n\n{command.source}" if command.mathlib else command.source


def _closed(fact: Fact, where: str, proof: Proof, command: Command, oracle: Any) -> Fact:
    from lanky.check import _rest_on_the_reading

    del proof
    account = {
        "where": where,
        "summary": command.summary,
        "closed": True,
        "lean_source": _source(command),
        "outline": [list(row) for row in command.outline],
    }
    cited = tuple(command.rests_on)
    rests_on = tuple(dict.fromkeys((*fact.rests_on, *cited)))
    extra: dict[str, Any] = {}
    if command.as_cited is not None and fact.term is not None:
        from lanky.citations import Proved

        if oracle.proved_texts.record(
            Proved(
                fact.id, command.declared, command.as_cited,
                command.mathlib, fact.term, cited, source=command.source,
            )
        ):
            extra["lean_as_cited"] = command.as_cited
    if fact.status in (Status.PROVED, Status.CERTIFIED):
        return replace(fact.with_status(fact.status, proof=account, **extra), rests_on=rests_on)
    session = oracle.session
    if command.mathlib:
        extra["lean_mathlib"] = session.mathlib_revision
    proved = fact.with_status(
        Status.PROVED,
        oracle.name,
        proof=account,
        tactic="its written proof",
        lean_source=_source(command),
        lean_version=session.version,
        trust_class=oracle.trust_class(),
        **extra,
    )
    return _rest_on_the_reading(replace(proved, rests_on=rests_on))


def _holes(fact: Fact, where: str, proof: Proof, command: Command) -> Fact:
    base = os.path.basename(proof.path)
    account = {
        "where": where,
        "summary": command.summary,
        "closed": "holes",
        "holes": [f"{base}:{line}" for line in command.holes],
        "lean_source": _source(command),
        "outline": [list(row) for row in command.outline],
    }
    return fact.with_status(fact.status, proof=account)


def _without_lean(
    fact: Fact, where: str, proof: Proof, missing: str, reason: str, ran: int = 0
) -> Fact:
    draws = _draw_links(proof)
    natively = (
        f"without {missing}, its proof was not checked by Lean; it was run at {ran} drawn "
        f"value{'' if ran == 1 else 's'} instead, and every step held"
    )
    if not draws:
        if ran:
            return _not_checked(fact, where, f"{reason}; {natively}", natively)
        return _not_checked(fact, where, reason, f"without {missing}, its proof was not checked")
    for line, statement, outcome, detail in draws:
        if outcome == "refuted":
            failure = Failure(
                "false",
                line,
                "a step of its proof is false",
                (f"The step says {statement}, which is false {detail}.",),
                None,
            )
            return _failed(fact, where, None, [failure], proof.path)
    undrawn = [detail for _l, _s, outcome, detail in draws if outcome == "undrawn"]
    if undrawn and ran:
        return _not_checked(fact, where, f"{reason}; {natively}", natively)
    if undrawn:
        return _not_checked(
            fact,
            where,
            f"{reason}; its steps could not be drawn: {undrawn[0]}",
            f"without {missing}, its proof was not checked, and its steps cannot be drawn "
            f"({_short(undrawn[0])})",
        )
    lines = sorted({line for line, *_ in draws if line is not None})
    return _not_checked(
        fact,
        where,
        f"{reason}; the proof of {proof.theorem.__name__} was tested step by step at drawn "
        f"points ({', '.join(str(line) for line in lines)}), not checked by Lean",
        f"without {missing}, each step of its proof was tested at drawn points instead"
        + (f" ({_lines(lines)})" if lines else ""),
    )


def _lines(lines: list[int]) -> str:
    shown = [str(line) for line in lines]
    if len(shown) == 1:
        return f"line {shown[0]}"
    return f"lines {', '.join(shown[:-1])} and {shown[-1]}"


def _short(detail: str) -> str:
    return detail.rsplit(": ", 1)[-1].rstrip(".")


def _draw_links(proof: Proof, samples: int = 50) -> list[tuple[int | None, str, str, str]]:
    from lanky.terms import Forall, conjuncts

    theorem = proof.theorem
    variables = list(theorem.variables)
    goal = proof.conclusion
    guards: list[Any] = []
    if proof.claim is not None:
        names = {name for name, _ in variables}
        for name, domain in zip(proof.claim.params, proof.claim.domains, strict=True):
            if name not in names:
                variables.append((name, domain))
        if isinstance(goal, Forall):
            guards = list(conjuncts(goal.guard))
    hypotheses = [part for _name, prop in theorem.hypotheses for part in conjuncts(prop)]
    out: list[tuple[int | None, str, str, str]] = []
    seen: set[tuple[int, int]] = set()
    for leaf in proof.leaves:
        conditions = [cond for cond, _ in leaf.conditions]
        for step in leaf.steps:
            for index, chain in enumerate(step.chains):
                if (step.line, index) not in seen:
                    seen.add((step.line, index))
                    assumed = [*hypotheses, *guards, *conditions]
                    out.extend(_drawn(chain, variables, assumed, samples))
    return out


def _drawn(
    chain: Any, variables: list[Any], assumed: list[Any], samples: int
) -> list[tuple[int | None, str, str, str]]:
    from lanky.terms import Comparison, render
    from lanky.testing import OpenStatement, check

    out: list[tuple[int | None, str, str, str]] = []
    for left, link in chain.steps():
        prop = Comparison(left, link.relation, link.term)
        statement = render(prop)
        try:
            report = check(variables, assumed, prop, samples, 0)
        except OpenStatement as exc:
            out.append((link.line, statement, "undrawn", str(exc)))
            continue
        except Exception as exc:  # noqa: BLE001 - failed draw checks nothing
            out.append((link.line, statement, "undrawn", f"{type(exc).__name__}: {exc}"))
            continue
        if report.counterexample is not None:
            point = ", ".join(f"{k} = {v}" for k, v in report.counterexample.items())
            out.append((link.line, statement, "refuted", f"at {point}"))
        elif report.valid == 0:
            out.append((link.line, statement, "undrawn", report.reason or "no draw"))
        else:
            out.append((link.line, statement, "tested", f"{report.valid} draws"))
    return out


def _failed(
    fact: Fact,
    where: str,
    command: Command | None,
    failures: list[Failure],
    path: str,
    record: Mapping[str, Any] | None = None,
) -> Fact:
    account: dict[str, Any] = {
        "where": where,
        "summary": command.summary if command is not None else "",
        "closed": False,
        "failures": [f.to_dict(path) for f in failures],
    }
    if command is not None:
        account["lean_source"] = _source(command)
    if isinstance(record, Mapping):
        errors = [
            {k: item[k] for k in ("severity", "line", "column", "data") if item.get(k) is not None}
            for item in record.get("messages") or ()
            if isinstance(item, Mapping)
            and item.get("severity") == "error"
            and str(item.get("data") or "").strip()
        ]
        if errors:
            account["messages"] = errors
    return fact.with_status(fact.status, proof=account)


def _not_checked(fact: Fact, where: str, reason: str, said: str | None = None) -> Fact:
    account: dict[str, Any] = {"where": where, "closed": None, "reason": reason}
    if said is not None:
        account["said"] = said
    return fact.with_status(fact.status, proof=account)


def _checked_fix(
    failure: Failure, proof: Proof, command: Command, oracle: Any, fact: Fact
) -> Failure:
    if failure.kind != "step" or failure.fix is None:
        return failure
    step = next((s for s in command.steps if s.where == failure.line), None)
    if step is None:
        return failure
    repair = failure.repair
    if repair is None:
        found = fix_for(step, proof, command.measure)
        if found is None:
            return failure
        repair = ("point", *found)
    if repair[0] == "add":
        fixed = _with_added(proof, step, repair[1])
        if fixed is None:
            return failure
    else:
        _kind, index, citation = repair
        fixed = _with_citation(proof, step.leaf, step.instances[index].citation, citation)
    try:
        again = compile_proof(fixed, command.mathlib)
    except Exception:  # noqa: BLE001 - uncompilable fix stays unchecked
        return failure
    record, _said, _cached = oracle.written(again.source, fact)
    if record is None:
        return failure
    closed, failures = read(fixed, again, record)
    if closed or all(other.line != failure.line for other in failures):
        return replace(failure, fix=f"{failure.fix} (checked)")
    return failure


def _with_added(proof: Proof, step: Any, new: Citation) -> Proof | None:
    from lanky.proofs.trace import Asserted

    owner = getattr(step, "owner", None)
    if isinstance(owner, Asserted):
        return _rebuilt(
            proof,
            lambda leaf: leaf,
            lambda item: _with_facts(item, (*item.facts, new)) if item.line == owner.line else item,
        )
    if step.leaf is None:
        return None
    return _rebuilt(
        proof,
        lambda each: replace(each, facts=(*(each.facts or ()), new)) if each is step.leaf else each,
        lambda item: item,
    )


def _with_citation(proof: Proof, leaf: Any, old: Citation, new: Citation) -> Proof:
    del leaf

    def swapped(citations: Any) -> Any:
        return None if citations is None else tuple(new if c is old else c for c in citations)

    return _rebuilt(
        proof,
        lambda each: replace(each, facts=swapped(each.facts)),
        lambda item: _with_facts(item, swapped(item.facts)),
    )


def _with_facts(item: Any, facts: tuple[Citation, ...]) -> Any:
    from lanky.proofs.trace import TracedChain

    parts = tuple(
        replace(p, links=tuple(replace(lk, facts=facts) for lk in p.links))
        if isinstance(p, TracedChain)
        else p
        for p in item.parts
    )
    return replace(item, facts=facts, parts=parts)


def _rebuilt(proof: Proof, at_leaf: Any, at_step: Any) -> Proof:
    from lanky.proofs.trace import Asserted

    leaves = [
        replace(
            (changed := at_leaf(each)),
            order=tuple(at_step(i) if isinstance(i, Asserted) else i for i in changed.order),
        )
        for each in proof.leaves
    ]
    return replace(proof, leaves=tuple(leaves), root=_tree(leaves))
