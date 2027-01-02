"""Reverse-mapped proof-failure diagnostics, missing-hypothesis synthesis, and ``lanky explain``.

Builds a structured :class:`FactExplanation` for any :class:`~lanky.ledger.Fact` or
:class:`~lanky.theory.Claim`: reverse-mapped Python parameters and hypotheses, provenance
classification, counterexample localization, Lean/tactic stop info, and missing-hypothesis fixes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lanky._explain_model import (  # noqa: F401
    _MAX_COUNTEREXAMPLE_POINTS,
    _MAX_SNIPPET_LINES,
    PROVENANCE_ASSUMPTION,
    PROVENANCE_BRANCH,
    PROVENANCE_KNOWN_LEMMA,
    PROVENANCE_PARAMETER_TYPE,
    PROVENANCE_PRECONDITION,
    CounterexampleInfo,
    FactExplanation,
    HypothesisInfo,
    LeanStopInfo,
    ParameterInfo,
    _classify_dependency_provenance,
    _collect_goal_if_guards,
    _domain_constraints,
    _extract_dependencies,
    _extract_parameter_hypotheses,
    _extract_parameters,
    _extract_parameters_and_hypotheses,
    _extract_preconditions,
    _extract_snippet,
    _format_sort,
    _json_safe,
    _lean_prop_to_python,
    _normalize_python_sort,
    _opt_dict,
    _parse_where,
    _partition_lean_hypotheses,
    _reverse_map_text,
    _split_top_level,
)
from lanky._hyp_suggest import (
    HypothesisSuggestion,
    _unrefined,
    suggest_missing_hypotheses,
)
from lanky.ledger import Fact, Ledger, Status
from lanky.plugins import registry
from lanky.prelude import FinType
from lanky.suggest import suggestions as shape_suggestions
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    Term,
    evaluate,
    init_args,
    render,
    truth_value,
)

__all__ = [
    "CounterexampleInfo",
    "FactExplanation",
    "HypothesisInfo",
    "HypothesisSuggestion",
    "LeanStopInfo",
    "PROVENANCE_ASSUMPTION",
    "PROVENANCE_BRANCH",
    "PROVENANCE_KNOWN_LEMMA",
    "PROVENANCE_PARAMETER_TYPE",
    "PROVENANCE_PRECONDITION",
    "ParameterInfo",
    "explain_fact",
    "explain_file",
    "select_facts",
    "suggest_missing_hypotheses",
]

#: Canonical hypothesis provenance labels.
# {{{ counterexample analysis


def _try_lean_statement(fact: Fact) -> Any | None:
    """Build a :class:`~lanky.lean.LeanStatement` for ``fact`` when printable; else ``None``."""
    term = fact.term
    if term is None or isinstance(term, bool) or callable(getattr(term, "lean_obligation", None)):
        return None
    from lanky.lean import claim_statement

    for mathlib in (False, True):
        try:
            return claim_statement(fact, mathlib)
        except Exception:  # noqa: BLE001 - unprintable statements still explain in Python
            continue
    return None


def _analyze_counterexample(
    fact: Fact,
    parameters: Sequence[ParameterInfo],
) -> CounterexampleInfo | None:
    """Extract counterexample/witness and pinpoint the violated sub-expression."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    ce = provenance.get("counterexample")
    if ce is None:
        ce = provenance.get("semantics_counterexample")
    witness = provenance.get("witness")
    lean_confirmed = provenance.get("lean_counterexample")
    reason = provenance.get("reason")

    has_ce = isinstance(ce, Mapping) and len(ce) > 0
    has_empty_ce = isinstance(ce, Mapping) and len(ce) == 0 and fact.status is Status.REFUTED
    has_witness = witness is not None and (not hasattr(witness, "__len__") or len(witness) > 0)

    if not (has_ce or has_empty_ce or has_witness):
        return None

    assignments = dict(ce) if isinstance(ce, Mapping) else {}
    violated: str | None = None
    detail: str | None = None

    term = fact.term
    goal = term.body if isinstance(term, Forall) else term
    if has_ce and goal is not None:
        context = _evaluation_context(assignments, parameters)
        violated, detail = _find_violated(goal, context)
    elif has_empty_ce:
        violated = render(goal) if isinstance(goal, Term) else str(goal)
        detail = str(reason) if reason else "evaluates to False"

    if detail is None and reason:
        detail = str(reason)

    return CounterexampleInfo(
        assignments=assignments,
        violated=violated,
        detail=detail,
        witness=witness if has_witness else None,
        lean_confirmed=str(lean_confirmed) if lean_confirmed else None,
    )


class _MappingFamily:
    """Callable + subscriptable adapter for a dict-encoded family in a counterexample."""

    def __init__(self, mapping: Mapping[Any, Any]) -> None:
        self._mapping = mapping

    def _lookup(self, key: Any) -> Any:
        if key in self._mapping:
            return self._mapping[key]
        skey = str(key)
        if skey in self._mapping:
            return self._mapping[skey]
        raise KeyError(key)

    def __getitem__(self, key: Any) -> Any:
        return self._lookup(key)

    def __call__(self, *args: Any) -> Any:
        key = args[0] if len(args) == 1 else args
        return self._lookup(key)


def _evaluation_context(
    assignments: Mapping[str, Any],
    parameters: Sequence[ParameterInfo],
) -> dict[str, Any]:
    """Convert a serialized counterexample dict into an evaluation context for ``evaluate``."""
    from lanky.theory import _as_family

    sorts = {param.name: param.raw_sort for param in parameters if param.raw_sort is not None}
    context: dict[str, Any] = {}
    for name, value in assignments.items():
        sort = sorts.get(name)
        if isinstance(value, Mapping):
            context[name] = _MappingFamily(value)
        elif sort is not None:
            try:
                context[name] = _as_family(value, sort, name)
            except Exception:  # noqa: BLE001 - fall back to raw counterexample value
                context[name] = value
        else:
            context[name] = value
    return context


def _find_violated(
    expr: Any,
    context: Mapping[str, Any],
    witness_parts: tuple[str, ...] = (),
) -> tuple[str | None, str | None]:
    """Locate the specific violated sub-expression of ``expr`` under ``context``."""
    at_prefix = f"at {', '.join(witness_parts)}: " if witness_parts else ""

    if isinstance(expr, bool):
        return (str(expr), f"{at_prefix}constant {expr}") if not expr else (None, None)

    if isinstance(expr, LogicalAnd):
        for child in expr.children:
            sub_v, sub_d = _find_violated(child, context, witness_parts)
            if sub_v is not None:
                return sub_v, sub_d
        return render(expr), f"{at_prefix}conjunction is False"

    if isinstance(expr, Forall):
        found = _find_forall_counterpoint(expr, context)
        if found is not None:
            point_ctx, point_labels = found
            return _find_violated(expr.body, point_ctx, (*witness_parts, *point_labels))
        return render(expr), f"{at_prefix}quantified goal is False"

    if isinstance(expr, Comparison):
        try:
            lhs = evaluate(expr.left, context)
            rhs = evaluate(expr.right, context)
        except Exception as exc:  # noqa: BLE001 - surface runtime failure on the sub-expression
            failing = _find_raising_subterm(expr, context) or render(expr)
            return failing, f"{at_prefix}raised {type(exc).__name__}: {exc}"
        try:
            holds = truth_value(evaluate(expr, context), expr)
        except Exception as exc:  # noqa: BLE001
            return render(expr), f"{at_prefix}raised {type(exc).__name__}: {exc}"
        if not holds:
            return (
                render(expr),
                f"{at_prefix}evaluates to {lhs!r} {expr.operator} {rhs!r} -> False",
            )
        return None, None

    if isinstance(expr, Term):
        try:
            val = evaluate(expr, context)
        except Exception as exc:  # noqa: BLE001
            failing = _find_raising_subterm(expr, context) or render(expr)
            return failing, f"{at_prefix}raised {type(exc).__name__}: {exc}"
        if isinstance(val, bool) and not val:
            return render(expr), f"{at_prefix}evaluates to False"
        return None, None

    return None, None


def _find_forall_counterpoint(
    expr: Forall,
    context: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...]] | None:
    """Enumerate finite ``Fin`` binders of ``expr`` to find the first failing point."""
    if not expr.binders:
        return None
    # Recursively bind finite domains (each binder's bound may depend on earlier binders).
    budget = [_MAX_COUNTEREXAMPLE_POINTS]

    def walk(
        index: int,
        ctx: dict[str, Any],
        labels: list[str],
    ) -> tuple[dict[str, Any], tuple[str, ...]] | None:
        if budget[0] <= 0:
            return None
        if index == len(expr.binders):
            budget[0] -= 1
            if expr.guard is not None:
                try:
                    if not truth_value(evaluate(expr.guard, ctx), expr.guard):
                        return None
                except Exception:  # noqa: BLE001
                    return None
            try:
                ok = truth_value(evaluate(expr.body, ctx), expr.body)
            except Exception:  # noqa: BLE001
                return ctx, tuple(labels)
            return None if ok else (ctx, tuple(labels))

        var, domain = expr.binders[index]
        raw = _unrefined(domain)
        if not isinstance(raw, FinType):
            return None
        try:
            upper = int(evaluate(raw.bound, ctx))
        except Exception:  # noqa: BLE001
            return None
        for val in range(max(0, min(upper, 64))):
            next_ctx = {**ctx, var.name: val}
            result = walk(index + 1, next_ctx, [*labels, f"{var.name} = {val}"])
            if result is not None:
                return result
        return None

    return walk(0, dict(context), [])


def _find_raising_subterm(expr: Any, context: Mapping[str, Any]) -> str | None:
    """Find the innermost subterm of ``expr`` that raises during evaluation."""
    if not isinstance(expr, Term):
        return None
    for child in init_args(expr):
        items = child if isinstance(child, tuple) else (child,)
        for item in items:
            if isinstance(item, Term):
                inner = _find_raising_subterm(item, context)
                if inner is not None:
                    return inner
    try:
        evaluate(expr, context)
    except Exception:  # noqa: BLE001
        return render(expr)
    return None


# }}}


# {{{ Lean / tactic stop-point extraction


def _extract_lean_stop(
    fact: Fact,
    binder_map: Mapping[str, str],
) -> LeanStopInfo | None:
    """Summarize Lean / tactic / written-proof status and reverse-map residual goals."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}

    tactic_refused = provenance.get("tactic_refused")
    if isinstance(tactic_refused, dict):
        return LeanStopInfo(
            status="refused",
            reason=str(tactic_refused.get("reason") or "tactic script refused"),
        )

    proof = provenance.get("proof")
    if isinstance(proof, dict) and proof.get("closed") is False:
        failures = tuple(
            item for item in proof.get("failures") or () if isinstance(item, dict)
        )
        residual = _residual_from_proof_failures(failures)
        headline = str(failures[0].get("headline")) if failures else "written proof failed"
        return LeanStopInfo(
            status="written proof failed",
            reason=headline,
            residual_goal=residual,
            proof_failures=failures,
        )

    if fact.status in (Status.PROVED, Status.CERTIFIED):
        found = provenance.get("found_proof")
        how = found.get("how") if isinstance(found, dict) else None
        tactic = provenance.get("tactic")
        return LeanStopInfo(
            status="proved",
            reason=str(how) if how else f"proved by {fact.decided_by or 'lean'}",
            tactic=str(tactic) if tactic else None,
        )

    parts = provenance.get("lean_parts")
    if isinstance(parts, list) and parts:
        failed = tuple(
            {
                "name": str(part.get("name", "")),
                "label": part.get("label"),
                "reason": _reverse_map_text(str(part.get("reason", "not proved")), binder_map),
            }
            for part in parts
            if isinstance(part, dict) and not part.get("proved")
        )
        if failed:
            reason = provenance.get("lean_reason") or failed[0]["reason"]
            residual = _extract_residual_goal(str(reason), binder_map)
            return LeanStopInfo(
                status="unproved parts",
                reason=_reverse_map_text(str(reason), binder_map),
                residual_goal=residual,
                failed_parts=failed,
            )

    lean_reason = provenance.get("lean_reason")
    if lean_reason:
        mapped = _reverse_map_text(str(lean_reason), binder_map)
        return LeanStopInfo(
            status="not proved",
            reason=mapped,
            tactic=str(provenance["tactic"]) if provenance.get("tactic") else None,
            residual_goal=_extract_residual_goal(mapped, binder_map),
        )

    lean_declined = provenance.get("lean_declined")
    if lean_declined:
        return LeanStopInfo(
            status="declined",
            reason=_reverse_map_text(str(lean_declined), binder_map),
        )

    if isinstance(proof, dict) and proof.get("closed") == "holes":
        holes = ", ".join(str(h) for h in proof.get("holes") or ())
        return LeanStopInfo(
            status="left open",
            reason=f"written proof has open holes at {holes} (by(...))",
            residual_goal=next(
                (str(step["goal"]) for step in proof.get("open_steps") or ()), None
            ),
        )

    if isinstance(proof, dict) and proof.get("closed") is None and proof.get("reason"):
        return LeanStopInfo(
            status="not checked",
            reason=str(proof.get("said") or proof.get("reason")),
        )

    if provenance.get("lean_tried"):
        return LeanStopInfo(
            status="not proved",
            reason="Lean's tactic ladder did not close the goal",
        )

    return None


def _residual_from_proof_failures(failures: Sequence[Mapping[str, Any]]) -> str | None:
    """Read the structured ``residual`` equation from written-proof failure records."""
    for failure in failures:
        residual = failure.get("residual")
        if residual:
            return str(residual)
    return None


def _extract_residual_goal(text: str, binder_map: Mapping[str, str]) -> str | None:
    """Extract a residual Lean goal (after ``⊢``) if present in an error message."""
    if "⊢" in text:
        after = text.split("⊢", 1)[1].strip().splitlines()[0].strip()
        if after:
            return _lean_prop_to_python(_reverse_map_text(after, binder_map))
    return None


# }}}


# {{{ public API: explain_fact, select_facts, explain_file


def _fact_state(fact: Fact) -> str:
    """High-level diagnostic state for ``fact``."""
    if fact.status is Status.REFUTED:
        return "REFUTED"
    if fact.is_vacuous:
        return "VACUOUS"
    if fact.status in (Status.PROVED, Status.CERTIFIED):
        return "PROVED"
    if fact.is_cited:
        return "CITED"
    return "OPEN"


def _collect_oracle_notes(fact: Fact, ledger: Ledger | None) -> tuple[str, ...]:
    """Collect non-structural oracle notes (semantics, declines, raises, vacuity, unresolved)."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    notes: list[str] = []

    if fact.is_cited and provenance.get("cite"):
        notes.append(f"cited: {provenance['cite']}")
    if provenance.get("vacuous"):
        notes.append(f"vacuous: {provenance['vacuous']}")
    if provenance.get("unsatisfied"):
        notes.append(str(provenance["unsatisfied"]))
    if provenance.get("unsatisfied_detail"):
        notes.append(str(provenance["unsatisfied_detail"]))
    if provenance.get("untested") and not provenance.get("unsatisfied"):
        notes.append(str(provenance["untested"]))
    if provenance.get("goal_unreached"):
        notes.append(str(provenance["goal_unreached"]))
    if fact.status is Status.TESTED and provenance.get("reason"):
        notes.append(str(provenance["reason"]))

    for key in ("semantics_disagreement", "semantics_undecided"):
        if provenance.get(key):
            notes.append(f"semantics: {provenance[key]}")
    for sem in provenance.get("semantics") or ():
        notes.append(f"semantics: {sem}")

    for key, prefix in (("declined", "declined"), ("raised", "oracle raised")):
        raw = provenance.get(key)
        if raw:
            items = raw if isinstance(raw, list | tuple) else [raw]
            for item in items:
                if str(item).strip():
                    notes.append(f"{prefix}: {item}")

    if ledger is not None:
        unresolved = [entry for entry in dict.fromkeys(fact.rests_on) if entry not in ledger]
        if unresolved:
            notes.append(f"unresolved dependencies: {', '.join(unresolved)}")

    return tuple(dict.fromkeys(notes))


def explain_fact(fact: Fact | Any, ledger: Ledger | None = None) -> FactExplanation:
    """Build a structured, reverse-mapped :class:`FactExplanation` for ``fact``.

    ``fact`` may be a :class:`~lanky.ledger.Fact` or a :class:`~lanky.theory.Claim`
    (whose :meth:`~lanky.theory.Claim.fact` is inspected). When ``ledger`` is
    provided, effective status, assumption provenance, and ``rests_on`` labels
    are resolved against it.
    """
    if not isinstance(fact, Fact):
        if callable(getattr(fact, "fact", None)):
            fact = fact.fact()
        else:
            raise TypeError(f"explain_fact expects a Fact or Claim, got {type(fact).__name__}")

    registry.load_entry_points()
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    state = _fact_state(fact)

    path = provenance.get("path")
    line = provenance.get("line")
    if path is None or line is None:
        w_file, w_line = _parse_where(fact.where)
        if path is None and w_file and Path(w_file).is_file():
            path = w_file
        if line is None:
            line = w_line
    path_str = str(path) if path else None
    line_int = int(line) if isinstance(line, int) else None
    snippet = _extract_snippet(path_str, line_int)

    effective_status: str | None = None
    under: tuple[str, ...] = ()
    if ledger is not None:
        try:
            support = ledger.support(fact)
            effective_status = support.text
            under = support.under
        except Exception:  # noqa: BLE001
            pass

    lean_stmt = _try_lean_statement(fact)
    parameters, hypotheses, binder_map = _extract_parameters_and_hypotheses(
        fact, ledger, lean_stmt
    )
    counterexample = _analyze_counterexample(fact, parameters)
    lean_stop = _extract_lean_stop(fact, binder_map)
    oracle_notes = _collect_oracle_notes(fact, ledger)

    # Synthesize missing-hypothesis suggestions for non-proved facts (or failed proofs).
    suggestions: tuple[HypothesisSuggestion, ...] = ()
    if state != "PROVED" or (
        lean_stop is not None and lean_stop.status in ("written proof failed", "refused")
    ):
        suggestions = tuple(
            suggest_missing_hypotheses(
                fact,
                types={p.name: p.raw_sort for p in parameters if p.raw_sort is not None},
                counterexample=counterexample.assignments if counterexample else None,
                provenance=provenance,
            )
        )

    # Shape-matched known lemmas from lanky.suggest for open claims.
    known_suggestions: tuple[str, ...] = ()
    if state == "OPEN" and fact.kind == "claim" and fact.term is not None:
        try:
            own = fact.owner if fact.id.startswith("claim:lanky.known.") else None
            fitting = shape_suggestions(fact.term, exclude=(own,) if own else ())
            known_suggestions = tuple(item.text for item in fitting)
        except Exception:  # noqa: BLE001 - help only
            pass

    sequent = provenance.get("sequent") if isinstance(provenance.get("sequent"), dict) else {}
    goal_text = str(sequent.get("goal") or "")
    if not goal_text and fact.term is not None:
        raw_goal = fact.term.body if isinstance(fact.term, Forall) else fact.term
        goal_text = render(raw_goal) if isinstance(raw_goal, Term) else str(raw_goal)

    return FactExplanation(
        fact_id=fact.id,
        owner=fact.owner,
        kind=fact.kind,
        status=fact.status.value,
        state=state,
        decided_by=fact.decided_by,
        effective_status=effective_status,
        under=under,
        where=fact.where,
        path=path_str,
        line=line_int,
        snippet=snippet,
        statement=fact.statement,
        goal=goal_text,
        parameters=parameters,
        hypotheses=hypotheses,
        binder_map=binder_map,
        counterexample=counterexample,
        lean_stop=lean_stop,
        oracle_notes=oracle_notes,
        suggestions=suggestions,
        known_suggestions=known_suggestions,
    )


def select_facts(
    ledger: Ledger,
    *,
    fact: str | int | None = None,
    all_facts: bool = False,
) -> list[Fact]:
    """Select facts from ``ledger`` according to ``--fact`` and ``--all`` semantics.

    - Internal ``faithful`` reading facts are excluded unless refuted, vacuous,
      or explicitly named by ``fact`` (e.g. ``faithful:gauss``).
    - When ``fact`` is an integer (or numeric string), selects by 0-based index
      into the selectable facts of ``ledger``.
    - When ``fact`` is a label/name string, matches exact ``id``, exact ``owner``,
      ``faithful:<owner>``, provenance ``label``, or substring match.
    - When ``fact`` is ``None`` and ``all_facts`` is ``False``, returns all
      non-proved facts (excluding ``tested`` ``@condition`` rows).
    - When ``all_facts`` is ``True``, returns every selectable fact.
    """
    selectable = [
        entry
        for entry in ledger
        if not entry.is_reading or entry.status is Status.REFUTED or entry.is_vacuous
    ]

    if fact is not None:
        if isinstance(fact, int) or (isinstance(fact, str) and fact.isdigit()):
            index = int(fact)
            if 0 <= index < len(selectable):
                return [selectable[index]]
            raise IndexError(
                f"fact index {index} out of range (file has {len(selectable)} facts: "
                f"0..{len(selectable) - 1})"
                if selectable
                else f"fact index {index} out of range (ledger is empty)"
            )

        query = str(fact).strip()
        pool = list(ledger) if query.startswith("faithful:") else selectable

        # Exact matches first: id, owner, faithful:owner, provenance label
        exact = [
            entry
            for entry in pool
            if query in (
                entry.id,
                entry.owner,
                f"faithful:{entry.owner}" if entry.is_reading else "",
                str(entry.provenance.get("label", ""))
                if isinstance(entry.provenance, dict)
                else "",
            )
        ]
        if exact:
            return exact

        # Substring fallback across owner, id, statement
        matched = [
            entry
            for entry in pool
            if query in entry.owner or query in entry.id or query in entry.statement
        ]
        if matched:
            return matched

        available = ", ".join(entry.owner or entry.id for entry in selectable) or "none"
        raise KeyError(f"no fact matching {query!r} (available: {available})")

    if all_facts:
        return selectable

    return [
        entry
        for entry in selectable
        if (
            entry.status not in (Status.PROVED, Status.CERTIFIED)
            or entry.is_vacuous
            or _has_proof_failure(entry)
        )
        and not (entry.is_condition and entry.status is Status.TESTED and not entry.is_vacuous)
    ]


def _has_proof_failure(fact: Fact) -> bool:
    """Whether ``fact`` has a failed written proof or refused tactic script."""
    prov = fact.provenance if isinstance(fact.provenance, dict) else {}
    if isinstance(prov.get("tactic_refused"), dict):
        return True
    proof = prov.get("proof")
    return isinstance(proof, dict) and (
        proof.get("closed") is False or bool(proof.get("holes"))
    )


def _fact_filter_for_query(fact: str | int | None) -> str | None:
    """Return a pre-oracle ``fact_filter`` for non-numeric, non-``faithful:`` string queries."""
    if not isinstance(fact, str):
        return None
    query = fact.strip()
    if not query or query.isdigit() or query.startswith("faithful:"):
        return None
    return query


def explain_file(
    path: str | Path,
    *,
    fact: str | int | None = None,
    all_facts: bool = False,
    verbose: bool = False,
    no_lean: bool = False,
    no_cas: bool = False,
) -> list[FactExplanation]:
    """Check ``path`` using :func:`lanky.check.check_path` and explain matching facts.

    Args:
        path: Python file containing lanky claims or plugin facts.
        fact: Optional selector (owner name, fact id, provenance label, or
            0-based index). Non-numeric, non-``faithful:`` string queries are
            forwarded as ``fact_filter`` to :func:`lanky.check.check_path` so
            unrelated claims are skipped before oracle dispatch. When omitted,
            explains all non-proved facts (or all facts when ``all_facts=True``).
        all_facts: Include proved facts when ``fact`` is omitted.
        verbose: Pass ``verbose=True`` through to :func:`lanky.check.check_path`.
        no_lean: Disable the Lean oracle during checking (equivalent to
            ``LANKY_LEAN_DISABLE=1``).
        no_cas: Disable the CAS oracle during checking (equivalent to
            ``LANKY_CAS_DISABLE=1``).

    Returns:
        A list of :class:`FactExplanation` objects in ledger order.
    """
    from lanky.check import check_path, oracle_env

    fact_filter = _fact_filter_for_query(fact)
    with oracle_env(no_lean=no_lean, no_cas=no_cas):
        ledger = check_path(path, verbose=verbose, fact_filter=fact_filter)
    selected = select_facts(ledger, fact=fact, all_facts=all_facts)
    return [explain_fact(entry, ledger=ledger) for entry in selected]


# }}}
