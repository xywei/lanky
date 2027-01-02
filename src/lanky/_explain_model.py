"""Structured explanation dataclasses and binder/hypothesis reverse-mapping."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from lanky._hyp_suggest import (
    HypothesisSuggestion,
    _format_sort,
    _normalize_python_sort,
    _unrefined,
)
from lanky.ledger import Fact, Ledger
from lanky.plugins import registry
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.terms import (
    Exists,
    Forall,
    LogicalAnd,
    LogicalOr,
    Term,
    conjuncts,
    render,
)

PROVENANCE_PARAMETER_TYPE = "parameter type"
PROVENANCE_PRECONDITION = "precondition"
PROVENANCE_BRANCH = "branch / if-guard"
PROVENANCE_KNOWN_LEMMA = "known lemma"
PROVENANCE_ASSUMPTION = "assumption"

#: Maximum number of finite quantifier points scanned when localizing a counterexample.
_MAX_COUNTEREXAMPLE_POINTS = 1024

#: Maximum number of source lines included in a snippet.
_MAX_SNIPPET_LINES = 8


# {{{ structured diagnostic dataclasses


def _opt_dict(base: dict[str, Any], **optional: Any) -> dict[str, Any]:
    for key, value in optional.items():
        if value is not None:
            base[key] = value
    return base


@dataclass(frozen=True)
class ParameterInfo:
    """A Python parameter of a claim, with its declared sort and Lean mapping."""

    name: str
    sort: str
    lean_name: str | None = None
    lean_type: str | None = None
    raw_sort: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return _opt_dict(
            {"name": self.name, "sort": self.sort},
            lean_name=self.lean_name,
            lean_type=self.lean_type,
        )


@dataclass(frozen=True)
class HypothesisInfo:
    """A hypothesis in scope for a fact, classified by provenance."""

    name: str
    proposition: str
    provenance: str
    lean_name: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _opt_dict(
            {"name": self.name, "proposition": self.proposition, "provenance": self.provenance},
            lean_name=self.lean_name,
            source=self.source,
        )


@dataclass(frozen=True)
class CounterexampleInfo:
    """A concrete counterexample or witness paired with the violated sub-expression."""

    assignments: dict[str, Any]
    violated: str | None = None
    detail: str | None = None
    witness: Any = None
    lean_confirmed: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _opt_dict(
            {"assignments": _json_safe(self.assignments)},
            violated=self.violated,
            detail=self.detail,
            witness=None if self.witness is None else _json_safe(self.witness),
            lean_confirmed=self.lean_confirmed,
        )


@dataclass(frozen=True)
class LeanStopInfo:
    """Where Lean or a tactic / written proof stopped, reverse-mapped to Python."""

    status: str
    reason: str | None = None
    tactic: str | None = None
    residual_goal: str | None = None
    failed_parts: tuple[dict[str, Any], ...] = ()
    proof_failures: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = _opt_dict(
            {"status": self.status},
            reason=self.reason,
            tactic=self.tactic,
            residual_goal=self.residual_goal,
        )
        if self.failed_parts:
            out["failed_parts"] = [_json_safe(part) for part in self.failed_parts]
        if self.proof_failures:
            out["proof_failures"] = [_json_safe(item) for item in self.proof_failures]
        return out


@dataclass(frozen=True)
class FactExplanation:
    """Structured reverse-mapped diagnostic explanation of a ledger :class:`Fact`."""

    fact_id: str
    owner: str
    kind: str
    status: str
    state: str
    decided_by: str | None
    effective_status: str | None = None
    under: tuple[str, ...] = ()
    where: str = ""
    path: str | None = None
    line: int | None = None
    snippet: str | None = None
    statement: str = ""
    goal: str = ""
    parameters: tuple[ParameterInfo, ...] = ()
    hypotheses: tuple[HypothesisInfo, ...] = ()
    binder_map: dict[str, str] = field(default_factory=dict)
    counterexample: CounterexampleInfo | None = None
    lean_stop: LeanStopInfo | None = None
    oracle_notes: tuple[str, ...] = ()
    suggestions: tuple[HypothesisSuggestion, ...] = ()
    known_suggestions: tuple[str, ...] = ()

    @property
    def is_failure(self) -> bool:
        """Whether this explanation represents a refutation or vacuous/broken claim."""
        return self.state in ("REFUTED", "VACUOUS") or (
            self.lean_stop is not None
            and self.lean_stop.status in ("refused", "written proof failed")
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full explanation to a JSON-ready dictionary."""
        return {
            "fact_id": self.fact_id,
            "owner": self.owner,
            "kind": self.kind,
            "status": self.status,
            "state": self.state,
            "decided_by": self.decided_by,
            "effective_status": self.effective_status,
            "under": list(self.under),
            "where": self.where,
            "path": self.path,
            "line": self.line,
            "snippet": self.snippet,
            "statement": self.statement,
            "goal": self.goal,
            "parameters": [param.to_dict() for param in self.parameters],
            "hypotheses": [hyp.to_dict() for hyp in self.hypotheses],
            "binder_map": dict(self.binder_map),
            "counterexample": (
                None if self.counterexample is None else self.counterexample.to_dict()
            ),
            "lean_stop": None if self.lean_stop is None else self.lean_stop.to_dict(),
            "oracle_notes": list(self.oracle_notes),
            "suggestions": [item.to_dict() for item in self.suggestions],
            "known_suggestions": list(self.known_suggestions),
        }

    def render(self) -> str:
        """Render a clear, human-readable multi-line diagnostic report."""
        where_part = f" at {self.where}" if self.where else ""
        label = self.owner or self.fact_id
        lines = [f"EXPLAIN [{self.state}] {label}{where_part}"]

        by_part = f" by {self.decided_by}" if self.decided_by else ""
        eff_part = ""
        if self.effective_status and self.effective_status != self.status:
            eff_part = f" (effective: {self.effective_status})"
        under_part = f" under {', '.join(self.under)}" if self.under else ""
        lines.append(f"  status: {self.status}{by_part}{eff_part}{under_part}")

        if self.snippet:
            lines.append("  source:")
            for src_line in self.snippet.splitlines():
                lines.append(f"    {src_line}")

        if self.statement:
            lines.append(f"  statement: {self.statement}")
        if self.goal and self.goal != self.statement:
            lines.append(f"  goal: {self.goal}")

        if self.parameters:
            lines.append("  parameters:")
            for param in self.parameters:
                lean_note = ""
                if param.lean_name or param.lean_type:
                    ln = param.lean_name or param.name
                    lt = f" : {param.lean_type}" if param.lean_type else ""
                    lean_note = f"  (Lean: {ln}{lt})"
                lines.append(f"    {param.name} : {param.sort}{lean_note}")

        if self.hypotheses:
            lines.append("  hypotheses:")
            for hyp in self.hypotheses:
                lean_tag = f"  (Lean: {hyp.lean_name})" if hyp.lean_name else ""
                src_tag = f"  [{hyp.source}]" if hyp.source else ""
                lines.append(
                    f"    [{hyp.provenance}] {hyp.name}: {hyp.proposition}{lean_tag}{src_tag}"
                )

        if self.counterexample is not None:
            lines.append("  counterexample:")
            if self.counterexample.assignments:
                assigned = ", ".join(
                    f"{k} = {v!r}" for k, v in self.counterexample.assignments.items()
                )
                lines.append(f"    assignment: {assigned}")
            if self.counterexample.witness is not None:
                lines.append(f"    witness: {self.counterexample.witness}")
            if self.counterexample.violated:
                detail = (
                    f"  ({self.counterexample.detail})" if self.counterexample.detail else ""
                )
                lines.append(f"    violated: {self.counterexample.violated}{detail}")
            elif self.counterexample.detail:
                lines.append(f"    detail: {self.counterexample.detail}")
            if self.counterexample.lean_confirmed:
                lines.append(f"    lean: {self.counterexample.lean_confirmed}")

        if self.lean_stop is not None:
            heading = "proof:" if self.state == "PROVED" else "lean / tactic:"
            lines.append(f"  {heading}")
            if self.lean_stop.reason:
                lines.append(f"    {self.lean_stop.status}: {self.lean_stop.reason}")
            else:
                lines.append(f"    {self.lean_stop.status}")
            if self.lean_stop.tactic:
                lines.append(f"    tactic: {self.lean_stop.tactic}")
            if self.lean_stop.residual_goal:
                lines.append(f"    residual goal: {self.lean_stop.residual_goal}")
            for part in self.lean_stop.failed_parts:
                name = part.get("name", "part")
                reason = part.get("reason", "not proved")
                lines.append(f"    failed part {name}: {reason}")
            for failure in self.lean_stop.proof_failures:
                where_f = failure.get("where") or ""
                headline = failure.get("headline") or "proof step failed"
                prefix = f"{where_f}: " if where_f else ""
                lines.append(f"    {prefix}{headline}")
                for fline in failure.get("lines") or ():
                    lines.append(f"      {fline}")

        if self.oracle_notes:
            lines.append("  oracle notes:")
            for note in self.oracle_notes:
                lines.append(f"    - {note}")

        if self.suggestions:
            lines.append("  suggestions:")
            for suggestion in self.suggestions:
                lines.append(f"    - [{suggestion.kind}] {suggestion.fix}")

        if self.known_suggestions:
            lines.append("  known lemmas:")
            for item in self.known_suggestions:
                lines.append(f"    - {item}")

        return "\n".join(lines)


# }}}


# {{{ formatting and source helpers


def _json_safe(value: Any) -> Any:
    """Convert ``value`` into JSON-serializable primitives."""
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, complex):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, Term):
        return render(value)
    return str(value)


def _extract_snippet(path: str | None, line: int | None) -> str | None:
    """Read a concise source snippet around ``path:line`` (definition signature)."""
    if not path or not line or line < 1:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        all_lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if line > len(all_lines):
        return None

    start = line - 1
    # If line points to a decorator like @claim, include the def signature below it.
    # If line points to def ..., also include an immediately preceding @claim/@condition line.
    if start > 0 and all_lines[start].lstrip().startswith("def "):
        prev = all_lines[start - 1].lstrip()
        if prev.startswith("@"):
            start -= 1

    collected: list[tuple[int, str]] = []
    seen_def = False
    paren_depth = 0
    for idx in range(start, min(len(all_lines), start + _MAX_SNIPPET_LINES)):
        raw = all_lines[idx]
        collected.append((idx + 1, raw))
        stripped = raw.strip()
        if stripped.startswith("def ") or stripped.startswith("async def "):
            seen_def = True
        if seen_def:
            paren_depth += stripped.count("(") - stripped.count(")")
            paren_depth += stripped.count("[") - stripped.count("]")
            if paren_depth <= 0 and stripped.endswith(":"):
                break
    if not collected:
        return None
    width = len(str(collected[-1][0]))
    return "\n".join(f"{num:>{width}} | {text}" for num, text in collected)


def _parse_where(where: str) -> tuple[str | None, int | None]:
    """Parse ``file:line`` into ``(file, line)`` when possible."""
    if not where or ":" not in where:
        return (where or None), None
    head, tail = where.rsplit(":", 1)
    if tail.isdigit():
        return head, int(tail)
    return where, None


# }}}


# {{{ reverse-mapping binders and hypotheses


def _domain_constraints(name: str, sort: Any) -> list[tuple[str, str]]:
    """Implicit propositions induced by a parameter's declared sort.

    Returns ``(proposition_text, source_detail)`` pairs in Python/lanky notation.
    """
    out: list[tuple[str, str]] = []
    current = sort
    while isinstance(current, Refined):
        for prop in current.props:
            out.append((render(prop), f"refinement on {name}"))
        current = current.base

    if isinstance(current, Sort) and current.name == "Nat":
        out.append((f"0 <= {name}", f"from parameter {name} : Nat"))
    elif isinstance(current, FinType):
        bound = render(current.bound)
        out.append((f"0 <= {name}", f"from parameter {name} : Fin[{bound}]"))
        out.append((f"{name} < {bound}", f"from parameter {name} : Fin[{bound}]"))
    elif isinstance(current, FnType):
        entries = _unrefined(current.entries)
        arity = len(current.indices)
        idx_vars = [f"_i{k}" if arity > 1 else "i" for k in range(arity)]
        idx_str = ", ".join(idx_vars)
        if isinstance(entries, FinType):
            bound = render(entries.bound)
            out.append(
                (
                    f"0 <= {name}[{idx_str}] < {bound}",
                    f"from parameter {name} : {_format_sort(sort)}",
                )
            )
        elif isinstance(entries, Sort) and entries.name == "Nat":
            out.append(
                (f"0 <= {name}[{idx_str}]", f"from parameter {name} : {_format_sort(sort)}")
            )
    return out


def _extract_parameters(
    term: Any,
    sequent: Mapping[str, Any],
    lean_binders: Mapping[str, tuple[str, str]],
) -> tuple[list[ParameterInfo], dict[str, str]]:
    params: list[ParameterInfo] = []
    binder_map: dict[str, str] = {}
    if isinstance(term, Forall) and term.binders:
        for var, sort in term.binders:
            formatted = _format_sort(sort)
            ln, lt = lean_binders.get(var.name, (None, None))
            params.append(ParameterInfo(var.name, formatted, ln, lt, raw_sort=sort))
            if ln:
                binder_map[ln] = f"{var.name} : {formatted}"
    elif isinstance(sequent.get("variables"), str) and sequent["variables"].strip():
        for chunk in _split_top_level(sequent["variables"]):
            if ":" in chunk:
                pname, psort = chunk.split(":", 1)
                pname, psort = pname.strip(), _normalize_python_sort(psort.strip())
                ln, lt = lean_binders.get(pname, (None, None))
                params.append(ParameterInfo(pname, psort, ln, lt))
                if ln:
                    binder_map[ln] = f"{pname} : {psort}"
    return params, binder_map


def _partition_lean_hypotheses(
    lean_stmt: Any | None,
) -> tuple[dict[str, list[tuple[str, str]]], list[tuple[str, str]]]:
    lean_domain_hyps: dict[str, list[tuple[str, str]]] = {}
    lean_guard_hyps: list[tuple[str, str]] = []
    if lean_stmt is None:
        return lean_domain_hyps, lean_guard_hyps
    anchors = lean_stmt.anchors or (len(lean_stmt.binders),) * len(lean_stmt.hypotheses)
    codomain_by_hyp = {hname: fname for fname, hname in lean_stmt.codomain_bounds}
    terms = lean_stmt.hypothesis_terms or (None,) * len(lean_stmt.hypotheses)
    for idx, ((hname, hprop), hterm) in enumerate(zip(lean_stmt.hypotheses, terms, strict=False)):
        if hterm is None:
            if hname in codomain_by_hyp:
                owner_var = codomain_by_hyp[hname]
            else:
                anchor = anchors[idx] if idx < len(anchors) else len(lean_stmt.variables)
                owner_var = (
                    lean_stmt.variables[anchor - 1]
                    if 0 < anchor <= len(lean_stmt.variables)
                    else ""
                )
            lean_domain_hyps.setdefault(owner_var, []).append((hname, hprop))
        else:
            lean_guard_hyps.append((hname, hprop))
    return lean_domain_hyps, lean_guard_hyps


def _extract_parameter_hypotheses(
    params: Sequence[ParameterInfo],
    lean_domain_hyps: Mapping[str, list[tuple[str, str]]],
    binder_map: dict[str, str],
) -> list[HypothesisInfo]:
    out: list[HypothesisInfo] = []
    for param in params:
        lean_for_param = list(lean_domain_hyps.get(param.name, ()))
        label = f"{param.name} : {param.sort}"
        if param.raw_sort is not None:
            for idx, (prop_text, src) in enumerate(_domain_constraints(param.name, param.raw_sort)):
                ln = lean_for_param[idx][0] if idx < len(lean_for_param) else None
                if ln:
                    binder_map[ln] = f"{label} ({prop_text})"
                out.append(HypothesisInfo(label, prop_text, PROVENANCE_PARAMETER_TYPE, ln, src))
        elif lean_for_param:
            for ln, lprop in lean_for_param:
                py_prop = _lean_prop_to_python(lprop)
                binder_map[ln] = f"{label} ({py_prop})"
                out.append(
                    HypothesisInfo(
                        label, py_prop, PROVENANCE_PARAMETER_TYPE, ln, f"from parameter {label}"
                    )
                )
    return out


def _extract_preconditions(
    term: Any,
    sequent: Mapping[str, Any],
    provenance: Mapping[str, Any],
    own_hyps: set[str] | None,
    under_label: Any,
    lean_guard_hyps: Sequence[tuple[str, str]],
    binder_map: dict[str, str],
) -> list[HypothesisInfo]:
    out: list[HypothesisInfo] = []
    seq_hyps = sequent.get("hypotheses") if isinstance(sequent.get("hypotheses"), list) else []
    if seq_hyps:
        raw_top_guards: list[Any] = []
        if isinstance(term, Forall) and term.guard is not None:
            if len(seq_hyps) == 1:
                raw_top_guards = [term.guard]
            elif isinstance(term.guard, LogicalAnd) and len(term.guard.children) == len(
                seq_hyps
            ):
                raw_top_guards = list(term.guard.children)
        lean_cursor = 0
        for idx, entry in enumerate(seq_hyps):
            if not (isinstance(entry, list | tuple) and len(entry) >= 2):
                continue
            hname, htext = str(entry[0]), str(entry[1])
            step = len(conjuncts(raw_top_guards[idx])) if idx < len(raw_top_guards) else 1
            mapped = [
                lean_guard_hyps[pos][0]
                for pos in range(lean_cursor, min(lean_cursor + step, len(lean_guard_hyps)))
            ]
            lean_cursor += step
            ln = ", ".join(mapped) if mapped else None
            for one_ln in mapped:
                binder_map[one_ln] = f"{hname}: {htext}"
            src = (
                f"from @condition {under_label}"
                if own_hyps is not None and hname not in own_hyps and under_label
                else f"parameter {hname}"
            )
            out.append(HypothesisInfo(hname, htext, PROVENANCE_PRECONDITION, ln, src))
        return out
    guard_conjuncts = (
        list(conjuncts(term.guard)) if isinstance(term, Forall) and term.guard is not None else []
    )
    hyp_names = provenance.get("hypothesis_names")
    for idx, prop in enumerate(guard_conjuncts):
        hname = (
            str(hyp_names[idx])
            if isinstance(hyp_names, list | tuple) and idx < len(hyp_names)
            else f"h{idx}"
        )
        htext = render(prop)
        ln = lean_guard_hyps[idx][0] if idx < len(lean_guard_hyps) else None
        if ln:
            binder_map[ln] = f"{hname}: {htext}"
        out.append(HypothesisInfo(hname, htext, PROVENANCE_PRECONDITION, ln, "claim guard"))
    return out


def _extract_dependencies(
    fact: Fact, ledger: Ledger | None, provenance: Mapping[str, Any]
) -> list[HypothesisInfo]:
    out: list[HypothesisInfo] = []
    for dep_id in dict.fromkeys(fact.rests_on):
        dep_fact = ledger[dep_id] if ledger is not None and dep_id in ledger else None
        if dep_fact is not None and dep_fact.is_reading:
            continue
        if dep_fact is not None:
            dep_prov = dep_fact.provenance if isinstance(dep_fact.provenance, dict) else {}
            classified = _classify_dependency_provenance(dep_fact)
            name = (
                str(dep_prov.get("label") or dep_fact.owner or dep_fact.id)
                if classified != PROVENANCE_KNOWN_LEMMA
                else (dep_fact.owner or dep_fact.id)
            )
            out.append(
                HypothesisInfo(
                    name,
                    dep_fact.statement,
                    classified,
                    source=f"from {dep_fact.id} ({dep_fact.status.value})",
                )
            )
        elif dep_id.startswith("claim:"):
            short = dep_id.split(":", 1)[1].split("@", 1)[0]
            out.append(
                HypothesisInfo(
                    short, dep_id, PROVENANCE_KNOWN_LEMMA, source="external / unresolved lemma"
                )
            )
        else:
            out.append(
                HypothesisInfo(dep_id, dep_id, PROVENANCE_ASSUMPTION, source="external assumption")
            )

    extra = provenance.get("assumptions")
    if isinstance(extra, str):
        extra = [extra]
    if isinstance(extra, list | tuple):
        for idx, item in enumerate(extra):
            text = render(item) if isinstance(item, Term) else str(item)
            out.append(
                HypothesisInfo(
                    f"assume_{idx}",
                    text,
                    PROVENANCE_ASSUMPTION,
                    source="from provenance['assumptions']",
                )
            )

    for classifier in registry.provenance_classifiers:
        extractor = getattr(classifier, "extra_hypotheses", None)
        if not callable(extractor):
            continue
        for hname, prop_item, prov_label, hsource in extractor(fact):
            text = (
                render(prop_item) if isinstance(prop_item, Term) else str(prop_item)
            )
            out.append(
                HypothesisInfo(
                    str(hname),
                    text,
                    str(prov_label),
                    source=str(hsource) if hsource is not None else None,
                )
            )
    return out


def _extract_parameters_and_hypotheses(
    fact: Fact,
    ledger: Ledger | None,
    lean_stmt: Any | None,
) -> tuple[tuple[ParameterInfo, ...], tuple[HypothesisInfo, ...], dict[str, str]]:
    """Extract reverse-mapped parameters, classified hypotheses, and Lean->Python binder map."""
    provenance = fact.provenance if isinstance(fact.provenance, dict) else {}
    term = fact.term
    sequent = provenance.get("sequent") if isinstance(provenance.get("sequent"), dict) else {}
    under_label = sequent.get("under") if isinstance(sequent, dict) else None
    own_hyps = (
        {entry[0] for entry in sequent.get("own", {}).get("hypotheses", ())}
        if isinstance(sequent.get("own"), dict)
        else None
    )
    lean_binders = (
        dict(zip(lean_stmt.variables, lean_stmt.binders, strict=False))
        if lean_stmt is not None
        else {}
    )
    params, binder_map = _extract_parameters(term, sequent, lean_binders)
    lean_domain_hyps, lean_guard_hyps = _partition_lean_hypotheses(lean_stmt)

    hypotheses = _extract_parameter_hypotheses(params, lean_domain_hyps, binder_map)
    hypotheses.extend(
        _extract_preconditions(
            term, sequent, provenance, own_hyps, under_label, lean_guard_hyps, binder_map
        )
    )

    goal = term.body if isinstance(term, Forall) else term
    _collect_goal_if_guards(goal, hypotheses)
    proof_info = provenance.get("proof")
    if isinstance(proof_info, dict):
        for failure in proof_info.get("failures") or ():
            if isinstance(failure, dict) and failure.get("branch"):
                loc = failure.get("branch_location")
                hypotheses.append(
                    HypothesisInfo(
                        "branch",
                        str(failure["branch"]),
                        PROVENANCE_BRANCH,
                        source=f"proof branch at {loc}" if loc else "proof branch",
                    )
                )

    hypotheses.extend(_extract_dependencies(fact, ledger, provenance))
    return tuple(params), tuple(hypotheses), binder_map


def _classify_dependency_provenance(fact: Fact) -> str:
    """Classify a dependency ``fact`` via registered classifiers or its generic kind."""
    for classifier in registry.provenance_classifiers:
        label = classifier.classify(fact)
        if label is not None:
            return str(label)
    if (fact.kind or "").lower() == "assumption":
        return PROVENANCE_ASSUMPTION
    return PROVENANCE_KNOWN_LEMMA


def _collect_goal_if_guards(expr: Any, out: list[HypothesisInfo], depth: int = 0) -> None:
    """Collect ``if``-guards nested inside quantified goals (``all(... if guard)``)."""
    if isinstance(expr, Forall | Exists):
        if expr.guard is not None:
            for idx, cond in enumerate(conjuncts(expr.guard)):
                out.append(
                    HypothesisInfo(
                        name="if-guard" if depth == 0 and idx == 0 else f"if-guard_{depth}_{idx}",
                        proposition=render(cond),
                        provenance=PROVENANCE_BRANCH,
                        source="quantifier if-guard",
                    )
                )
        _collect_goal_if_guards(expr.body, out, depth + 1)
    elif isinstance(expr, LogicalAnd | LogicalOr):
        for child in expr.children:
            _collect_goal_if_guards(child, out, depth)


def _split_top_level(text: str) -> list[str]:
    """Split a comma-separated string at top-level commas (ignoring brackets/parens)."""
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            chunk = text[start:idx].strip()
            if chunk:
                parts.append(chunk)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _lean_prop_to_python(text: str) -> str:
    """Lightly translate core Lean proposition symbols to readable Python/lanky syntax."""
    return (
        text.replace("≤", "<=")
        .replace("≥", ">=")
        .replace("≠", "!=")
        .replace("∧", "and")
        .replace("∨", "or")
        .replace("«", "")
        .replace("»", "")
    )


def _reverse_map_text(text: str, binder_map: Mapping[str, str]) -> str:
    """Replace Lean-quoted identifiers and annotate synthetic Lean hypothesis names."""
    out = re.sub(r"«([^»]+)»", r"\1", text)
    for lean_name, py_desc in binder_map.items():
        clean_lean = lean_name.strip("«»")
        if re.fullmatch(r"h\d+_?", clean_lean):
            pattern = rf"\b{re.escape(clean_lean)}\b"
            if re.search(pattern, out):
                out = re.sub(pattern, f"{clean_lean} [{py_desc}]", out)
    return out


# }}}


