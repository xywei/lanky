"""Reverse-mapped proof-failure diagnostics, missing-hypothesis synthesis, and ``lanky explain``.

The design idea. When a claim is refuted, stays open (``assumed`` / ``tested`` /
``decided`` without a proof), or fails a Lean / written-proof step, raw oracle
status or Lean binder names (``h0``, ``h1``, ``Int`` erasures of ``Fin[n]``) are
rarely enough to see *why* the obligation did not close or *what hypothesis is
missing*.

This module builds a structured :class:`FactExplanation` for any :class:`~lanky.ledger.Fact`
(or :class:`~lanky.theory.Claim`):

- **Reverse mapping**: maps Lean/symbolic binders and hypotheses back to their
  Python parameter names, declared sorts (``Int``, ``Nat``, ``Fin[n]``,
  ``Fn[Fin[n], Real]``, ...), and source ``file:line`` + snippet.
- **Hypothesis provenance**: classifies each hypothesis in scope as one of
  ``parameter type``, ``precondition``, ``branch / if-guard``,
  ``known lemma``, or ``assumption`` (with plugin extensibility via
  :meth:`lanky.plugins.Registry.register_provenance_classifier`).
- **Counterexample localization**: when a counterexample or witness is recorded,
  evaluates sub-expressions of the goal to display the concrete assignment next
  to the violated sub-expression.
- **Lean / tactic stop point**: captures why Lean stopped, any unproved plugin
  parts, written-proof failures, and reverse-maps residual goals back to Python
  names.
- **Missing-hypothesis synthesis** (:func:`suggest_missing_hypotheses`): analyzes
  common bound and domain obligations (unbounded indices ``Int`` -> ``Fin[m]``,
  missing positivity ``n > 0`` / ``m >= 1``, missing nonzero divisors ``d != 0``,
  missing upper bounds ``i < n``, range ordering ``a <= b``, real domain guards)
  and generates concrete, copy-pasteable Python fix suggestions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import pymbolic.primitives as prim

from lanky._hyp_suggest import (
    HypothesisSuggestion,
    _application_spine,  # noqa: F401 - backward-compatible re-export
    _difference_pair,  # noqa: F401 - backward-compatible re-export
    _emit_positivity,  # noqa: F401 - backward-compatible re-export
    _emit_range_ordering,  # noqa: F401 - backward-compatible re-export
    _emit_unbounded_index_family,  # noqa: F401 - backward-compatible re-export
    _emit_unbounded_scalar_index,  # noqa: F401 - backward-compatible re-export
    _emit_upper_bound,  # noqa: F401 - backward-compatible re-export
    _format_sort,
    _int_literal,  # noqa: F401 - backward-compatible re-export
    _is_scalar_order_operand,  # noqa: F401 - backward-compatible re-export
    _is_zero_lit,  # noqa: F401 - backward-compatible re-export
    _KnownFacts,  # noqa: F401 - backward-compatible re-export
    _mentions_minus_one,  # noqa: F401 - backward-compatible re-export
    _negated,  # noqa: F401 - backward-compatible re-export
    _normalize_python_sort,
    _replace_fn_entries,  # noqa: F401 - backward-compatible re-export
    _suggest_domain_guards,  # noqa: F401 - backward-compatible re-export
    _suggest_family_access_bounds,  # noqa: F401 - backward-compatible re-export
    _suggest_fin_difference_ordering,  # noqa: F401 - backward-compatible re-export
    _suggest_from_comparisons,  # noqa: F401 - backward-compatible re-export
    _suggest_nonzero_divisors,  # noqa: F401 - backward-compatible re-export
    _unrefined,
    _var_plus_const,  # noqa: F401 - backward-compatible re-export
    _walk_nodes,  # noqa: F401 - backward-compatible re-export
    suggest_missing_hypotheses,
)
from lanky.ledger import Fact, Ledger, Status
from lanky.plugins import registry
from lanky.prelude import FinType, FnType, Refined, Sort
from lanky.suggest import suggestions as shape_suggestions
from lanky.terms import (
    Exists,
    Forall,
    conjuncts,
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


@dataclass(frozen=True)
class ParameterInfo:
    """A Python parameter of a claim, with its declared sort and Lean mapping."""

    name: str
    sort: str
    lean_name: str | None = None
    lean_type: str | None = None
    raw_sort: Any = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        out: dict[str, Any] = {"name": self.name, "sort": self.sort}
        if self.lean_name is not None:
            out["lean_name"] = self.lean_name
        if self.lean_type is not None:
            out["lean_type"] = self.lean_type
        return out


@dataclass(frozen=True)
class HypothesisInfo:
    """A hypothesis in scope for a fact, classified by provenance."""

    name: str
    proposition: str
    provenance: str
    lean_name: str | None = None
    source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        out: dict[str, Any] = {
            "name": self.name,
            "proposition": self.proposition,
            "provenance": self.provenance,
        }
        if self.lean_name is not None:
            out["lean_name"] = self.lean_name
        if self.source is not None:
            out["source"] = self.source
        return out


@dataclass(frozen=True)
class CounterexampleInfo:
    """A concrete counterexample or witness paired with the violated sub-expression."""

    assignments: dict[str, Any]
    violated: str | None = None
    detail: str | None = None
    witness: Any = None
    lean_confirmed: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        out: dict[str, Any] = {"assignments": _json_safe(self.assignments)}
        if self.violated is not None:
            out["violated"] = self.violated
        if self.detail is not None:
            out["detail"] = self.detail
        if self.witness is not None:
            out["witness"] = _json_safe(self.witness)
        if self.lean_confirmed is not None:
            out["lean_confirmed"] = self.lean_confirmed
        return out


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
        """Serialize to a JSON-ready dictionary."""
        out: dict[str, Any] = {"status": self.status}
        if self.reason is not None:
            out["reason"] = self.reason
        if self.tactic is not None:
            out["tactic"] = self.tactic
        if self.residual_goal is not None:
            out["residual_goal"] = self.residual_goal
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
    if isinstance(value, prim.ExpressionNode):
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

    lean_binders: dict[str, tuple[str, str]] = {}
    if lean_stmt is not None:
        for py_name, (lean_name, lean_type) in zip(
            lean_stmt.variables, lean_stmt.binders, strict=False
        ):
            lean_binders[py_name] = (lean_name, lean_type)

    params: list[ParameterInfo] = []
    binder_map: dict[str, str] = {}
    hypotheses: list[HypothesisInfo] = []

    # 1. Parameters from Forall binders (or fallback to sequent["variables"]).
    if isinstance(term, Forall) and term.binders:
        for var, sort in term.binders:
            formatted = _format_sort(sort)
            ln, lt = lean_binders.get(var.name, (None, None))
            params.append(
                ParameterInfo(
                    name=var.name,
                    sort=formatted,
                    lean_name=ln,
                    lean_type=lt,
                    raw_sort=sort,
                )
            )
            if ln:
                binder_map[ln] = f"{var.name} : {formatted}"
    elif isinstance(sequent.get("variables"), str) and sequent["variables"].strip():
        for chunk in _split_top_level(sequent["variables"]):
            if ":" in chunk:
                pname, psort = chunk.split(":", 1)
                pname, psort = pname.strip(), _normalize_python_sort(psort.strip())
                ln, lt = lean_binders.get(pname, (None, None))
                params.append(ParameterInfo(name=pname, sort=psort, lean_name=ln, lean_type=lt))
                if ln:
                    binder_map[ln] = f"{pname} : {psort}"

    # Match Lean domain-guard hypotheses (where hypothesis_terms[i] is None) to parameters.
    lean_domain_hyps: dict[str, list[tuple[str, str]]] = {}
    lean_guard_hyps: list[tuple[str, str]] = []
    if lean_stmt is not None:
        anchors = lean_stmt.anchors or (len(lean_stmt.binders),) * len(lean_stmt.hypotheses)
        codomain_by_hyp = {hname: fname for fname, hname in lean_stmt.codomain_bounds}
        terms = lean_stmt.hypothesis_terms or (None,) * len(lean_stmt.hypotheses)
        for idx, ((hname, hprop), hterm) in enumerate(
            zip(lean_stmt.hypotheses, terms, strict=False)
        ):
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

    # 2. Parameter-type hypotheses.
    for param in params:
        lean_for_param = list(lean_domain_hyps.get(param.name, ()))
        if param.raw_sort is not None:
            constraints = _domain_constraints(param.name, param.raw_sort)
            for idx, (prop_text, src) in enumerate(constraints):
                ln = lean_for_param[idx][0] if idx < len(lean_for_param) else None
                if ln:
                    binder_map[ln] = f"{param.name} : {param.sort} ({prop_text})"
                hypotheses.append(
                    HypothesisInfo(
                        name=f"{param.name} : {param.sort}",
                        proposition=prop_text,
                        provenance=PROVENANCE_PARAMETER_TYPE,
                        lean_name=ln,
                        source=src,
                    )
                )
        elif lean_for_param:
            for ln, lprop in lean_for_param:
                py_prop = _lean_prop_to_python(lprop)
                binder_map[ln] = f"{param.name} : {param.sort} ({py_prop})"
                hypotheses.append(
                    HypothesisInfo(
                        name=f"{param.name} : {param.sort}",
                        proposition=py_prop,
                        provenance=PROVENANCE_PARAMETER_TYPE,
                        lean_name=ln,
                        source=f"from parameter {param.name} : {param.sort}",
                    )
                )

    # 3. Explicit preconditions / requires (claim hypotheses & @condition hypotheses).
    seq_hyps = sequent.get("hypotheses") if isinstance(sequent.get("hypotheses"), list) else []
    hyp_names = provenance.get("hypothesis_names")
    guard_conjuncts = (
        list(conjuncts(term.guard)) if isinstance(term, Forall) and term.guard is not None else []
    )
    if seq_hyps:
        raw_top_guards: list[Any] = []
        if isinstance(term, Forall) and term.guard is not None:
            if len(seq_hyps) == 1:
                raw_top_guards = [term.guard]
            elif isinstance(term.guard, prim.LogicalAnd) and len(term.guard.children) == len(
                seq_hyps
            ):
                raw_top_guards = list(term.guard.children)
        lean_cursor = 0
        for idx, entry in enumerate(seq_hyps):
            if not (isinstance(entry, list | tuple) and len(entry) >= 2):
                continue
            hname, htext = str(entry[0]), str(entry[1])
            step = len(conjuncts(raw_top_guards[idx])) if idx < len(raw_top_guards) else 1
            mapped_lean = [
                lean_guard_hyps[pos][0]
                for pos in range(lean_cursor, min(lean_cursor + step, len(lean_guard_hyps)))
            ]
            lean_cursor += step
            ln = ", ".join(mapped_lean) if mapped_lean else None
            for one_ln in mapped_lean:
                binder_map[one_ln] = f"{hname}: {htext}"
            if own_hyps is not None and hname not in own_hyps and under_label:
                src = f"from @condition {under_label}"
            else:
                src = f"parameter {hname}"
            hypotheses.append(
                HypothesisInfo(
                    name=hname,
                    proposition=htext,
                    provenance=PROVENANCE_PRECONDITION,
                    lean_name=ln,
                    source=src,
                )
            )
    elif guard_conjuncts:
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
            hypotheses.append(
                HypothesisInfo(
                    name=hname,
                    proposition=htext,
                    provenance=PROVENANCE_PRECONDITION,
                    lean_name=ln,
                    source="claim guard",
                )
            )

    # 4. Branch / if-guards from quantified goal guards and written-proof case splits.
    goal = term.body if isinstance(term, Forall) else term
    _collect_goal_if_guards(goal, hypotheses)
    proof_info = provenance.get("proof")
    if isinstance(proof_info, dict):
        for failure in proof_info.get("failures") or ():
            if not isinstance(failure, dict):
                continue
            branch = failure.get("branch")
            if branch:
                loc = failure.get("branch_location")
                hypotheses.append(
                    HypothesisInfo(
                        name="branch",
                        proposition=str(branch),
                        provenance=PROVENANCE_BRANCH,
                        source=f"proof branch at {loc}" if loc else "proof branch",
                    )
                )

    # 5. Known lemmas and external/plugin assumptions from rests_on / provenance.
    seen_rests: set[str] = set()
    for dep_id in fact.rests_on:
        if dep_id in seen_rests:
            continue
        seen_rests.add(dep_id)
        dep_fact = ledger[dep_id] if ledger is not None and dep_id in ledger else None
        if dep_fact is not None and dep_fact.is_reading:
            continue
        if dep_fact is not None:
            dep_prov = dep_fact.provenance if isinstance(dep_fact.provenance, dict) else {}
            dep_label = dep_prov.get("label")
            classified = _classify_dependency_provenance(dep_fact)
            hypotheses.append(
                HypothesisInfo(
                    name=str(dep_label or dep_fact.owner or dep_fact.id)
                    if classified != PROVENANCE_KNOWN_LEMMA
                    else (dep_fact.owner or dep_fact.id),
                    proposition=dep_fact.statement,
                    provenance=classified,
                    source=f"from {dep_fact.id} ({dep_fact.status.value})",
                )
            )
        elif dep_id.startswith("claim:"):
            short = dep_id.split(":", 1)[1].split("@", 1)[0]
            hypotheses.append(
                HypothesisInfo(
                    name=short,
                    proposition=dep_id,
                    provenance=PROVENANCE_KNOWN_LEMMA,
                    source="external / unresolved lemma",
                )
            )
        else:
            hypotheses.append(
                HypothesisInfo(
                    name=dep_id,
                    proposition=dep_id,
                    provenance=PROVENANCE_ASSUMPTION,
                    source="external assumption",
                )
            )

    extra_assumptions = provenance.get("assumptions")
    if isinstance(extra_assumptions, str):
        extra_assumptions = [extra_assumptions]
    if isinstance(extra_assumptions, list | tuple):
        for idx, item in enumerate(extra_assumptions):
            text = render(item) if isinstance(item, prim.ExpressionNode) else str(item)
            hypotheses.append(
                HypothesisInfo(
                    name=f"assume_{idx}",
                    proposition=text,
                    provenance=PROVENANCE_ASSUMPTION,
                    source="from provenance['assumptions']",
                )
            )

    for classifier in registry.provenance_classifiers:
        extractor = getattr(classifier, "extra_hypotheses", None)
        if not callable(extractor):
            continue
        for hname, prop_item, prov_label, hsource in extractor(fact):
            text = (
                render(prop_item) if isinstance(prop_item, prim.ExpressionNode) else str(prop_item)
            )
            hypotheses.append(
                HypothesisInfo(
                    name=str(hname),
                    proposition=text,
                    provenance=str(prov_label),
                    source=str(hsource) if hsource is not None else None,
                )
            )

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
    elif isinstance(expr, prim.LogicalAnd | prim.LogicalOr):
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


# {{{ counterexample analysis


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
        violated = render(goal) if isinstance(goal, prim.ExpressionNode) else str(goal)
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

    if isinstance(expr, prim.LogicalAnd):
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

    if isinstance(expr, prim.Comparison):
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

    if isinstance(expr, prim.ExpressionNode):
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
    if not isinstance(expr, prim.ExpressionNode):
        return None
    for child in init_args(expr):
        items = child if isinstance(child, tuple) else (child,)
        for item in items:
            if isinstance(item, prim.ExpressionNode):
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

    declined = provenance.get("declined")
    if declined:
        items = declined if isinstance(declined, list | tuple) else [declined]
        for item in items:
            if str(item).strip():
                notes.append(f"declined: {item}")

    raised = provenance.get("raised")
    if raised:
        items = raised if isinstance(raised, list | tuple) else [raised]
        for item in items:
            if str(item).strip():
                notes.append(f"oracle raised: {item}")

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
        goal_text = render(raw_goal) if isinstance(raw_goal, prim.ExpressionNode) else str(raw_goal)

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
    return isinstance(proof, dict) and proof.get("closed") is False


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
