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

from lanky.ledger import Fact, Ledger, Status
from lanky.plugins import registry
from lanky.prelude import FinType, FnType, Refined, Sort, SumType
from lanky.suggest import suggestions as shape_suggestions
from lanky.terms import (
    Elementary,
    Exists,
    Forall,
    Sum,
    Var,
    conjuncts,
    evaluate,
    free_variables,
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
class HypothesisSuggestion:
    """A concrete, copy-pasteable Python fix suggestion for a missing hypothesis or guard."""

    kind: str
    expression: str
    message: str
    fix: str
    variables: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        """Single-line human-readable summary of the suggestion."""
        return f"{self.message}: {self.fix}" if self.message else self.fix

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-ready dictionary."""
        return {
            "kind": self.kind,
            "expression": self.expression,
            "message": self.message,
            "fix": self.fix,
            "variables": list(self.variables),
        }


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


def _normalize_python_sort(text: str) -> str:
    """Normalize mathematical ``Fin(n)`` notation in sort strings to Python ``Fin[n]`` syntax."""
    out: list[str] = []
    i = 0
    length = len(text)
    while i < length:
        if (
            text.startswith("Fin(", i)
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            out.append("Fin[")
            i += 4
            depth = 1
            start = i
            while i < length and depth > 0:
                ch = text[i]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            inner = _normalize_python_sort(text[start:i])
            out.append(inner)
            if i < length and text[i] == ")":
                out.append("]")
                i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _format_sort(sort: Any) -> str:
    """Format a lanky sort using Python annotation syntax (``Fin[n]``, ``Fn[Fin[n], Real]``).

    While :class:`~lanky.prelude.FinType`'s ``__str__`` renders mathematical
    notation ``Fin(n)`` for statements and ledgers, ``lanky explain`` formats
    parameters and copy-pasteable fix suggestions consistently in Python
    annotation syntax (``Fin[n]``).
    """
    if isinstance(sort, Refined):
        props = " & ".join(render(prop) for prop in sort.props)
        base = _format_sort(sort.base)
        return f"{base} & ({props})" if len(sort.props) > 1 else f"{base} & {props}"
    if isinstance(sort, FinType):
        return f"Fin[{render(sort.bound)}]"
    if isinstance(sort, FnType):
        indices, entries = sort._chain(through_refinements=False)
        parts = [_format_sort(idx) for idx in indices]
        parts.append(_format_sort(entries))
        return f"Fn[{', '.join(parts)}]"
    if isinstance(sort, SumType):
        return " + ".join(_format_sort(piece) for piece in sort.pieces)
    if isinstance(sort, Sort):
        return str(sort)
    return _normalize_python_sort(str(sort))


def _unrefined(sort: Any) -> Any:
    """Strip refinement wrappers from ``sort``."""
    while isinstance(sort, Refined):
        sort = sort.base
    return sort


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


# {{{ missing-hypothesis / guard synthesizer


def suggest_missing_hypotheses(
    fact_or_term: Any,
    *,
    types: Mapping[str, Any] | None = None,
    counterexample: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> list[HypothesisSuggestion]:
    """Analyze an open or refuted obligation and synthesize copy-pasteable Python fix suggestions.

    Handles common bound and domain gaps:

    - **Unbounded index**: ``(0 <= idx[i]) & (idx[i] < m)`` or ``arr[idx[i]]`` when
      ``idx: Fn[Fin[n], Int]`` (or scalar ``i: Int``) is unbounded -> narrow to
      ``Fin[m]`` or add ``(0 <= idx[i]) & (idx[i] < m)``.
    - **Missing positivity**: ``n - 1 >= 0``, ``n > 0``, ``m >= 1``, ``arr[0]``
      on ``Fn[Fin[n], ...]`` -> add ``n > 0`` / ``n >= 1``.
    - **Missing nonzero divisor**: ``x // d``, ``x % d``, ``x / d`` without
      ``d != 0`` -> add a hypothesis parameter ``h_d_nonzero: d != 0`` to
      ``@claim`` (or a ``@condition`` block, or refine ``d: Int & (d != 0)``).
    - **Missing upper bound**: ``i < n``, ``i + k < n``, or ``arr[i]`` on
      ``Fn[Fin[n], ...]`` where ``i: Nat`` is not bounded by ``n``.
    - **Range ordering**: ``a <= b`` / ``b - a >= 0`` / ``Fin[b - a]`` without
      an ordering hypothesis.
    - **Real domain guards**: ``log(x)`` without ``x > 0``, ``sqrt(x)`` without
      ``x >= 0``.
    """
    term: Any = fact_or_term
    prov: Mapping[str, Any] = provenance or {}
    ce: Mapping[str, Any] | None = counterexample
    scope: dict[str, Any] = dict(types or {})

    if isinstance(fact_or_term, Fact):
        term = fact_or_term.term
        prov = provenance if provenance is not None else fact_or_term.provenance
        if ce is None and isinstance(prov, Mapping):
            raw_ce = prov.get("counterexample")
            if isinstance(raw_ce, Mapping):
                ce = raw_ce
    elif hasattr(fact_or_term, "term") and hasattr(fact_or_term, "variables"):
        term = fact_or_term.term
        for vname, vsort in fact_or_term.variables:
            scope.setdefault(vname, vsort)

    if isinstance(term, Forall):
        for var, domain in term.binders:
            scope.setdefault(var.name, domain)
        guard_terms = list(conjuncts(term.guard)) if term.guard is not None else []
        goal = term.body
    else:
        guard_terms = []
        goal = term

    suggestions: list[HypothesisSuggestion] = []
    seen_keys: set[tuple[str, str]] = set()

    def add(item: HypothesisSuggestion) -> None:
        key = (item.kind, item.expression)
        if key not in seen_keys:
            seen_keys.add(key)
            suggestions.append(item)

    # 1. Written-proof fixes recorded by proofs/report.py
    if isinstance(prov, Mapping):
        proof_info = prov.get("proof")
        if isinstance(proof_info, Mapping):
            for failure in proof_info.get("failures") or ():
                if isinstance(failure, Mapping) and failure.get("fix"):
                    fix_text = str(failure["fix"])
                    add(
                        HypothesisSuggestion(
                            kind="written_proof_fix",
                            expression=fix_text,
                            message=str(failure.get("headline") or "Written proof step failed"),
                            fix=fix_text,
                        )
                    )

        # 1b. @condition suggestions recorded by check_path (_suggest_conditions)
        raw_cond_suggs = prov.get("suggestion")
        if isinstance(raw_cond_suggs, str):
            raw_cond_suggs = [raw_cond_suggs]
        if isinstance(raw_cond_suggs, list | tuple):
            for entry in raw_cond_suggs:
                text = str(entry).strip()
                if not text:
                    continue
                add(
                    HypothesisSuggestion(
                        kind="condition",
                        expression=text,
                        message="Matching @condition in this file excludes every failing draw",
                        fix=text,
                    )
                )

    if goal is None or isinstance(goal, bool):
        return suggestions

    # Collect local scopes inside quantified goals (e.g. `for i in Fin[n]`).
    goal_scope = dict(scope)
    goal_guards = list(guard_terms)
    inner_goal = goal
    while isinstance(inner_goal, Forall):
        for var, dom in inner_goal.binders:
            goal_scope[var.name] = dom
        if inner_goal.guard is not None:
            goal_guards.extend(conjuncts(inner_goal.guard))
        inner_goal = inner_goal.body

    known_in_goal = _KnownFacts(goal_scope, goal_guards)

    # 2. Division / modulo by possible zero (`d != 0`).
    _suggest_nonzero_divisors(term, goal_scope, known_in_goal, add)

    # 3. Family accesses against Fn[Fin[m], ...] (unbounded index / upper bound / positivity).
    _suggest_family_access_bounds(goal, goal_scope, known_in_goal, add)

    # 4. Goal comparisons (unbounded index checks, positivity, upper bounds, range ordering).
    _suggest_from_comparisons(inner_goal, goal_scope, known_in_goal, ce, add)

    # 5. Range ordering from Fin[b - a] domains in term.
    _suggest_fin_difference_ordering(term, goal_scope, known_in_goal, add)

    # 6. Real domain guards for log / sqrt.
    _suggest_domain_guards(term, goal_scope, known_in_goal, add)

    return suggestions


class _KnownFacts:
    """Lightweight syntactic summary of facts already established by types & hypotheses."""

    def __init__(self, scope: Mapping[str, Any], guards: Sequence[Any]) -> None:
        self.scope = dict(scope)
        self.nonzero: set[str] = set()
        self.positive: set[str] = set()
        self.nonneg: set[str] = set()
        self.upper_bounds: set[tuple[str, str]] = set()  # (expr_str, bound_str) for expr < bound
        self.le_pairs: set[tuple[str, str]] = set()  # (a_str, b_str) for a <= b
        self.lt_pairs: set[tuple[str, str]] = set()  # (a_str, b_str) for a < b
        self.lower_min: dict[str, int] = {}  # var -> minimum known integer value
        self.bounded_families: set[tuple[str, str]] = set()  # (family_name, bound_str)
        self.nonneg_families: set[str] = set()

        for name, sort in self.scope.items():
            self._absorb_sort(name, sort)
        for guard in guards:
            self._absorb_prop(guard)

    def _absorb_sort(self, name: str, sort: Any) -> None:
        current = sort
        while isinstance(current, Refined):
            for prop in current.props:
                self._absorb_prop(prop)
            current = current.base
        if isinstance(current, Sort) and current.name == "Nat":
            self.nonneg.add(name)
            self.lower_min[name] = max(self.lower_min.get(name, -10**9), 0)
        elif isinstance(current, FinType):
            bound_str = render(current.bound)
            self.nonneg.add(name)
            self.lower_min[name] = max(self.lower_min.get(name, -10**9), 0)
            self.upper_bounds.add((name, bound_str))
            self.lt_pairs.add((name, bound_str))
            self.le_pairs.add((name, bound_str))
        elif isinstance(current, FnType):
            entries = _unrefined(current.entries)
            if isinstance(entries, FinType):
                self.bounded_families.add((name, render(entries.bound)))

    def _absorb_prop(self, prop: Any) -> None:
        if isinstance(prop, Forall):
            self._absorb_prop(prop.body)
            return
        if isinstance(prop, prim.LogicalAnd):
            for child in prop.children:
                self._absorb_prop(child)
            return
        if not isinstance(prop, prim.Comparison):
            return
        left, op, right = prop.left, prop.operator, prop.right
        # Normalize > and >= into < and <=
        if op == ">":
            left, right, op = right, left, "<"
        elif op == ">=":
            left, right, op = right, left, "<="

        l_str, r_str = render(left), render(right)
        if op == "!=":
            if _is_zero_lit(right):
                self.nonzero.add(l_str)
            elif _is_zero_lit(left):
                self.nonzero.add(r_str)
        elif op == "<":
            self.lt_pairs.add((l_str, r_str))
            self.le_pairs.add((l_str, r_str))
            self.upper_bounds.add((l_str, r_str))
            fam, _ = _application_spine(left)
            if fam is not None:
                self.bounded_families.add((fam, r_str))
            if _is_zero_lit(left):
                self.positive.add(r_str)
                self.nonneg.add(r_str)
                self.nonzero.add(r_str)
                self.lower_min[r_str] = max(self.lower_min.get(r_str, -10**9), 1)
            elif _is_zero_lit(right):
                self.nonzero.add(l_str)
            elif _int_literal(left) is not None:
                val = _int_literal(left)
                assert val is not None
                self.lower_min[r_str] = max(self.lower_min.get(r_str, -10**9), val + 1)
                if val >= 0:
                    self.positive.add(r_str)
                    self.nonneg.add(r_str)
                    self.nonzero.add(r_str)
        elif op == "<=":
            self.le_pairs.add((l_str, r_str))
            if _is_zero_lit(left):
                self.nonneg.add(r_str)
                self.lower_min[r_str] = max(self.lower_min.get(r_str, -10**9), 0)
                fam, _ = _application_spine(right)
                if fam is not None:
                    self.nonneg_families.add(fam)
            elif _int_literal(left) is not None:
                val = _int_literal(left)
                assert val is not None
                self.lower_min[r_str] = max(self.lower_min.get(r_str, -10**9), val)
                if val >= 1:
                    self.positive.add(r_str)
                    self.nonneg.add(r_str)
                    self.nonzero.add(r_str)
            # Detect x <= bound - 1  ==>  x < bound
            base, offset = _var_plus_const(right)
            if base is not None and offset == -1:
                self.upper_bounds.add((l_str, base))
                self.lt_pairs.add((l_str, base))
                fam, _ = _application_spine(left)
                if fam is not None:
                    self.bounded_families.add((fam, base))

    def is_nonzero(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val != 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr != 0
        text = render(expr)
        if text in self.nonzero or text in self.positive:
            return True
        # n + k with n >= 0 and k > 0 is always positive
        base, offset = _var_plus_const(expr)
        if base is not None and offset > 0 and self.is_nonneg_name(base):
            return True
        return False

    def is_positive(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val > 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr > 0
        text = render(expr)
        if text in self.positive or self.lower_min.get(text, -10**9) >= 1:
            return True
        base, offset = _var_plus_const(expr)
        if base is not None and offset > 0 and self.is_nonneg_name(base):
            return True
        return False

    def is_nonneg(self, expr: Any) -> bool:
        val = _int_literal(expr)
        if val is not None:
            return val >= 0
        if isinstance(expr, float | Fraction) and not isinstance(expr, bool):
            return expr >= 0
        text = render(expr)
        if self.is_nonneg_name(text):
            return True
        base, offset = _var_plus_const(expr)
        if base is not None and offset >= 0 and self.is_nonneg_name(base):
            return True
        fam, _ = _application_spine(expr)
        if fam is not None:
            if fam in self.nonneg_families:
                return True
            if fam in self.scope:
                fsort = _unrefined(self.scope[fam])
                if isinstance(fsort, FnType):
                    entries = _unrefined(fsort.entries)
                    if isinstance(entries, FinType) or (
                        isinstance(entries, Sort) and entries.name == "Nat"
                    ):
                        return True
        return False

    def is_nonneg_name(self, name: str) -> bool:
        return name in self.nonneg or name in self.positive or self.lower_min.get(name, -1) >= 0

    def is_lt(self, expr: Any, bound: Any) -> bool:
        e_str, b_str = render(expr), render(bound)
        if (e_str, b_str) in self.upper_bounds or (e_str, b_str) in self.lt_pairs:
            return True
        # e < b holds if e is literal c >= 0 and b >= c + 1, or b = x + k with k > c and x >= 0
        e_val = _int_literal(expr)
        b_val = _int_literal(bound)
        if e_val is not None and b_val is not None:
            return e_val < b_val
        if e_val is not None and e_val >= 0:
            if self.lower_min.get(b_str, -10**9) > e_val:
                return True
            b_base, b_off = _var_plus_const(bound)
            if b_base is not None and b_off > e_val and self.is_nonneg_name(b_base):
                return True
        # i + k < n + m when i < n and k <= m
        e_base, e_off = _var_plus_const(expr)
        b_base, b_off = _var_plus_const(bound)
        if e_base is not None:
            if (e_base, b_str) in self.upper_bounds and e_off <= 0:
                return True
            if b_base is not None and (e_base, b_base) in self.upper_bounds and e_off <= b_off:
                return True
        fam, _ = _application_spine(expr)
        if fam is not None and (fam, b_str) in self.bounded_families:
            return True
        return False

    def is_le(self, a: Any, b: Any) -> bool:
        a_str, b_str = render(a), render(b)
        if a_str == b_str:
            return True
        if (a_str, b_str) in self.le_pairs or (a_str, b_str) in self.lt_pairs:
            return True
        a_val = _int_literal(a)
        b_val = _int_literal(b)
        if a_val is not None and b_val is not None:
            return a_val <= b_val
        if a_val is not None:
            if self.lower_min.get(b_str, -10**9) >= a_val:
                return True
            b_base, b_off = _var_plus_const(b)
            if b_base is not None and b_off >= a_val and self.is_nonneg_name(b_base):
                return True
        return self.is_lt(a, b)


def _walk_nodes(expr: Any) -> list[Any]:
    """Return every sub-expression / domain node reachable from ``expr``."""
    out: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        out.append(node)
        if isinstance(node, Forall | Exists | Sum):
            stack.append(node.body)
            if node.guard is not None:
                stack.append(node.guard)
            for _v, dom in node.binders:
                stack.append(dom)
        elif isinstance(node, Refined):
            stack.append(node.base)
            stack.extend(node.props)
        elif isinstance(node, FnType):
            stack.extend((node.domain, node.codomain))
        elif isinstance(node, FinType):
            stack.append(node.bound)
        elif isinstance(node, prim.ExpressionNode):
            for child in init_args(node):
                if isinstance(child, tuple):
                    stack.extend(child)
                else:
                    stack.append(child)
    return out


def _suggest_nonzero_divisors(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``d != 0`` guards for divisions/remainders whose divisor may be zero."""
    for node in _walk_nodes(term):
        if not isinstance(node, prim.FloorDiv | prim.Remainder | prim.Quotient):
            continue
        denom = node.denominator
        if known.is_nonzero(denom):
            continue
        d_str = render(denom)
        expr_vars = tuple(sorted(free_variables(denom)))
        refine_hint = ""
        if isinstance(denom, prim.Variable) and denom.name in scope:
            sort_str = _format_sort(scope[denom.name])
            refine_hint = f", or refine `{denom.name}: {sort_str} & ({d_str} != 0)`"
        h_name = f"h_{denom.name}_nonzero" if isinstance(denom, prim.Variable) else "h_nonzero"
        add(
            HypothesisSuggestion(
                kind="nonzero_divisor",
                expression=f"{d_str} != 0",
                message=f"Divisor `{d_str}` may be zero in `{render(node)}`",
                fix=(
                    f"Add hypothesis `{h_name}: {d_str} != 0` to `@claim` "
                    f"(or a `@condition` block){refine_hint}"
                ),
                variables=expr_vars,
            )
        )


def _suggest_family_access_bounds(
    goal: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest narrowing or preconditions when a family is indexed outside its declared ``Fin``."""
    for node in _walk_nodes(goal):
        fam_name, args = _application_spine(node)
        if fam_name is None or fam_name not in scope:
            continue
        fsort = _unrefined(scope[fam_name])
        if not isinstance(fsort, FnType):
            continue
        for arg, idx_domain in zip(args, fsort.indices, strict=False):
            raw_dom = _unrefined(idx_domain)
            if not isinstance(raw_dom, FinType):
                continue
            bound = raw_dom.bound
            bound_str = render(bound)

            # Case A: Indexing by a constant c >= 0 (e.g. a[0] on Fn[Fin[n], ...]) -> need n > c
            c_val = _int_literal(arg)
            if c_val is not None and c_val >= 0:
                if not known.is_lt(arg, bound):
                    if c_val == 0:
                        _emit_positivity(bound, scope, add, context=f"for `{render(node)}`")
                    else:
                        b_vars = tuple(sorted(free_variables(bound)))
                        add(
                            HypothesisSuggestion(
                                kind="positivity",
                                expression=f"{bound_str} > {c_val}",
                                message=(
                                    f"Access `{render(node)}` requires `{bound_str} > {c_val}` "
                                    f"(i.e. `{bound_str} >= {c_val + 1}`)"
                                ),
                                fix=(
                                    f"Add precondition `h_size: {bound_str} > {c_val}` "
                                    f"(or `{bound_str} >= {c_val + 1}`)"
                                ),
                                variables=b_vars,
                            )
                        )
                continue

            # Case B: Indexing by another family `idx[i]` where `idx: Fn[..., Int|Nat]`
            inner_fam, _inner_args = _application_spine(arg)
            if inner_fam is not None and inner_fam in scope:
                if not (known.is_nonneg(arg) and known.is_lt(arg, bound)):
                    _emit_unbounded_index_family(inner_fam, arg, bound, scope, add)
                continue

            # Case C: Indexing by scalar variable `i` or affine `i + k`
            if isinstance(arg, prim.Variable) and arg.name in scope:
                var_sort = _unrefined(scope[arg.name])
                if isinstance(var_sort, Sort) and var_sort.name == "Int":
                    if not (known.is_nonneg(arg) and known.is_lt(arg, bound)):
                        _emit_unbounded_scalar_index(arg.name, bound, scope, add)
                elif not known.is_lt(arg, bound):
                    _emit_upper_bound(arg, bound, scope, add, array_name=fam_name)
                continue

            if not known.is_lt(arg, bound):
                _emit_upper_bound(arg, bound, scope, add, array_name=fam_name)


def _suggest_from_comparisons(
    goal: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    counterexample: Mapping[str, Any] | None,
    add: Any,
) -> None:
    """Analyze comparison obligations in ``goal`` to synthesize missing guards."""
    parts = list(conjuncts(goal))

    # Track per-expression lower (0 <= e) and upper (e < m) bounds demanded by the goal
    # so `0 <= idx[i]` + `idx[i] < m` combines into one crisp unbounded-index suggestion!
    demanded_nonneg: dict[str, Any] = {}
    demanded_upper: dict[str, tuple[Any, Any]] = {}  # expr_str -> (expr, bound)
    other_comparisons: list[prim.Comparison] = []

    for part in parts:
        if not isinstance(part, prim.Comparison):
            continue
        left, op, right = part.left, part.operator, part.right
        if op == ">":
            left, right, op = right, left, "<"
        elif op == ">=":
            left, right, op = right, left, "<="

        # 0 <= e
        if op == "<=" and _is_zero_lit(left):
            # Check for `0 <= n - k` (i.e. `n - k >= 0`) -> positivity / ordering!
            var_name, offset = _var_plus_const(right)
            if var_name is not None and offset < 0:
                needed = -offset
                if not known.is_le(needed, Var(var_name)):
                    _emit_positivity(
                        Var(var_name),
                        scope,
                        add,
                        min_value=needed,
                        context=f"for `{render(part)}`",
                    )
                continue
            # Check for `0 <= b - a` (i.e. `b - a >= 0`) -> ordering `a <= b`!
            diff = _difference_pair(right)
            if (
                diff is not None
                and _is_scalar_order_operand(diff[0])
                and _is_scalar_order_operand(diff[1])
            ):
                hi, lo = diff
                if not known.is_le(lo, hi):
                    _emit_range_ordering(lo, hi, strict=False, add=add)
                continue
            demanded_nonneg[render(right)] = right
            continue

        # 0 < e  or  1 <= e
        if (op == "<" and _is_zero_lit(left)) or (op == "<=" and _int_literal(left) == 1):
            if not known.is_positive(right):
                _emit_positivity(right, scope, add, context=f"for `{render(part)}`")
            continue

        # k <= e for integer literal k >= 2
        if op == "<=" and _int_literal(left) is not None and _int_literal(left) >= 2:
            k = _int_literal(left)
            assert k is not None
            if not known.is_le(left, right):
                _emit_positivity(right, scope, add, min_value=k, context=f"for `{render(part)}`")
            continue

        # e < bound  (or e <= bound - 1)
        if op == "<":
            if not known.is_lt(left, right):
                demanded_upper[render(left)] = (left, right)
            continue

        if op == "<=":
            b_base, b_off = _var_plus_const(right)
            if b_base is not None and b_off == -1:
                bound_expr = Var(b_base)
                if not known.is_lt(left, bound_expr):
                    demanded_upper[render(left)] = (left, bound_expr)
                continue
            other_comparisons.append(prim.Comparison(left, op, right))
            continue

        if op == "!=" and (_is_zero_lit(left) or _is_zero_lit(right)):
            target = right if _is_zero_lit(left) else left
            if not known.is_nonzero(target):
                t_str = render(target)
                add(
                    HypothesisSuggestion(
                        kind="nonzero_divisor",
                        expression=f"{t_str} != 0",
                        message=f"Expression `{t_str}` is not guaranteed nonzero",
                        fix=(
                            f"Add hypothesis `h_nonzero: {t_str} != 0` to `@claim` "
                            f"(or a `@condition` block)"
                        ),
                        variables=tuple(sorted(free_variables(target))),
                    )
                )

    # Emit combined unbounded-index / upper-bound suggestions.
    handled_nonneg: set[str] = set()
    for expr_str, (expr, bound) in demanded_upper.items():
        fam, _ = _application_spine(expr)
        if fam is not None and fam in scope:
            _emit_unbounded_index_family(fam, expr, bound, scope, add)
            handled_nonneg.add(expr_str)
            continue
        if isinstance(expr, prim.Variable) and expr.name in scope:
            vsort = _unrefined(scope[expr.name])
            if isinstance(vsort, Sort) and vsort.name == "Int":
                _emit_unbounded_scalar_index(expr.name, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
            if isinstance(vsort, Sort) and vsort.name == "Nat":
                # If bound is another parameter and `expr` looks like an index or bound
                _emit_upper_bound(expr, bound, scope, add)
                handled_nonneg.add(expr_str)
                continue
        # Otherwise check if it's a general ordering a < b between two variables
        if isinstance(expr, prim.Variable) and isinstance(bound, prim.Variable):
            _emit_range_ordering(expr, bound, strict=True, add=add)
        else:
            _emit_upper_bound(expr, bound, scope, add)

    for expr_str, expr in demanded_nonneg.items():
        if expr_str in handled_nonneg or known.is_nonneg(expr):
            continue
        fam, _ = _application_spine(expr)
        if fam is not None and fam in scope:
            fsort = _unrefined(scope[fam])
            if isinstance(fsort, FnType) and isinstance(_unrefined(fsort.entries), Sort):
                old_sort = _format_sort(scope[fam])
                new_sort = _replace_fn_entries(fsort, "Nat")
                add(
                    HypothesisSuggestion(
                        kind="unbounded_index",
                        expression=f"0 <= {expr_str}",
                        message=f"Family `{fam}` has signed codomain (`{old_sort}`)",
                        fix=(
                            f"Narrow `{fam}` from `{old_sort}` to `{new_sort}`, "
                            f"or add precondition `0 <= {expr_str}`"
                        ),
                        variables=(fam,),
                    )
                )
                continue
        if isinstance(expr, prim.Variable) and expr.name in scope:
            vsort = _unrefined(scope[expr.name])
            if isinstance(vsort, Sort) and vsort.name == "Int":
                add(
                    HypothesisSuggestion(
                        kind="positivity",
                        expression=f"{expr.name} >= 0",
                        message=f"Parameter `{expr.name}` has sort `Int` (may be negative)",
                        fix=(
                            f"Narrow `{expr.name}` from `Int` to `Nat`, "
                            f"or add precondition `h_{expr.name}: {expr.name} >= 0`"
                        ),
                        variables=(expr.name,),
                    )
                )

    for comp in other_comparisons:
        if not known.is_le(comp.left, comp.right):
            if _is_scalar_order_operand(comp.left) and _is_scalar_order_operand(comp.right):
                _emit_range_ordering(comp.left, comp.right, strict=False, add=add)

    # Counterexample-guided positivity hint (e.g. Nat parameter == 0 in counterexample
    # and goal mentions `n - 1` or `Fin[n]` or similar).
    if counterexample:
        for name, val in counterexample.items():
            if val == 0 and name in scope:
                vsort = _unrefined(scope[name])
                if isinstance(vsort, Sort) and vsort.name == "Nat":
                    if not known.is_positive(Var(name)) and _mentions_minus_one(goal, name):
                        _emit_positivity(
                            Var(name),
                            scope,
                            add,
                            context="counterexample fails at 0",
                        )


def _suggest_fin_difference_ordering(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``a <= b`` when ``Fin[b - a]`` appears without an ordering hypothesis."""
    for node in _walk_nodes(term):
        if isinstance(node, FinType):
            diff = _difference_pair(node.bound)
            if diff is not None:
                hi, lo = diff
                if not known.is_le(lo, hi):
                    _emit_range_ordering(lo, hi, strict=False, add=add)


def _suggest_domain_guards(
    term: Any,
    scope: Mapping[str, Any],
    known: _KnownFacts,
    add: Any,
) -> None:
    """Suggest ``x > 0`` for ``log(x)`` and ``x >= 0`` for ``sqrt(x)`` when unguarded."""
    for node in _walk_nodes(term):
        if not isinstance(node, Elementary):
            continue
        arg = node.argument
        arg_str = render(arg)
        if node.function == "log" and not known.is_positive(arg):
            add(
                HypothesisSuggestion(
                    kind="domain_guard",
                    expression=f"{arg_str} > 0",
                    message=f"`log({arg_str})` requires a positive argument",
                    fix=(
                        f"Add domain hypothesis `h_log: {arg_str} > 0` to `@claim` "
                        f"(or a `@condition` block)"
                    ),
                    variables=tuple(sorted(free_variables(arg))),
                )
            )
        elif node.function == "sqrt" and not known.is_nonneg(arg):
            add(
                HypothesisSuggestion(
                    kind="domain_guard",
                    expression=f"{arg_str} >= 0",
                    message=f"`sqrt({arg_str})` requires a non-negative argument",
                    fix=(
                        f"Add domain hypothesis `h_sqrt: {arg_str} >= 0` to `@claim` "
                        f"(or a `@condition` block)"
                    ),
                    variables=tuple(sorted(free_variables(arg))),
                )
            )


def _emit_unbounded_index_family(
    fam_name: str,
    access_expr: Any,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
) -> None:
    """Emit a suggestion narrowing ``idx: Fn[..., Int|Nat]`` to ``Fn[..., Fin[m]]``."""
    raw_sort = scope.get(fam_name)
    fsort = _unrefined(raw_sort)
    bound_str = render(bound)
    access_str = render(access_expr)
    if not isinstance(fsort, FnType):
        return
    entries = _unrefined(fsort.entries)
    if isinstance(entries, FinType) and render(entries.bound) == bound_str:
        return
    old_sort = _format_sort(raw_sort)
    new_sort = _replace_fn_entries(fsort, f"Fin[{bound_str}]")
    vars_involved = tuple(dict.fromkeys((fam_name, *sorted(free_variables(bound)))))
    add(
        HypothesisSuggestion(
            kind="unbounded_index",
            expression=f"(0 <= {access_str}) & ({access_str} < {bound_str})",
            message=f"Index family `{fam_name}` ({old_sort}) is not bounded by `{bound_str}`",
            fix=(
                f"Narrow `{fam_name}` from `{old_sort}` to `{new_sort}`, "
                f"or add precondition `(0 <= {access_str}) & ({access_str} < {bound_str})`"
            ),
            variables=vars_involved,
        )
    )


def _emit_unbounded_scalar_index(
    var_name: str,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
) -> None:
    """Emit a suggestion narrowing ``i: Int`` to ``Fin[n]`` or adding ``0 <= i < n``."""
    bound_str = render(bound)
    vars_involved = tuple(dict.fromkeys((var_name, *sorted(free_variables(bound)))))
    add(
        HypothesisSuggestion(
            kind="unbounded_index",
            expression=f"0 <= {var_name} < {bound_str}",
            message=(
                f"Index `{var_name}` has unbounded sort `Int` "
                f"(needs `0 <= {var_name} < {bound_str}`)"
            ),
            fix=(
                f"Narrow `{var_name}` from `Int` to `Fin[{bound_str}]`, "
                f"or add precondition `h_{var_name}: (0 <= {var_name}) & "
                f"({var_name} < {bound_str})` (i.e. `0 <= {var_name} < {bound_str}`)"
            ),
            variables=vars_involved,
        )
    )


def _emit_upper_bound(
    expr: Any,
    bound: Any,
    scope: Mapping[str, Any],
    add: Any,
    *,
    array_name: str | None = None,
) -> None:
    """Emit a suggestion adding an upper-bound precondition ``expr < bound``."""
    expr_str = render(expr)
    bound_str = render(bound)
    vars_involved = tuple(sorted(free_variables(expr) | free_variables(bound)))
    if isinstance(expr, prim.Variable) and expr.name in scope:
        vsort = _unrefined(scope[expr.name])
        if isinstance(vsort, Sort) and vsort.name == "Nat":
            add(
                HypothesisSuggestion(
                    kind="upper_bound",
                    expression=f"{expr_str} < {bound_str}",
                    message=(
                        f"Index `{expr_str}` (`Nat`) lacks upper bound "
                        f"`{expr_str} < {bound_str}`"
                    ),
                    fix=(
                        f"Narrow `{expr_str}` from `Nat` to `Fin[{bound_str}]`, "
                        f"or add hypothesis `h_{expr.name}: {expr_str} < {bound_str}` to `@claim`"
                    ),
                    variables=vars_involved,
                )
            )
            return
    context = f" for `{array_name}[{expr_str}]`" if array_name else ""
    add(
        HypothesisSuggestion(
            kind="upper_bound",
            expression=f"{expr_str} < {bound_str}",
            message=f"Missing upper bound `{expr_str} < {bound_str}`{context}",
            fix=f"Add upper-bound hypothesis `h_bound: {expr_str} < {bound_str}` to `@claim`",
            variables=vars_involved,
        )
    )


def _emit_positivity(
    target: Any,
    scope: Mapping[str, Any],
    add: Any,
    *,
    min_value: int = 1,
    context: str = "",
) -> None:
    """Emit a positivity / lower-bound guard suggestion (``n > 0`` / ``n >= 1``)."""
    t_str = render(target)
    vars_involved = tuple(sorted(free_variables(target)))
    ctx_suffix = f" ({context})" if context else ""
    if min_value == 1:
        expr_str = f"{t_str} > 0"
        h_name = f"h_{target.name}_pos" if isinstance(target, prim.Variable) else "h_pos"
        refine = ""
        if isinstance(target, prim.Variable) and target.name in scope:
            sort_str = _format_sort(scope[target.name])
            refine = f" / refine `{target.name}: {sort_str} & ({t_str} > 0)`"
        add(
            HypothesisSuggestion(
                kind="positivity",
                expression=expr_str,
                message=f"`{t_str}` is not guaranteed positive{ctx_suffix}",
                fix=(
                    f"Add positivity hypothesis `{h_name}: {t_str} > 0` (or `{t_str} >= 1`) "
                    f"to `@claim`{refine}"
                ),
                variables=vars_involved,
            )
        )
    else:
        expr_str = f"{t_str} >= {min_value}"
        h_name = f"h_{target.name}" if isinstance(target, prim.Variable) else "h_min"
        add(
            HypothesisSuggestion(
                kind="positivity",
                expression=expr_str,
                message=f"`{t_str}` is not guaranteed >= {min_value}{ctx_suffix}",
                fix=f"Add hypothesis `{h_name}: {t_str} >= {min_value}` to `@claim`",
                variables=vars_involved,
            )
        )


def _emit_range_ordering(lo: Any, hi: Any, *, strict: bool, add: Any) -> None:
    """Emit a range-ordering suggestion (``a <= b`` or ``a < b``)."""
    op = "<" if strict else "<="
    lo_str, hi_str = render(lo), render(hi)
    vars_involved = tuple(sorted(free_variables(lo) | free_variables(hi)))
    add(
        HypothesisSuggestion(
            kind="range_ordering",
            expression=f"{lo_str} {op} {hi_str}",
            message=f"Ordering `{lo_str} {op} {hi_str}` is not guaranteed by the hypotheses",
            fix=f"Add ordering hypothesis `h_order: {lo_str} {op} {hi_str}` to `@claim`",
            variables=vars_involved,
        )
    )


def _replace_fn_entries(fsort: FnType, new_entry: str) -> str:
    """Format ``fsort`` with its final entry type replaced by ``new_entry``."""
    indices, _entries = fsort._chain(through_refinements=False)
    parts = [_format_sort(idx) for idx in indices]
    parts.append(new_entry)
    return f"Fn[{', '.join(parts)}]"


def _application_spine(term: Any) -> tuple[str | None, tuple[Any, ...]]:
    """Return ``(family_name, args)`` for ``f[i, j]`` or ``f(i)(j)``; ``(None, ())`` else."""
    arguments: list[Any] = []
    node = term
    while isinstance(node, prim.Call | prim.Subscript):
        if isinstance(node, prim.Subscript):
            index = node.index
            arguments[:0] = list(index) if isinstance(index, tuple) else [index]
            node = node.aggregate
        else:
            arguments[:0] = list(node.parameters)
            node = node.function
    if isinstance(node, prim.Variable) and arguments:
        return node.name, tuple(arguments)
    return None, ()


def _int_literal(expr: Any) -> int | None:
    """Return integer value if ``expr`` is an integer literal (not ``bool``)."""
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return expr
    if isinstance(expr, Fraction) and expr.denominator == 1:
        return int(expr)
    return None


def _is_zero_lit(expr: Any) -> bool:
    """Whether ``expr`` is the numeric literal ``0``."""
    if isinstance(expr, bool):
        return False
    return isinstance(expr, int | float | Fraction) and expr == 0


def _is_scalar_order_operand(expr: Any) -> bool:
    """Whether ``expr`` is a simple scalar/affine bound (not a family application or sum)."""
    if isinstance(expr, prim.Variable):
        return True
    name, _offset = _var_plus_const(expr)
    return name is not None


def _var_plus_const(expr: Any) -> tuple[str | None, int]:
    """Recognize ``v`` or ``v + c`` / ``v - c`` for a variable ``v`` and integer ``c``."""
    if isinstance(expr, prim.Variable):
        return expr.name, 0
    if isinstance(expr, prim.Sum) and len(expr.children) == 2:
        a, b = expr.children
        if isinstance(a, prim.Variable) and _int_literal(b) is not None:
            return a.name, int(_int_literal(b))  # type: ignore[arg-type]
        if isinstance(b, prim.Variable) and _int_literal(a) is not None:
            return b.name, int(_int_literal(a))  # type: ignore[arg-type]
    return None, 0


def _difference_pair(expr: Any) -> tuple[Any, Any] | None:
    """Recognize ``b - a`` (pymbolic ``Sum((b, Product((-1, a))))``) -> ``(b, a)``."""
    if not isinstance(expr, prim.Sum) or len(expr.children) != 2:
        return None
    c0, c1 = expr.children
    neg0 = _negated(c0)
    neg1 = _negated(c1)
    if neg1 is not None and neg0 is None and _int_literal(neg1) is None:
        return c0, neg1
    if neg0 is not None and neg1 is None and _int_literal(neg0) is None:
        return c1, neg0
    return None


def _negated(expr: Any) -> Any | None:
    """Return ``x`` if ``expr`` is ``-x`` (``Product((-1, x))``), else ``None``."""
    if isinstance(expr, prim.Product) and len(expr.children) == 2:
        a, b = expr.children
        if _int_literal(a) == -1:
            return b
        if _int_literal(b) == -1:
            return a
    return None


def _mentions_minus_one(expr: Any, var_name: str) -> bool:
    """Whether ``expr`` contains ``var_name - k`` for some positive ``k``."""
    for node in _walk_nodes(expr):
        name, offset = _var_plus_const(node)
        if name == var_name and offset < 0:
            return True
    return False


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


def explain_file(
    path: str | Path,
    *,
    fact: str | int | None = None,
    all_facts: bool = False,
    verbose: bool = False,
) -> list[FactExplanation]:
    """Check ``path`` using :func:`lanky.check.check_path` and explain matching facts.

    Args:
        path: Python file containing lanky claims or plugin facts.
        fact: Optional selector (owner name, fact id, provenance label, or
            0-based index). When omitted, explains all non-proved facts (or all
            facts when ``all_facts=True``).
        all_facts: Include proved facts when ``fact`` is omitted.
        verbose: Pass ``verbose=True`` through to :func:`lanky.check.check_path`.

    Returns:
        A list of :class:`FactExplanation` objects in ledger order.
    """
    from lanky.check import check_path

    ledger = check_path(path, verbose=verbose)
    selected = select_facts(ledger, fact=fact, all_facts=all_facts)
    return [explain_fact(entry, ledger=ledger) for entry in selected]


# }}}
