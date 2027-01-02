"""Plugin proof obligations checked by Lean, part by part, with untrusted solver hints.

A fact term exposes an :class:`Obligation` via ``lean_obligation()``, composed of independent
:class:`Part` terms with optional :class:`Hints` (instances, existential witnesses, case splits,
applications, rewrites, nonlinear product/quotient/ring hints, or a screened tactic script) or
a :class:`Counterexample` checked via :func:`negation_source`.
"""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any

from lanky._obligations_types import (  # noqa: F401
    _SCRIPT_NAMES,
    Application,
    Counterexample,
    Hints,
    Instance,
    Obligation,
    Part,
    Piece,
    Product,
    Quotient,
    Rewrite,
    obligation_of,
)
from lanky._term_ops import unrefined as _unrefined
from lanky.audit import audit_lines
from lanky.backends.lean._obligations_scripts import (  # noqa: F401
    _RING_LEMMAS,
    _WRITTEN_OUT,
    _absolute_value_attempts,
    _absolute_values,
    _application_line,
    _argument,
    _condition_dischargers,
    _congruence_chain,
    _congruence_lines,
    _counted,
    _discharged_instance_line,
    _disjunct_list,
    _disjuncts,
    _form,
    _guard_hypothesis,
    _hypothesis_names,
    _instance_line,
    _multiplied_attempt,
    _named_hypothesis_call,
    _navigation,
    _pieces_lines,
    _product_line,
    _quotient_lines,
    _rewrite_line,
    _rewrite_lines,
    _script_text,
    _sum_hints,
    _universal_hypothesis,
    _value,
    _witness_lines,
    hints_witness_only,
)
from lanky.lean import (
    LeanStatement,
    UnsupportedTerm,
    dialect,
    domain_guards,
    is_natural,
    render_term,
    statement_of,
)
from lanky.prelude import FnType, Int
from lanky.terms import Exists, Forall, LogicalOr

__all__ = [
    "Application",
    "Counterexample",
    "Hints",
    "Instance",
    "Obligation",
    "Part",
    "Piece",
    "Product",
    "Quotient",
    "Rewrite",
    "attempts",
    "negation_source",
    "obligation_of",
    "part_statement",
    "theorem_name",
]


def part_statement(
    part: Part, name: str, restated: Mapping[int, str] | None = None
) -> LeanStatement:
    """Print ``part.term`` as a Lean theorem named ``name``."""
    return statement_of(
        part.term,
        name,
        mathlib=bool(getattr(part, "mathlib", False)),
        restated=restated,
    )


def attempts(part: Part, statement: LeanStatement) -> list[tuple[str, str]]:
    """Return ``(how, tactic)`` scripts to try on ``part``, starting with plain ``omega``."""
    out: list[tuple[str, str]] = []
    goal = statement.goal_term
    if goal is True:
        # a claim with nothing at stake, the writes of a statement with one
        # instance: omega has no arithmetic to work on
        return [("trivial", "trivial")]
    if any(term is False for term in statement.hypothesis_terms):
        # a hypothesis that is false as written, a class of pairs the source
        # never runs in that order: omega reads arithmetic, not False
        return [("a hypothesis is False", "contradiction")]
    intro = "intros\n" if isinstance(goal, Forall) else ""
    mathlib = bool(getattr(part, "mathlib", False))
    # a part about reals is closed by linarith, an integer one by omega
    closer = "linarith" if mathlib else "omega"
    if not isinstance(goal, Exists) and not (
        hints_witness_only(part) and isinstance(goal, LogicalOr)
    ):
        out.append(("omega", f"{intro}omega"))
    if mathlib:
        out += _absolute_value_attempts(statement, intro)
    hints = part.hints
    script = getattr(hints, "script", "")
    if script:
        try:
            out.append(("the script the plugin wrote", _script_text(statement, part, script)))
        except UnsupportedTerm:
            pass
    if not hints:
        if mathlib and not isinstance(goal, Exists):
            out.append(("linarith", f"{intro}linarith"))
        return out
    rewrites: list[str] = []
    for rewrite in getattr(hints, "rewrites", ()):
        if not isinstance(rewrite, Application):
            # a step of the unfolding script below, not an identity
            continue
        try:
            rewrites.append(_rewrite_line(statement, part, rewrite))
        except UnsupportedTerm:
            continue
    for application in getattr(hints, "applications", ()):
        try:
            line = _application_line(statement, part, application)
        except UnsupportedTerm:
            continue
        rest = "first | assumption | omega" + (" | linarith" if mathlib else "")
        if rewrites:
            # the identities first, which make the goal what the theorem concludes
            identities = "identity" if len(rewrites) == 1 else "identities"
            script = "\n".join(["intros", *rewrites, line, f"all_goals {rest}"])
            out.append((f"rewritten by the {identities}, the theorem applied", script))
        else:
            out.append(("the theorem applied", f"intros\n{line}\nall_goals {rest}"))
        if mathlib:
            # ``apply`` unifies the conclusion's numerals with the goal's, and
            # ``↑(1 : ℤ)`` is not ``(1 : ℂ)`` to it: rewrite the goal by the
            # theorem instead, and leave the numerals to norm_num
            by_theorem = "rw [" + line.removeprefix("apply ") + "]"
            to_nat = statement.qualified("Int.toNat")
            closers = f"{rest} | (norm_num [{to_nat}]; done)"
            script = "\n".join(["intros", *rewrites, by_theorem, f"all_goals {closers}"])
            what = "the theorem" if not rewrites else f"the {identities} and the theorem"
            out.append((f"rewritten by {what}", script))
    steps = [step for step in getattr(hints, "rewrites", ()) if isinstance(step, Rewrite)]
    if steps:
        try:
            script = _rewrite_lines(statement, part, steps)
        except UnsupportedTerm:
            script = []
        if script:
            if isinstance(goal, Forall):
                from lanky.lean import _goal_intro

                with dialect(mathlib):
                    names = _goal_intro(statement)[0]
                script = [f"intro {' '.join(names)}", *script]
            how = "the equations rewritten with, in order, then " + (
                "ring" if mathlib else "omega"
            )
            out.append((how, "\n".join(script)))
    lines: list[str] = []
    said: list[str] = []
    instances: list[str] = []
    usable: list[Instance] = []
    for instance in hints.instances:
        # an instance that cannot be written is dropped, and the others kept
        try:
            if mathlib:
                line = _discharged_instance_line(statement, part, instance, len(instances))
            else:
                line = _instance_line(statement, part, instance, len(instances))
        except UnsupportedTerm:
            continue
        instances.append(line)
        usable.append(instance)
    if instances:
        lines += instances
        lines += _congruence_lines(statement, part, usable, 0)
        said.append(
            f"the hypotheses taken at {len(instances)} "
            f"point{'s' if len(instances) != 1 else ''}"
        )
        if mathlib:
            prefix = intro + "\n".join(lines) + "\n"
            for reason, script in _absolute_value_attempts(statement, prefix):
                out.append((f"{reason}, with {said[-1]}", script))
    split_lines: list[str] = []
    for index, split in enumerate(hints.splits):
        try:
            text = render_term(split, statement.types)
        except UnsupportedTerm:
            continue
        pattern = " | ".join([f"hs{index}"] * _disjuncts(split))
        lines_of_split = [
            f"have hs{index} : {text} := by omega",
            f"rcases hs{index} with {pattern}",
        ]
        if split_lines:
            # every case the splits before made is split again, not only the
            # first: the cases are their cross-product
            split_lines.append("all_goals")
            split_lines += ["  " + line for line in lines_of_split]
        else:
            split_lines += lines_of_split
    if getattr(hints, "multiplies", False) and not mathlib:
        # where unknowns multiply, the hints above are tried with the
        # products and quotients, and the arithmetic multiplied out
        found = _multiplied_attempt(statement, hints, lines, said, split_lines)
        if found is not None:
            out.append((found[0], intro + found[1]))
            return out
        # a witness in pieces, which that script does not give: the script
        # below, as a part with no products has it
    if split_lines:
        lines += split_lines
        said.append("a case split")
    if hints.witness and (
        isinstance(goal, Exists)
        or (isinstance(goal, LogicalOr) and hints.witness[0].disjunct is not None)
    ):
        try:
            witness = _pieces_lines(statement, hints.witness)
        except UnsupportedTerm:
            witness = []
        if witness:
            if split_lines:
                lines.append("all_goals")
                lines += ["  " + line for line in witness]
            else:
                lines += witness
            pieces = len(hints.witness)
            said.append(
                "the witness" if pieces == 1 else f"a witness in {pieces} pieces"
            )
    elif lines:
        lines.append(f"all_goals {closer}" if split_lines else closer)
    if said and lines:
        out.append((f"{closer}, with {' and '.join(said)}", intro + "\n".join(lines)))
    return out


def _table_argument(name: str, family: FnType, table: Mapping[tuple[int, ...], int]) -> str:
    """An integer-valued array as a closed curried function with zero default."""
    rank = 0
    current: Any = family
    while isinstance(current, FnType):
        index = _unrefined(current.domain)
        if index is not Int and not is_natural(index):
            raise UnsupportedTerm(f"{name}'s counterexample table needs integer index domains")
        rank += 1
        current = _unrefined(current.codomain)
    natural = is_natural(current)
    if current is not Int and not natural:
        raise UnsupportedTerm(f"{name}'s counterexample table needs an integer value domain")
    axes = [f"x{axis}" for axis in range(rank)]
    cells = {}
    if not isinstance(table, Mapping):
        raise UnsupportedTerm(f"the counterexample for {name} must give a table of cells")
    for indices, value in table.items():
        if not isinstance(indices, tuple) or len(indices) != rank or not all(
            isinstance(index, Integral) and not isinstance(index, bool) for index in indices
        ):
            raise UnsupportedTerm(f"a cell of {name} needs {rank} integer indices")
        if not isinstance(value, Integral) or isinstance(value, bool) or (natural and value < 0):
            kind = "natural" if natural else "integer"
            raise UnsupportedTerm(f"a cell of {name} needs a {kind} value")
        cells[tuple(map(int, indices))] = int(value)
    body = "0"
    for indices, value in reversed(sorted(cells.items())):
        test = " ∧ ".join(f"{axis} = {index}" for axis, index in zip(axes, indices, strict=True))
        body = f"if {test} then {value} else {body}"
    return f"(fun {' '.join(axes)} => {body})"


def negation_source(
    part: Part,
    statement: LeanStatement,
    point: Mapping[str, int],
    decide: bool = True,
    *,
    tables: Mapping[str, Mapping[tuple[int, ...], int]] | None = None,
) -> str:
    """Build a Lean theorem proving ``¬statement`` at ``point`` (and optional array ``tables``)."""
    if not isinstance(part.term, Forall):
        raise UnsupportedTerm("a counterexample is a point of a universal")
    arguments: list[str] = []
    scope: dict[str, Any] = {}
    bounded = {hypothesis for _, hypothesis in statement.codomain_bounds}
    anchors = statement.anchors or (len(statement.binders),) * len(statement.hypotheses)
    bound_positions = [
        at for (hypothesis, _), at in zip(statement.hypotheses, anchors, strict=True)
        if hypothesis in bounded
    ]
    for position, (var, domain) in enumerate(part.term.binders, 1):
        base = _unrefined(domain)
        if isinstance(base, FnType):
            if tables is None or var.name not in tables:
                raise UnsupportedTerm(f"the counterexample gives {var.name} no table of cells")
            arguments.append(_table_argument(var.name, base, tables[var.name]))
        else:
            if var.name not in point:
                raise UnsupportedTerm(f"the counterexample gives {var.name} no value")
            value = int(point[var.name])
            arguments.append(str(value) if value >= 0 else f"({value})")
        arguments.extend("(by decide)" for _ in domain_guards(var, domain, scope))
        # The printed theorem asks for a family's Fin value bound at the
        # first position where every size it mentions has been supplied.
        arguments.extend(
            "(by intros <;> dsimp <;> (repeat' split) <;> omega)"
            for _ in range(bound_positions.count(position))
        )
        scope = {**scope, var.name: domain}
    name = statement.declared_name + "_false"
    proof = "revert hw\n  decide" if decide else "omega"
    option = "set_option synthInstance.maxSize 4096 in\n" if decide else ""
    return (
        f"{option}set_option autoImplicit false in\n"
        f"theorem {name} : ¬({statement.proposition}) := by\n"
        f"  intro h\n  have hw := h {' '.join(arguments)}\n  {proof}\n"
        f"\n{audit_lines((name,))}\n"
    )


def theorem_name(owner: str, part: Part) -> str:
    """The name of a part's theorem: ``{owner}_{part.name}``."""
    return f"{owner}_{part.name}"
