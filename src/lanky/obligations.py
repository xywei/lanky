"""Plugin proof obligations checked by Lean, part by part, with untrusted solver hints.

A fact term exposes an :class:`Obligation` via ``lean_obligation()``, composed of independent
:class:`Part` terms with optional :class:`Hints` (instances, existential witnesses, case splits,
applications, rewrites, nonlinear product/quotient/ring hints, or a screened tactic script) or
a :class:`Counterexample` checked via :func:`negation_source`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

from lanky._term_ops import application_triples as _applications
from lanky._term_ops import unrefined as _unrefined
from lanky.audit import audit_lines
from lanky.induction import substitute
from lanky.lean import (
    LeanStatement,
    UnsupportedTerm,
    _affine,
    dialect,
    domain_guards,
    is_natural,
    lean_identifier,
    number_type,
    render_term,
    statement_of,
)
from lanky.prelude import FinType, FnType, Int
from lanky.terms import (
    Comparison,
    Exists,
    Forall,
    LogicalOr,
    Term,
    conjuncts,
    init_args,
)
from lanky.terms import (
    Product as TermProduct,
)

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


#: A name in a part's script: ``{h3}``, the guard's conjunct at position 3, and
#: ``{x:acc}``, the variable ``acc`` (:attr:`Hints.script`).
_SCRIPT_NAMES = re.compile(r"\{(?:h(\d+)|x:([A-Za-z_][A-Za-z0-9_']*))\}")


@dataclass(frozen=True)
class Instance:
    """One universal hypothesis instantiated at a point: ``have := h3 r``."""

    hypothesis: int
    arguments: tuple[Any, ...]


@dataclass(frozen=True)
class Piece:
    """One piecewise witness region for an existential (or disjunctive) goal."""

    values: tuple[Any, ...]
    condition: Any = None
    disjunct: int | None = None


@dataclass(frozen=True)
class Application:
    """A universal theorem hypothesis applied or rewritten with named binder values."""

    hypothesis: int
    values: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Product:
    """Nonlinear nonnegativity hint ``0 ≤ left * right`` via ``Int.mul_nonneg``."""

    left: Any
    right: Any
    in_cases: bool = False


@dataclass(frozen=True)
class Quotient:
    """Floor-division/remainder facts for ``dividend // divisor`` with symbolic divisor."""

    dividend: Any
    divisor: Any


@dataclass(frozen=True)
class Rewrite:
    """Rewrite step using an equality hypothesis (globally via ``simp`` or at ``arguments``)."""

    hypothesis: int
    arguments: tuple[Any, ...] = ()
    backwards: bool = False


@dataclass(frozen=True)
class Hints:
    """Untrusted solver hints for discharging a :class:`Part` in Lean."""

    instances: tuple[Instance, ...] = ()
    witness: tuple[Piece, ...] = ()
    splits: tuple[Any, ...] = ()
    applications: tuple[Application, ...] = ()
    products: tuple[Product, ...] = ()
    quotients: tuple[Quotient, ...] = ()
    ring: bool = False
    rewrites: tuple[Rewrite | Application, ...] = ()
    script: str = ""

    def __post_init__(self) -> None:
        if not self.script:
            return
        if not isinstance(self.script, str):
            raise TypeError(
                f"a part's script is the text of a tactic block, and {self.script!r} "
                "is not text"
            )
        from lanky.audit import screen

        reason = screen(_SCRIPT_NAMES.sub("x", self.script), library=True)
        if reason is not None:
            raise ValueError(f"a part's script is a proof, and this one is not: {reason}")

    def __bool__(self) -> bool:
        return bool(
            self.instances
            or self.witness
            or self.splits
            or self.applications
            or self.products
            or self.quotients
            or self.ring
            or self.rewrites
            or self.script
        )

    @property
    def multiplies(self) -> bool:
        """Whether the part's arithmetic multiplies unknowns, and is multiplied out."""
        return bool(self.products or self.quotients or self.ring)


@dataclass(frozen=True)
class Part:
    """One closed conjunct of an :class:`Obligation`, checked independently by Lean."""

    name: str
    label: str
    term: Any
    hints: Hints = field(default_factory=Hints)
    fallback: Any = field(default=None, compare=False, repr=False)
    mathlib: bool = False
    citations: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Counterexample:
    """A concrete counterexample for one refuted :class:`Part`."""

    part: str
    point: Mapping[str, int]
    text: str = ""
    tables: Mapping[str, Mapping[tuple[int, ...], int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Obligation:
    """A plugin claim offered to Lean: parts to prove, a counterexample, or a decline reason."""

    parts: tuple[Part, ...] = ()
    counterexample: Counterexample | None = None
    declined: str = ""
    rests_on: tuple[str, ...] = ()
    decider: str = ""
    stated_by: str = ""


def obligation_of(term: Any) -> Obligation | None:
    """Return ``term.lean_obligation()`` if callable and an :class:`Obligation`, else ``None``."""
    method = getattr(term, "lean_obligation", None)
    if not callable(method):
        return None
    obligation = method()
    return obligation if isinstance(obligation, Obligation) else None


# {{{ the scripts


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


def _hypothesis_names(statement: LeanStatement) -> list[str]:
    return [
        name
        for (name, _), term in zip(
            statement.hypotheses, statement.hypothesis_terms, strict=True
        )
        if term is not None
    ]


def _guard_hypothesis(part: Part, index: int, kind: str) -> Any:
    guards = list(conjuncts(part.term.guard)) if isinstance(part.term, Forall) else []
    if not 0 <= index < len(guards):
        raise UnsupportedTerm(
            f"the {kind} names hypothesis {index}, and the part has {len(guards)}"
        )
    return guards[index]


def _universal_hypothesis(part: Part, index: int, arity: int, kind: str) -> Forall:
    hypothesis = _guard_hypothesis(part, index, kind)
    if not isinstance(hypothesis, Forall) or len(hypothesis.binders) != arity:
        raise UnsupportedTerm(
            f"hypothesis {index} is not a universal over {arity} variables"
        )
    return hypothesis


def _instance_line(
    statement: LeanStatement, part: Part, instance: Instance, index: int
) -> str:
    """``have hi0 := fun g0 g1 => h3 a g0 g1 b``: instantiate a universal hypothesis."""
    hypothesis = _universal_hypothesis(
        part, instance.hypothesis, len(instance.arguments), "instance"
    )
    name = _hypothesis_names(statement)[instance.hypothesis]
    types = dict(statement.types)
    pieces: list[str] = []
    premises: list[str] = []
    scope = dict(types)
    last = len(hypothesis.binders) - 1
    for position, ((var, domain), value) in enumerate(
        zip(hypothesis.binders, instance.arguments, strict=True)
    ):
        pieces.append(_argument(value, domain, types))
        conditions = domain_guards(var, domain, scope)
        scope = {**scope, var.name: domain}
        if position == last:
            break
        for _ in conditions:
            premise = f"g{index}_{len(premises)}"
            premises.append(premise)
            pieces.append(premise)
    applied = f"{name} {' '.join(pieces)}"
    if premises:
        applied = f"fun {' '.join(premises)} => {applied}"
    return f"have hi{index} := {applied}"


def _form(expr: Any) -> dict[str, int] | None:
    found = _affine(expr)
    return None if found is None else {name: value for name, value in found.items() if value}


def _congruence_lines(
    statement: LeanStatement, part: Part, instances: Sequence[Instance], start: int
) -> list[str]:
    """Emit congruence equalities linking affine-equivalent family calls in instances and goal."""
    if not isinstance(part.term, Forall):
        return []
    guards = list(conjuncts(part.term.guard))
    context: list[tuple[str, tuple[Any, ...], Any]] = []
    _applications(statement.goal_term, context)
    _applications([term for term in statement.hypothesis_terms if term is not None], context)
    lines: list[str] = []
    said: set[tuple[str, str]] = set()
    for instance in instances:
        hypothesis = guards[instance.hypothesis]
        values = {
            var.name: value
            for (var, _), value in zip(hypothesis.binders, instance.arguments, strict=True)
        }
        found: list[tuple[str, tuple[Any, ...], Any]] = []
        _applications(substitute(hypothesis.body, values), found)
        if hypothesis.guard is not None:
            _applications(substitute(hypothesis.guard, values), found)
        for name, arguments, node in found:
            forms = [_form(argument) for argument in arguments]
            if any(form is None for form in forms):
                continue
            for other, theirs, there in context:
                if other != name or len(theirs) != len(arguments):
                    continue
                if [_form(argument) for argument in theirs] != forms:
                    continue
                left = render_term(node, statement.types)
                right = render_term(there, statement.types)
                if left == right or (left, right) in said:
                    continue
                said.add((left, right))
                index = start + len(lines)
                if len(arguments) == 1:
                    lines.append(f"have hc{index} : {left} = {right} := by congr 1 <;> omega")
                    continue
                lines.append(_congruence_chain(statement, name, arguments, theirs, index))
    if getattr(part, "mathlib", False):
        # a premise of one omega cannot show leaves it out, and the rest stand
        lines = [f"try {line}" for line in lines]
    return lines


def _congruence_chain(
    statement: LeanStatement,
    name: str,
    mine: Sequence[Any],
    theirs: Sequence[Any],
    index: int,
) -> str:
    """Build multi-argument congruence proof argument-by-argument via ``congrArg`` and ``trans``."""
    used = set(statement.variables) | {binder for binder, _ in statement.binders}
    hole = "x_cong"
    while hole in used:
        hole += "_"
    head = lean_identifier(name)
    first = [render_term(argument, statement.types, atomic=True) for argument in mine]
    second = [render_term(argument, statement.types, atomic=True) for argument in theirs]
    steps = []
    for position in range(len(first)):
        around = [*second[:position], hole, *first[position + 1 :]]
        equation = f"{first[position]} = {second[position]}"
        steps.append(
            f"(congrArg (fun {hole} => {head} {' '.join(around)}) (by omega : {equation}))"
        )
    proof = steps[0]
    for step in steps[1:]:
        proof = f"({proof}.trans {step})"
    return (
        f"have hc{index} : {head} {' '.join(first)} = {head} {' '.join(second)} := {proof}"
    )


def _discharged_instance_line(
    statement: LeanStatement, part: Part, instance: Instance, index: int
) -> str:
    """``try have hi0 := h3 a (by omega) ...``: instantiate with premises closed by ``omega``."""
    hypothesis = _universal_hypothesis(
        part, instance.hypothesis, len(instance.arguments), "instance"
    )
    name = _hypothesis_names(statement)[instance.hypothesis]
    scope = dict(statement.types)
    pieces: list[str] = []
    for (var, domain), value in zip(hypothesis.binders, instance.arguments, strict=True):
        pieces.append(_argument(value, domain, statement.types))
        pieces += ["(by omega)"] * len(domain_guards(var, domain, scope))
        scope = {**scope, var.name: domain}
    pieces += ["(by omega)"] * len(conjuncts(hypothesis.guard))
    return f"try have hi{index} := {name} {' '.join(pieces)}"


def _argument(value: Any, domain: Any, types: Mapping[str, Any]) -> str:
    """Format an instance argument as Lean source (or a lambda for a :class:`FamilyValue`)."""
    from lanky.matching import FamilyValue, family_scope

    if not isinstance(value, FamilyValue):
        return render_term(value, types, atomic=True)
    inner, _ = family_scope(domain, value, types)
    names = " ".join(lean_identifier(var.name) for var in value.parameters)
    return f"(fun {names} => {render_term(value.body, inner)})"


def _named_hypothesis_call(
    statement: LeanStatement,
    part: Part,
    item: Application,
    kind: str,
    *,
    require_eq: bool = False,
) -> tuple[str, list[str]]:
    hypothesis = _guard_hypothesis(part, item.hypothesis, kind)
    if require_eq:
        if not (
            isinstance(hypothesis, Forall)
            and isinstance(hypothesis.body, Comparison)
            and hypothesis.body.operator == "=="
        ):
            raise UnsupportedTerm(f"hypothesis {item.hypothesis} is no identity to rewrite by")
    elif not isinstance(hypothesis, Forall):
        raise UnsupportedTerm(f"hypothesis {item.hypothesis} is not a universal")
    binders = {var.name for var, _ in hypothesis.binders}
    name = _hypothesis_names(statement)[item.hypothesis]
    values = [
        f"({lean_identifier(binder)} := {_value(value, statement)})"
        for binder, value in item.values
        if binder in binders
    ]
    return name, values


def _application_line(statement: LeanStatement, part: Part, application: Application) -> str:
    """``apply h3 (p := p) (c := c)``: apply a universal theorem hypothesis."""
    name, values = _named_hypothesis_call(statement, part, application, "application")
    return " ".join(["apply", name, *values])


#: The longest literal range a sum the rewrites leave is written out over,
#: term by term: ``∑ d ∈ Finset.Ico 0 3, f d`` is ``f 0 + f 1 + f 2``.
_WRITTEN_OUT = 8


def _sum_hints(expr: Any, out: set[int], filters: list[Any]) -> None:
    """Collect small literal bounds and filters on sums below ``expr``."""
    from lanky.terms import Sum

    if isinstance(expr, tuple | list):
        for item in expr:
            _sum_hints(item, out, filters)
        return
    if isinstance(expr, Sum):
        for _var, domain in expr.binders:
            bound = getattr(domain, "bound", None)
            if (
                isinstance(domain, FinType)
                and isinstance(bound, int)
                and not isinstance(bound, bool)
                and 0 < bound <= _WRITTEN_OUT
            ):
                out.add(bound)
        _sum_hints(expr.body, out, filters)
        if expr.guard is not None:
            filters.extend(conjuncts(expr.guard))
            _sum_hints(expr.guard, out, filters)
        return
    if isinstance(expr, Forall | Exists):
        _sum_hints(expr.body, out, filters)
        if expr.guard is not None:
            _sum_hints(expr.guard, out, filters)
        return
    if isinstance(expr, Term):
        _sum_hints(init_args(expr), out, filters)


def _rewrite_lines(statement: LeanStatement, part: Part, rewrites: Sequence[Rewrite]) -> list[str]:
    """Generate tactic lines for ordered :class:`Rewrite` hints, literal sums, and ``ring``."""
    guards = list(conjuncts(part.term.guard)) if isinstance(part.term, Forall) else []
    names = _hypothesis_names(statement)
    mathlib = bool(getattr(part, "mathlib", False))
    if mathlib:
        member = statement.qualified("Finset.mem_Ico")
        conditions = _condition_dischargers(statement, guards, names, member)
        # an index array's value is in a table's range by the family's Fin, the
        # bound the statement takes after it, which omega does not instantiate
        conditions += "".join(f" | (apply {bound})" for _, bound in statement.codomain_bounds)
        # a sum with a filter, `∑ s ∈ Finset.Ico 0 nq with nk ≥ 0`, gives the
        # membership of the filter, which names the range under it
        member_filter = statement.qualified("Finset.mem_filter")
        discharge = (
            f"(first | omega | (simp only [{member}, {member_filter}] at *; omega)"
            f"{conditions})"
        )
    else:
        discharge = "omega"
    lines: list[str] = []
    batch: list[str] = []
    rewritten: list[Any] = []

    def flush() -> None:
        if batch:
            lines.append(f"all_goals simp (disch := {discharge}) only [{', '.join(batch)}]")
            batch.clear()

    for rewrite in rewrites:
        if not 0 <= rewrite.hypothesis < len(guards):
            raise UnsupportedTerm(
                f"the rewrite names hypothesis {rewrite.hypothesis}, and the part has "
                f"{len(guards)}"
            )
        hypothesis = guards[rewrite.hypothesis]
        rewritten.append(hypothesis)
        name = names[rewrite.hypothesis]
        arrow = "← " if rewrite.backwards else ""
        if not rewrite.arguments:
            batch.append(f"{arrow}{name}")
            continue
        if not isinstance(hypothesis, Forall) or len(hypothesis.binders) != len(
            rewrite.arguments
        ):
            raise UnsupportedTerm(
                f"hypothesis {rewrite.hypothesis} is not a universal over "
                f"{len(rewrite.arguments)} variables"
            )
        flush()
        scope = dict(statement.types)
        pieces: list[str] = []
        for (var, domain), value in zip(hypothesis.binders, rewrite.arguments, strict=True):
            pieces.append(render_term(value, statement.types, atomic=True))
            pieces += ["(by omega)"] * len(domain_guards(var, domain, scope))
            scope = {**scope, var.name: domain}
        pieces += ["(by omega)"] * len(conjuncts(hypothesis.guard))
        lines.append(f"all_goals rw [{arrow}{name} {' '.join(pieces)}]")
    flush()
    if not mathlib:
        return [*lines, "all_goals first | omega | rfl"]
    ranges: set[int] = set()
    filters: list[Any] = []
    _sum_hints([statement.goal_term, *rewritten], ranges, filters)
    if filters:
        from lanky.terms import structurally_equal

        # Unfolding a stored sum may reintroduce a size premise as a
        # Finset filter. Simplify it only with hypotheses in this part.
        known = [
            name
            for name, guard in zip(names, guards, strict=False)
            if isinstance(guard, Comparison)
            and guard.operator in (">=", "<=", ">", "<")
            and any(structurally_equal(guard, f) for f in filters)
        ]
        if known:
            known.append(statement.qualified("Finset.filter_true"))
            lines.append(f"all_goals try simp only [{', '.join(known)}]")
    if ranges:
        ico = statement.qualified("Finset.Ico")
        shown = [
            f"show {ico} (0 : ℤ) {bound} = {{{', '.join(map(str, range(bound)))}}} by decide"
            for bound in sorted(ranges)
        ]
        written = ("Finset.sum_insert", "Finset.sum_singleton")
        lemmas = ", ".join([*shown, *map(statement.qualified, written)])
        lines.append(f"all_goals try simp (disch := decide) only [{lemmas}]")
    order = ", ".join(
        statement.qualified(name) for name in ("mul_comm", "mul_assoc", "mul_left_comm")
    )
    lines.append(
        "all_goals first | (ring_nf; done) "
        f"| (ring_nf; simp only [{order}]; done) | linarith"
    )
    return lines
def _condition_dischargers(
    statement: LeanStatement, guards: Sequence[Any], names: Sequence[str], member: str
) -> str:
    """Discharger alternatives for non-equation condition hypotheses under sums."""
    out: list[str] = []
    stated = False
    for name, hypothesis in zip(names, guards, strict=False):
        if not isinstance(hypothesis, Forall):
            # a condition at no sum's point, c t - y 0 ≠ 0, is a hypothesis as it is
            stated = stated or (
                isinstance(hypothesis, Comparison) and hypothesis.operator == "!="
            )
            continue
        body = hypothesis.body
        if isinstance(body, Comparison) and body.operator == "==":
            continue
        scope = dict(statement.types)
        pieces: list[str] = []
        for var, domain in hypothesis.binders:
            pieces.append("_")
            pieces += ["?_"] * len(domain_guards(var, domain, scope))
            scope = {**scope, var.name: domain}
        pieces += ["?_"] * len(conjuncts(hypothesis.guard))
        out.append(
            f"((try simp only [{member}] at *); refine {name} {' '.join(pieces)} <;> omega)"
        )
    if stated:
        out.insert(0, "assumption")
    return "".join(f" | {item}" for item in out)


def _value(value: Any, statement: LeanStatement) -> str:
    return render_term(
        value, statement.types, mathlib=statement.mathlib, shadowed=statement.shadowed
    )


def _rewrite_line(statement: LeanStatement, part: Part, rewrite: Application) -> str:
    """``rw [h3 (alpha := ...)]``: rewrite by a universal identity hypothesis."""
    name, values = _named_hypothesis_call(statement, part, rewrite, "rewrite", require_eq=True)
    return f"rw [{' '.join([name, *values])}]"


def _absolute_values(statement: LeanStatement) -> list[str]:
    """Collect distinct real-valued ``|t|`` operands from ``statement`` (innermost first)."""
    found: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, tuple | list):
            for item in node:
                visit(item)
            return
        if isinstance(node, Forall | Exists) or not isinstance(node, Term):
            # under a binder, an operand names what the script cannot
            return
        visit(init_args(node))
        if type(node).__name__ == "Abs":
            found.append(node.operand)

    visit(statement.goal_term)
    visit([term for term in statement.hypothesis_terms if term is not None])
    out: list[str] = []
    for operand in found:
        try:
            if number_type(operand, statement.types, mathlib=True) == "ℂ":
                continue
            # printed as the statement is, in Mathlib's dialect
            text = render_term(
                operand, statement.types, mathlib=True, shadowed=statement.shadowed
            )
        except UnsupportedTerm:
            continue
        if text not in out:
            out.append(text)
    return out


def _absolute_value_attempts(statement: LeanStatement, intro: str) -> list[tuple[str, str]]:
    """``linarith`` attempts supplying ``abs`` bounds (and ``abs_le`` for ``|a| ≤ b`` goals)."""
    operands = _absolute_values(statement)
    if not operands:
        return []
    nonneg = statement.qualified("abs_nonneg")
    above = statement.qualified("le_abs_self")
    below = statement.qualified("neg_abs_le")
    bounds = ", ".join(
        f"{lemma} ({operand})" for operand in operands for lemma in (nonneg, above, below)
    )
    out = []
    goal = statement.goal_term
    while isinstance(goal, Forall):
        goal = goal.body
    if (
        isinstance(goal, Comparison)
        and goal.operator == "<="
        and type(goal.left).__name__ == "Abs"
    ):
        out.append(
            (
                "linarith, with the absolute values taken apart",
                f"{intro}rw [{statement.qualified('abs_le')}]\n"
                f"constructor <;> linarith [{bounds}]",
            )
        )
    out.append(("linarith, with the bounds of the absolute values", f"{intro}linarith [{bounds}]"))
    return out


def _disjuncts(prop: Any) -> int:
    return len(_disjunct_list(prop))


def _disjunct_list(prop: Any) -> list[Any]:
    if isinstance(prop, LogicalOr):
        out: list[Any] = []
        for child in prop.children:
            out.extend(_disjunct_list(child))
        return out
    return [prop]


def _navigation(index: int, count: int) -> list[str]:
    lines = ["refine Or.inr ?_"] * index
    if index < count - 1:
        lines.append("refine Or.inl ?_")
    return lines


def _witness_lines(
    statement: LeanStatement, values: Sequence[Any], disjunct: int | None = None
) -> list[str]:
    """Tactic lines proving an existential (or disjunct) goal at ``values``."""
    goal = statement.goal_term
    lines: list[str] = []
    if disjunct is not None:
        options = _disjunct_list(goal)
        if not 0 <= disjunct < len(options):
            raise UnsupportedTerm(f"the goal has no disjunct {disjunct}")
        lines += _navigation(disjunct, len(options))
        goal = options[disjunct]
        if not isinstance(goal, Exists):
            if values:
                raise UnsupportedTerm("a disjunct with no variable takes no values")
            return [*lines, "omega"]
    if not isinstance(goal, Exists) or len(goal.binders) != len(values):
        raise UnsupportedTerm(
            "a witness is for a goal that is an existential over as many variables "
            "as the witness has values"
        )
    scope = dict(statement.types)
    guards = list(conjuncts(goal.guard))
    last = len(goal.binders) - 1
    for position, ((var, domain), value) in enumerate(
        zip(goal.binders, values, strict=True)
    ):
        lines.append(f"refine ⟨{render_term(value, scope)}, ?_⟩")
        conditions = len(domain_guards(var, domain, scope))
        scope = {**scope, var.name: domain}
        if position == last:
            conditions += len(guards)
        lines.extend("refine ⟨by omega, ?_⟩" for _ in range(conditions))
    lines.append("omega")
    return lines


def _pieces_lines(statement: LeanStatement, pieces: Sequence[Piece], depth: int = 0) -> list[str]:
    """A case split on the pieces' conditions, each piece's witness in its case."""
    first, *rest = pieces
    if not rest or first.condition is None:
        return _witness_lines(statement, first.values, first.disjunct)
    condition = render_term(first.condition, statement.types)
    inner = _pieces_lines(statement, rest, depth + 1)
    lines = [f"by_cases hp{depth} : {condition}"]
    lines += [("· " if index == 0 else "  ") + line for index, line in
              enumerate(_witness_lines(statement, first.values, first.disjunct))]
    lines += [("· " if index == 0 else "  ") + line for index, line in enumerate(inner)]
    return lines


def hints_witness_only(part: Part) -> bool:
    """Whether the part's goal is a disjunction its witness pieces pick from."""
    return bool(part.hints.witness) and part.hints.witness[0].disjunct is not None


#: The lemmas that multiply out integer arithmetic: powers by a number as
#: products, products of sums expanded, and every product of atoms put in one
#: order by commutativity and associativity, which ``simp`` rewrites with as an
#: ordered rewriting and so does not loop. A conjunct ``simp`` closes is
#: ``True``, which ``omega`` does not read, and goes.
_RING_LEMMAS = (
    "Int.pow_succ",
    "Int.pow_zero",
    "Int.one_mul",
    "Int.mul_one",
    "Int.zero_mul",
    "Int.mul_zero",
    "Int.mul_add",
    "Int.add_mul",
    "Int.mul_sub",
    "Int.sub_mul",
    "Int.neg_mul",
    "Int.mul_neg",
    "Int.mul_assoc",
    "Int.mul_comm",
    "Int.mul_left_comm",
    "true_and",
    "and_true",
)


def _counted(count: int, one: str, many: str) -> str:
    """``a product``, ``3 products``: a count of hints in words."""
    return one if count == 1 else f"{count} {many}"


def _product_line(statement: LeanStatement, product: Product, index: int) -> str:
    text = render_term(TermProduct((product.left, product.right)), statement.types)
    lemma = statement.qualified("Int.mul_nonneg")
    return f"have hp{index} : 0 ≤ {text} := {lemma} (by omega) (by omega)"


def _quotient_lines(statement: LeanStatement, quotient: Quotient, index: int) -> list[str]:
    """Emit ``Int.fdiv``/``Int.fmod`` facts for a non-literal positive divisor."""
    divisor = quotient.divisor
    if isinstance(divisor, int) and not isinstance(divisor, bool) and divisor > 0:
        return []
    a = render_term(quotient.dividend, statement.types, atomic=True)
    m = render_term(divisor, statement.types, atomic=True)
    q = statement.qualified
    return [
        f"have hq{index} := {q('Int.fmod_add_fdiv_mul')} {a} {m}",
        f"have hq{index}_r := {q('Int.fmod_nonneg_of_pos')} {a} (show 0 < {m} by omega)",
        f"have hq{index}_s := {q('Int.fmod_lt_of_pos')} {a} (show 0 < {m} by omega)",
        f"have hq{index}_q := {q('Int.fdiv_nonneg')} (show 0 ≤ {a} by omega) "
        f"(show 0 ≤ {m} by omega)",
    ]


def _multiplied_attempt(
    statement: LeanStatement,
    hints: Hints,
    lines: Sequence[str],
    said: Sequence[str],
    split_lines: Sequence[str],
) -> tuple[str, str] | None:
    """Build tactic script for nonlinear hints (products, quotients, ring expansion, omega)."""
    goal = statement.goal_term
    out = list(lines)
    words = list(said)
    try:
        everywhere = [p for p in hints.products if not p.in_cases]
        in_cases = [p for p in hints.products if p.in_cases]
        for index, product in enumerate(everywhere):
            out.append(_product_line(statement, product, index))
        out += split_lines
        each = "all_goals " if split_lines else ""
        for index, quotient in enumerate(hints.quotients):
            out += [f"{each}try {line}" for line in _quotient_lines(statement, quotient, index)]
        for index, product in enumerate(in_cases, start=len(everywhere)):
            out.append(f"{each}try {_product_line(statement, product, index)}")
        witness = ""
        if hints.witness:
            if (
                len(hints.witness) != 1
                or hints.witness[0].condition is not None
                or hints.witness[0].disjunct is not None
                or not isinstance(goal, Exists)
                or len(goal.binders) != len(hints.witness[0].values)
            ):
                return None
            scope = dict(statement.types)
            for var, domain in goal.binders:
                if domain_guards(var, domain, scope):
                    # a binder with conditions of its own between the next
                    return None
                scope = {**scope, var.name: domain}
            values = ", ".join(
                render_term(value, statement.types) for value in hints.witness[0].values
            )
            witness = f"refine ⟨{values}, ?_⟩"
    except UnsupportedTerm:
        return None
    if hints.products:
        words.append(_counted(len(hints.products), "a product", "products"))
    if hints.quotients:
        words.append(_counted(len(hints.quotients), "a quotient", "quotients"))
    if split_lines:
        words.append("a case split")
    if witness:
        out.append(f"{each}{witness}")
        words.append("the witness")
    ring = ", ".join(statement.qualified(lemma) for lemma in _RING_LEMMAS)
    out.append(f"{each or 'all_goals '}(try simp only [{ring}] at *)")
    out.append("all_goals omega")
    words.append("the arithmetic multiplied out")
    listed = words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"
    return f"omega, with {listed}", "\n".join(out)


def _script_text(statement: LeanStatement, part: Part, script: str) -> str:
    """Substitute ``{hN}`` and ``{x:name}`` placeholders in a plugin tactic script."""
    names = _hypothesis_names(statement)
    variables = dict(
        zip(statement.variables, (source for source, _ in statement.binders), strict=False)
    )

    def name(found: re.Match) -> str:
        if found.group(1) is not None:
            position = int(found.group(1))
            if not 0 <= position < len(names):
                raise UnsupportedTerm(
                    f"the script names hypothesis {position}, and the part has "
                    f"{len(names)}"
                )
            return names[position]
        variable = found.group(2)
        if variable not in variables:
            raise UnsupportedTerm(f"the script names {variable}, which the part does not bind")
        return variables[variable]

    return _SCRIPT_NAMES.sub(name, script)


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
        # below, as a part with no products has it (Codex)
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


# }}}


def theorem_name(owner: str, part: Part) -> str:
    """The name of a part's theorem: ``{owner}_{part.name}``."""
    return f"{owner}_{part.name}"
