"""Tactic-script synthesis helpers for :mod:`lanky.obligations`."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from lanky._obligations_types import (
    _SCRIPT_NAMES,
    Application,
    Hints,
    Instance,
    Part,
    Piece,
    Product,
    Quotient,
    Rewrite,
)
from lanky._term_ops import application_triples as _applications
from lanky.induction import substitute
from lanky.lean import (
    LeanStatement,
    UnsupportedTerm,
    _affine,
    domain_guards,
    lean_identifier,
    number_type,
    render_term,
)
from lanky.prelude import FinType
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

#: The longest literal range a sum the rewrites leave is written out over,
#: term by term: ``∑ d ∈ Finset.Ico 0 3, f d`` is ``f 0 + f 1 + f 2``.
_WRITTEN_OUT = 8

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
    lines += [
        ("· " if index == 0 else "  ") + line
        for index, line in enumerate(_witness_lines(statement, first.values, first.disjunct))
    ]
    lines += [("· " if index == 0 else "  ") + line for index, line in enumerate(inner)]
    return lines


def hints_witness_only(part: Part) -> bool:
    """Whether the part's goal is a disjunction its witness pieces pick from."""
    return bool(part.hints.witness) and part.hints.witness[0].disjunct is not None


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
