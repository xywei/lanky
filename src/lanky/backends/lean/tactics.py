"""Deterministic Lean tactic scripts and proof-search ladders derived from statements."""

from __future__ import annotations

from typing import Any

from lanky import series_bounds
from lanky._term_ops import applications as _applications
from lanky.audit import screen
from lanky.backends.lean._tactics_family import (  # noqa: F401
    _GUARD_DISCHARGER,
    _MAX_STEP,
    _bounds_of,
    _combination,
    _divides,
    _family_induction,
    _family_names,
    _family_plan,
    _FamilyGoal,
    _guard_excludes,
    _introduced_as_natural,
    _lowest_order,
    _offset,
    _steps,
    family_induction_scripts,
    induction_over_families,
)
from lanky.backends.lean.printer import (
    _EXPONENTIAL_LEMMAS,
    _PATTERN_NAMES,
    LeanStatement,
    UnsupportedTerm,
    _closers,
    _fresh,
    _goal_intro,
    dialect,
    domain_guards,
    exponential_laws,
    is_natural,
    number_type,
    render_term,
    sum_scripts,
)
from lanky.induction import (
    Finder,
    substitute,
)
from lanky.outline import Script
from lanky.prelude import FinType, Refined
from lanky.terms import (
    Add,
    Call,
    Comparison,
    Elementary,
    Exists,
    Forall,
    LogicalAnd,
    Product,
    Subscript,
    Sum,
    Term,
    Var,
    conjuncts,
    free_variables,
    init_args,
    structurally_equal,
)

__all__ = [
    "BASE_TACTICS",
    "MATHLIB_TACTICS",
    "SIDE_CONDITION_TACTICS",
    "conjunction_scripts",
    "domain_sum_scripts",
    "family_induction_scripts",
    "fiber_scripts",
    "induction_over_families",
    "induction_scripts",
    "part_scripts",
    "reduction_scripts",
    "tactic_ladder",
]

BASE_TACTICS: tuple[str, ...] = ("omega", "decide", "simp", "simp_all", "simp_all <;> omega")

_ELEMENTARY_LEMMAS = (
    "Real.exp_add",
    "Complex.exp_add",
    "Real.exp_sub",
    "Complex.exp_sub",
    "Real.sqrt_eq_zero'",
    "Complex.exp_log",
    "Complex.sqrt",
)


def _mathlib_tactics(
    lemmas: tuple[str, ...],
    refuting: bool = False,
    exponential: tuple[str, ...] = _EXPONENTIAL_LEMMAS,
) -> tuple[str, ...]:
    tactics = (
        "norm_num",
        "positivity",
        "ring",
        "field_simp",
        "linarith",
        "nlinarith",
        # a sum is no longer than its terms together
        "exact norm_sum_le _ _",
        "(push_cast; ring)",
        "(field_simp; ring)",
        f"simp [{', '.join(lemmas)}]",
        f"simp_all [{', '.join(lemmas)}] <;> linarith",
    )
    if refuting:
        return tuple(tactic for tactic in tactics if tactic not in _CANNOT_REFUTE)
    return (*tactics, exponential_laws(exponential, split=True))


_CANNOT_REFUTE = frozenset(
    {"positivity", "ring", "field_simp", "(field_simp; ring)", "(push_cast; ring)"}
)
MATHLIB_TACTICS: tuple[str, ...] = _mathlib_tactics(_ELEMENTARY_LEMMAS)

_OFF_THE_CUT_CLOSERS = (
    "first | positivity | linarith | nlinarith "
    "| (left; positivity) | (left; linarith) | (left; nlinarith) "
    "| (right; positivity) | (right; intro; linarith) | (right; intro; nlinarith) "
    "| (right; intro; simp_all; done) | (simp_all; done)"
)

SIDE_CONDITION_TACTICS: tuple[str, ...] = (
    f"(try norm_num) <;> {_OFF_THE_CUT_CLOSERS}",
    "simp_all",
)

_NONZERO_CLOSERS = (
    "first | positivity | linarith | nlinarith "
    "| (intro; linarith) | (intro; nlinarith) | (intro; positivity)"
)

_SHIFT_NONZERO = "intro h; rw [_root_.add_eq_zero_iff_eq_neg] at h; subst_vars; norm_num at *"
_WITNESS = "first " + " ".join(
    f"| (refine ⟨{point}, ?_⟩ <;> norm_num <;> done)" for point in ("1", "0", "-1", "2")
)


def _nonzero(statement: LeanStatement) -> str:
    ext = statement.qualified("Complex.ext_iff")
    return (
        f"first | assumption | ({_SHIFT_NONZERO}; done) "
        f"| (simp [{ext}] <;> {_NONZERO_CLOSERS}; done)"
    )


def _peel_sum(statement: LeanStatement) -> str:
    insert = statement.qualified("Finset.insert_Ico_right_eq_Ico_add_one")
    return f"try rw [← {insert} (by omega), {statement.qualified('Finset.sum_insert')} (by simp)]"



# {{{ tactic scripts derived from the statement


def _induction_target(variables: list[Var], guards: list[Any]) -> tuple[Var | None, str | None]:
    names = [var.name for var in variables]
    for guard in guards:
        if not isinstance(guard, Comparison) or guard.operator not in ("<=", "<"):
            continue
        left, right = guard.left, guard.right
        if isinstance(right, Var) and right.name in names and isinstance(left, Var):
            return right, left.name
    return (variables[-1] if variables else None), None


def _bounded_hypotheses(statement: LeanStatement) -> list[tuple[str, int]]:
    found = []
    for (name, _), term in zip(statement.hypotheses, statement.hypothesis_terms, strict=False):
        if isinstance(term, Forall) and len(term.binders) == 1:
            var, domain = term.binders[0]
            premises = len(domain_guards(var, domain, statement.types))
            found.append((name, premises + len(conjuncts(term.guard))))
    return found


def induction_scripts(statement: LeanStatement) -> list[str]:
    """Tactic scripts inducing on the statement's recurrence variable."""
    with dialect(statement.mathlib):
        names, variables, guards, naturals, introduced = _goal_intro(statement)
    target, companion = _induction_target(variables, guards)
    if target is None or target.name not in naturals:
        return []
    induced = introduced[target.name]
    if companion is not None:
        companion = introduced[companion]
    closers = _closers(statement)
    peel = [f"  {_peel_sum(statement)}"] if _has_reduction(statement) else []
    integer, natural = statement.qualified("Int"), statement.qualified("Nat")
    used = set(names) | {name for name, _ in statement.binders}
    used |= {name for name, _ in statement.hypotheses}
    step = _fresh("k", used)
    hypothesis = _fresh("ih", used)
    cast = _fresh("hcast", used)
    instantiations = []
    for name, premises in _bounded_hypotheses(statement):
        instance = _fresh("hstep", used)
        instantiations.append(
            f"  first | (have {instance} := {name} {step}{' (by omega)' * premises}) | skip"
        )
    # The induction reverts every hypothesis that mentions the variable, and
    # the hypothesis it gets back takes them as premises again; at most every
    # name introduced after the variable, and the attempts count down from there.
    later = len(names) - names.index(induced) - 1
    applied = _fresh("hih", used)
    apply_ih = " | ".join(
        f"(have {applied} := {hypothesis}{' (by omega)' * count})"
        for count in range(later, -1, -1)
    )
    apply_ih = f"first | {apply_ih} | skip"
    zero = closers
    if companion is not None:
        pinned = _fresh("hzero", used)
        zero = (
            f"first | omega | (have {pinned} : {companion} = ((0 : {natural}) : {integer}) "
            f":= (by omega); subst {pinned}; {closers}) | (simp_all; done) "
            "| (simp_all <;> omega)"
        )
    head = [f"intro {' '.join(names)}"] if names else []
    head += [
        f"obtain ⟨{induced}, rfl⟩ := {statement.qualified('Int.eq_ofNat_of_zero_le')} "
        f"{naturals[target.name]}",
        f"induction {induced} with",
        "| zero =>",
        f"  {zero}",
        f"| succ {step} {hypothesis} =>",
        f"  have {cast} : (({step} + 1 : {natural}) : {integer}) = ({step} : {integer}) + 1 "
        ":= (by omega)",
        f"  try simp only [{cast}] at *",
    ]

    scripts = []
    if companion is not None:
        equality = _fresh("heq", used)
        less = _fresh("hlt", used)
        scripts.append(
            "\n".join(
                [
                    *head,
                    *instantiations,
                    f"  by_cases {less} : ({step} : {integer}) < {companion}",
                    f"  · have {equality} : {companion} = ({step} : {integer}) + 1 := (by omega)",
                    f"    subst {equality}",
                    f"    {closers}",
                    f"  · {apply_ih}",
                    f"    {closers}",
                ]
            )
        )
    scripts.append(
        "\n".join([*head, *instantiations, f"  {apply_ih}", *peel, f"  {closers}"])
    )
    return [Script(script, f"by induction on {target.name}") for script in scripts]



def _reductions(term: Any) -> list[Sum]:
    """Every reduction in the body or the guard of ``term``, at any depth."""
    found: list[Sum] = []
    stack = [term]
    while stack:
        node = stack.pop()
        if isinstance(node, Sum):
            found.append(node)
        if isinstance(node, Forall | Exists | Sum):
            stack.extend(child for child in (node.body, node.guard) if child is not None)
        elif isinstance(node, Term):
            for child in init_args(node):
                stack.extend(child if isinstance(child, tuple) else (child,))
    return found


def _has_reduction(statement: LeanStatement) -> bool:
    """Whether a Mathlib statement's goal has a reduction in it to peel."""
    return statement.mathlib and bool(_reductions(statement.goal_term))


def reduction_scripts(statement: LeanStatement) -> list[str]:
    """Induction on a natural parameter appearing in a reduction's bound (Mathlib mode)."""
    if not statement.mathlib or isinstance(statement.goal_term, Forall):
        return []
    bounds: set[str] = set()
    for reduction in _reductions(statement.goal_term):
        for _var, domain in reduction.binders:
            while isinstance(domain, Refined):
                domain = domain.base
            if isinstance(domain, FinType):
                bounds |= free_variables(domain.bound)
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    closers = _closers(statement)
    peel = _peel_sum(statement)
    integer, natural = statement.qualified("Int"), statement.qualified("Nat")
    scripts = []
    # a statement built by hand may leave out the lanky names, which are then
    # the printed ones
    variables = statement.variables or tuple(name for name, _ in statement.binders)
    for position, ((printed, _sort), name) in enumerate(
        zip(statement.binders, variables, strict=True)
    ):
        if name not in bounds or not is_natural(statement.types.get(name)):
            continue
        anchors = statement.anchors or (len(statement.binders),) * len(statement.hypotheses)
        own = [
            hypothesis
            for (hypothesis, _), at, term in zip(
                statement.hypotheses,
                anchors,
                statement.hypothesis_terms or (None,) * len(statement.hypotheses),
                strict=True,
            )
            if at == position + 1 and term is None
        ]
        if not own:
            continue
        later = sum(1 for at in anchors if at > position)
        traded = _fresh("x", used) if name in _PATTERN_NAMES else printed
        step = _fresh("k", used)
        hypothesis = _fresh("ih", used)
        cast = _fresh("hcast", used)
        applied = _fresh("hih", used)
        apply_ih = " | ".join(
            f"(have {applied} := {hypothesis}{' (by omega)' * count})"
            for count in range(later, -1, -1)
        )
        script = "\n".join(
            [
                f"obtain ⟨{traded}, rfl⟩ := "
                f"{statement.qualified('Int.eq_ofNat_of_zero_le')} {own[0]}",
                f"induction {traded} with",
                "| zero =>",
                f"  {peel}",
                f"  {closers}",
                f"| succ {step} {hypothesis} =>",
                f"  have {cast} : (({step} + 1 : {natural}) : {integer}) = "
                f"({step} : {integer}) + 1 := (by omega)",
                f"  try simp only [{cast}] at *",
                f"  first | {apply_ih} | skip",
                f"  {peel}",
                f"  {closers}",
            ]
        )
        scripts.append(Script(script, f"by induction on {name}, taking the last term off the sum"))
    return scripts



def _sum_domain(term: Any) -> tuple[list[tuple[Var, Any]], Any, bool]:
    """Nested finite binders, their summand, and whether an extent or guard ties the axes."""
    binders = []
    previous: set[str] = set()
    dependent = False
    while isinstance(term, Sum):
        dependent |= term.guard is not None
        for var, domain in term.binders:
            if isinstance(domain, Refined):
                dependent = True
                domain = domain.base
            if not isinstance(domain, FinType):
                return [], None, False
            dependent |= bool(free_variables(domain.bound) & previous)
            binders.append((var, domain))
            previous.add(var.name)
        term = term.body
    return binders, term, dependent


def domain_sum_scripts(statement: LeanStatement) -> list[str]:
    """Exchange dependent or filtered axes and distribute additions over finite sets."""
    if not statement.mathlib:
        return []
    goal = statement.goal_term
    body = goal.body if isinstance(goal, Forall) else goal
    if not isinstance(body, Comparison) or body.operator != "==":
        return []
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    intro = f"intro {' '.join(names)}\n" if names else ""
    left, lbody, ld = _sum_domain(body.left)
    right, rbody, rd = _sum_domain(body.right)
    scripts = []
    if len(left) == len(right) == 2 and (ld or rd):
        # sum_comm' checks that the two index pairs constitute the same set.
        # Its function is shared, so the proposed exchange must preserve the
        # summand when the bound variables trade places.
        rename = {left[0][0].name: right[1][0], left[1][0].name: right[0][0]}
        if structurally_equal(substitute(lbody, rename), rbody):
            comm = statement.qualified("Finset.sum_comm'")
            membership = ", ".join(
                statement.qualified(name) for name in (
                    "Finset.mem_filter", "Finset.mem_Ico", "add_comm",
                    "and_assoc", "and_left_comm", "and_comm",
                )
            )
            scripts.append(Script(
                f"{intro}refine {comm} fun _ _ => ?_\nsimp only [{membership}]\n"
                "all_goals first | omega | tauto | (simp_all; done)",
                "by checking membership after exchanging the two finite axes",
            ))
    additive = any(
        isinstance(side, Add) and any(isinstance(child, Sum) for child in side.children)
        for side in (body.left, body.right)
    )
    if not (ld or rd or additive):
        return scripts
    filtered = statement.qualified("Finset.sum_filter")
    add = statement.qualified("Finset.sum_add_distrib")
    congr = statement.qualified("Finset.sum_congr")
    close = (
        f"all_goals repeat' refine {congr} rfl fun _ _ => ?_\n"
        "all_goals try split_ifs\nall_goals first | rfl | (simp_all; done) | omega | ring"
    )
    linear = ", ".join(statement.qualified(name) for name in (
        "Finset.mul_sum", "Finset.sum_mul", "mul_ite", "ite_mul", "mul_zero", "zero_mul",
    ))
    for lemmas in (f"{filtered}, {add}, {linear}", f"{filtered}, ← {add}"):
        scripts.append(Script(f"{intro}try simp only [{lemmas}]\n{close}",
                              "by comparing the contributions of each guarded summand"))
    return scripts


def _application(term: Any) -> tuple[str, tuple[Any, ...]] | None:
    """``term`` as one application of a variable, ``(name, arguments)``; or ``None``."""
    if not isinstance(term, Call | Subscript):
        return None
    found = _applications(term)
    return found[0] if found else None


def _fiber(sum_term: Any, outer: Var) -> tuple[Any, tuple[Var, ...]] | None:
    """A sum over the cells a map sends to ``outer``: its map and its binders.

    ``sum(g for c in Fin[nc] for k in Fin[d] if cell[c, k] == i)`` with
    ``outer`` the ``i``: the map is ``cell[c, k]``, an application whose
    arguments are the sum's binders, each once, and neither it nor the
    summand mentions ``i``. ``None`` for any other sum.
    """
    if not isinstance(sum_term, Sum) or sum_term.guard is None:
        return None
    if not isinstance(sum_term.guard, Comparison) or sum_term.guard.operator != "==":
        return None
    left, right = sum_term.guard.left, sum_term.guard.right
    if isinstance(right, Var) and right.name == outer.name:
        mapped = left
    elif isinstance(left, Var) and left.name == outer.name:
        mapped = right
    else:
        return None
    binders = tuple(var for var, _ in sum_term.binders)
    if not all(isinstance(domain, FinType) for _, domain in sum_term.binders):
        return None
    found = _application(mapped)
    if found is None:
        return None
    _name, arguments = found
    names = [argument.name for argument in arguments if isinstance(argument, Var)]
    if len(names) != len(arguments) or sorted(names) != sorted(v.name for v in binders):
        return None
    mentioned = set(free_variables(sum_term.body)) | set(free_variables(mapped))
    if outer.name in mentioned:
        return None
    return mapped, binders


def _weighted_fiber(term: Any, outer: Var) -> tuple[Any, tuple[Var, ...]] | None:
    """A sum over a fiber of a map, times other factors: its map and its binders.

    ``sum(h[p] for p in Fin[nf] if node[p] == i) * u[i]`` with ``outer`` the
    ``i``: one factor of the product is a sum :func:`_fiber` reads, and the
    others, the weight, may mention ``i``. ``None`` for any other term.
    """
    if not isinstance(term, Product):
        return None
    found = [fiber for fiber in (_fiber(child, outer) for child in term.children) if fiber]
    return found[0] if len(found) == 1 else None


#: What moves a weight into the sums over a fiber and through their ``if``,
#: either side of the product.
_WEIGHT_INWARD = (
    "Finset.sum_mul",
    "Finset.mul_sum",
    "ite_mul",
    "mul_ite",
    "zero_mul",
    "mul_zero",
)


def fiber_scripts(statement: LeanStatement) -> list[str]:
    """Scripts summing over fibers of a ``Fin``-valued map (scatter-add / transpose)."""
    if not statement.mathlib or isinstance(statement.goal_term, Forall):
        return []
    body = statement.goal_term
    if not (isinstance(body, Comparison) and body.operator == "=="):
        return []
    bounds = dict(statement.codomain_bounds)
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    used |= set(statement.types)
    congruence = statement.qualified("Finset.sum_congr")
    member = statement.qualified("Finset.mem_Ico")
    scripts = []
    sides = ((False, (body.left, body.right)), (True, (body.right, body.left)))
    for flip, (outer_side, total) in sides:
        if not isinstance(outer_side, Sum) or outer_side.guard is not None:
            continue
        if len(outer_side.binders) != 1 or not isinstance(outer_side.binders[0][1], FinType):
            continue
        outer = outer_side.binders[0][0]
        head = ["symm"] if flip else []
        fiber = _fiber(outer_side.body, outer)
        weighted = False
        if fiber is None:
            fiber = _weighted_fiber(outer_side.body, outer)
            weighted = fiber is not None
        if fiber is None:
            # y[i], with a hypothesis that says what it is
            applied = _application(outer_side.body)
            if applied is None or len(applied[1]) != 1:
                continue
            family, (argument,) = applied
            if not (isinstance(argument, Var) and argument.name == outer.name):
                continue
            hypotheses = zip(statement.hypotheses, statement.hypothesis_terms, strict=False)
            for (name, _), term in hypotheses:
                if not (isinstance(term, Forall) and len(term.binders) == 1):
                    continue
                var, domain = term.binders[0]
                eq = term.body
                if term.guard is not None or not isinstance(domain, FinType):
                    continue
                if not (isinstance(eq, Comparison) and eq.operator == "=="):
                    continue
                defined = _application(eq.left)
                if defined is None or defined[0] != family or len(defined[1]) != 1:
                    continue
                (index,) = defined[1]
                if not (isinstance(index, Var) and index.name == var.name):
                    continue
                fiber = _fiber(eq.right, var)
                if fiber is None:
                    continue
                x, hx = _fresh("x", used), _fresh("hx", used)
                head.append(
                    f"rw [{congruence} rfl fun {x} {hx} => {name} {x} "
                    f"({member}.mp {hx}).1 ({member}.mp {hx}).2]"
                )
                break
            else:
                continue
        mapped, binders = fiber
        family = _application(mapped)[0]
        if family not in bounds or not isinstance(total, Sum):
            continue
        if len(total.binders) != len(binders):
            continue
        names = {
            var.name: (_fresh(f"{var.name}_", used), _fresh(f"h{var.name}_", used))
            for var in binders
        }
        rewrites = ["Finset.sum_filter", *(_WEIGHT_INWARD if weighted else ())]
        names_used = ", ".join(statement.qualified(name) for name in rewrites)
        steps = [*head, f"simp only [{names_used}]"]
        for var in binders:
            point, held = names[var.name]
            steps.append(f"rw [{statement.qualified('Finset.sum_comm')}]")
            steps.append(f"refine {congruence} rfl fun {point} {held} => ?_")
        steps.append(
            f"first | rw [{statement.qualified('Finset.sum_ite_eq')}] "
            f"| rw [{statement.qualified('Finset.sum_ite_eq')}']"
        )
        arguments = " ".join(
            f"{names[argument.name][0]} ({member}.mp {names[argument.name][1]}).1 "
            f"({member}.mp {names[argument.name][1]}).2"
            for argument in _application(mapped)[1]
        )
        steps.append(
            f"rw [if_pos ({member}.mpr ⟨by omega, {bounds[family]} {arguments}⟩)]"
        )
        if weighted:
            # the weight may stand on the other side of the value on the right
            steps.append("all_goals ring1")
        scripts.append(
            Script("\n".join(steps), f"by adding up the sums over the fibers of {family}")
        )
    return scripts


#: Each conjunct of a conjunction, once ``And.intro`` has split it: the
#: closers of Mathlib mode, each one closing its goal or failing.
_CONJUNCT_CLOSERS = (
    "first | ring1 | (simp_all <;> ring1) | (norm_num; done) | linarith | nlinarith "
    "| positivity | ((push_cast; ring1))"
)


def conjunction_scripts(statement: LeanStatement) -> list[str]:
    """Prove a conjunction a conjunct at a time.

    Mathlib mode only, for a goal that is a conjunction at the top: a claim
    over a concrete ``Fin[3]``, ``all(... for j in Fin[3])``, is one, the
    claim at ``j = 0``, ``1`` and ``2``, and ``ring`` proves each equation of
    reals but not the three at once.
    """
    if not statement.mathlib or not isinstance(statement.goal_term, LogicalAnd):
        return []
    script = f"(repeat' apply And.intro) <;> ({_CONJUNCT_CLOSERS})"
    return [Script(script, "a conjunct at a time, by algebra")]


def tactic_ladder(
    statement: LeanStatement, finder: Finder | None = None, until: float | None = None
) -> list[str]:
    """Candidate tactic scripts for ``statement``, cheapest and most general first."""
    with dialect(statement.mathlib):
        names, _, _, _, _ = _goal_intro(statement)
    refuting = _goal_is_false(statement)
    ladder = list(BASE_TACTICS)
    if statement.mathlib and not refuting:
        bounded = series_bounds.script_for(statement)
        if bounded is not None:
            ladder.insert(0, bounded)
    if statement.mathlib:
        if not refuting:
            ladder += conjunction_scripts(statement)
            ladder += family_induction_scripts(statement, finder, until)
            ladder += sum_scripts(statement, until)
            ladder += fiber_scripts(statement)
            ladder += domain_sum_scripts(statement)
        if not refuting and _takes_parts(statement):
            ladder += part_scripts(statement)
        if statement.side_conditions and not refuting:
            goal = statement.goal_term
            if isinstance(goal, Exists):
                ladder.append(_WITNESS)
            if isinstance(goal, Comparison) and goal.operator == "==":
                left = goal.left
                if isinstance(left, Elementary) and left.function == "exp":
                    exp_log = statement.qualified("Complex.exp_log")
                    ladder.append(f"apply {exp_log}\n{_nonzero(statement)}")
                if isinstance(left, Product) and any(
                    isinstance(child, Elementary) and child.function == "sqrt"
                    for child in left.children
                ):
                    sqrt = statement.qualified("Complex.sqrt")
                    lemma = statement.qualified("Complex.cpow_nat_inv_pow")
                    ladder.append(f"rw [← _root_.sq, {sqrt}]\nexact {lemma} _ (n := 2) (by decide)")
        lemmas = tuple(map(statement.qualified, _ELEMENTARY_LEMMAS))
        exponential = tuple(map(statement.qualified, _EXPONENTIAL_LEMMAS))
        ladder += _mathlib_tactics(lemmas, refuting, exponential)
        if statement.side_conditions and not refuting:
            ext = statement.qualified("Complex.ext_iff")
            parts = ", ".join((*lemmas, ext))
            ladder.append(f"simp [{parts}]")
            ladder.append(f"simp (disch := (simp [{ext}] <;> {_NONZERO_CLOSERS})) [{parts}]")
    if names:
        introduction = f"intro {' '.join(names)}"
        ladder += [
            f"{introduction}\n{_closers(statement)}",
            f"{introduction}\nsimp_all\nomega",
        ]
    if not refuting:
        ladder += induction_scripts(statement)
        ladder += reduction_scripts(statement)
    ladder += _plugin_strategy_scripts(statement, refuting=refuting)
    return ladder


def _plugin_strategy_scripts(statement: LeanStatement, *, refuting: bool = False) -> list[str]:
    """Collect and screen scripts from registered :class:`~lanky.plugins.TacticStrategy` plugins."""
    from lanky.plugins import registry

    registry.load_entry_points()
    scripts: list[str] = []
    for strategy in registry.tactic_strategies:
        produced = strategy.scripts(statement, refuting=refuting)
        for script in produced:
            why = screen(script, library=True)
            if why is not None:
                strategy_name = getattr(strategy, "name", "<unnamed>")
                raise ValueError(
                    f"tactic strategy {strategy_name!r} produced a refused script: {why}"
                )
            scripts.append(script)
    return scripts


def _takes_parts(statement: LeanStatement) -> bool:
    """Whether the statement takes a real part, an imaginary part or a conjugate."""

    def visit(node: Any) -> bool:
        if isinstance(node, tuple | list):
            return any(visit(item) for item in node)
        if isinstance(node, Elementary) and node.function in ("real", "imag", "conj"):
            return True
        if isinstance(node, Forall | Exists):
            return visit(node.body) or (node.guard is not None and visit(node.guard))
        if isinstance(node, Term):
            return visit(init_args(node))
        return False

    hypotheses = [term for term in statement.hypothesis_terms if term is not None]
    return visit(statement.goal_term) or visit(hypotheses)


def part_scripts(statement: LeanStatement) -> list[str]:
    """Scripts for identities taking complex numbers apart via ``Complex.normSq``."""
    norm_sq = statement.qualified("Complex.normSq")
    positive = statement.qualified("Complex.normSq_pos")
    mul_conj = statement.qualified("Complex.mul_conj")
    of_real_re = statement.qualified("Complex.ofReal_re")
    nonzero = []
    for hypothesis in statement.hypothesis_terms:
        for part in conjuncts(hypothesis) if hypothesis is not None else ():
            if not (isinstance(part, Comparison) and part.operator == "!="):
                continue
            sides = (part.left, part.right)
            for side, other in (sides, sides[::-1]):
                # a term's == builds a proposition: a number is asked as one
                if isinstance(other, int | float) and not isinstance(other, bool) and other == 0:
                    try:
                        if number_type(side, statement.types, mathlib=True) == "ℂ":
                            nonzero.append(
                                render_term(
                                    side,
                                    statement.types,
                                    mathlib=statement.mathlib,
                                    shadowed=statement.shadowed,
                                )
                            )
                    except UnsupportedTerm:
                        pass
    # drawn fresh, so that a hypothesis named hz0 is not hidden by the fact named for it
    used = {name for name, _ in statement.binders} | {name for name, _ in statement.hypotheses}
    lines = [
        f"try have {_fresh(f'hz{k}', used)} : (({norm_sq} ({z}) : ℝ) : ℂ) ≠ 0 := "
        f"by exact_mod_cast ({positive}.mpr (by assumption)).ne'"
        for k, z in enumerate(dict.fromkeys(nonzero))
    ]
    lines += [
        f"simp only [{mul_conj}, {of_real_re}]",
        "push_cast",
        "field_simp",
        f"simp only [← {mul_conj}]",
        "ring",
    ]
    squares = statement.qualified("Complex.normSq_apply")
    rung = "through the conjugate, by algebra"
    return [
        Script("\n".join(lines), rung),
        Script(f"simp only [{mul_conj}, {of_real_re}, {squares}]\nring", rung),
    ]


def _goal_is_false(statement: LeanStatement) -> bool:
    """Whether the statement's goal is ``False``, under any number of universals."""
    goal = statement.goal_term
    while isinstance(goal, Forall):
        goal = goal.body
    return goal is False


# }}}
