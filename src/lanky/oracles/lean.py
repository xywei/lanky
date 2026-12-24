"""The Lean oracle: kernel-checked proofs via ``lean_interact`` (core Lean and Mathlib).

Prints statements via :mod:`lanky.lean`, runs a deterministic tactic ladder
(whole-goal tactics, induction, family induction, sum exchange, fiber exchange,
and registered :class:`~lanky.plugins.TacticStrategy` plugins), verifies
obligations part-by-part (:mod:`lanky.obligations`), audits axioms, and caches
verified answers in :class:`ProofCache`.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import threading
import time
from dataclasses import replace
from importlib.util import find_spec
from typing import Any

import pymbolic.primitives as prim

from lanky import mathlib as mathlib_mode
from lanky import series_bounds
from lanky._term_ops import applications as _applications
from lanky.audit import audited, declares, refusal, screen
from lanky.citations import Proved, ProvedTexts, restatements
from lanky.deadline import Expired, deadline
from lanky.induction import (
    Case,
    Finder,
    Lemma,
    Use,
    domain_conditions,
    find_certificate,
    lemma_of,
    positive_guard_splits,
    substitute,
    substitute_domain,
)
from lanky.lean import (
    _EXPONENTIAL_LEMMAS,
    _PATTERN_NAMES,
    COMBINATION_NORM,
    LeanStatement,
    UnsupportedTerm,
    _closers,
    _fresh,
    _goal_intro,
    claim_statement,
    combination_norm,
    default_proof_cache_dir,
    dialect,
    domain_guards,
    exponential_laws,
    hypothesis_names,
    is_natural,
    lean_identifier,
    number_type,
    render_term,
    sum_scripts,
)
from lanky.lean import (
    is_plain_number as _is_number,
)
from lanky.ledger import Fact, Status
from lanky.obligations import (
    attempts,
    negation_source,
    obligation_of,
    part_statement,
    theorem_name,
)
from lanky.oracles import _lean_session
from lanky.oracles._lean_cache import ProofCache, _mathlib_key
from lanky.oracles._lean_session import (
    _ASKING,
    _ASKING_LOCK,
    _SHARED_LOCK,
    BUDGET_SPENT,
    DEFAULT_TIMEOUT,
    UNAUDITED,
    LeanSession,
    _jobs,
    _lean_interact_installed,
    _mathlib_jobs,
    _out_of_time,
    _pool_of,
    _shared_session,
    _spent,
    default_cache_dir,
    kill_servers,
)
from lanky.oracles._lean_session import _OPENED as _OPENED
from lanky.oracles.known import proof_of as known_proof
from lanky.outline import FamilyPlan, Script, found_proof
from lanky.prelude import FinType, FnType, Nat, Refined
from lanky.terms import (
    Add,
    Comparison,
    Elementary,
    Exists,
    Forall,
    Sum,
    Var,
    conjuncts,
    free_variables,
    init_args,
    structurally_equal,
)

__all__ = [
    "COMBINATION_NORM",
    "LeanOracle",
    "LeanSession",
    "ProofCache",
    "UNAUDITED",
    "claim_statement",
    "combination_norm",
    "decline",
    "default_cache_dir",
    "default_proof_cache_dir",
    "family_induction_scripts",
    "hypothesis_names",
    "induction_over_families",
    "induction_scripts",
    "kill_servers",
    "part_scripts",
    "reduction_scripts",
    "sum_scripts",
    "tactic_ladder",
    "use_certificate",
    "use_tactic",
]

DEFAULT_BUDGET = 120.0
DEFAULT_VACUITY_BUDGET = 30.0
VACUITY_KINDS = frozenset({"hypotheses", "goal-guard"})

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


def _sympy_imports() -> bool:
    try:
        spec = find_spec("sympy")
    except (ImportError, ValueError):  # pragma: no cover
        return False
    return spec is not None and spec.origin is not None


# {{{ tactic scripts derived from the statement


def _induction_target(variables: list[Var], guards: list[Any]) -> tuple[Var | None, str | None]:
    names = [var.name for var in variables]
    for guard in guards:
        if not isinstance(guard, prim.Comparison) or guard.operator not in ("<=", "<"):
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
        elif isinstance(node, prim.ExpressionNode):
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
    if not isinstance(body, prim.Comparison) or body.operator != "==":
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
        isinstance(side, prim.Sum) and any(isinstance(child, Sum) for child in side.children)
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
    if not isinstance(term, prim.Call | prim.Subscript):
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
    if isinstance(right, prim.Variable) and right.name == outer.name:
        mapped = left
    elif isinstance(left, prim.Variable) and left.name == outer.name:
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
    names = [argument.name for argument in arguments if isinstance(argument, prim.Variable)]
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
    if not isinstance(term, prim.Product):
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
            if not (isinstance(argument, prim.Variable) and argument.name == outer.name):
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
                if not (isinstance(index, prim.Variable) and index.name == var.name):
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
    if not statement.mathlib or not isinstance(statement.goal_term, prim.LogicalAnd):
        return []
    script = f"(repeat' apply And.intro) <;> ({_CONJUNCT_CLOSERS})"
    return [Script(script, "a conjunct at a time, by algebra")]


#: How a linear combination is checked once it is moved to one side. The casts
#: are pushed down to the variables first, since the order a step is at is a
#: ``Nat`` inside an ``Int`` inside a ``ℝ``. Then ``ring``; ``ring_nf``, which
#: What discharges a guard of a hypothesis a certificate applies: the search
#: proposes a use only where the case's bounds show its guards as linear
#: arithmetic over the integers (see :mod:`lanky.induction`), which is
#: ``omega``'s.
_GUARD_DISCHARGER = "(by omega)"

#: The largest step a family induction is tried with: the order the goal is
#: at is ``k + step``, and the cases below it are the base.
_MAX_STEP = 4


def _family_names(statement: LeanStatement) -> frozenset[str]:
    """The statement's binders that are families, whose applications a certificate combines."""
    names = set()
    for name, sort in statement.types.items():
        while isinstance(sort, Refined):
            sort = sort.base
        if isinstance(sort, FnType):
            names.add(name)
    return frozenset(names)


def _offset(argument: Any) -> tuple[str, int] | None:
    """``("a", 2)`` for the argument ``a + 2``, ``("a", 0)`` for ``a``, and ``None`` otherwise."""
    if isinstance(argument, prim.Variable):
        return argument.name, 0
    if isinstance(argument, prim.Sum):
        names = [child for child in argument.children if isinstance(child, prim.Variable)]
        constants = [
            child
            for child in argument.children
            if isinstance(child, int) and not isinstance(child, bool)
        ]
        if len(names) == 1 and len(names) + len(constants) == len(argument.children):
            return names[0].name, sum(constants)
    return None


def _steps(target: Var, goal: Forall, lemmas: list[Lemma]) -> list[int]:
    positions = {
        (name, index)
        for name, arguments in _applications(goal.body)
        for index, argument in enumerate(arguments)
        if target.name in free_variables(argument)
    }
    steps = {1}
    for lemma in lemmas:
        offsets: dict[str, list[int]] = {}
        for name, arguments in _applications(lemma.equation):
            for index, argument in enumerate(arguments):
                found = _offset(argument)
                if (name, index) in positions and found is not None:
                    offsets.setdefault(found[0], []).append(found[1])
        for values in offsets.values():
            spread = max(values) - min(values)
            if 0 < spread <= _MAX_STEP:
                steps.add(spread)
    start = _lowest_order(target, goal.guard)
    if start:
        steps |= {step + start for step in steps if step + start <= _MAX_STEP}
    return sorted(steps)


def _lowest_order(target: Var, guard: Any) -> int:
    lowest = 0
    for condition in conjuncts(guard):
        if not isinstance(condition, prim.Comparison):
            continue
        left, operator, right = condition.left, condition.operator, condition.right
        if isinstance(right, Var) and right.name == target.name:
            left, right = right, left
            operator = {"<=": ">=", "<": ">", ">=": "<=", ">": "<"}.get(operator, operator)
        if not (isinstance(left, Var) and left.name == target.name):
            continue
        if not isinstance(right, int) or isinstance(right, bool):
            continue
        if operator == ">=":
            lowest = max(lowest, right)
        elif operator == ">":
            lowest = max(lowest, right + 1)
    return lowest


def _guard_excludes(guard: Any, target: Var, value: int) -> bool:
    from lanky.terms import evaluate

    for condition in conjuncts(guard):
        instance = substitute(condition, {target.name: value})
        if free_variables(instance):
            continue
        try:
            if evaluate(instance, {}) is False:
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _divides(term: Any, names: set[str]) -> bool:
    if isinstance(term, prim.Quotient) and free_variables(term.denominator) & names:
        return True
    if isinstance(term, tuple):
        return any(_divides(item, names) for item in term)
    if isinstance(term, prim.ExpressionNode):
        return any(_divides(child, names) for child in init_args(term))
    return False


def _bounds_of(domain: Any) -> tuple[Any, Any] | None:
    while isinstance(domain, Refined):
        domain = domain.base
    if isinstance(domain, FinType):
        return 0, domain.bound - 1
    return (0, None) if is_natural(domain) else None


def induction_over_families(statement: LeanStatement) -> bool:
    """Whether :func:`family_induction_scripts` searches for ``statement``'s steps."""
    return _family_plan(statement) is not None


def _family_plan(statement: LeanStatement) -> tuple[_FamilyGoal, list[Var]] | None:
    if not statement.mathlib:
        return None
    goal = statement.goal_term
    if not isinstance(goal, Forall) or not (
        isinstance(goal.body, prim.Comparison) and goal.body.operator == "=="
    ):
        return None
    families = _family_names(statement)
    if not families or ({var.name for var, _ in goal.binders} & set(statement.types)):
        return None
    terms = statement.hypothesis_terms or (None,) * len(statement.hypotheses)
    lemmas = [
        lemma
        for (name, _), term in zip(statement.hypotheses, terms, strict=False)
        if term is not None
        for lemma in (lemma_of(name, term),)
        if lemma is not None
    ]
    if not lemmas:
        return None
    with dialect(statement.mathlib):
        names, variables, _, naturals, introduced = _goal_intro(statement)
    shared = _FamilyGoal(goal, families, lemmas, names, variables, naturals, introduced)
    orders = [
        target
        for target in variables
        if target.name in naturals and _introduced_as_natural(shared, target)
    ]
    return (shared, orders) if orders else None


def _introduced_as_natural(shared: _FamilyGoal, target: Var) -> bool:
    position = shared.names.index(shared.introduced[target.name])
    return shared.names[position + 1 : position + 2] == [shared.naturals[target.name]]


def family_induction_scripts(
    statement: LeanStatement, finder: Finder | None = None, until: float | None = None
) -> list[str]:
    """Strong induction on an order with each case closed by ``linear_combination`` certificates."""
    plan = _family_plan(statement)
    if plan is None:
        return []
    shared, orders = plan
    scripts: list[str] = []
    for target in orders:
        for step in _steps(target, shared.goal, shared.lemmas):
            left = None if until is None else until - time.monotonic()
            if left is not None and left <= 0:
                return scripts
            owner = object()
            try:
                with deadline(left, owner):
                    script = _family_induction(
                        statement, shared, target, step, finder or find_certificate
                    )
            except Expired as exc:
                if exc.owner is not owner:
                    raise
                return scripts
            if script is not None:
                scripts.append(script)
    return scripts


class _FamilyGoal:
    """What every case of one family induction shares, read off the statement once."""

    def __init__(
        self,
        goal: Forall,
        families: frozenset[str],
        lemmas: list[Lemma],
        names: list[str],
        variables: list[Var],
        naturals: dict[str, str],
        introduced: dict[str, str],
    ) -> None:
        self.goal = goal
        self.families = families
        self.lemmas = lemmas
        self.names = names
        self.variables = variables
        self.naturals = naturals
        self.introduced = introduced
        # a variable introduced under another name than its own is written so
        self.renaming = {
            var.name: Var(introduced[var.name])
            for var in variables
            if introduced[var.name] != lean_identifier(var.name)
        }


def _family_induction(
    statement: LeanStatement, shared: _FamilyGoal, target: Var, step: int, finder: Finder
) -> str | None:
    """The script for an induction on ``target`` with this step; ``None`` if a case has none."""
    goal, renaming = shared.goal, shared.renaming
    order = shared.introduced[target.name]
    # the order as the cases name it: the name it is introduced under (see _goal_intro)
    name = renaming.get(target.name, target).name
    position = shared.names.index(order)
    natural_guard = shared.naturals[target.name]
    if shared.names[position + 1] != natural_guard:
        return None
    # Only the order and the guard that makes it a natural are introduced to
    # be traded for a Nat; the rest of the goal stays as the statement binds it,
    # so the induction hypothesis takes the order's other guards, the later
    # variables and the goal's guards in the order they are printed. The
    # earlier variables are reverted before the induction, so the hypothesis
    # holds at any values of them too, and come first.
    earlier = shared.names[:position]
    later = shared.names[position + 2 :]
    used = set(shared.names) | {binder for binder, _ in statement.binders}
    used |= {hypothesis for hypothesis, _ in statement.hypotheses}
    induction_name = _fresh("ih", used)
    below = _fresh("hbase", used)
    successor = _fresh("k", used)
    smaller = _fresh("m", used)
    body = substitute(goal.body, renaming)
    domains = {var.name: domain for var, domain in goal.binders}
    index = [var.name for var, _ in goal.binders].index(target.name)

    # the names every case has in scope, and what is known of their values
    types: dict[str, Any] = dict(statement.types)
    bounds: dict[str, tuple[Any, Any]] = {}
    for variable, sort in statement.types.items():
        found = _bounds_of(sort)
        if found is not None:
            bounds[variable] = found
    for var, domain in goal.binders:
        if var.name == target.name:
            continue
        renamed = renaming.get(var.name, var).name
        types[renamed] = substitute_domain(domain, renaming)
        found = _bounds_of(types[renamed])
        if found is not None:
            bounds[renamed] = found
    # the order's own upper bound, a point of Fin[n] being at most n - 1
    _, highest = _bounds_of(substitute_domain(domains[target.name], renaming)) or (0, None)

    def induction_hypothesis(below_this: Any) -> Lemma | None:
        """The induction hypothesis, at every order below ``below_this``.

        Its premises are in the order Lean's hypothesis takes them: the
        smaller order and that it is smaller, then the earlier variables,
        each with its domain's guards, then the order's own guards beyond
        ``0 ≤ m``, then the later variables with theirs, then the goal's
        guards.
        """
        m = Var(smaller)
        values = {**renaming, target.name: m}
        premises: list[tuple[str, Any]] = [
            ("value", smaller),
            ("proof", Comparison(m, "<", below_this)),
        ]
        binders: list[tuple[Var, Any]] = [(m, Nat)]

        def generalized(var: Var, domain: Any) -> None:
            renamed = renaming.get(var.name, var)
            binders.append((renamed, substitute_domain(domain, values)))
            premises.append(("value", renamed.name))
            premises.extend(
                ("proof", substitute(guard, values)) for guard in domain_conditions(var, domain)
            )

        for var, domain in goal.binders[:index]:
            generalized(var, domain)
        own = domain_conditions(target, domains[target.name])[1:]
        premises.extend(("proof", substitute(guard, values)) for guard in own)
        for var, domain in goal.binders[index + 1 :]:
            generalized(var, domain)
        premises.extend(("proof", substitute(guard, values)) for guard in conjuncts(goal.guard))
        if len(premises) - 2 != len(earlier) + len(later):
            return None
        return Lemma(
            induction_name,
            tuple(binders),
            tuple(premises),
            substitute(goal.body, values),
            conditions=(Comparison(0, "<=", m),),
        )

    # the goal's guards, which every case has as hypotheses: a guard of a
    # lemma is shown from them too (lanky.induction.Case.facts)
    guards = [substitute(guard, renaming) for guard in conjuncts(goal.guard)]

    def case(label: str, value: Any, own: dict[str, Any], inductive: bool) -> Case | None:
        """The case where the order is ``value``; ``own`` maps its new name to its bounds."""
        lemmas = list(shared.lemmas)
        if inductive:
            hypothesis = induction_hypothesis(value)
            if hypothesis is None:
                return None
            lemmas.append(hypothesis)
        return Case(
            name=label,
            goal=substitute(body, {name: value}),
            lemmas=tuple(lemmas),
            variables={**types, **dict.fromkeys(own, Nat)},
            bounds={**bounds, **own},
            families=shared.families,
            step=step,
            order=name,
            facts=tuple(substitute(guard, {name: value}) for guard in guards),
        )

    printing = {**types, name: Nat, successor: Nat}
    # the ring the equation is in, which a multiplier is ascribed: the wider side's
    ring = number_type(Add((body.left, body.right)), printing, mathlib=True)

    # the uses of the last certificate a case was closed with
    certificate: list[Use] = []
    # each case closed, with its certificate, by its name: for lanky check --proofs
    cases_closed: dict[str, tuple[Case, tuple[Use, ...]]] = {}

    def closing(this: Case | None) -> str | None:
        """The ``linear_combination`` that checks the certificate the finder gives for a case."""
        if this is None:
            return None
        try:
            uses = finder(this)
        except Exception:  # noqa: BLE001 - a hook that fails finds nothing
            return None
        if not uses:
            return None
        certificate[:] = uses
        try:
            text = _combination(statement, tuple(uses), this.lemmas, printing, ring)
        except UnsupportedTerm:
            return None
        if text is not None:
            cases_closed[this.name] = (this, tuple(uses))
        return text

    base_case = case("base", Var(name), {name: (0, step - 1)}, inductive=False)
    assert base_case is not None
    base = closing(base_case)
    split_sum = None
    if base is not None:
        base_lines = [base]
    else:
        base_lines = []
        indices = {renaming.get(var.name, var).name for var, _ in goal.binders}
        for total, variables in positive_guard_splits(base_case, indices):
            zeros = dict.fromkeys(variables, 0)
            zero = closing(
                replace(
                    base_case,
                    name="zero",
                    goal=substitute(base_case.goal, zeros),
                    bounds={**base_case.bounds, **dict.fromkeys(variables, (0, 0))},
                    facts=tuple(substitute(fact, zeros) for fact in base_case.facts),
                )
            )
            if zero is None:
                continue
            positive = closing(
                replace(
                    base_case, name="positive", facts=(*base_case.facts, Comparison(total, ">=", 1))
                )
            )
            if positive is None:
                continue
            split_sum = total
            printed = render_term(total, printing, True, statement.shadowed)
            boundary = _fresh("hzero", used)
            base_lines = [f"by_cases {boundary} : ({printed} : {statement.qualified('Int')}) = 0"]
            zero_lines = []
            for variable in variables:
                at = lean_identifier(variable)
                equal = _fresh("hvalue", used)
                zero_lines += [f"have {equal} : {at} = 0 := by omega", f"subst {at}"]
            zero_lines.append(zero)
            base_lines += [f"· {zero_lines[0]}", *(f"  {line}" for line in zero_lines[1:])]
            base_lines.append(f"· {positive}")
            break
    if not base_lines:
        base_lines = [f"interval_cases {order}"]
        for value in range(step):
            if _guard_excludes(goal.guard, target, value):
                # the goal's guard is false here, and among the hypotheses
                base_lines.append("· omega")
                continue
            closed = closing(case(str(value), value, {}, inductive=True))
            if closed is None:
                return None
            base_lines.append(f"· {closed}")
    highest_successor = None if highest is None else highest - step
    successive = closing(
        case("step", Var(successor) + step, {successor: (0, highest_successor)}, inductive=True)
    )
    if successive is None:
        return None
    # The orders the step reaches are naturals cast into the ring, k + 1 to k +
    # step, which the goal or the certificate may divide by; field_simp's own
    # discharger shows only ↑k + 1 is not zero, so the step says so of each.
    nonzero = []
    divides = _divides(body, {name}) or any(
        _divides(use.multiplier, {successor}) for use in certificate
    )
    if ring in ("ℝ", "ℂ") and divides:
        for offset in range(1, step + 1):
            fact = _fresh("hnz", used)
            nonzero.append(
                f"    try have {fact} : (({successor} : {ring}) + {offset}) ≠ 0 := "
                "by first | (norm_cast <;> omega) | norm_cast | positivity"
            )
    lines = [
        f"intro {' '.join([*earlier, order, natural_guard])}",
        f"obtain ⟨{order}, rfl⟩ := {statement.qualified('Int.eq_ofNat_of_zero_le')} "
        f"{natural_guard}",
        f"clear {natural_guard}",
    ]
    if earlier:
        lines.append(f"revert {' '.join(earlier)}")
    lines += [
        f"induction {order} using {statement.qualified('Nat.strong_induction_on')} with",
        f"| _ {order} {induction_name} =>",
    ]
    if earlier or later:
        lines.append(f"  intro {' '.join([*earlier, *later])}")
    lines += [
        f"  by_cases {below} : {order} < {step}",
        f"  · {base_lines[0]}",
        *(f"    {line}" for line in base_lines[1:]),
        f"  · obtain ⟨{successor}, rfl⟩ : ∃ {successor} : {statement.qualified('Nat')}, "
        f"{order} = {successor} + {step} := ⟨{order} - {step}, by omega⟩",
        *nonzero,
        f"    {successive}",
    ]
    # what was found, in the claim's terms, for lanky check --proofs (see lanky.outline)
    if base is not None:
        found_base = ((None, *cases_closed["base"]),)
    elif split_sum is not None:
        found_base = ((None, *cases_closed["zero"]), (None, *cases_closed["positive"]))
    else:
        found_base = tuple(
            (value, *cases_closed[str(value)])
            for value in range(step)
            if str(value) in cases_closed
        )
    plan = FamilyPlan(
        goal=goal,
        target=target,
        order=name,
        step=step,
        lowest=_lowest_order(target, goal.guard),
        successor=successor,
        hypothesis=induction_name,
        renaming=dict(renaming),
        base=found_base,
        inductive=cases_closed["step"],
        split_sum=split_sum,
    )
    return Script("\n".join(lines), f"by induction on {target.name}", plan)


def _combination(
    statement: LeanStatement,
    uses: tuple[Use, ...],
    lemmas: tuple[Lemma, ...],
    types: dict[str, Any],
    ring: str,
) -> str | None:
    """The ``linear_combination`` that checks a certificate; ``None`` if it names no lemma here.

    Each use is its lemma applied to its values, with every guard discharged
    by :data:`_GUARD_DISCHARGER`, and multiplied by its multiplier, which is
    ascribed the ring the goal is in so that Lean elaborates it there.
    """
    by_name = {lemma.name: lemma for lemma in lemmas}
    parts: list[str] = []
    # a use taken once is written first, so the combination does not open with a sign
    for use in sorted(uses, key=lambda use: not _is_number(use.multiplier, 1)):
        lemma = by_name.get(use.lemma)
        if lemma is None or len(use.arguments) != len(lemma.binders):
            return None
        values = dict(zip((var.name for var, _ in lemma.binders), use.arguments, strict=True))
        arguments = [
            render_term(values[item], types, True, statement.shadowed, atomic=True)
            if kind == "value"
            else _GUARD_DISCHARGER
            for kind, item in lemma.premises
        ]
        proof = " ".join([lemma.name, *arguments])
        multiplier = use.multiplier
        if _is_number(multiplier, 1):
            term = proof
        elif _is_number(multiplier, -1) and parts:
            parts.append(f"- {proof}")
            continue
        else:
            factor = render_term(multiplier, types, True, statement.shadowed)
            term = f"({factor} : {ring}) * ({proof})"
        parts.append(f"+ {term}" if parts else term)
    if not parts:
        return None
    return f"linear_combination (norm := {combination_norm(statement)}) {' '.join(parts)}"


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
            if isinstance(goal, prim.Comparison) and goal.operator == "==":
                left = goal.left
                if isinstance(left, Elementary) and left.function == "exp":
                    exp_log = statement.qualified("Complex.exp_log")
                    ladder.append(f"apply {exp_log}\n{_nonzero(statement)}")
                if isinstance(left, prim.Product) and any(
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
        if isinstance(node, prim.ExpressionNode):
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


# {{{ obligations: a plugin's claim in parts, with its solver's hints


def _side_tactics(condition: LeanStatement) -> tuple[str, ...]:
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        prover = getattr(strategy, "side_condition_proof", None)
        if callable(prover):
            proof = prover(condition.name)
            if proof is not None:
                return (proof,)
    return SIDE_CONDITION_TACTICS


def _side_condition_reason(condition: Any) -> str:
    """Why a statement is declined whose side condition Lean could not prove."""
    from lanky.plugins import registry

    for strategy in registry.tactic_strategies:
        explainer = getattr(strategy, "side_condition_reason", None)
        if callable(explainer):
            reason = explainer(condition)
            if reason:
                return str(reason)
    if "_branch_cut_" not in condition.name:
        return (
            f"Lean could not prove the domain side condition: {condition.proposition}"
        )
    return (
        f"Lean could not prove {condition.proposition}, so the statement "
        "may take a complex logarithm or square root on its branch cut, "
        "where cmath picks a side by the sign of a zero imaginary part "
        "and Lean's complex numbers have no signed zero, or the "
        "logarithm of zero, which has no value in Python"
    )


def _fallback_attempts(part: Any, statement: LeanStatement) -> list[tuple[str, str]]:
    """The scripts a part's ``fallback`` hints make, with its own, ``omega`` alone left out.

    The fallback's hints are added to the part's, not put in their place: a
    part may need an instance of a hypothesis, or the products of unknowns
    its plugin found, which its hints give, and a case split, which only its
    fallback does, in one script.
    """
    from dataclasses import replace as replaced

    from lanky.obligations import Hints

    try:
        more = part.fallback()
    except Exception:  # noqa: BLE001 - a solver's failure is no hint
        return []
    if not more:
        return []
    own = part.hints
    hints = Hints(
        instances=(*own.instances, *more.instances),
        witness=more.witness or own.witness,
        splits=(*own.splits, *more.splits),
        applications=(*own.applications, *more.applications),
        products=(*own.products, *more.products),
        quotients=(*own.quotients, *more.quotients),
        ring=own.ring or more.ring,
    )
    return [
        (how, tactic)
        for how, tactic in attempts(replaced(part, hints=hints, fallback=None), statement)
        if how != "omega"
    ]



#: How many parts a reason names before it counts the rest.
_PARTS_SHOWN = 3


def _missed_text(records: list[dict]) -> str:
    """Why a claim was not proved, in plain words: which parts, and what Lean did.

    ``Lean ran out of time``, or ``Lean proved 3 of its 5 parts, and found no
    proof for u[t, i + 1] read by S0 after u[t + 1, i] is written by S0``. A
    part is named by its label, the plugin's words for it, and at most
    :data:`_PARTS_SHOWN` of them are named. What Lean said stays in each
    part's record, which ``--show-lean`` prints.
    """
    missed = [record for record in records if not record.get("proved")]
    if len(records) == 1:
        return f"Lean {missed[0].get('short') or missed[0].get('reason', '')}"
    by_reason: dict[str, list[str]] = {}
    for record in missed:
        short = record.get("short") or record.get("reason", "")
        by_reason.setdefault(short, []).append(record.get("label") or record["name"])
    said = []
    for short, labels in by_reason.items():
        shown = "; ".join(labels[:_PARTS_SHOWN])
        if len(labels) > _PARTS_SHOWN:
            shown += f"; and {len(labels) - _PARTS_SHOWN} more"
        said.append(f"{short} for {shown}")
    proved = len(records) - len(missed)
    return f"Lean proved {proved} of its {len(records)} parts, and {', and '.join(said)}"


_WITNESS_HOW = re.compile(r"\Aomega, with (?:the witness|a witness in (?P<pieces>\d+) pieces)\Z")


def _how_text(records: list[dict], decider: str | None = None) -> str:
    """What proved the parts, in plain words, and how many each way when there are several.

    ``omega`` when every part was; ``omega, checked at isl's witness`` for a
    part whose script took the witness the solver found, which Lean checked;
    and ``192 parts by omega; 2 parts checked at isl's witness`` for several
    ways. ``decider`` is the solver's name, ``the solver`` when not given.
    """
    whose = f"{decider}'s" if decider else "the solver's"

    def plain(how: str) -> str:
        witness = _WITNESS_HOW.match(how)
        if witness is None:
            return how
        pieces = witness.group("pieces")
        return f"checked at {whose} witness" + (f" in {pieces} pieces" if pieces else "")

    counts: dict[str, int] = {}
    for record in records:
        if record.get("how"):
            counts[record["how"]] = counts.get(record["how"], 0) + 1
    if not counts:
        return "omega"
    if len(counts) == 1:
        (how,) = counts
        return how if _WITNESS_HOW.match(how) is None else f"omega, {plain(how)}"
    said = []
    for how, count in counts.items():
        phrase = plain(how)
        if phrase == how:
            phrase = f"by {how}"
        said.append(f"{count} {'part' if count == 1 else 'parts'} {phrase}")
    return "; ".join(said)


class _Unkept(Exception):
    """An answer the cache does not hold, and no stop record passes over: Lean has to be asked."""


def _condition_sources(
    condition: LeanStatement, index: int, pins: dict[int, str]
) -> list[str]:
    if index in pins:
        return [condition.source(pins[index])]
    scripts = []
    body = condition.goal_term
    while isinstance(body, Forall):
        body = body.body
    if isinstance(body, prim.Comparison) and body.operator == "!=":
        scripts.append(_nonzero(condition))
    if isinstance(body, prim.LogicalOr) and any(
        isinstance(child, Exists) for child in body.children
    ):
        # A pointwise proof on the first arm also works when no witness is
        # readily computed. On the other arm Lean checks the complete witness.
        scripts.append(
            f"intros\nfirst | (right; {_WITNESS}) "
            f"| (left; intros; try norm_num; {_OFF_THE_CUT_CLOSERS}; done)"
        )
    scripts.extend(f"intros\n{tactic}" for tactic in _side_tactics(condition))
    return [condition.source(script) for script in scripts]


def _claim_questions(
    statement: LeanStatement, ladder: list[str], pins: dict[int, str]
) -> list[str]:
    """The declarations Lean may receive, including individually pinned conditions."""
    sources = [
        source
        for index, condition in enumerate(statement.side_conditions)
        for source in _condition_sources(condition, index, pins)
    ]
    return sources + [statement.source(tactic) for tactic in ladder]


#: What an attempt the stop record passes over answers on a check after the
#: one that stopped (:meth:`LeanOracle._part_from_cache`): not answered.
_LEFT_OPEN = "not answered in the time the check that kept it had"


# }}}


# {{{ the oracle


class LeanOracle:
    """Establish facts by proving them in Lean (core Lean or Mathlib)."""

    name = "lean"

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        session: LeanSession | None = None,
        budget: float | None = None,
        vacuity_budget: float | None = None,
    ) -> None:
        self.timeout = timeout
        self.budget = budget
        self.vacuity_budget = vacuity_budget
        self._pinned = session
        self._sessions: dict[str | None, LeanSession] = {}
        self.tactics: dict[str, str] = {}
        self.side_tactics: dict[str, dict[int, str]] = {}
        self.certificates: dict[str, Finder] = {}
        self.declines: dict[str, str] = {}
        self.proofs: ProofCache | None = None
        self._on_path: tuple[str] | None = None
        self.proved_texts = ProvedTexts()

    def _decline(self, fact: Fact, reason: str, **extra: Any) -> Fact:
        return fact.with_status(
            fact.status, lean_declined=reason, declined=f"{self.name}: {reason}", **extra
        )

    def _ensure_cache(self) -> ProofCache:
        if self.proofs is None:
            self.proofs = ProofCache(default_proof_cache_dir())
        return self.proofs

    def _cache_key(self, session: LeanSession) -> str | None:
        if session.mathlib is not None:
            return _mathlib_key(session.mathlib)
        return session.version if self._pinned is not None else self._cache_version()

    @property
    def session(self) -> LeanSession:
        """The active :class:`LeanSession` for the current mode."""
        if self._pinned is not None:
            return self._pinned
        project = mathlib_mode.project_directory()
        session = self._sessions.get(project)
        if session is None:
            session = self._sessions[project] = _shared_session(project)
        session.timeout = self.timeout
        return session

    def _core_first(self) -> LeanSession:
        session = self.session
        if session.mathlib is None:
            return session
        core = self._sessions.get(None)
        if core is None:
            core = self._sessions[None] = _shared_session(None)
        core.timeout = self.timeout if session is not self._pinned else session.timeout
        return core

    @property
    def _pool(self) -> list[LeanSession]:
        first = self._core_first()
        pool = first._pool or []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def close(self) -> None:
        """Stop every REPL opened by this oracle."""
        taken = [*self._sessions.values()]
        if self._pinned is not None:
            taken.append(self._pinned)
        for first in dict.fromkeys(taken):
            with _SHARED_LOCK:
                members = list(first._pool or [first])
                if first._pool is not None:
                    del first._pool[1:]
            for session in members:
                session.close()

    @session.setter
    def session(self, session: LeanSession) -> None:
        self._pinned = session

    def trust_class(self) -> str:
        """Lean's kernel checks the proof (``"kernel"``)."""
        return "kernel"

    def availability(self) -> tuple[bool, str]:
        """Whether Lean can be driven here, and the one-line reason if not."""
        if os.environ.get("LANKY_LEAN_DISABLE"):
            return False, "disabled by LANKY_LEAN_DISABLE"
        if shutil.which("lean") is None:
            return False, "lean is not on PATH"
        if not _lean_interact_installed():
            return False, 'lean_interact is not installed (pip install "lanky[lean]")'
        session = self.session
        if session.mathlib is not None:
            return self._mathlib_availability(session)
        if session.error is not None:
            return False, session.error
        if session.server is None:
            version = session.version or self._cache_version()
            built = "untested until the first fact: the REPL is built on demand"
            return True, f"{built}, Lean {version}" if version else built
        return True, f"Lean {session.version}" if session.version else ""

    @staticmethod
    def _mathlib_availability(session: LeanSession) -> tuple[bool, str]:
        assert session.mathlib is not None
        if session.error is not None:
            return False, session.error
        problem = mathlib_mode.problem(session.mathlib)
        if problem is not None:
            return False, problem
        if session.server is None:
            version = mathlib_mode.toolchain(session.mathlib)
            pinned = os.environ.get("LANKY_LEAN_VERSION")
            if pinned and version and pinned.lstrip("v") != version.lstrip("v"):
                return False, (
                    f"LANKY_LEAN_VERSION is {pinned}, but the Mathlib project at "
                    f"{session.mathlib} runs Lean {version}"
                )
            revision = mathlib_mode.revision(session.mathlib)
            tag = revision.split(" (", 1)[0] if revision else None
            lean = f"Lean {version}, " if version else ""
            mathlib = f"Mathlib {tag}" if tag else "Mathlib"
            return True, (
                "untested until the first fact: the REPL is built on demand, "
                f"{lean}with {mathlib} from {session.mathlib}"
            )
        return True, f"Lean {session.version} with Mathlib {session.mathlib_revision}"

    def refused_scripts(self) -> dict[str, dict[str, str]]:
        """Scripts pinned on this oracle via :func:`use_tactic` that the screen refuses."""
        found: dict[str, dict[str, str]] = {}
        for fact_id, script in self.tactics.items():
            said = refused_account(script)
            if said is not None:
                found.setdefault(fact_id, said)
        for fact_id, pins in self.side_tactics.items():
            for script in pins.values():
                said = refused_account(script)
                if said is not None:
                    found.setdefault(fact_id, said)
        return found

    def forget_scripts(self, fact_ids: Any) -> None:
        """Remove scripts pinned for ``fact_ids`` on this oracle."""
        for fact_id in fact_ids:
            self.tactics.pop(fact_id, None)
            self.side_tactics.pop(fact_id, None)

    def can_establish(self, fact: Fact, /) -> bool:
        """Whether ``fact`` lands in the active Lean fragment or offers a Lean obligation."""
        if fact.term is None:
            return False
        if callable(getattr(fact.term, "lean_obligation", None)):
            return True
        try:
            claim_statement(fact, self._mathlib())
        except (UnsupportedTerm, AttributeError, TypeError, ValueError):
            return False
        return True

    def not_taken(self, fact: Fact, /) -> dict[str, Any]:
        """Provenance explaining why :meth:`can_establish` declined ``fact``."""
        if fact.term is None or callable(getattr(fact.term, "lean_obligation", None)):
            return {}
        try:
            claim_statement(fact, self._mathlib())
        except UnsupportedTerm as exc:
            return {"lean_declined": str(exc)}
        except (AttributeError, TypeError, ValueError) as exc:
            return {
                "lean_declined": (
                    f"the Lean printer could not state it ({type(exc).__name__}: {exc})"
                )
            }
        return {}

    def missing(self, fact: Fact, /) -> tuple[str, ...]:
        """Components (``"lean"``, ``"mathlib"``, ``"cas"``) missing to prove ``fact``."""
        settled = (Status.PROVED, Status.CERTIFIED, Status.REFUTED)
        if fact.status in settled or fact.is_reading or fact.is_cited or fact.term is None:
            return ()
        if fact.provenance.get("unfaithful") or fact.id in self.declines:
            return ()
        available, _ = self.availability()
        with_mathlib = mathlib_mode.project_directory() is not None
        if callable(getattr(fact.term, "lean_obligation", None)):
            if available:
                return ("mathlib",) if fact.provenance.get("lean_needs_mathlib") else ()
            try:
                obligation = obligation_of(fact.term)
            except Exception:  # noqa: BLE001
                return ()
            if obligation is None or obligation.declined or not obligation.parts:
                return ()
            reals = any(getattr(part, "mathlib", False) for part in obligation.parts)
            return ("lean", "mathlib") if reals and not with_mathlib else ("lean",)
        stated: dict[bool, LeanStatement] = {}
        for mathlib in (False, True):
            try:
                stated[mathlib] = claim_statement(fact, mathlib)
            except (UnsupportedTerm, AttributeError, TypeError, ValueError):
                continue
        if not stated:
            return ()
        needs: list[str] = []
        if not available:
            needs.append("lean")
        if False not in stated and not with_mathlib:
            needs.append("mathlib")
        if (
            available
            and with_mathlib
            and True in stated
            and not _sympy_imports()
            and induction_over_families(stated[True])
        ):
            needs.append("cas")
        return tuple(needs)

    def remedy(self, piece: str, /) -> str:
        """One-line installation command for a missing piece named by :meth:`missing`."""
        if piece == "lean":
            disabled = bool(os.environ.get("LANKY_LEAN_DISABLE"))
            steps = []
            if disabled or not _lean_interact_installed():
                steps.append('pip install "lanky[lean]"')
            if disabled or shutil.which("lean") is None:
                steps.append(
                    f"Lean {mathlib_mode.MATHLIB_REVISION} from elan "
                    f"(elan default {mathlib_mode.TOOLCHAIN})"
                )
            return ", and ".join(steps)
        if piece == "mathlib":
            return (
                "python -m lanky.mathlib ~/mathlib (about 7 GB), then "
                "export LANKY_LEAN_MATHLIB=~/mathlib"
            )
        if piece == "cas":
            return 'pip install "lanky[cas]"'
        return ""

    def _mathlib(self) -> bool:
        return self.session.mathlib is not None

    def _budget(self, fact: Fact) -> float | None:
        vacuity = fact.kind in VACUITY_KINDS
        given = self.vacuity_budget if vacuity else self.budget
        if given is not None and not math.isfinite(given):
            keyword = "vacuity_budget" if vacuity else "budget"
            raise ValueError(
                f"the oracle's {keyword} is {given!r}, which is not a finite number of seconds"
            )
        if given is None:
            variable = "LANKY_LEAN_VACUITY_BUDGET" if vacuity else "LANKY_LEAN_BUDGET"
            text = os.environ.get(variable)
            if text is None:
                given = DEFAULT_VACUITY_BUDGET if vacuity else DEFAULT_BUDGET
            else:
                try:
                    given = float(text)
                except ValueError:
                    given = math.nan
                if not math.isfinite(given):
                    raise ValueError(
                        f"{variable} is {text!r}, which is not a finite number of seconds"
                    )
        return given if given > 0 else None

    def establish(self, fact: Fact, /) -> Fact | None:
        """Prove ``fact`` via Lean (cache, core routing, tactic ladder, or obligation parts)."""
        self.proved_texts.forget(fact.id)
        declined = self.declines.get(fact.id)
        if declined is not None:
            return self._decline(fact, declined)
        if callable(getattr(fact.term, "lean_obligation", None)):
            return self._establish_obligation(fact)
        session = self.session
        core = self._core_route(fact, session)
        if core is not None:
            proved = self._establish_claim(fact, core)
            if proved.status is Status.PROVED:
                return proved
            self.proved_texts.forget(fact.id)
        return self._establish_claim(fact, session)

    def _core_route(self, fact: Fact, session: LeanSession) -> LeanSession | None:
        if session.mathlib is None or session is self._pinned or fact.kind in VACUITY_KINDS:
            return None
        if (
            self.side_tactics.get(fact.id)
            or fact.id in self.certificates
            or fact.id in self.tactics
        ):
            return None
        try:
            if known_proof(fact) is not None:
                return None
            statement = claim_statement(fact, False)
        except (UnsupportedTerm, ValueError):
            return None
        return None if statement.side_conditions else self._core_first()

    def _establish_claim(self, fact: Fact, session: LeanSession) -> Fact:
        mathlib = session.mathlib is not None
        try:
            statement = claim_statement(fact, mathlib)
        except UnsupportedTerm as exc:
            return self._decline(fact, str(exc))
        available, reason = self.availability()
        if not available:
            return self._decline(fact, reason)
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return self._decline(fact, str(exc))
        until = None if budget is None else time.monotonic() + budget
        self._ensure_cache()
        pins = self.side_tactics.get(fact.id, {})
        for index, script in pins.items():
            said = refused_account(script)
            if said is not None:
                return self._decline(fact, said["reason"], tactic_refused=said)
            if index >= len(statement.side_conditions):
                count = len(statement.side_conditions)
                return self._decline(
                    fact,
                    f"pinned side condition {index} exceeds the statement's {count} conditions",
                )
        override = self.tactics.get(fact.id)
        library = False
        if override is None:
            try:
                override = known_proof(fact)
            except ValueError as exc:
                return self._decline(fact, str(exc))
            library = override is not None
        if override is not None:
            refused = refusal(override, library=library)
            if refused is not None:
                why, _fix = refused
                if library:
                    return self._decline(
                        fact, f"the library proof kept for it is not sent to Lean: {why}"
                    )
                said = refused_account(override)
                assert said is not None
                return self._decline(fact, said["reason"], tactic_refused=said)
            ladder = [override]
        else:
            try:
                ladder = tactic_ladder(statement, self.certificates.get(fact.id), until)
            except ValueError as exc:
                return self._decline(fact, str(exc))
        key = self._cache_key(session)
        if key is not None:
            kept = self._claim_from_cache(fact, statement, ladder, key, budget)
            if kept is not None:
                return kept
        if not session.ready():
            return fact.with_status(fact.status, lean_tried=0, lean_reason=session.error)
        until = None if budget is None else time.monotonic() + budget
        short: list[str] = []
        proved: str | None = None
        outcome: dict[str, Any] | None
        conditions, declined = self._side_conditions(statement, pins, until, short)
        if declined is not None:
            if session.error is not None:
                return fact.with_status(fact.status, lean_tried=0, lean_reason=session.error)
            if _spent(until):
                outcome = {
                    "lean_tried": 0,
                    "lean_budget": budget,
                    "lean_reason": (
                        f"the ladder's budget of {budget:g} s ran out while the statement's "
                        "side conditions were tried"
                    ),
                }
            else:
                outcome = {"lean_declined": declined, "declined": f"{self.name}: {declined}"}
            return self._stopping(fact, session, statement, ladder, budget, short, outcome)
        last = ""
        tried = 0
        for tactic in ladder:
            source = statement.source(tactic)
            if _spent(until):
                short.append(source)
                break
            closed, detail, _cached, answered = self._ask(session, source, until)
            if detail == BUDGET_SPENT:
                short.append(source)
                break
            if not answered and _out_of_time(detail):
                short.append(source)
            tried += 1
            if closed:
                proved = tactic
                break
            last = detail
            if session.error is not None:
                break
        if session.error is not None:
            return fact.with_status(fact.status, lean_tried=tried, lean_reason=session.error)
        if proved is not None:
            outcome = None
        elif tried < len(ladder):
            spent = (
                f"the ladder's budget of {budget:g} s ran out after {tried} of its "
                f"{len(ladder)} attempts"
            )
            outcome = {
                "lean_tried": tried,
                "lean_budget": budget,
                "lean_reason": f"{spent}; the last: {last}" if last else spent,
            }
        else:
            outcome = {"lean_tried": tried, "lean_reason": last}
        result = self._stopping(fact, session, statement, ladder, budget, short, outcome)
        if proved is None:
            return result
        source = statement.source(proved)
        return self._proved_claim(fact, statement, proved, source, conditions, session.version)

    def written(self, source: str, fact: Fact | None = None) -> tuple[dict | None, str, bool]:
        """Check compiled written proof ``source``; return ``(record, reason, cached)``."""
        available, reason = self.availability()
        if not available:
            return None, reason, False
        session = self.session
        cache = self._ensure_cache()
        key = self._cache_key(session)
        if key is not None:
            kept = cache.said(key, source)
            if kept is not None:
                return kept, "", True
        if not session.ready():
            return None, session.error or "no Lean session", False
        budget: float | None = None
        if fact is not None:
            try:
                budget = self._budget(fact)
            except ValueError as exc:
                return None, str(exc), False
        until = None if budget is None else time.monotonic() + budget
        record, reason = session.said(source, until)
        if record is not None:
            answered = self._answer_key(session)
            if answered is not None:
                cache.keep_said(answered, source, record)
        return record, reason, False

    def _stopping(
        self,
        fact: Fact,
        session: LeanSession,
        statement: LeanStatement,
        ladder: list[str],
        budget: float | None,
        short: list[str],
        outcome: dict | None,
    ) -> Fact:
        if short and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None:
                self.proofs.stop(
                    key,
                    _claim_questions(statement, ladder, self.side_tactics.get(fact.id, {})),
                    budget,
                    session.timeout,
                    {"fields": outcome},
                )
        return fact.with_status(fact.status, **(outcome or {}))

    def _proved_claim(
        self,
        fact: Fact,
        statement: LeanStatement,
        tactic: str,
        source: str,
        conditions: list[str],
        version: str | None,
    ) -> Fact:
        extra: dict[str, Any] = {}
        if statement.citable and fact.term is not None:
            kept = self.proved_texts.record(
                Proved(
                    fact.id,
                    statement.declared_name,
                    statement.as_cited,
                    statement.mathlib,
                    fact.term,
                    source=source,
                )
            )
            if kept:
                extra["lean_as_cited"] = statement.as_cited
        if conditions:
            source = "\n".join((*conditions, source))
            extra["lean_side_conditions"] = [
                condition.proposition for condition in statement.side_conditions
            ]
        if statement.mathlib:
            source = f"import Mathlib\n\n{source}"
            directory = self.session.mathlib
            extra["lean_mathlib"] = self.session.mathlib_revision or (
                mathlib_mode.revision(directory) if directory else None
            )
        extra["found_proof"] = found_proof(
            fact, statement, tactic, given=fact.id in self.tactics
        )
        return fact.with_status(
            Status.PROVED,
            self.name,
            tactic=tactic,
            lean_source=source,
            lean_version=version,
            **extra,
        )

    def _claim_from_cache(
        self,
        fact: Fact,
        statement: LeanStatement,
        ladder: list[str],
        key: str,
        budget: float | None = None,
    ) -> Fact | None:
        cache = self.proofs
        if cache is None:
            return None
        questions = _claim_questions(statement, ladder, self.side_tactics.get(fact.id, {}))
        stop: dict | None | bool = False

        def read(source: str) -> tuple[bool, str] | None:
            nonlocal stop
            kept = cache.get(key, source)
            if kept is not None:
                return kept
            if stop is False:
                stop = cache.stopped(key, questions, budget, self.session.timeout)
            if not stop:
                raise _Unkept
            return None

        def stopped() -> Fact | None:
            fields = stop.get("fields") if isinstance(stop, dict) else None
            return fact.with_status(fact.status, **fields) if isinstance(fields, dict) else None

        try:
            conditions: list[str] = []
            pins = self.side_tactics.get(fact.id, {})
            for index, condition in enumerate(statement.side_conditions):
                closing = None
                for source in _condition_sources(condition, index, pins):
                    kept = read(source)
                    if kept is not None and kept[0]:
                        closing = source
                        break
                if closing is None:
                    if stop:
                        return stopped()
                    return self._decline(fact, _side_condition_reason(condition))
                conditions.append(closing)
            last = ""
            for tactic in ladder:
                source = statement.source(tactic)
                kept = read(source)
                if kept is None:
                    continue
                closed, detail = kept
                if closed:
                    version = key
                    if statement.mathlib:
                        directory = self.session.mathlib
                        version = mathlib_mode.toolchain(directory) if directory else None
                    return self._proved_claim(
                        fact, statement, tactic, source, conditions, version
                    )
                last = detail
        except _Unkept:
            return None
        if stop:
            return stopped()
        return fact.with_status(fact.status, lean_tried=len(ladder), lean_reason=last)

    def _side_conditions(
        self,
        statement: LeanStatement,
        pins: dict[int, str],
        until: float | None = None,
        short: list[str] | None = None,
    ) -> tuple[list[str], str | None]:
        session = self.session
        proved: list[str] = []
        for index, condition in enumerate(statement.side_conditions):
            closing = None
            for source in _condition_sources(condition, index, pins):
                closed, detail, _cached, answered = self._ask(session, source, until)
                if closed:
                    closing = source
                    break
                if not answered and _out_of_time(detail) and short is not None:
                    short.append(source)
                if session.error is not None:
                    return proved, session.error
                if _spent(until):
                    if short is not None:
                        short.append(source)
                    return proved, BUDGET_SPENT
            if closing is None:
                return proved, _side_condition_reason(condition)
            proved.append(closing)
        return proved, None

    # {{{ obligations

    def _establish_obligation(self, fact: Fact) -> Fact:
        try:
            obligation = obligation_of(fact.term)
        except Exception as exc:  # noqa: BLE001
            obligation = None
            reason = f"the claim could not be stated for Lean ({type(exc).__name__}: {exc})"
        else:
            reason = "the claim is stated with nothing for Lean to check"
        if obligation is not None and obligation.declined:
            reason = obligation.declined
        if obligation is None or obligation.declined or not obligation.parts:
            return self._decline(fact, reason)
        if fact.status is Status.REFUTED and obligation.counterexample is None:
            return fact.with_status(
                fact.status,
                lean_counterexample=(
                    "Lean did not check the refutation: no counterexample to it "
                    "was stated for Lean"
                ),
            )
        available, why = self.availability()
        if not available:
            return self._decline(fact, why)
        counter = obligation.counterexample
        if counter is not None:
            refuted = next((p for p in obligation.parts if p.name == counter.part), None)
            reals = refuted is not None and bool(getattr(refuted, "mathlib", False))
        else:
            reals = any(getattr(part, "mathlib", False) for part in obligation.parts)
        if reals and not self._mathlib():
            reason = (
                "the claim is about real numbers, which core Lean does not have; "
                "where Mathlib is (LANKY_LEAN_MATHLIB), Lean checks it"
            )
            return self._decline(fact, reason, lean_needs_mathlib=True)
        try:
            budget = self._budget(fact)
        except ValueError as exc:
            return self._decline(fact, str(exc))
        self._ensure_cache()
        owner = fact.owner or fact.id
        directory = self.session.mathlib if reals else None
        version = self._cache_version()
        real_key = _mathlib_key(directory) if reals else None
        records: list[dict] | None = None
        pending = obligation.parts
        cached: list[dict | None] = [None] * len(pending)
        if counter is not None:
            key = real_key if reals else version
            if key is not None:
                found = self._check_counterexample(fact, obligation, owner, None, key, budget)
                if found is not None:
                    return found
        else:
            cached = self._cached_parts(obligation.parts, owner, version, real_key, budget)
            pending = tuple(
                part for part, record in zip(obligation.parts, cached, strict=True)
                if record is None
            )
            if not pending:
                records = [record for record in cached if record is not None]
                if reals:
                    version = mathlib_mode.toolchain(directory) if directory else None
        if records is None:
            if counter is not None:
                core, on_reals = not reals, reals
            else:
                core = any(not getattr(part, "mathlib", False) for part in pending)
                on_reals = any(getattr(part, "mathlib", False) for part in pending)
            sessions = self._part_sessions() if core else []
            if core and not sessions:
                return fact.with_status(
                    fact.status, lean_tried=0, lean_reason=self._pool_error()
                )
            real_count = (
                1 if counter is not None
                else sum(bool(getattr(part, "mathlib", False)) for part in pending)
            )
            if on_reals and not self._ready_mathlib_workers(real_count):
                return fact.with_status(
                    fact.status, lean_tried=0, lean_reason=self.session.error
                )
            until = None if budget is None else time.monotonic() + budget
            if counter is not None:
                checked = self._check_counterexample(
                    fact, obligation, owner, until, budget=budget
                )
                assert checked is not None
                return checked
            fresh = iter(self._check_parts(pending, owner, until, budget))
            records = [next(fresh) if record is None else record for record in cached]
            if reals:
                version = self.session.version or mathlib_mode.toolchain(directory)
            else:
                version = sessions[0].version
        common: dict[str, Any] = {"lean_parts": records, "lean_version": version}
        printed = sorted(
            {
                str(note.get("theorem"))
                for record in records
                for note in record.get("cited", ())
                if note.get("restated") == "by the printer"
            }
        )
        if printed:
            common["lean_restated_by_printer"] = printed
        if obligation.decider:
            common["lean_decider"] = obligation.decider
        if obligation.stated_by:
            common["lean_stated_by"] = obligation.stated_by
        if reals:
            common["lean_mathlib"] = self.session.mathlib_revision or (
                mathlib_mode.revision(directory) if directory else None
            )
        if all(record.get("proved") for record in records):
            source = "\n".join(record["source"] for record in records)
            if reals:
                source = f"import Mathlib\n\n{source}"
            result = fact.with_status(
                Status.PROVED,
                self.name,
                tactic=_how_text(records, obligation.decider),
                lean_source=source,
                **common,
            )
            if obligation.rests_on:
                result = replace(
                    result,
                    rests_on=tuple(dict.fromkeys((*fact.rests_on, *obligation.rests_on))),
                )
            return result
        return fact.with_status(
            fact.status, lean_tried=len(records), lean_reason=_missed_text(records), **common
        )

    def _pool_error(self) -> str:
        if self._pool and self._pool[0].error:
            return self._pool[0].error
        return "no Lean session could be started"

    def _ready_mathlib_workers(self, count: int) -> bool:
        first = self.session
        if not first.ready():
            return False
        pool = _pool_of(first)
        wanted = min(count, _mathlib_jobs())
        active = [first]
        for worker in pool[1:]:
            if len(active) >= wanted or worker.ready():
                active.append(worker)
        pool[:] = active
        while len(pool) < wanted:
            try:
                worker = first.twin()
            except ValueError:
                break
            if not worker.ready():
                break
            pool.append(worker)
        return True

    def _part_sessions(self) -> list[LeanSession]:
        first = self._core_first()
        pool = _pool_of(first)
        if not first.ready():
            return []
        for session in pool[1:]:
            session.timeout = first.timeout
        return pool

    def _cache_version(self) -> str | None:
        if self._pool and self._pool[0].server is not None:
            return self._pool[0].version
        pinned = os.environ.get("LANKY_LEAN_VERSION")
        if pinned:
            return pinned
        if _lean_session._RESOLVED != ():
            return _lean_session._RESOLVED  # type: ignore[return-value]
        if self._on_path is None:
            self._on_path = (_lean_session._lean_on_path_version() or "",)
        return self._on_path[0] or None

    def _cached_parts(
        self,
        parts: Any,
        owner: str,
        version: str | None,
        real_key: str | None = None,
        budget: float | None = None,
    ) -> list[dict | None]:
        records = []
        for part in parts:
            mathlib = bool(getattr(part, "mathlib", False))
            key = real_key if mathlib else version
            record = None
            if key is not None:
                record = self._part_from_cache(
                    part, owner, key, budget, self._part_timeout(mathlib)
                )
            records.append(record)
        return records

    def _part_from_cache(
        self, part: Any, owner: str, key: str, budget: float | None, timeout: float
    ) -> dict | None:
        cache = self.proofs
        if cache is None:
            return None
        passed = False

        def kept(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal passed
            found = cache.get(key, source)
            if found is not None:
                return found[0], found[1], True, True
            passed = True
            return False, _LEFT_OPEN, True, False

        questions: list[str] = []
        record = self._check_part(part, owner, None, kept, questions)
        if record is None or not passed:
            return record
        stop = cache.stopped(key, questions, budget, timeout) if questions else None
        if not stop:
            return None
        if record.get("proved"):
            return record
        stored = stop.get("record")
        if not isinstance(stored, dict) or stored.get("proved"):
            return None
        return {**stored, "cached": True}

    def _part_timeout(self, mathlib: bool) -> float:
        if mathlib:
            return self.session.timeout
        if self._pool:
            return self._pool[0].timeout
        session = self.session
        return session.timeout if session.mathlib is None else self.timeout

    def _check_parts(
        self, parts: Any, owner: str, until: float | None, budget: float | None = None
    ) -> list[dict]:
        records: dict[int, dict] = {}
        for mathlib in (True, False):
            indices = [
                index for index, part in enumerate(parts)
                if bool(getattr(part, "mathlib", False)) == mathlib
            ]
            if not indices:
                continue
            if mathlib:
                sessions = _pool_of(self.session)
                for session in sessions[1:]:
                    session.timeout = sessions[0].timeout
            else:
                sessions = self._part_sessions()
            checked = self._check_batch(
                sessions, [parts[index] for index in indices], owner, until, budget
            )
            records.update(zip(indices, checked, strict=True))
        return [records[index] for index in range(len(parts))]

    def _check_batch(
        self, sessions: list[LeanSession], parts: list, owner: str,
        until: float | None, budget: float | None,
    ) -> list[dict]:
        jobs = min(len(parts), _jobs())
        while sessions[0].mathlib is None and len(sessions) < jobs:
            try:
                sessions.append(sessions[0].twin())
            except ValueError:
                break
        jobs = min(jobs, len(sessions))
        if jobs <= 1:
            return [self._checked(sessions[0], part, owner, until, budget) for part in parts]
        import queue
        from concurrent.futures import ThreadPoolExecutor

        free: queue.Queue[LeanSession] = queue.Queue()
        for session in sessions[:jobs]:
            free.put(session)

        def check(part: Any) -> dict:
            session = free.get()
            try:
                return self._checked(session, part, owner, until, budget)
            finally:
                free.put(session)

        with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix="lanky-lean") as pool:
            return list(pool.map(check, parts))

    def _checked(
        self,
        session: LeanSession,
        part: Any,
        owner: str,
        until: float | None,
        budget: float | None = None,
    ) -> dict:
        short = False

        def ask(source: str) -> tuple[bool, str, bool, bool]:
            nonlocal short
            answer = self._ask(session, source, until)
            if not answer[3] and _out_of_time(answer[1]):
                short = True
            return answer

        questions: list[str] = []
        record = self._check_part(part, owner, until, ask, questions)
        assert record is not None
        if record.get("timed_out") and _spent(until):
            short = True
        if short and session.error is None and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None and questions:
                self.proofs.stop(key, questions, budget, session.timeout, {"record": record})
        return record

    def _ask(
        self, session: LeanSession, source: str, until: float | None
    ) -> tuple[bool, str, bool, bool]:
        if declares(source) and not audited(source):
            return False, UNAUDITED, False, True
        cache = self.proofs
        version = self._answer_key(session)
        asking = None
        if cache is not None and version is not None:
            kept = cache.get(version, source)
            if kept is not None:
                return kept[0], kept[1], True, True
            asking = cache.key(version, source)
            while asking is not None:
                with _ASKING_LOCK:
                    asked = _ASKING.get(asking)
                    if asked is None:
                        _ASKING[asking] = threading.Event()
                        break
                if not asked.wait(None if until is None else max(0.0, until - time.monotonic())):
                    asking = None
                    break
                kept = cache.get(version, source)
                if kept is not None:
                    return kept[0], kept[1], True, True
        try:
            closed, detail, answered = session.answer(source, until)
            version = self._answer_key(session)
            if answered and cache is not None and version is not None:
                cache.put(version, source, closed, detail)
        finally:
            if asking is not None:
                with _ASKING_LOCK:
                    _ASKING.pop(asking).set()
        return closed, detail, False, answered

    @staticmethod
    def _answer_key(session: LeanSession) -> str | None:
        if session.mathlib is not None:
            found = _mathlib_key(session.mathlib)
            if found is None and session.version and session.mathlib_revision:
                found = f"{session.version}+mathlib@{session.mathlib_revision}"
            return found
        return session.version

    def _check_part(
        self,
        part: Any,
        owner: str,
        until: float | None,
        ask: Any,
        questions: list[str] | None = None,
    ) -> dict | None:
        record: dict[str, Any] = {"name": part.name, "label": part.label, "proved": False}
        restated = restatements(part, self.proved_texts)
        if restated.notes:
            record["cited"] = list(restated.notes)
        if restated.refused:
            record["reason"] = restated.refused
            record["short"] = (
                "was not asked, since the part restates a cited theorem other than as "
                "Lean proved it"
            )
            return record
        try:
            statement = part_statement(part, theorem_name(owner, part), restated.texts)
        except (UnsupportedTerm, AttributeError, TypeError, ValueError) as exc:
            record["reason"] = f"it has no Lean statement ({exc})"
            record["short"] = f"had no statement of it ({exc})"
            return record
        tried = attempts(part, statement)
        if not tried:
            record["reason"] = (
                "its goal is an existential and no witness was given for it, which "
                "omega does not look for"
            )
            record["short"] = "was given no witness for what it claims exists"
            record["source"] = statement.source("sorry")
            return record
        start = time.monotonic()
        last = ""
        tried = list(tried)
        if questions is not None:
            questions.extend(statement.source(tactic) for _how, tactic in tried)
        asked = False
        while tried:
            how, tactic = tried.pop(0)
            source = statement.source(tactic)
            record["source"] = source
            if _spent(until):
                record["timed_out"] = True
                record["reason"] = "the budget ran out before Lean was asked"
                record["short"] = "ran out of time"
                break
            answer = ask(source)
            if answer is None:
                return None
            closed, detail, cached, answered = answer
            if closed:
                record.update(proved=True, how=how, cached=cached)
                record.pop("reason", None)
                record.pop("short", None)
                record.pop("timed_out", None)
                break
            if not answered:
                record["timed_out"] = True
                record["reason"] = (
                    f"Lean did not answer within the time it was given ({detail})"
                )
                record["short"] = "ran out of time"
                continue
            last = detail
            record.pop("timed_out", None)
            record["reason"] = f"no script closed it; Lean said: {last}"
            record["short"] = "found no proof"
            if not tried and not asked and callable(getattr(part, "fallback", None)):
                asked = True
                tried = _fallback_attempts(part, statement)
                if questions is not None:
                    questions.extend(statement.source(tactic) for _how, tactic in tried)
        record["seconds"] = round(time.monotonic() - start, 3)
        return record

    def _check_counterexample(
        self,
        fact: Fact,
        obligation: Any,
        owner: str,
        until: float | None,
        version: str | None = None,
        budget: float | None = None,
    ) -> Fact | None:
        counter = obligation.counterexample
        where = counter.text or ", ".join(
            f"{k}={v}" for k, v in (*counter.point.items(), *counter.tables.items())
        )
        part = next((p for p in obligation.parts if p.name == counter.part), None)
        if part is None:
            return fact.with_status(
                fact.status,
                lean_counterexample=(
                    f"Lean did not check the counterexample: it is to the part "
                    f"{counter.part}, which the claim does not have"
                ),
            )
        try:
            restated = restatements(part, self.proved_texts)
            if restated.refused:
                raise UnsupportedTerm(restated.refused)
            statement = part_statement(part, theorem_name(owner, part), restated.texts)
            sources = [
                (
                    how,
                    negation_source(part, statement, counter.point, decide, tables=counter.tables),
                )
                for how, decide in (("decide", True), ("omega", False))
            ]
        except (UnsupportedTerm, AttributeError, TypeError, ValueError) as exc:
            return fact.with_status(
                fact.status,
                lean_counterexample=f"Lean did not check the counterexample: {exc}",
            )
        questions = [source for _how, source in sources]
        session: LeanSession | None = None
        short = False
        stop: dict | None | bool = False
        if version is None:
            session = self.session if getattr(part, "mathlib", False) else self._part_sessions()[0]
            version = session.version

            def ask(source: str) -> tuple[bool, str, bool, bool] | None:
                nonlocal short
                assert session is not None
                answer = self._ask(session, source, until)
                if not answer[3] and _out_of_time(answer[1]):
                    short = True
                return answer
        else:
            mathlib = bool(getattr(part, "mathlib", False))
            timeout = self._part_timeout(mathlib)
            key = version
            if mathlib:
                project = self.session.mathlib
                version = mathlib_mode.toolchain(project) if project else None

            def ask(source: str) -> tuple[bool, str, bool, bool] | None:
                nonlocal stop
                cache = self.proofs
                kept = cache.get(key, source) if cache else None
                if kept is not None:
                    return kept[0], kept[1], True, True
                if stop is False:
                    stop = cache.stopped(key, questions, budget, timeout) if cache else None
                if not stop:
                    return None
                return False, _LEFT_OPEN, True, False

        last = ""
        heard = False
        for how, source in sources:
            answer = ask(source)
            if answer is None:
                return None
            closed, detail, _cached, answered = answer
            heard = heard or answered
            if closed:
                return fact.with_status(
                    fact.status,
                    lean_counterexample=(
                        f"Lean confirmed the counterexample: the claim is false at {where}"
                    ),
                    lean_refuted_by=how,
                    lean_refutation=source,
                    lean_version=version,
                )
            last = detail if answered else f"no answer in time ({detail})"
        if isinstance(stop, dict):
            fields = stop.get("fields")
            return fact.with_status(fact.status, **fields) if isinstance(fields, dict) else None
        if not heard:
            outcome: dict[str, Any] = {
                "lean_counterexample": (
                    f"Lean did not check the counterexample at {where}: it ran out of time"
                ),
                "lean_counterexample_detail": last,
                "lean_refutation": sources[-1][1],
            }
        else:
            outcome = {
                "lean_counterexample": (
                    f"the counterexample and Lean disagree: Lean could not prove the claim "
                    f"false at {where} (--show-lean shows what Lean said)"
                ),
                "lean_counterexample_detail": last,
                "lean_refutation": sources[-1][1],
                "lean_disagrees": True,
            }
        if short and session is not None and session.error is None and self.proofs is not None:
            key = self._answer_key(session)
            if key is not None:
                self.proofs.stop(key, questions, budget, session.timeout, {"fields": outcome})
        return fact.with_status(fact.status, **outcome)

    # }}}


# }}}


def use_tactic(claim: Any, script: str, *, side_condition: int | None = None) -> None:
    """Pin a Lean tactic script for ``claim`` (or one of its side conditions)."""
    if side_condition is not None and (type(side_condition) is not int or side_condition < 0):
        raise ValueError("side_condition must be a zero-based index")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        if side_condition is not None:
            oracle.side_tactics.setdefault(fact_id, {})[side_condition] = script
            continue
        oracle.tactics[fact_id] = script


def refused_account(script: str) -> dict[str, str] | None:
    """Return ``{"reason", "fix"}`` if ``script`` fails the audit screen, else ``None``."""
    refused = refusal(script)
    if refused is None:
        return None
    why, fix = refused
    return {
        "reason": f"the script use_tactic gives it is not sent to Lean, since {why}",
        "fix": fix,
    }


def refused_scripts() -> dict[str, dict[str, str]]:
    """Refused ``use_tactic`` scripts across registered Lean oracles, keyed by fact id."""
    import lanky.oracles  # noqa: F401
    from lanky.plugins import registry

    found: dict[str, dict[str, str]] = {}
    for oracle in registry.oracles:
        if isinstance(oracle, LeanOracle):
            for fact_id, said in oracle.refused_scripts().items():
                found.setdefault(fact_id, said)
    return found


def forget_scripts(fact_ids: Any) -> None:
    """Remove pinned scripts for ``fact_ids`` on every registered Lean oracle."""
    from lanky.plugins import registry

    for oracle in registry.oracles:
        if isinstance(oracle, LeanOracle):
            oracle.forget_scripts(fact_ids)


def use_certificate(claim: Any, finder: Finder) -> None:
    """Register a custom family-induction certificate ``finder`` for ``claim``."""
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.certificates[fact_id] = finder


def decline(claim: Any, reason: str) -> None:
    """Have the Lean oracle decline ``claim`` with ``reason``, leaving it to later oracles."""
    if not isinstance(reason, str) or not reason.strip():
        raise TypeError("decline() needs the reason, which the ledger records")
    fact_id = _claim_id(claim)
    for oracle in _lean_oracles():
        oracle.declines[fact_id] = reason


def _claim_id(claim: Any) -> str:
    fact_id = getattr(claim, "id", None)
    if fact_id is None and hasattr(claim, "fact"):
        fact_id = claim.fact().id
    return str(claim) if fact_id is None else fact_id


def _lean_oracles() -> list[LeanOracle]:
    import lanky.oracles  # noqa: F401
    from lanky.plugins import registry

    oracles = [oracle for oracle in registry.oracles if isinstance(oracle, LeanOracle)]
    if not oracles:
        raise LookupError("no Lean oracle is registered")
    return oracles
