"""Lean 4 kernel replay hooks for ``ScheduleOrderObligation`` and ``RankInvarianceObligation``.

Both replay hooks follow the soundness-by-construction lattice:
1. Run the fast finite-model / 2-rank refuter first. If ``REFUTED``, return
   the ``REFUTED`` certificate immediately (never attempting to upgrade ``⊥``).
2. Lower valid obligations into standalone, zero-Mathlib Lean 4 theorems with
   ``set_option autoImplicit false`` and ``#print axioms _root_.Lanky.<name>``.
3. When ``check_in_lean=True``, verify live in Lean 4, mint an unforgeable
   :class:`~lanky.backends.lean.witness.LeanProofWitness`, and upgrade via
   :func:`~lanky.proof_ir.upgrade_to_lean_proved`.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Any

from lanky.audit import audit_lines
from lanky.backends.lean.printer import ELABORATION_OPTIONS, UnsupportedTerm, lean_identifier
from lanky.backends.lean.printer_statements import _lean_name
from lanky.backends.lean.session import DEFAULT_TIMEOUT
from lanky.backends.lean.witness import verify_lean_source_and_mint_witness
from lanky.ir.nodes import (
    Abs,
    Add,
    Comparison,
    FloorDiv,
    LogicalAnd,
    LogicalNot,
    LogicalOr,
    Power,
    Product,
    Quotient,
    Remainder,
    Subscript,
    Var,
)
from lanky.proof_ir.lattice import upgrade_to_lean_proved
from lanky.proof_ir.rank_invariance import RankInvarianceObligation
from lanky.proof_ir.schedule import ScheduleOrderObligation
from lanky.proof_ir.types import Certificate, Discharge, ExternalOracle

if TYPE_CHECKING:
    from lanky.backends.lean.session import LeanSession

__all__ = [
    "render_rank_invariance_lean",
    "render_schedule_order_lean",
    "replay_rank_invariance_in_lean",
    "replay_schedule_order_in_lean",
]

_LEAN_REL = {
    "==": "=",
    "!=": "≠",
    "<": "<",
    "<=": "≤",
    ">": ">",
    ">=": "≥",
}


def _render_int_expr(expr: Any) -> str:
    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, int):
        return f"({expr} : Int)" if expr < 0 else f"({expr} : Int)"
    if isinstance(expr, Var):
        return lean_identifier(expr.name)
    if isinstance(expr, Add):
        if not expr.children:
            return "(0 : Int)"
        return "(" + " + ".join(_render_int_expr(c) for c in expr.children) + ")"
    if isinstance(expr, Product):
        if not expr.children:
            return "(1 : Int)"
        return "(" + " * ".join(_render_int_expr(c) for c in expr.children) + ")"
    if isinstance(expr, FloorDiv):
        return f"({_render_int_expr(expr.numerator)} / {_render_int_expr(expr.denominator)})"
    if isinstance(expr, Remainder):
        return f"({_render_int_expr(expr.numerator)} % {_render_int_expr(expr.denominator)})"
    raise UnsupportedTerm(f"Unsupported integer term in schedule replay: {expr!r}")


def _render_int_prop(expr: Any) -> str:
    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, Comparison):
        rel = _LEAN_REL[expr.operator]
        return f"({_render_int_expr(expr.left)} {rel} {_render_int_expr(expr.right)})"
    if isinstance(expr, LogicalAnd):
        if not expr.children:
            return "True"
        return "(" + " ∧ ".join(_render_int_prop(c) for c in expr.children) + ")"
    if isinstance(expr, LogicalOr):
        if not expr.children:
            return "False"
        return "(" + " ∨ ".join(_render_int_prop(c) for c in expr.children) + ")"
    if isinstance(expr, LogicalNot):
        return f"(¬{_render_int_prop(expr.child)})"
    raise UnsupportedTerm(f"Unsupported proposition in schedule replay: {expr!r}")


def render_schedule_order_lean(
    ob: ScheduleOrderObligation,
    *,
    theorem_name: str | None = None,
) -> str:
    """Render a standalone zero-Mathlib Lean 4 file verifying ``ScheduleOrderObligation``."""
    sub_obs = ob.to_obligations()
    base_name = _lean_name(theorem_name or ob.id or "schedule_order")

    header_lines = [
        "/- Standalone Lean 4 schedule-order certificate exported by lanky.",
        f"   Obligation: {ob.id}",
        f"   Transform: {ob.transform or 'unspecified'}",
        "   Verify directly with `lean` (zero Mathlib, zero Python/lanky runtime). -/",
        "",
    ]

    if not sub_obs:
        decl = f"Lanky.{base_name}"
        return (
            "\n".join(header_lines)
            + f"{ELABORATION_OPTIONS}\n"
            + f"theorem {decl} : True := by\n  trivial\n\n"
            + f"{audit_lines((decl,))}\n"
        )

    blocks: list[str] = []
    declared: list[str] = []
    for idx, sub in enumerate(sub_obs):
        decl = f"Lanky.{base_name}" if len(sub_obs) == 1 else f"Lanky.{base_name}_dep_{idx}"
        declared.append(decl)
        binders: list[str] = []
        hyps: list[str] = []
        for pname, dom in sub.params:
            ident = lean_identifier(pname)
            binders.append(f"({ident} : Int)")
            if getattr(dom, "name", None) == "Nat":
                hyps.append(f"(0 : Int) ≤ {ident}")
        for h in sub.hypotheses:
            hyps.append(_render_int_prop(h))
        hyp_binders = [f"(h{i} : {ht})" for i, ht in enumerate(hyps)]
        sig_params = " ".join([*binders, *hyp_binders])
        goal_str = _render_int_prop(sub.goal)
        blocks.append(
            f"{ELABORATION_OPTIONS}\n"
            f"theorem {decl} {sig_params} : {goal_str} := by\n"
            f"  omega\n"
        )

    return "\n".join(header_lines) + "\n".join(blocks) + "\n" + audit_lines(declared) + "\n"


def replay_schedule_order_in_lean(
    ob: ScheduleOrderObligation,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    max_n: int = 4,
) -> Certificate:
    """Refute or kernel-verify a :class:`ScheduleOrderObligation` in Lean 4."""
    checked = ob.refute_finite_model(max_n=max_n)
    if checked.is_refuted:
        return checked

    lean_source = render_schedule_order_lean(ob, theorem_name=theorem_name)
    if not check_in_lean:
        return Certificate(
            obligation_id=ob.id,
            status=checked.status,
            evidence_tier=checked.evidence_tier,
            proof=None,
            counterexample=None,
            backend=checked.backend,
            metadata={
                **dict(checked.metadata),
                "lean_source": lean_source,
                "lean_dialect": "core-int",
                "lean_checked": False,
            },
        )

    witness, detail, answered = verify_lean_source_and_mint_witness(
        lean_source,
        session=session,
        obligation_digest=ob.digest(),
        theorem_name=theorem_name or ob.id,
        timeout=timeout,
    )
    if witness is not None:
        return upgrade_to_lean_proved(
            checked,
            witness,
            proof=Discharge(
                justification=ExternalOracle(
                    backend="lean",
                    witness=lean_source,
                    tactic="omega",
                    detail="kernel-checked Lean 4 schedule dependence replay (core-int)",
                ),
                goal=ob.to_obligation().goal,
                origin=ob.origin,
            ),
            extra_metadata={
                "lean_source": lean_source,
                "lean_dialect": "core-int",
            },
        )

    return Certificate(
        obligation_id=ob.id,
        status="unproved" if answered else "declined",
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="lean",
        metadata={
            **dict(checked.metadata),
            "lean_source": lean_source,
            "lean_dialect": "core-int",
            "lean_checked": False,
            "reason": detail or "Lean kernel rejected schedule-order theorem",
        },
    )


def _render_rat_expr(expr: Any, array_vars: frozenset[str], int_vars: frozenset[str]) -> str:
    if isinstance(expr, bool):
        return "True" if expr else "False"
    if isinstance(expr, int):
        return f"({expr} : Rat)"
    if isinstance(expr, Fraction):
        if expr.denominator == 1:
            return f"({expr.numerator} : Rat)"
        return f"(({expr.numerator} : Rat) / ({expr.denominator} : Rat))"
    if isinstance(expr, float):
        q = Fraction(expr)
        return _render_rat_expr(q, array_vars, int_vars)
    if isinstance(expr, Var):
        ident = lean_identifier(expr.name)
        return f"({ident} : Rat)" if expr.name in int_vars else ident
    if isinstance(expr, Subscript):
        if not isinstance(expr.aggregate, Var):
            raise UnsupportedTerm(f"Unsupported subscript aggregate {expr.aggregate!r}")
        arr = lean_identifier(expr.aggregate.name)
        raw_idx = expr.index[0] if isinstance(expr.index, tuple) else expr.index
        idx_str = _render_int_expr(raw_idx)
        return f"({arr} {idx_str})"
    if isinstance(expr, Add):
        if not expr.children:
            return "(0 : Rat)"
        parts = " + ".join(_render_rat_expr(c, array_vars, int_vars) for c in expr.children)
        return f"({parts})"
    if isinstance(expr, Product):
        if not expr.children:
            return "(1 : Rat)"
        parts = " * ".join(_render_rat_expr(c, array_vars, int_vars) for c in expr.children)
        return f"({parts})"
    if isinstance(expr, Quotient):
        num = _render_rat_expr(expr.numerator, array_vars, int_vars)
        den = _render_rat_expr(expr.denominator, array_vars, int_vars)
        return f"({num} / {den})"
    if isinstance(expr, Power):
        base = _render_rat_expr(expr.base, array_vars, int_vars)
        exp = expr.exponent
        if isinstance(exp, int) and not isinstance(exp, bool) and exp >= 0:
            return f"({base} ^ {exp})"
        raise UnsupportedTerm(
            f"Unsupported power exponent {exp!r} in rank invariance replay"
        )
    if isinstance(expr, Abs):
        inner = _render_rat_expr(expr.operand, array_vars, int_vars)
        return f"(if (0 : Rat) ≤ {inner} then {inner} else -{inner})"
    raise UnsupportedTerm(f"Unsupported term {type(expr).__name__} in rank invariance replay")


def _render_stateful_rank_theorem(
    ob: RankInvarianceObligation,
    decl: str,
) -> str:
    """Render the zero-Mathlib Lean 4 theorem proving stateful output-buffer invariance."""
    write_kind = ob.write_kind
    strategy = ob.effective_reduction_strategy
    acc_init = ob.accumulate_initial
    has_untouched = bool(ob.untouched_elements) or (
        write_kind == "partial_reduce"
        and isinstance(ob.initial_output, tuple)
        and len(ob.initial_output) > 1
    )

    clauses: list[str] = []
    if write_kind == "partial_reduce":
        binders = (
            "(y0 : Rat) (n_other : Int) (h_other : (0 : Int) ≤ n_other) "
            "(s0 s1 s_rest s_global : Rat) "
            "(h_sum : s0 + s1 + s_rest = s_global)"
        )
        if strategy == "none":
            lhs = "(y0 + s0)" if acc_init else "s0"
            rhs = "(y0 + s_global)" if acc_init else "s_global"
            clauses.append(f"({lhs} = {rhs})")
        elif strategy == "full_allreduce":
            if has_untouched:
                clauses.append("((y0 + (n_other : Rat) * y0) = y0)")
            if acc_init:
                clauses.append(
                    "(((y0 + s0) + (y0 + s1) + ((n_other - 1 : Int) : Rat) * y0 + s_rest)"
                    " = (y0 + s_global))"
                )
            else:
                clauses.append("((s0 + s1 + s_rest) = s_global)")
        elif strategy == "rank0_init":
            if has_untouched:
                clauses.append("((y0 + (n_other : Rat) * (0 : Rat)) = y0)")
            if acc_init:
                clauses.append("(((y0 + s0) + s1 + s_rest) = (y0 + s_global))")
            else:
                clauses.append("((s0 + s1 + s_rest) = s_global)")
        else:  # delta_reduce
            if has_untouched:
                clauses.append("((y0 + ((0 : Rat) + (n_other : Rat) * (0 : Rat))) = y0)")
            if acc_init:
                clauses.append("((y0 + (s0 + s1 + s_rest)) = (y0 + s_global))")
            else:
                clauses.append("((s0 + s1 + s_rest) = s_global)")
    else:
        is_acc = write_kind == "accumulate"
        binders = (
            "(y0 : Rat) (n_other : Int) (h_other : (0 : Int) ≤ n_other) "
            "(c_local c_global : Rat) (h_eq : c_local = c_global)"
        )
        if strategy == "none":
            if is_acc:
                clauses.append("((y0 + c_local) = (y0 + c_global))")
            else:
                clauses.append("(c_local = c_global)")
            if has_untouched:
                clauses.append("(y0 = y0)")
        elif strategy == "full_allreduce":
            if has_untouched:
                clauses.append("((y0 + (n_other : Rat) * y0) = y0)")
            if is_acc:
                clauses.append("(((y0 + c_local) + (n_other : Rat) * y0) = (y0 + c_global))")
            else:
                clauses.append("((c_local + (n_other : Rat) * y0) = c_global)")
        elif strategy == "rank0_init":
            if has_untouched:
                clauses.append("((y0 + (n_other : Rat) * (0 : Rat)) = y0)")
            if is_acc:
                clauses.append("(((y0 + c_local) + (n_other : Rat) * (0 : Rat)) = (y0 + c_global))")
            else:
                clauses.append("((c_local + (n_other : Rat) * (0 : Rat)) = c_global)")
        else:  # delta_reduce
            if has_untouched:
                clauses.append("((y0 + ((0 : Rat) + (n_other : Rat) * (0 : Rat))) = y0)")
            if is_acc:
                clauses.append(
                    "((y0 + (c_local + (n_other : Rat) * (0 : Rat))) = (y0 + c_global))"
                )
            else:
                clauses.append(
                    "((y0 + ((c_local - y0) + (n_other : Rat) * (0 : Rat))) = c_global)"
                )

    goal = " ∧ ".join(clauses) if clauses else "True"
    return (
        f"{ELABORATION_OPTIONS}\n"
        f"theorem {decl} {binders} : {goal} := by\n"
        "  first | rfl | grind\n"
    )


def render_rank_invariance_lean(
    ob: RankInvarianceObligation,
    *,
    theorem_name: str | None = None,
) -> str:
    """Render a standalone zero-Mathlib Lean 4 file verifying ``RankInvarianceObligation``."""
    base_name = _lean_name(theorem_name or ob.id or "rank_invariance")
    decl = f"Lanky.{base_name}"
    local_expr, global_expr = ob.local_and_global_terms()

    int_vars = frozenset({"s_r", "n_r", "n_total", "k"})
    arr_vars = frozenset(ob.array_vars)

    binders = [
        "(s_r : Int)",
        "(n_r : Int)",
        "(n_total : Int)",
        "(k : Int)",
        *(f"({lean_identifier(a)} : Int → Rat)" for a in ob.array_vars),
        *(f"({lean_identifier(name)} : Rat)" for name, _ in ob.scalar_params),
        "(h_s_nonneg : (0 : Int) ≤ s_r)",
        "(h_nr_pos : (0 : Int) < n_r)",
        "(h_k_nonneg : (0 : Int) ≤ k)",
        "(h_k_lt : k < n_r)",
        "(h_slice : s_r + n_r ≤ n_total)",
    ]
    lhs = _render_rat_expr(local_expr, arr_vars, int_vars)
    rhs = _render_rat_expr(global_expr, arr_vars, int_vars)

    header = (
        "/- Standalone Lean 4 MPI rank-invariance certificate exported by lanky.\n"
        f"   Obligation: {ob.id}\n"
    )
    if ob.is_stateful:
        header += (
            f"   Write kind: {ob.write_kind} (strategy: {ob.effective_reduction_strategy})\n"
        )
    header += "   Verify directly with `lean` (zero Mathlib, zero Python/lanky runtime). -/\n\n"

    expr_thm = (
        f"{ELABORATION_OPTIONS}\n"
        f"theorem {decl} {' '.join(binders)} : {lhs} = {rhs} := by\n"
        "  first | rfl | grind\n"
    )
    if not ob.is_stateful:
        return header + expr_thm + "\n" + audit_lines((decl,)) + "\n"

    state_decl = f"Lanky.{base_name}_state"
    state_thm = _render_stateful_rank_theorem(ob, state_decl)
    return header + expr_thm + "\n" + state_thm + "\n" + audit_lines((decl, state_decl)) + "\n"


def replay_rank_invariance_in_lean(
    ob: RankInvarianceObligation,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Certificate:
    """Refute or kernel-verify a :class:`RankInvarianceObligation` in Lean 4."""
    checked = ob.refute_two_rank()
    if checked.is_refuted:
        return checked

    lean_source = render_rank_invariance_lean(ob, theorem_name=theorem_name)
    if not check_in_lean:
        return Certificate(
            obligation_id=ob.id,
            status=checked.status,
            evidence_tier=checked.evidence_tier,
            proof=None,
            counterexample=None,
            backend=checked.backend,
            metadata={
                **dict(checked.metadata),
                "lean_source": lean_source,
                "lean_dialect": "core-rat",
                "lean_checked": False,
            },
        )

    witness, detail, answered = verify_lean_source_and_mint_witness(
        lean_source,
        session=session,
        obligation_digest=ob.digest(),
        theorem_name=theorem_name or ob.id,
        timeout=timeout,
    )
    if witness is not None:
        return upgrade_to_lean_proved(
            checked,
            witness,
            proof=Discharge(
                justification=ExternalOracle(
                    backend="lean",
                    witness=lean_source,
                    tactic="grind",
                    detail="kernel-checked Lean 4 MPI rank-invariance replay (core-rat)",
                ),
                goal=ob.to_obligation().goal,
                origin=ob.origin,
            ),
            extra_metadata={
                "lean_source": lean_source,
                "lean_dialect": "core-rat",
            },
        )

    return Certificate(
        obligation_id=ob.id,
        status="unproved" if answered else "declined",
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="lean",
        metadata={
            **dict(checked.metadata),
            "lean_source": lean_source,
            "lean_dialect": "core-rat",
            "lean_checked": False,
            "reason": detail or "Lean kernel rejected rank-invariance theorem",
        },
    )
