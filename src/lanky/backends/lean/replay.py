"""Kernel-checked Lean 4 proof replay for E-graph and interval certificates.

Translates untrusted :mod:`lanky.proof_ir` certificates produced by pure-Python
engines (:class:`~lanky.oracles.egraph.EGraphOracle` and
:class:`~lanky.oracles.intervals.IntervalOracle`) into standalone, human-readable
Lean 4 theorems and verifies them through the real Lean 4 kernel
(:class:`~lanky.backends.lean.session.LeanSession`).

Successful kernel verification removes both Python engines from the Trusted
Computing Base (TCB), upgrading ``egraph-proved`` and ``interval-proved``
certificates to ``evidence_tier="lean-proved"`` with zero ``sorry``, zero
custom ``axiom``, and full ``#print axioms`` auditing.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lanky import mathlib as mathlib_mode
from lanky.audit import audit_lines, refusal
from lanky.backends.lean._replay_intervals import _emit_interval_tactic
from lanky.backends.lean._replay_num_certs import (
    _cert_is_num_cert,  # noqa: F401
    _dispatch_num_cert_tactic,
)
from lanky.backends.lean._replay_render import (  # noqa: F401
    _LEAN_REL,
    DialectKind,
    _as_negated,
    _build_theorem_header,
    _cert_has_non_integer_bounds,
    _cert_is_rounding,
    _fmt_fraction,
    _fmt_int_exp,
    _has_pi,
    _is_non_integer_fraction,
    _render_int_index,
    _render_term_dialect,
    _select_dialect,
    _sort_base_name,
    _term_needs_rational,
    _TheoremHeader,
)
from lanky.backends.lean._replay_rounding import _emit_rounding_tactic
from lanky.backends.lean._replay_transcendentals import (
    _emit_transcendental_taylor_tactic,
    _has_transcendental,  # noqa: F401
)
from lanky.backends.lean.printer import ELABORATION_OPTIONS, UnsupportedTerm, lean_identifier
from lanky.backends.lean.session import DEFAULT_TIMEOUT, LeanSession, _shared_session
from lanky.backends.lean.witness import verify_lean_source_and_mint_witness
from lanky.ir.nodes import Comparison
from lanky.proof_ir.lattice import upgrade_to_lean_proved
from lanky.proof_ir.types import (
    AlgebraicIdentity,
    AlgebraicRewrite,
    AssertStep,
    Certificate,
    Discharge,
    EvidenceTier,
    ExternalOracle,
    IntervalCert,
    Obligation,
    ProofNode,
    RoundingCert,
)

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof, Expr

__all__ = [
    "export_lean_certificate",
    "render_standalone_lean",
    "replay_certificate_in_lean",
    "replay_certificates_in_lean",
]


# {{{ E-graph AlgebraicRewrite -> Lean 4 calc replay


def _render_egraph_expr(expr: Expr, dialect_kind: DialectKind) -> str:
    """Render an :class:`~lanky.egraph.types.Expr` into Lean 4 source."""
    op = expr.op
    if op == "var":
        return lean_identifier(str(expr.value))
    if op == "const":
        val = expr.value
        if isinstance(val, int) and not isinstance(val, bool):
            return _fmt_fraction(Fraction(val), dialect_kind)
        if isinstance(val, Fraction):
            return _fmt_fraction(val, dialect_kind)
        if isinstance(val, float):
            return _fmt_fraction(Fraction(val), dialect_kind)
        raise UnsupportedTerm(f"unsupported e-graph constant {val!r}")
    if op == "neg" and len(expr.children) == 1:
        return f"(-{_render_egraph_expr(expr.children[0], dialect_kind)})"
    if op == "add" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} + {b})"
    if op == "sub" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} - {b})"
    if op == "mul" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} * {b})"
    if op == "div" and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({a} / {b})"
    if op == "pow" and len(expr.children) == 2:
        base = _render_egraph_expr(expr.children[0], dialect_kind)
        exp_node = expr.children[1]
        if exp_node.op != "const":
            raise UnsupportedTerm(f"non-constant power exponent in e-graph replay: {exp_node}")
        exp = _fmt_int_exp(exp_node.value)
        return f"({base} ^ {exp})"
    if op == "fma" and len(expr.children) == 3:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        c = _render_egraph_expr(expr.children[2], dialect_kind)
        return f"(({a} * {b}) + {c})"
    if op == "abs" and len(expr.children) == 1:
        inner = _render_egraph_expr(expr.children[0], dialect_kind)
        if dialect_kind == "mathlib-real":
            return f"|{inner}|"
        zero = _fmt_fraction(0, dialect_kind)
        return f"(if {zero} ≤ {inner} then {inner} else -{inner})"
    if op in ("min", "max") and len(expr.children) == 2:
        a = _render_egraph_expr(expr.children[0], dialect_kind)
        b = _render_egraph_expr(expr.children[1], dialect_kind)
        return f"({op} {a} {b})"
    raise UnsupportedTerm(f"unsupported e-graph op {op!r} in Lean replay")


def _extract_egraph_rewrites(proof: ProofNode, goal: Any) -> list[tuple[AlgebraicRewrite, Any]]:
    """Extract ordered ``(AlgebraicRewrite, comparison_goal)`` pairs from ``proof``."""
    if isinstance(proof, Discharge) and isinstance(proof.justification, AlgebraicRewrite):
        return [(proof.justification, goal)]
    if isinstance(proof, AssertStep):
        items: list[tuple[AlgebraicRewrite, Any]] = []
        cur: ProofNode = proof
        while isinstance(cur, AssertStep):
            if not isinstance(cur.justification, AlgebraicRewrite):
                raise UnsupportedTerm(
                    f"unexpected justification {type(cur.justification).__name__} in e-graph replay"
                )
            items.append((cur.justification, cur.prop))
            cur = cur.rest
        if items:
            return items
    raise UnsupportedTerm("certificate proof does not contain an AlgebraicRewrite")


def _egraph_step_tactic(
    rule_name: str, dialect_kind: DialectKind, hyp_names: Sequence[str]
) -> str:
    if dialect_kind == "mathlib-real":
        if rule_name.startswith("hyp_eq_"):
            if hyp_names:
                hyps_csv = ", ".join(hyp_names)
                return f"first | (simp only [{hyps_csv}]; ring) | (simp_all; ring) | grind"
            return "simp_all; ring"
        if rule_name == "const_fold":
            return "first | norm_num | ring"
        return "ring"
    return "grind"


def _emit_egraph_calc(
    eq_proof: EquivalenceProof,
    eq_goal: Any,
    dialect_kind: DialectKind,
    hyp_names: Sequence[str],
    indent: str = "",
) -> list[str]:
    if not (isinstance(eq_goal, Comparison) and eq_goal.operator == "=="):
        raise UnsupportedTerm("E-graph replay requires an equality comparison goal")

    goal_lhs = _render_term_dialect(eq_goal.left, dialect_kind)
    goal_rhs = _render_term_dialect(eq_goal.right, dialect_kind)
    src_str = _render_egraph_expr(eq_proof.source, dialect_kind)
    align_tactic = "ring" if dialect_kind == "mathlib-real" else "grind"

    if not eq_proof.steps:
        if goal_lhs == goal_rhs:
            return [f"{indent}rfl"]
        return [f"{indent}{align_tactic}"]

    lines: list[str] = [f"{indent}calc {goal_lhs}"]
    current_str = goal_lhs
    if current_str != src_str:
        lines.append(
            f"{indent}  _ = {src_str} := by {align_tactic} -- align with E-graph source"
        )
        current_str = src_str

    for idx, step in enumerate(eq_proof.steps, start=1):
        after_str = _render_egraph_expr(step.after, dialect_kind)
        if after_str == current_str:
            continue
        tactic = _egraph_step_tactic(step.rule_name, dialect_kind, hyp_names)
        arrow = "->" if step.direction == "forward" else "<-"
        lines.append(
            f"{indent}  _ = {after_str} := by {tactic} "
            f"-- step {idx}: {step.rule_name} ({arrow}, {step.lemma_ref})"
        )
        current_str = after_str

    if current_str != goal_rhs:
        lines.append(
            f"{indent}  _ = {goal_rhs} := by {align_tactic} -- align with goal RHS"
        )
    elif current_str == goal_lhs:
        return [f"{indent}rfl"]

    return lines


def _emit_egraph_tactic(
    cert: Certificate,
    obligation: Obligation,
    header: _TheoremHeader,
) -> str:
    assert cert.proof is not None
    items = _extract_egraph_rewrites(cert.proof, obligation.goal)
    if len(items) == 1:
        rw_just, eq_goal = items[0]
        calc_lines = _emit_egraph_calc(
            rw_just.proof, eq_goal, header.dialect, header.hyp_names
        )
        return "\n".join(calc_lines)

    lines: list[str] = []
    for idx, (rw_just, eq_goal) in enumerate(items):
        is_last = idx == len(items) - 1
        if not is_last:
            lines.append("constructor")
        sub = _emit_egraph_calc(rw_just.proof, eq_goal, header.dialect, header.hyp_names)
        lines.append(f"· {sub[0]}")
        lines.extend(f"  {line}" for line in sub[1:])
    return "\n".join(lines)


# }}}


# {{{ Public standalone rendering, kernel replay, batch replay, and export APIs


def _verify_digest_match(cert: Certificate, obligation: Obligation) -> None:
    expected = cert.metadata.get("obligation_digest")
    if expected is not None and str(expected) != obligation.digest():
        raise ValueError(
            f"certificate obligation_digest {expected!r} does not match obligation "
            f"{obligation.id!r} (digest {obligation.digest()!r})"
        )


def _assemble_standalone_lean(
    header: _TheoremHeader,
    tactic: str,
    obligation: Obligation,
    source_tier: str,
) -> str:
    reason = refusal(tactic, library=True)
    if reason is not None:
        raise ValueError(f"generated Lean replay tactic failed audit screen: {reason[0]}")

    body = "\n".join("  " + line if line.strip() else line for line in tactic.splitlines())
    sig = f"theorem {header.declared_name}"
    if header.params_str:
        sig = f"{sig} {header.params_str}"

    preamble_lines = [
        "/- Standalone Lean 4 proof certificate exported by lanky.",
        f"   Obligation: {obligation.id}",
        f"   Replayed from: {source_tier}",
        f"   Dialect: {header.dialect}",
        "   Verify directly with `lean` / `lake build` (zero Python/lanky runtime). -/",
    ]
    if header.mathlib:
        preamble_lines.append("import Mathlib")
    preamble = "\n".join(preamble_lines)
    return (
        f"{preamble}\n\n"
        f"{ELABORATION_OPTIONS}\n"
        f"{sig} : {header.goal_str} := by\n"
        f"{body}\n\n"
        f"{audit_lines((header.declared_name,))}\n"
    )


def render_standalone_lean(
    cert: Certificate,
    obligation: Obligation,
    *,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
) -> str:
    """Render a standalone, self-contained Lean 4 file replaying ``cert`` for ``obligation``."""
    _verify_digest_match(cert, obligation)

    if cert.evidence_tier == EvidenceTier.LEAN_PROVED.value:
        if (
            isinstance(cert.proof, Discharge)
            and isinstance(cert.proof.justification, ExternalOracle)
            and isinstance(cert.proof.justification.witness, str)
            and cert.proof.justification.witness.strip()
        ):
            return cert.proof.justification.witness
        saved = cert.metadata.get("lean_source")
        if isinstance(saved, str) and saved.strip():
            return saved
        raise UnsupportedTerm("lean-proved certificate has no embedded Lean source to export")

    if cert.proof is None:
        raise UnsupportedTerm(
            f"cannot replay certificate with status={cert.status!r} and no ProofNode"
        )

    dialect_kind = _select_dialect(obligation, cert, mathlib)
    header = _build_theorem_header(obligation, dialect_kind, theorem_name)

    if cert.evidence_tier in (
        EvidenceTier.EGRAPH_PROVED.value,
        EvidenceTier.INTERVAL_PROVED.value,
        EvidenceTier.NUMERICALLY_TESTED.value,
    ):
        num_tactic = _dispatch_num_cert_tactic(
            cert, obligation, header.dialect, header.hyp_names,
            _fmt_fraction, _render_term_dialect, _as_negated,
        )
        if num_tactic is not None:
            return _assemble_standalone_lean(header, num_tactic, obligation, cert.evidence_tier)

    if cert.evidence_tier == EvidenceTier.EGRAPH_PROVED.value:
        tactic = _emit_egraph_tactic(cert, obligation, header)
        return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)

    if cert.evidence_tier == EvidenceTier.INTERVAL_PROVED.value:
        if isinstance(cert.proof, Discharge) and isinstance(
            cert.proof.justification, RoundingCert
        ):
            tactic = _emit_rounding_tactic(
                cert, obligation, header.dialect, header.hyp_names, _fmt_fraction
            )
            return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)
        if (
            isinstance(cert.proof, Discharge)
            and isinstance(cert.proof.justification, IntervalCert)
            and cert.proof.justification.scheme == "transcendental-taylor"
        ):
            tactic = _emit_transcendental_taylor_tactic(
                cert, obligation, header.dialect, _render_term_dialect
            )
            return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)
        tactic = _emit_interval_tactic(
            cert, obligation, header.dialect, _fmt_fraction, _render_term_dialect, _as_negated
        )
        return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)

    if cert.evidence_tier == EvidenceTier.CAS_CHECKED.value:
        if (
            isinstance(cert.proof, Discharge)
            and isinstance(cert.proof.justification, AlgebraicIdentity)
            and isinstance(obligation.goal, Comparison)
            and obligation.goal.operator == "=="
        ):
            tactic = "ring" if header.dialect == "mathlib-real" else "grind"
            return _assemble_standalone_lean(header, tactic, obligation, cert.evidence_tier)

    raise UnsupportedTerm(
        f"Lean replay supports 'egraph-proved', 'interval-proved', 'cas-checked' "
        f"(AlgebraicIdentity), and 'numerically-tested' certificates, got "
        f"evidence_tier={cert.evidence_tier!r}"
    )


def _resolve_replay_session(
    dialect_kind: DialectKind,
    session: LeanSession | None,
    timeout: float,
) -> tuple[LeanSession | None, str | None]:
    if session is not None:
        return session, None
    project = mathlib_mode.project_directory() if dialect_kind == "mathlib-real" else None
    if dialect_kind == "mathlib-real" and project is None:
        return (
            None,
            "Mathlib replay requires LANKY_LEAN_MATHLIB (set up via "
            "`python -m lanky.mathlib DIR`)",
        )
    active = _shared_session(project)
    active.timeout = timeout
    return active, None


def replay_certificate_in_lean(
    cert: Certificate,
    obligation: Obligation,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> Certificate:
    """Replay an E-graph or interval :class:`Certificate` in the Lean 4 kernel.

    When to use / Gotchas:
        Use directly for ``(Certificate, Obligation)`` pairs, or prefer
        :func:`lanky.backends.lean.replay_proof_ir` to dispatch any v0.16/v0.17
        wrapper (``CondBoundCert``, ``FloatFormatCert``, ``ErrorBudgetCert``,
        ``PiecewiseSynthesisResult``). ``check_in_lean=False`` renders and audits
        ``metadata["lean_source"]`` without upgrading ``evidence_tier``; digest
        mismatches raise ``ValueError``.

    Trust / Evidence:
        ``lean-proved`` **only** when ``check_in_lean=True`` and Lean's kernel +
        ``#print axioms`` accept the theorem (recording ``replayed_from``).
    """
    _verify_digest_match(cert, obligation)
    dialect_kind = _select_dialect(obligation, cert, mathlib)
    lean_source = render_standalone_lean(
        cert,
        obligation,
        theorem_name=theorem_name,
        mathlib=(dialect_kind == "mathlib-real"),
    )

    if not check_in_lean:
        return Certificate(
            obligation_id=obligation.id,
            status=cert.status,
            evidence_tier=cert.evidence_tier,
            proof=cert.proof,
            counterexample=cert.counterexample,
            backend=cert.backend,
            metadata={
                **dict(cert.metadata),
                "obligation_digest": obligation.digest(),
                "lean_source": lean_source,
                "lean_dialect": dialect_kind,
                "lean_checked": False,
            },
        )

    active_session, missing_reason = _resolve_replay_session(dialect_kind, session, timeout)
    if active_session is None:
        return Certificate(
            obligation_id=obligation.id,
            status="declined",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="lean",
            metadata={
                "obligation_digest": obligation.digest(),
                "replayed_from": cert.evidence_tier,
                "lean_dialect": dialect_kind,
                "lean_source": lean_source,
                "reason": missing_reason or "Lean session unavailable",
            },
        )

    repl_source = (
        "\n".join(
            line for line in lean_source.splitlines() if line.strip() != "import Mathlib"
        )
        + "\n"
        if dialect_kind == "mathlib-real"
        else lean_source
    )

    if not active_session.ready():
        return Certificate(
            obligation_id=obligation.id,
            status="declined",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="lean",
            metadata={
                "obligation_digest": obligation.digest(),
                "replayed_from": cert.evidence_tier,
                "lean_dialect": dialect_kind,
                "lean_source": lean_source,
                "reason": active_session.error or "Lean session unavailable",
            },
        )

    witness, detail, answered = verify_lean_source_and_mint_witness(
        lean_source,
        session=active_session,
        repl_source=repl_source,
        obligation_digest=obligation.digest(),
        theorem_name=theorem_name or obligation.id,
        timeout=timeout,
    )
    if witness is not None:
        return upgrade_to_lean_proved(
            cert,
            witness,
            proof=Discharge(
                justification=ExternalOracle(
                    backend="lean",
                    witness=lean_source,
                    tactic=f"replay({cert.evidence_tier})",
                    detail=f"kernel-checked Lean 4 replay ({dialect_kind})",
                ),
                goal=obligation.goal,
                origin=obligation.origin,
            ),
            backend="lean",
            extra_metadata={
                "obligation_digest": obligation.digest(),
                "replayed_from": cert.evidence_tier,
                "lean_dialect": dialect_kind,
                "lean_source": lean_source,
            },
        )

    return Certificate(
        obligation_id=obligation.id,
        status="unproved" if answered else "declined",
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="lean",
        metadata={
            "obligation_digest": obligation.digest(),
            "replayed_from": cert.evidence_tier,
            "lean_dialect": dialect_kind,
            "lean_version": active_session.version,
            "lean_source": lean_source,
            "lean_checked": False,
            "reason": detail or "Lean kernel rejected replayed certificate",
        },
    )


def replay_certificates_in_lean(
    items: Sequence[tuple[Certificate, Obligation]],
    *,
    check_in_lean: bool = True,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> tuple[Certificate, ...]:
    """Batch-replay ``(Certificate, Obligation)`` pairs reusing one Lean session per dialect."""
    if not items:
        return ()
    sessions_by_dialect: dict[DialectKind, LeanSession | None] = {}
    out: list[Certificate] = []
    for cert, obligation in items:
        active = session
        if check_in_lean and active is None:
            dialect_kind = _select_dialect(obligation, cert, mathlib)
            if dialect_kind not in sessions_by_dialect:
                resolved, _ = _resolve_replay_session(dialect_kind, None, timeout)
                sessions_by_dialect[dialect_kind] = resolved
            active = sessions_by_dialect[dialect_kind]
        out.append(
            replay_certificate_in_lean(
                cert,
                obligation,
                check_in_lean=check_in_lean,
                mathlib=mathlib,
                session=active,
                timeout=timeout,
            )
        )
    return tuple(out)


def export_lean_certificate(
    cert: Certificate,
    obligation: Obligation,
    path: str | os.PathLike[str] | None = None,
    *,
    check_in_lean: bool = False,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Export ``cert`` as a standalone ``.lean`` certificate file (optionally kernel-checked)."""
    if check_in_lean:
        upgraded = replay_certificate_in_lean(
            cert,
            obligation,
            check_in_lean=True,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
        if upgraded.evidence_tier != EvidenceTier.LEAN_PROVED.value:
            reason = upgraded.metadata.get("reason", "Lean kernel did not accept proof")
            raise RuntimeError(f"Lean replay verification failed: {reason}")
        source = str(upgraded.metadata["lean_source"])
    else:
        source = render_standalone_lean(
            cert,
            obligation,
            theorem_name=theorem_name,
            mathlib=mathlib,
        )

    if path is not None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(source, encoding="utf-8")
    return source


# }}}
