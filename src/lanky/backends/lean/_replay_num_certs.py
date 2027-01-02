"""Lean 4 proof replay for ``FloatFormatCert`` / FTZ and unified v0.16 cert dispatch.

Provides:
* Exact IEEE-754 ``f16``/``bf16``/``f32``/``f64`` normal-range enclosure replay
  (including rescaled ``s * x`` scale-window certificates with automatic
  coarse-to-fine split-tree pruning).
* Exact IEEE-754 FTZ error-budget replay:
  ``|x| < min_normal -> fl_ftz = 0 -> |fl_ftz - x| <= min_normal <= tol``.
* Unified replay dispatcher (:func:`_dispatch_num_cert_tactic` and
  :func:`replay_proof_ir`) plus typed convenience wrappers for
  :class:`~lanky.proof_ir.ErrorBudgetCert`,
  :class:`~lanky.diagnose.cancellation.CondBoundCert`,
  :class:`~lanky.intervals.float_format.FloatFormatCert`, and cancellation-free
  algebraic rewrites.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Literal

from lanky.backends.lean._replay_cancellation import (
    _collect_quotient_denominators,
    _emit_cancellation_rewrite_tactic,
    _emit_cond_bound_tactic,
    _has_trig_or_sqrt,
    _prune_split_tree,
    cond_bound_obligation,
)
from lanky.backends.lean._replay_error_budget import (
    _G0,
    _emit_error_budget_tactic,
    error_budget_obligation,
)
from lanky.backends.lean._replay_intervals import (
    _build_split_tree,
    _emit_split_tree,
)
from lanky.backends.lean.printer import UnsupportedTerm, lean_identifier
from lanky.ir.nodes import Abs, Comparison, LogicalAnd, Term, Var
from lanky.ir.pretty import conjuncts, render
from lanky.prelude import Real
from lanky.proof_ir.error_budget import ErrorBudgetCert
from lanky.proof_ir.types import (
    AlgebraicRewrite,
    Certificate,
    Discharge,
    EvidenceTier,
    IntervalCert,
    Obligation,
    Origin,
)

if TYPE_CHECKING:
    from lanky.backends.lean.session import LeanSession
    from lanky.diagnose.cancellation import CondBoundCert
    from lanky.intervals.float_format import FloatFormatCert, FloatFormatSpec

DialectKind = Literal["core-int", "core-rat", "mathlib-real"]

__all__ = [
    "_cert_is_num_cert",
    "_dispatch_num_cert_tactic",
    "_emit_float_format_tactic",
    "cond_bound_obligation",
    "error_budget_obligation",
    "float_format_obligation",
    "ftz_bound_obligation",
    "replay_cancellation_rewrite_in_lean",
    "replay_cond_bound_in_lean",
    "replay_error_budget_in_lean",
    "replay_float_format_in_lean",
    "replay_ftz_bound_in_lean",
    "replay_piecewise_synth_in_lean",
    "replay_proof_ir",
]


# {{{ FloatFormatCert & FTZ error-bound emitters


def _emit_ftz_tactic(
    obligation: Obligation,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
) -> str:
    """Emit a Lean 4 proof of ``|x| < min_normal -> |fl_ftz - x| <= min_normal <= tol``."""
    parts = list(conjuncts(obligation.goal))
    zero = fmt_fraction(0, dialect)
    lines: list[str] = []

    x_name = "x"
    fl_name: str | None = None
    for pname, _dom in obligation.params:
        if pname == "fl_ftz":
            fl_name = lean_identifier(pname)
        elif pname == "x":
            x_name = lean_identifier(pname)

    if dialect == "mathlib-real":
        if fl_name is not None:
            lines.append(f"have hsub : {fl_name} - {x_name} = -{x_name} := by linarith")
            lines.append("rw [hsub, abs_neg]")
        else:
            lines.append(f"have hsub : (0 : ℝ) - {x_name} = -{x_name} := by ring")
            lines.append("rw [hsub, abs_neg]")
        if len(parts) == 1:
            lines.append("linarith")
        else:
            for _ in range(len(parts) - 1):
                lines.append("constructor")
                lines.append("· linarith")
            lines.append("· linarith")
        return "\n".join(lines)

    lhs_inner = f"({fl_name} - {x_name})" if fl_name is not None else f"({zero} - {x_name})"
    abs_x = f"(if {zero} ≤ {x_name} then {x_name} else -{x_name})"
    abs_diff = f"(if {zero} ≤ {lhs_inner} then {lhs_inner} else -{lhs_inner})"
    lines.append(f"have habs_eq : {abs_diff} = {abs_x} := by")
    lines.append(
        f"  by_cases hx : {zero} ≤ {x_name} <;> by_cases hfx : {zero} ≤ {lhs_inner} <;> "
        f"simp only [hx, hfx, ↓reduceIte] <;> {_G0}"
    )
    if len(parts) == 1:
        lines.append(_G0)
    else:
        for _ in range(len(parts) - 1):
            lines.append("constructor")
            lines.append(f"· {_G0}")
        lines.append(f"· {_G0}")
    return "\n".join(lines)


def _float_box_satisfies_goal(
    box: Mapping[str, tuple[Fraction, Fraction]],
    goal: Any,
) -> bool:
    """Return True if exact interval evaluation on ``box`` already proves every conjunct."""
    from lanky.intervals.float_format import _as_bounds_pair, _box_env, _enclose_node

    env = _box_env(box)
    for part in conjuncts(goal):
        if not isinstance(part, Comparison):
            return False
        try:
            l_lo, l_hi = _as_bounds_pair(_enclose_node(part.left, env))
            r_lo, r_hi = _as_bounds_pair(_enclose_node(part.right, env))
        except Exception:  # noqa: BLE001
            return False
        op = part.operator
        if op == "<=" and not (l_hi <= r_lo):
            return False
        if op == "<" and not (l_hi < r_lo):
            return False
        if op == ">=" and not (l_lo >= r_hi):
            return False
        if op == ">" and not (l_lo > r_hi):
            return False
        if op not in ("<=", "<", ">=", ">"):
            return False
    return True


def _emit_float_format_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect: DialectKind,
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> str:
    """Emit a Lean 4 proof discharging ``FloatFormatCert`` normal-range or FTZ safety."""
    if not (
        isinstance(cert.proof, Discharge)
        and isinstance(cert.proof.justification, IntervalCert)
    ):
        raise UnsupportedTerm("certificate proof does not contain an IntervalCert")

    icert = cert.proof.justification
    if icert.scheme == "float_format_ftz":
        return _emit_ftz_tactic(obligation, dialect, fmt_fraction)

    boxes = icert.subdivisions if icert.subdivisions else (icert.bounds,)
    if not boxes or not boxes[0]:
        tac = "norm_num" if dialect == "mathlib-real" else _G0
        parts = list(conjuncts(obligation.goal))
        if len(parts) == 1:
            return tac
        lines: list[str] = []
        for _ in range(len(parts) - 1):
            lines.append("constructor")
            lines.append(f"· {tac}")
        lines.append(f"· {tac}")
        return "\n".join(lines)

    tree = _prune_split_tree(
        _build_split_tree(boxes),
        lambda box: _float_box_satisfies_goal(box, obligation.goal),
    )
    lines = _emit_split_tree(
        tree, obligation.goal, dialect, [0], fmt_fraction, render_term, as_negated
    )
    return "\n".join(lines)


# }}}


# {{{ Dispatcher hook for replay.py


def _cert_is_num_cert(cert: Certificate) -> bool:
    if not isinstance(cert.proof, Discharge):
        return False
    just = cert.proof.justification
    if isinstance(just, ErrorBudgetCert):
        return True
    return isinstance(just, IntervalCert) and (
        just.scheme == "cancellation_cond_bound" or just.scheme.startswith("float_format_")
    )


def _dispatch_num_cert_tactic(
    cert: Certificate,
    obligation: Obligation,
    dialect: DialectKind,
    hyp_names: Sequence[str],
    fmt_fraction: Callable[[Fraction | int, DialectKind], str],
    render_term: Callable[[Any, DialectKind], str],
    as_negated: Callable[[Any], Any | None],
) -> str | None:
    """Return a Lean tactic string if ``cert`` is a v0.16 numeric-safety certificate, else None."""
    if not isinstance(cert.proof, Discharge):
        return None
    just = cert.proof.justification
    if isinstance(just, ErrorBudgetCert):
        return _emit_error_budget_tactic(
            cert, obligation, dialect, hyp_names, fmt_fraction, render_term
        )
    if isinstance(just, IntervalCert):
        if just.scheme == "cancellation_cond_bound":
            return _emit_cond_bound_tactic(
                cert, obligation, dialect, fmt_fraction, render_term, as_negated
            )
        if just.scheme.startswith("float_format_"):
            return _emit_float_format_tactic(
                cert, obligation, dialect, fmt_fraction, render_term, as_negated
            )
    if isinstance(just, AlgebraicRewrite) and (
        cert.evidence_tier == EvidenceTier.NUMERICALLY_TESTED.value
        or (
            just.ruleset == "cancellation"
            and (
                not just.proof.steps
                or any(_has_trig_or_sqrt(obligation.goal))
                or bool(_collect_quotient_denominators(obligation.goal))
            )
        )
    ):
        return _emit_cancellation_rewrite_tactic(obligation, dialect, fmt_fraction, render_term)
    return None


# }}}


# {{{ FloatFormat & FTZ obligation builders


def float_format_obligation(
    ff_cert: FloatFormatCert,
    expr: Any,
    *,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> Obligation:
    """Reconstruct the exact ProofIR :class:`Obligation` matching a :class:`FloatFormatCert`."""
    from lanky.intervals.float_format import resolve_float_format

    spec = resolve_float_format(ff_cert.format_name)
    params = tuple((k, Real) for k in sorted(ff_cert.bounds))
    hyps: list[Any] = []
    for k in sorted(ff_cert.bounds):
        lo, hi = ff_cert.bounds[k]
        v = Var(k)
        hyps.append(Comparison(v, ">=", lo))
        hyps.append(Comparison(v, "<=", hi))
    abs_expr = Abs(expr) if isinstance(expr, Term) else abs(expr)
    goal = LogicalAnd(
        (
            Comparison(abs_expr, "<=", spec.max_finite),
            Comparison(abs_expr, ">=", spec.min_normal),
        )
    )
    ob_id = obligation_id or ff_cert.obligation_id
    return Obligation(
        id=ob_id,
        params=params,
        hypotheses=tuple(hyps),
        goal=goal,
        origin=origin,
        tags=("float_format", spec.name, ff_cert.risk_kind),
    )


def ftz_bound_obligation(
    fmt_or_cert: str | FloatFormatSpec | FloatFormatCert,
    tol: Any,
    *,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> tuple[Obligation, Certificate]:
    """Build a ProofIR ``(Obligation, Certificate)`` for IEEE-754 FTZ error-budget safety."""
    from lanky.intervals.float_format import FloatFormatCert, _to_fraction, resolve_float_format

    tol_q = _to_fraction(tol, "tol")
    if tol_q < 0:
        raise ValueError(f"tol must be >= 0, got {tol_q}")

    if isinstance(fmt_or_cert, FloatFormatCert):
        spec = resolve_float_format(fmt_or_cert.format_name)
        if not fmt_or_cert.ftz_safe_for_tol(tol_q):
            raise ValueError(
                f"FloatFormatCert is not FTZ-safe for tol={tol_q} "
                f"(overflow_free={fmt_or_cert.overflow_free}, "
                f"ftz_error_bound={fmt_or_cert.ftz_error_bound})"
            )
    else:
        spec = resolve_float_format(fmt_or_cert)
        if spec.min_normal > tol_q:
            raise ValueError(
                f"format {spec.name} min_normal ({spec.min_normal}) exceeds tol ({tol_q})"
            )

    x_var, fl_var = Var("x"), Var("fl_ftz")
    goal = LogicalAnd(
        (
            Comparison(Abs(fl_var - x_var), "<=", spec.min_normal),
            Comparison(Abs(fl_var - x_var), "<=", tol_q),
        )
    )
    ob_id = obligation_id or f"float_format_ftz:{spec.name}"
    ob = Obligation(
        id=ob_id,
        params=(("x", Real), ("fl_ftz", Real)),
        hypotheses=(
            Comparison(Abs(x_var), "<", spec.min_normal),
            Comparison(fl_var, "==", Fraction(0)),
        ),
        goal=goal,
        origin=origin,
        tags=("float_format", spec.name, "ftz"),
    )
    icert = IntervalCert(
        scheme="float_format_ftz",
        error_bound=spec.min_normal,
        detail=f"FTZ error bound <= min_normal ({spec.name}) <= {float(tol_q):.3e}",
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=icert, goal=ob.goal, origin=origin),
        counterexample=None,
        backend="float_format",
        metadata={
            "obligation_digest": ob.digest(),
            "format": spec.name,
            "min_normal": spec.min_normal,
            "tol": tol_q,
        },
    )
    return ob, cert


# }}}


# {{{ High-level Lean 4 replay convenience APIs


def replay_error_budget_in_lean(
    eb: ErrorBudgetCert,
    *,
    tol: Any = None,
    analytical: bool = False,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay an :class:`~lanky.proof_ir.ErrorBudgetCert` into a Lean 4 certificate."""
    from lanky.backends.lean.replay import replay_certificate_in_lean

    use_mathlib = bool(mathlib) if mathlib is not None else False
    ob = error_budget_obligation(eb, tol=tol, analytical=analytical, mathlib=use_mathlib)
    base_cert = eb.to_certificate(obligation_id=ob.id, tol=tol)
    if base_cert.status != "proved":
        return base_cert
    if analytical:
        base_cert = Certificate(
            obligation_id=ob.id,
            status="proved",
            evidence_tier=EvidenceTier.INTERVAL_PROVED,
            proof=Discharge(justification=eb, goal=ob.goal),
            counterexample=None,
            backend="error_budget",
            metadata={**dict(base_cert.metadata), "obligation_digest": ob.digest()},
        )
    return replay_certificate_in_lean(
        base_cert,
        ob,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
        mathlib=mathlib,
        session=session,
        timeout=timeout,
    )


def replay_cond_bound_in_lean(
    cond_cert: CondBoundCert,
    expr: Any,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay a :class:`~lanky.diagnose.cancellation.CondBoundCert` into a Lean 4 certificate."""
    from lanky.backends.lean.replay import replay_certificate_in_lean

    if not cond_cert.cancellation_free or not cond_cert.is_proved:
        return cond_cert.certificate
    ob, cert = cond_bound_obligation(cond_cert, expr)
    return replay_certificate_in_lean(
        cert,
        ob,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
        mathlib=mathlib,
        session=session,
        timeout=timeout,
    )


def replay_float_format_in_lean(
    ff_cert: FloatFormatCert,
    expr: Any,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay a :class:`~lanky.intervals.float_format.FloatFormatCert` into a Lean 4 certificate."""
    from lanky.backends.lean.replay import replay_certificate_in_lean

    if not ff_cert.is_proved:
        return ff_cert.certificate
    ob = float_format_obligation(ff_cert, expr)
    return replay_certificate_in_lean(
        ff_cert.certificate,
        ob,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
        mathlib=mathlib,
        session=session,
        timeout=timeout,
    )


def replay_ftz_bound_in_lean(
    fmt_or_cert: str | FloatFormatSpec | FloatFormatCert,
    tol: Any,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay an IEEE-754 FTZ error-budget certificate into a Lean 4 certificate."""
    from lanky.backends.lean.replay import replay_certificate_in_lean

    ob, cert = ftz_bound_obligation(fmt_or_cert, tol)
    return replay_certificate_in_lean(
        cert,
        ob,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
        mathlib=mathlib,
        session=session,
        timeout=timeout,
    )


def replay_cancellation_rewrite_in_lean(
    source: Any,
    target: Any,
    *,
    params: Sequence[tuple[str, Any]],
    hypotheses: Sequence[Any] = (),
    obligation_id: str | None = None,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay a cancellation-free algebraic rewrite ``source == target`` into Lean 4."""
    from lanky.backends.lean.replay import replay_certificate_in_lean
    from lanky.egraph.types import EquivalenceProof
    from lanky.egraph.types import Expr as EExpr

    goal = Comparison(source, "==", target)
    ob_id = obligation_id or f"cancellation_rewrite:{render(source)}"
    ob = Obligation(
        id=ob_id,
        params=tuple(params),
        hypotheses=tuple(hypotheses),
        goal=goal,
        tags=("cancellation", "rewrite"),
    )
    placeholder = EExpr("var", ob_id)
    eq_proof = EquivalenceProof(
        source=placeholder,
        target=placeholder,
        steps=(),
        lemmas_used=frozenset({"cancellation.algebraic_equivalence"}),
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.EGRAPH_PROVED,
        proof=Discharge(
            justification=AlgebraicRewrite(proof=eq_proof, ruleset="cancellation"),
            goal=ob.goal,
        ),
        counterexample=None,
        backend="egraph",
        metadata={"obligation_digest": ob.digest(), "ruleset": "cancellation"},
    )
    return replay_certificate_in_lean(
        cert,
        ob,
        check_in_lean=check_in_lean,
        theorem_name=theorem_name,
        mathlib=mathlib,
        session=session,
        timeout=timeout,
    )


def _combine_standalone_lean_sources(
    sources: Sequence[str],
    obligation_id: str,
    source_tier: str | None,
    use_mathlib: bool,
) -> str:
    """Merge per-obligation standalone Lean files into one self-contained ``.lean`` file."""
    theorem_blocks: list[str] = []
    axiom_lines: list[str] = []
    for src in sources:
        lines = src.splitlines()
        body_lines: list[str] = []
        in_body = False
        for ln in lines:
            stripped = ln.strip()
            if stripped.startswith("#print axioms "):
                axiom_lines.append(ln)
                in_body = False
                continue
            if stripped.startswith("set_option "):
                in_body = True
            if in_body:
                body_lines.append(ln)
        block = "\n".join(body_lines).strip()
        if block:
            theorem_blocks.append(block)

    dialect_label = "mathlib-real" if use_mathlib else "core-rat"
    preamble = [
        "/- Standalone Lean 4 piecewise cancellation-free certificate exported by lanky.",
        f"   Obligation: {obligation_id}",
        f"   Replayed from: {source_tier or 'none'}",
        f"   Dialect: {dialect_label}",
        f"   Theorems: {len(theorem_blocks)}",
        "   Verify directly with `lean` / `lake build` (zero Python/lanky runtime). -/",
    ]
    if use_mathlib:
        preamble.append("import Mathlib")
    parts = ["\n".join(preamble), *theorem_blocks, "\n".join(axiom_lines)]
    return "\n\n".join(p for p in parts if p) + "\n"


def replay_piecewise_synth_in_lean(
    obj: Any,
    *,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay a :class:`PiecewiseSynthesisResult`, :class:`PiecewiseSafeTerm`, or bundle."""
    from lanky.backends.lean.replay import replay_certificate_in_lean
    from lanky.proof_ir.types import ExternalOracle

    bundle = obj.proof_bundle if hasattr(obj, "proof_bundle") else obj
    base_cert: Certificate = bundle.certificate
    obs: Sequence[tuple[Obligation, Certificate]] = bundle.obligations

    if base_cert.status != "proved":
        return base_cert
    if not obs:
        return base_cert

    stem = theorem_name or base_cert.obligation_id or "piecewise_safe"
    replayed: list[Certificate] = []
    sources: list[str] = []
    any_mathlib = False

    for idx, (ob, cert) in enumerate(obs):
        rep = replay_certificate_in_lean(
            cert,
            ob,
            check_in_lean=check_in_lean,
            theorem_name=f"{stem}_ob_{idx}",
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
        replayed.append(rep)
        src = rep.metadata.get("lean_source")
        if isinstance(src, str) and src.strip():
            sources.append(src)
        if rep.metadata.get("lean_dialect") == "mathlib-real":
            any_mathlib = True

    combined = _combine_standalone_lean_sources(
        sources, base_cert.obligation_id, base_cert.evidence_tier, any_mathlib
    )
    dialect_label = "mathlib-real" if any_mathlib else "core-rat"
    common_meta: dict[str, Any] = {
        "replayed_from": base_cert.evidence_tier,
        "lean_dialect": dialect_label,
        "lean_source": combined,
        "obligation_count": len(replayed),
        "branch_certificates": [c.to_dict() for c in replayed],
    }

    if not check_in_lean:
        return Certificate(
            obligation_id=base_cert.obligation_id,
            status=base_cert.status,
            evidence_tier=base_cert.evidence_tier,
            proof=base_cert.proof,
            counterexample=None,
            backend=base_cert.backend,
            metadata={**common_meta, "lean_checked": False},
        )

    if all(c.evidence_tier == EvidenceTier.LEAN_PROVED.value for c in replayed):
        from lanky.backends.lean.witness import mint_composite_lean_witness
        from lanky.proof_ir.lattice import upgrade_to_lean_proved

        branch_witnesses = [c.lean_witness for c in replayed if c.lean_witness is not None]
        composite_witness = mint_composite_lean_witness(
            branch_witnesses,
            combined,
            theorem_name=stem,
        )
        return upgrade_to_lean_proved(
            base_cert,
            composite_witness,
            proof=Discharge(
                justification=ExternalOracle(
                    backend="lean",
                    witness=combined,
                    tactic=f"replay_piecewise({len(replayed)})",
                    detail=f"kernel-checked Lean 4 piecewise replay ({dialect_label})",
                ),
                goal=base_cert.proof.goal if isinstance(base_cert.proof, Discharge) else True,
            ),
            backend="lean",
            extra_metadata=common_meta,
        )

    failed = [c for c in replayed if c.evidence_tier != EvidenceTier.LEAN_PROVED.value]
    any_declined = any(c.status == "declined" for c in failed)
    reasons = [str(c.metadata.get("reason", c.status)) for c in failed]
    return Certificate(
        obligation_id=base_cert.obligation_id,
        status="declined" if any_declined else "unproved",
        evidence_tier=None,
        proof=None,
        counterexample=None,
        backend="lean",
        metadata={
            **common_meta,
            "lean_checked": False,
            "reason": "; ".join(reasons),
        },
    )


def replay_proof_ir(
    cert_or_obj: Any,
    obligation: Obligation | None = None,
    *,
    expr: Any = None,
    tol: Any = None,
    analytical: bool = False,
    check_in_lean: bool = True,
    theorem_name: str | None = None,
    mathlib: bool | None = None,
    session: LeanSession | None = None,
    timeout: float = 60.0,
) -> Certificate:
    """Replay any ProofIR ``Certificate`` or numerical-safety wrapper into the Lean 4 kernel.

    When to use / Gotchas:
        * Accepts ``Certificate`` (requires ``obligation=``), ``ErrorBudgetCert``,
          ``CondBoundCert`` (requires ``expr=``), ``FloatFormatCert`` (requires
          ``expr=``), or ``PiecewiseSynthesisResult`` / ``PiecewiseSafeTerm`` /
          ``PiecewiseProofBundle``.
        * ``check_in_lean=False`` renders and audits standalone ``.lean`` source
          in ``metadata["lean_source"]`` but **never** upgrades ``evidence_tier``
          to ``"lean-proved"``.
        * Pass ``mathlib=False`` for zero-Mathlib ``core-int``/``core-rat``
          replay; transcendentals (``exp``, ``log``, ``sqrt``, ``sin``, ``cos``)
          require ``mathlib=True`` and ``LANKY_LEAN_MATHLIB``.

    Example:
        >>> from fractions import Fraction
        >>> from lanky.backends.lean import replay_proof_ir
        >>> from lanky.proof_ir import multipole_truncation_bound
        >>> eb = multipole_truncation_bound(Fraction(1, 2), order=8, M_bound=1)
        >>> preview = replay_proof_ir(eb, check_in_lean=False, mathlib=False)
        >>> preview.evidence_tier, "lean_source" in preview.metadata
        ('interval-proved', True)

    Trust / Evidence:
        Upgrades to ``lean-proved`` **only** when ``check_in_lean=True``, Lean 4
        accepts the theorem with zero ``sorry``/custom axioms, and
        ``#print axioms`` passes; otherwise stays at the source tier or returns
        ``status="declined"``/``"unproved"`` with ``evidence_tier=None``.
    """
    from lanky.backends.lean.replay import replay_certificate_in_lean

    if isinstance(cert_or_obj, ErrorBudgetCert):
        return replay_error_budget_in_lean(
            cert_or_obj,
            tol=tol,
            analytical=analytical,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    if isinstance(cert_or_obj, Certificate):
        if obligation is None:
            raise ValueError("replay_proof_ir requires an Obligation when given a Certificate")
        return replay_certificate_in_lean(
            cert_or_obj,
            obligation,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    cls_name = type(cert_or_obj).__name__
    if cls_name == "CondBoundCert":
        if expr is None:
            raise ValueError("replay_proof_ir requires expr=... when given a CondBoundCert")
        return replay_cond_bound_in_lean(
            cert_or_obj,
            expr,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    if cls_name == "FloatFormatCert":
        if expr is None:
            raise ValueError("replay_proof_ir requires expr=... when given a FloatFormatCert")
        return replay_float_format_in_lean(
            cert_or_obj,
            expr,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    if cls_name == "ScheduleOrderObligation":
        from lanky.backends.lean._replay_tcb import replay_schedule_order_in_lean

        return replay_schedule_order_in_lean(
            cert_or_obj,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            session=session,
            timeout=timeout,
        )
    if cls_name == "RankInvarianceObligation":
        from lanky.backends.lean._replay_tcb import replay_rank_invariance_in_lean

        return replay_rank_invariance_in_lean(
            cert_or_obj,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            session=session,
            timeout=timeout,
        )
    if cls_name == "TaylorIdentityResult":
        if cert_or_obj.status == "refuted":
            return cert_or_obj.certificate
        return replay_certificate_in_lean(
            cert_or_obj.certificate,
            cert_or_obj.obligation,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    if cls_name in ("PiecewiseSynthesisResult", "PiecewiseSafeTerm", "PiecewiseProofBundle"):
        return replay_piecewise_synth_in_lean(
            cert_or_obj,
            check_in_lean=check_in_lean,
            theorem_name=theorem_name,
            mathlib=mathlib,
            session=session,
            timeout=timeout,
        )
    raise TypeError(f"unsupported certificate object for Lean replay: {type(cert_or_obj).__name__}")


# }}}
