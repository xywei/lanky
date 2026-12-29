"""Certified piecewise cancellation-free synthesis (``synthesize_safe_piecewise``).

Audits ``term`` over exact rational ``domain`` boxes via :class:`CancellationAudit`,
returns ``status="already-safe"`` when ``sup kappa <= max_cond``, or bisects
ill-conditioned regions, saturates :mod:`lanky.egraph` with cancellation rules
(plus ``extra_rules``), and emits a coalesced :class:`PiecewiseSafeTerm` +
:class:`PiecewiseProofBundle` for guarded lowering and ``replay_proof_ir``.
Never imports any Lean backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from lanky.diagnose._piecewise_scoring import (
    _build_cond_bound_obligation,
    _build_equiv_obligation,
    _build_sterbenz_obligation,
    _Candidate,
    _candidate_score,
    _effective_cond_on_box,
    _enumerate_candidates,
    _guard_for_box,
    _verify_candidate_on_box,
)
from lanky.diagnose._piecewise_types import (
    GuardedBranch,
    GuardedIf,
    GuardedTermNode,
    PiecewiseBranch,
    PiecewiseProofBundle,
    PiecewiseSafeTerm,
    PiecewiseSynthesisResult,
    SynthStatus,
    _Box,
)
from lanky.diagnose.cancellation import (
    DEFAULT_MAX_COND,
    CancellationAudit,
    CondBoundCert,
    _cond_more_severe,
    _digits_lost,
    audit_cancellation,
)
from lanky.intervals.float_format import _to_fraction, normalize_boxes
from lanky.ir.nodes import Comparison, Term, Var
from lanky.ir.pretty import render, structurally_equal
from lanky.proof_ir.types import (
    AlgebraicRewrite,
    AssertStep,
    CaseSplit,
    Certificate,
    Discharge,
    EvidenceTier,
    IntervalCert,
    Obligation,
    Origin,
    ProofNode,
)

if TYPE_CHECKING:
    from lanky.egraph.types import EquivalenceProof, RewriteRule

__all__ = [
    "GuardedBranch",
    "GuardedIf",
    "GuardedTermNode",
    "PiecewiseBranch",
    "PiecewiseProofBundle",
    "PiecewiseSafeTerm",
    "PiecewiseSynthesisResult",
    "synthesize_safe_piecewise",
]


# {{{ Adaptive bisection & subdivision-preserving coalescing


@dataclass
class _LeafSpec:
    box: dict[str, tuple[Fraction, Fraction]]
    term: Any
    rewritten: bool
    cand: _Candidate | None
    cond_before: CondBoundCert
    cond_after: CondBoundCert
    eff_before: Fraction | None
    eff_after: Fraction | None
    sterbenz_exact: bool
    sterbenz_pairs: tuple[tuple[Any, Any, bool], ...]
    interval_verified: bool | None


@dataclass
class _SplitSpec:
    split_var: str
    threshold: Fraction
    left: _TreeSpec
    right: _TreeSpec


_TreeSpec = _LeafSpec | _SplitSpec


def _pick_split_var(box: _Box, cond_cert: CondBoundCert) -> str | None:
    candidates = [k for k in sorted(box) if box[k][1] > box[k][0]]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    hvars: set[str] = set()
    if cond_cert.hotspots and cond_cert.hotspots[0].witness:
        hvars.update(k for k in cond_cert.hotspots[0].witness if k in candidates)
    pool = [k for k in candidates if k in hvars] or candidates
    return max(pool, key=lambda k: (box[k][1] - box[k][0], k))


def _digits_recovered(before_digits: float, after_digits: float) -> float:
    if math.isinf(after_digits):
        return 0.0
    if math.isinf(before_digits):
        return math.inf
    return max(0.0, before_digits - after_digits)


def _cert_subdivisions(cert: CondBoundCert) -> tuple[_Box, ...]:
    proof = cert.certificate.proof
    if isinstance(proof, Discharge) and isinstance(proof.justification, IntervalCert):
        subs = proof.justification.subdivisions
        if subs:
            return subs
    return (cert.bounds,)


def _evaluate_leaf(
    source_term: Any,
    box: dict[str, tuple[Fraction, Fraction]],
    thresh: Fraction,
    candidates: Sequence[_Candidate],
    max_subdivisions: int,
    *,
    allow_rewrite: bool,
) -> _LeafSpec:
    cond_before = audit_cancellation(
        source_term, box, max_cond=thresh, max_subdivisions=max_subdivisions, suggest_rewrites=False
    )
    eff_before, _, _, _ = _effective_cond_on_box(
        source_term, box, max_subdivisions=max_subdivisions
    )
    if cond_before.cancellation_free or not allow_rewrite:
        return _LeafSpec(
            box, source_term, False, None, cond_before, cond_before, eff_before, eff_before,
            False, (), True,
        )

    best: _LeafSpec | None = None
    best_key: tuple[int, float, int] = (*_candidate_score(eff_before), 1 << 20)
    for cand in candidates:
        ok, iv_ver = _verify_candidate_on_box(source_term, cand, box, max_subdivisions)
        if not ok:
            continue
        eff_after, _, st_exact, st_pairs = _effective_cond_on_box(
            cand.term, box, max_subdivisions=max_subdivisions
        )
        score = (*_candidate_score(eff_after), cand.ast_size)
        if score < best_key:
            cond_after = audit_cancellation(
                cand.term,
                box,
                max_cond=thresh,
                max_subdivisions=max_subdivisions,
                suggest_rewrites=False,
            )
            best_key = score
            best = _LeafSpec(
                box, cand.term, True, cand, cond_before, cond_after, eff_before, eff_after,
                st_exact, st_pairs, iv_ver,
            )
    if best is not None:
        return best
    return _LeafSpec(
        box, source_term, False, None, cond_before, cond_before, eff_before, eff_before,
        False, (), True,
    )


def _merge_safe_certs(
    source_term: Any,
    merged_box: dict[str, tuple[Fraction, Fraction]],
    left: _LeafSpec,
    right: _LeafSpec,
    thresh: Fraction,
) -> CondBoundCert:
    """Combine two certified safe sibling boxes by concatenating their exact subdivisions."""
    subs = (*_cert_subdivisions(left.cond_after), *_cert_subdivisions(right.cond_after))
    worst = left.cond_after.max_cond_upper
    if _cond_more_severe(right.cond_after.max_cond_upper, worst):
        worst = right.cond_after.max_cond_upper
    assert worst is not None
    expr_str = render(source_term) if isinstance(source_term, Term) else str(source_term)
    icert = IntervalCert(
        bounds=merged_box,
        scheme="cancellation_cond_bound",
        error_bound=worst,
        subboxes=len(subs),
        output_bounds=(Fraction(1), worst),
        subdivisions=subs,
        detail=f"{expr_str}: merged {len(subs)} certified safe sub-box(es)",
    )
    cert = Certificate(
        obligation_id=left.cond_after.obligation_id,
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        proof=Discharge(justification=icert, goal=Comparison(Var("cond_sub"), "<=", thresh)),
        backend="cancellation_audit",
        metadata={"threshold": thresh, "max_cond_upper": worst, "cancellation_free": True},
    )
    return CondBoundCert(
        expr_str=expr_str,
        bounds=merged_box,
        threshold=thresh,
        max_cond_upper=worst,
        max_digits_lost=_digits_lost(worst),
        cancellation_free=True,
        hotspots=(),
        certificate=cert,
        summary=f"{expr_str}: cancellation-free (merged {len(subs)} sub-boxes)",
    )


def _try_merge_leaves(
    source_term: Any,
    left: _LeafSpec,
    right: _LeafSpec,
    thresh: Fraction,
    max_subdivisions: int,
) -> _LeafSpec | None:
    if left.rewritten != right.rewritten or not structurally_equal(left.term, right.term):
        return None
    merged_box = {
        k: (min(left.box[k][0], right.box[k][0]), max(left.box[k][1], right.box[k][1]))
        for k in left.box
    }
    if not left.rewritten:
        if not (left.cond_after.cancellation_free and right.cond_after.cancellation_free):
            return None
        c_coarse = audit_cancellation(
            source_term,
            merged_box,
            max_cond=thresh,
            max_subdivisions=max_subdivisions,
            suggest_rewrites=False,
        )
        c_merged = (
            c_coarse
            if c_coarse.cancellation_free
            else _merge_safe_certs(source_term, merged_box, left, right, thresh)
        )
        eff = c_merged.max_cond_upper
        return _LeafSpec(
            merged_box, source_term, False, None, c_merged, c_merged, eff, eff, False, (), True
        )

    assert left.cand is not None
    ok, iv_ver = _verify_candidate_on_box(source_term, left.cand, merged_box, max_subdivisions)
    if not ok:
        return None
    eff_after, _, st_exact, st_pairs = _effective_cond_on_box(
        left.term, merged_box, max_subdivisions=max_subdivisions
    )
    if eff_after is None or eff_after > thresh:
        return None
    cond_before = audit_cancellation(
        source_term,
        merged_box,
        max_cond=thresh,
        max_subdivisions=max_subdivisions,
        suggest_rewrites=False,
    )
    cond_after = audit_cancellation(
        left.term,
        merged_box,
        max_cond=thresh,
        max_subdivisions=max_subdivisions,
        suggest_rewrites=False,
    )
    eff_before, _, _, _ = _effective_cond_on_box(source_term, merged_box, max_subdivisions)
    return _LeafSpec(
        merged_box, left.term, True, left.cand, cond_before, cond_after,
        eff_before, eff_after, st_exact, st_pairs, iv_ver,
    )


def _coalesce_tree(
    source_term: Any, node: _TreeSpec, thresh: Fraction, max_subdivisions: int
) -> _TreeSpec:
    if isinstance(node, _LeafSpec):
        return node
    left = _coalesce_tree(source_term, node.left, thresh, max_subdivisions)
    right = _coalesce_tree(source_term, node.right, thresh, max_subdivisions)

    if isinstance(left, _LeafSpec) and isinstance(right, _LeafSpec):
        merged = _try_merge_leaves(source_term, left, right, thresh, max_subdivisions)
        if merged is not None:
            return merged
        return _SplitSpec(node.split_var, node.threshold, left, right)

    if (
        isinstance(left, _LeafSpec)
        and isinstance(right, _SplitSpec)
        and right.split_var == node.split_var
        and isinstance(right.left, _LeafSpec)
    ):
        merged = _try_merge_leaves(source_term, left, right.left, thresh, max_subdivisions)
        if merged is not None:
            return _coalesce_tree(
                source_term,
                _SplitSpec(node.split_var, right.threshold, merged, right.right),
                thresh,
                max_subdivisions,
            )

    if (
        isinstance(right, _LeafSpec)
        and isinstance(left, _SplitSpec)
        and left.split_var == node.split_var
        and isinstance(left.right, _LeafSpec)
    ):
        merged = _try_merge_leaves(source_term, left.right, right, thresh, max_subdivisions)
        if merged is not None:
            return _coalesce_tree(
                source_term,
                _SplitSpec(node.split_var, left.threshold, left.left, merged),
                thresh,
                max_subdivisions,
            )

    if (
        isinstance(left, _SplitSpec)
        and isinstance(right, _SplitSpec)
        and left.split_var == node.split_var
        and right.split_var == node.split_var
        and isinstance(left.right, _LeafSpec)
        and isinstance(right.left, _LeafSpec)
    ):
        merged = _try_merge_leaves(source_term, left.right, right.left, thresh, max_subdivisions)
        if merged is not None:
            return _SplitSpec(
                node.split_var,
                left.threshold,
                left.left,
                _SplitSpec(node.split_var, right.threshold, merged, right.right),
            )
    return _SplitSpec(node.split_var, node.threshold, left, right)


def _synthesize_tree(
    source_term: Any,
    box: dict[str, tuple[Fraction, Fraction]],
    thresh: Fraction,
    splits_left: int,
    candidates: Sequence[_Candidate],
    max_subdivisions: int,
) -> _TreeSpec:
    cond_before = audit_cancellation(
        source_term, box, max_cond=thresh, max_subdivisions=max_subdivisions, suggest_rewrites=False
    )
    eff_before, min_lower, _, _ = _effective_cond_on_box(
        source_term, box, max_subdivisions=max_subdivisions
    )
    if cond_before.cancellation_free:
        return _LeafSpec(
            box, source_term, False, None, cond_before, cond_before, eff_before, eff_before,
            False, (), True,
        )
    if min_lower > thresh or splits_left <= 0:
        return _evaluate_leaf(
            source_term, box, thresh, candidates, max_subdivisions, allow_rewrite=True
        )
    split_var = _pick_split_var(box, cond_before)
    if split_var is None:
        return _evaluate_leaf(
            source_term, box, thresh, candidates, max_subdivisions, allow_rewrite=True
        )
    lo, hi = box[split_var]
    mid = (lo + hi) / 2
    left_tree = _synthesize_tree(
        source_term,
        {**box, split_var: (lo, mid)},
        thresh,
        splits_left - 1,
        candidates,
        max_subdivisions,
    )
    right_tree = _synthesize_tree(
        source_term,
        {**box, split_var: (mid, hi)},
        thresh,
        splits_left - 1,
        candidates,
        max_subdivisions,
    )
    return _SplitSpec(split_var=split_var, threshold=mid, left=left_tree, right=right_tree)


# }}}


# {{{ Public synthesize_safe_piecewise entrypoint


def synthesize_safe_piecewise(
    term: Any,
    domain: Mapping[str, Any],
    *,
    max_cond: Any = DEFAULT_MAX_COND,
    max_splits: int = 8,
    extra_rules: Sequence[RewriteRule] = (),
    max_subdivisions: int = 32,
    egraph_max_iters: int = 8,
    egraph_max_nodes: int = 2_000,
    obligation_id: str | None = None,
    origin: Origin | None = None,
) -> PiecewiseSynthesisResult:
    """Synthesize a certified cancellation-free guarded piecewise expression over ``domain``.

    When to use / Gotchas:
        Use when :class:`CancellationAudit` flags hotspots on ``term``. Pass
        ``extra_rules`` (``RewriteRule`` with ``lemma_ref``) for custom near-node
        rewrites; ``result.status`` is ``"already-safe"``, ``"synthesized"``, or
        ``"unrepaired"`` (never silently fabricates a rewrite on invalid domains).
    Example:
        >>> from fractions import Fraction; from lanky import synthesize_safe_piecewise
        >>> from lanky.ir import Var; a, b = Var("a"), Var("b")
        >>> r = synthesize_safe_piecewise(a**2 - b**2, {"a": (1, 3), "b": Fraction(1)})
        >>> r.status, r.evidence_tier
        ('synthesized', 'egraph-proved')

    Trust / Evidence:
        ``interval-proved`` (``already-safe``), ``egraph-proved`` (``synthesized``),
        or ``None`` (``unrepaired``); replay into ``lean-proved`` via ``replay_proof_ir``.
    """
    thresh = _to_fraction(max_cond, "max_cond")
    if thresh < 1:
        raise ValueError(f"max_cond must be >= 1, got {thresh}")
    if max_splits < 0:
        raise ValueError(f"max_splits must be >= 0, got {max_splits}")

    norm_domain = normalize_boxes(domain)
    expr_str = render(term) if isinstance(term, Term) else str(term)
    base_id = obligation_id or f"piecewise_safe:{expr_str}"

    auditor = CancellationAudit(
        max_cond=thresh, max_subdivisions=max_subdivisions, suggest_rewrites=False
    )
    initial_audit = auditor.audit(term, norm_domain, obligation_id=f"{base_id}:init", origin=origin)
    eff_init, _, _, _ = _effective_cond_on_box(term, norm_domain, max_subdivisions=max_subdivisions)

    if initial_audit.cancellation_free:
        d_init = _digits_lost(eff_init)
        branch = PiecewiseBranch(
            "branch_0", norm_domain, True, term, False,
            initial_audit, initial_audit, eff_init, eff_init, d_init, d_init, 0.0,
        )
        cb_pair = _build_cond_bound_obligation(
            term, norm_domain, thresh, initial_audit, f"{base_id}:branch_0:cond", origin
        )
        obs = (cb_pair,) if cb_pair is not None else ()
        proof_node = (
            cb_pair[1].proof
            if cb_pair is not None
            else Discharge(
                justification=IntervalCert(
                    bounds=norm_domain, scheme="cancellation_cond_bound", error_bound=eff_init
                ),
                goal=Comparison(Var("cond_sub"), "<=", thresh),
                origin=origin,
            )
        )
        top_cert = Certificate(
            obligation_id=base_id,
            status="proved",
            evidence_tier=EvidenceTier.INTERVAL_PROVED,
            proof=proof_node,
            backend="piecewise_synth",
            metadata={"status": "already-safe", "branches": 1, "obligations": len(obs)},
        )
        pw = PiecewiseSafeTerm(
            source_term=term,
            domain=norm_domain,
            max_cond=thresh,
            guard_tree=GuardedBranch(term=term, branch_id="branch_0", rewritten=False),
            branches=(branch,),
            guard_thresholds={},
            worst_cond_before=eff_init,
            worst_cond_after=eff_init,
            worst_digits_lost_before=d_init,
            worst_digits_lost_after=d_init,
            digits_recovered=0.0,
            proof_bundle=PiecewiseProofBundle(obs, proof_node, top_cert),
            summary=(
                f"{expr_str}: already safe (max cond <= {float(eff_init or 1):.3e}, "
                f"<= {d_init:.2f} digits lost)"
            ),
        )
        return PiecewiseSynthesisResult(
            status="already-safe", piecewise=pw, initial_audit=initial_audit
        )

    candidates = _enumerate_candidates(
        term, extra_rules, max_iters=egraph_max_iters, max_nodes=egraph_max_nodes
    )
    raw_tree = _synthesize_tree(term, norm_domain, thresh, max_splits, candidates, max_subdivisions)
    tree = _coalesce_tree(term, raw_tree, thresh, max_subdivisions)

    branches: list[PiecewiseBranch] = []
    obligations: list[tuple[Obligation, Certificate]] = []
    threshold_sets: dict[str, set[Fraction]] = {}

    def _materialize(node: _TreeSpec) -> tuple[GuardedTermNode, ProofNode | None]:
        if isinstance(node, _LeafSpec):
            bid = f"branch_{len(branches)}"
            guard = _guard_for_box(node.box, norm_domain)
            d_b, d_a = _digits_lost(node.eff_before), _digits_lost(node.eff_after)
            equiv_cert: Certificate | None = None
            equiv_proof: EquivalenceProof | None = None
            leaf_proof: ProofNode | None = None

            if node.rewritten and node.cand is not None:
                equiv_proof = node.cand.proof
                eq_ob, equiv_cert = _build_equiv_obligation(
                    term, node.term, node.box, equiv_proof, f"{base_id}:{bid}:equiv",
                    origin, node.interval_verified,
                )
                obligations.append((eq_ob, equiv_cert))
                safety_pair: tuple[Obligation, Certificate] | None = None
                if node.sterbenz_exact and node.sterbenz_pairs:
                    st_pair = _build_sterbenz_obligation(
                        node.sterbenz_pairs, node.box, f"{base_id}:{bid}:sterbenz", origin
                    )
                    if st_pair is not None:
                        obligations.append(st_pair)
                        safety_pair = st_pair
                    rem_pair = _build_cond_bound_obligation(
                        node.term, node.box, thresh, node.cond_after, f"{base_id}:{bid}:cond",
                        origin, exclude_sterbenz=True,
                    )
                    if rem_pair is not None:
                        obligations.append(rem_pair)
                elif node.cond_after.cancellation_free:
                    cb_pair = _build_cond_bound_obligation(
                        node.term,
                        node.box,
                        thresh,
                        node.cond_after,
                        f"{base_id}:{bid}:cond",
                        origin,
                    )
                    if cb_pair is not None:
                        obligations.append(cb_pair)
                        safety_pair = cb_pair
                leaf_proof = (
                    AssertStep(
                        prop=eq_ob.goal,
                        justification=AlgebraicRewrite(proof=equiv_proof, ruleset="cancellation"),
                        rest=safety_pair[1].proof,
                        label=bid,
                        origin=origin,
                    )
                    if safety_pair is not None and safety_pair[1].proof is not None
                    else equiv_cert.proof
                )
            elif node.cond_after.cancellation_free:
                cb_pair = _build_cond_bound_obligation(
                    node.term, node.box, thresh, node.cond_after, f"{base_id}:{bid}:cond", origin
                )
                if cb_pair is not None:
                    obligations.append(cb_pair)
                    leaf_proof = cb_pair[1].proof
                else:
                    leaf_proof = Discharge(
                        justification=IntervalCert(
                            bounds=node.box,
                            scheme="cancellation_cond_bound",
                            error_bound=node.eff_after,
                        ),
                        goal=Comparison(Var("cond_sub"), "<=", thresh),
                        origin=origin,
                    )

            branches.append(
                PiecewiseBranch(
                    branch_id=bid,
                    sub_box=node.box,
                    guard=guard,
                    term=node.term,
                    rewritten=node.rewritten,
                    cond_before=node.cond_before,
                    cond_after=node.cond_after,
                    effective_cond_before=node.eff_before,
                    effective_cond_after=node.eff_after,
                    digits_lost_before=d_b,
                    digits_lost_after=d_a,
                    digits_recovered=_digits_recovered(d_b, d_a),
                    equiv_cert=equiv_cert,
                    equiv_proof=equiv_proof,
                    sterbenz_exact=node.sterbenz_exact,
                    sterbenz_pairs=node.sterbenz_pairs,
                    lemmas_used=tuple(sorted(equiv_proof.lemmas_used)) if equiv_proof else (),
                )
            )
            leaf_node = GuardedBranch(term=node.term, branch_id=bid, rewritten=node.rewritten)
            return leaf_node, leaf_proof

        threshold_sets.setdefault(node.split_var, set()).add(node.threshold)
        cond_term = Comparison(Var(node.split_var), "<=", node.threshold)
        g_left, p_left = _materialize(node.left)
        g_right, p_right = _materialize(node.right)
        g_node = GuardedIf(cond_term, node.split_var, node.threshold, g_left, g_right)
        p_node = (
            CaseSplit(cond_term, p_left, p_right, origin=origin)
            if p_left is not None and p_right is not None
            else None
        )
        return g_node, p_node

    guard_tree, proof_tree = _materialize(tree)

    worst_after: Fraction | None = Fraction(1)
    for b in branches:
        if _cond_more_severe(b.effective_cond_after, worst_after):
            worst_after = b.effective_cond_after

    all_safe = all(
        b.effective_cond_after is not None and b.effective_cond_after <= thresh for b in branches
    )
    any_rewritten = any(b.rewritten for b in branches)
    status: SynthStatus = (
        "synthesized" if all_safe else ("partial" if any_rewritten else "unrepaired")
    )

    d_before_all = _digits_lost(eff_init)
    d_after_all = _digits_lost(worst_after)
    recovered_all = _digits_recovered(d_before_all, d_after_all)
    guard_thresholds = {k: tuple(sorted(ts)) for k, ts in sorted(threshold_sets.items())}

    top_tier: EvidenceTier | None = (
        (EvidenceTier.EGRAPH_PROVED if any_rewritten else EvidenceTier.INTERVAL_PROVED)
        if status == "synthesized"
        else None
    )
    top_status = "proved" if status == "synthesized" else "unproved"
    top_cert = Certificate(
        obligation_id=base_id,
        status=top_status,
        evidence_tier=top_tier,
        proof=proof_tree if top_status == "proved" else None,
        backend="piecewise_synth",
        metadata={
            "status": status,
            "branches": len(branches),
            "rewritten_branches": sum(1 for b in branches if b.rewritten),
            "obligations": len(obligations),
            "worst_cond_before": eff_init,
            "worst_cond_after": worst_after,
            "digits_recovered": None if math.isinf(recovered_all) else recovered_all,
        },
    )
    b_str = "inf" if eff_init is None else f"{float(eff_init):.3e}"
    a_str = "inf" if worst_after is None else f"{float(worst_after):.3e}"
    r_str = "inf" if math.isinf(recovered_all) else f"{recovered_all:.2f}"
    pw = PiecewiseSafeTerm(
        source_term=term,
        domain=norm_domain,
        max_cond=thresh,
        guard_tree=guard_tree,
        branches=tuple(branches),
        guard_thresholds=guard_thresholds,
        worst_cond_before=eff_init,
        worst_cond_after=worst_after,
        worst_digits_lost_before=d_before_all,
        worst_digits_lost_after=d_after_all,
        digits_recovered=recovered_all,
        proof_bundle=PiecewiseProofBundle(tuple(obligations), proof_tree, top_cert),
        summary=(
            f"{expr_str}: {status} into {len(branches)} branch(es) "
            f"(worst cond {b_str} -> {a_str}, ~{r_str} digits recovered)"
        ),
    )
    return PiecewiseSynthesisResult(status=status, piecewise=pw, initial_audit=initial_audit)


# }}}
