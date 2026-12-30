"""Unit and live Lean 4 replay tests for stateful ``RankInvarianceObligation``."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest

from lanky.backends.lean import (
    LeanProofWitness,
    render_rank_invariance_lean,
    replay_proof_ir,
    replay_rank_invariance_in_lean,
    verify_lean_source_and_mint_witness,
)
from lanky.ir import Subscript, Var
from lanky.prelude import Real
from lanky.proof_ir import (
    DEFAULT_NONZERO_SENTINELS,
    REDUCTION_STRATEGIES,
    TRUSTED_LEAN_AXIOMS,
    WRITE_KINDS,
    EvidenceTier,
    RankInvarianceObligation,
    SoundnessError,
    is_valid_lean_witness,
    waive_obligation,
)


def test_partial_reduce_naive_full_allreduce_refutes_doubled_untouched_elements() -> None:
    """Naive full-buffer allreduce doubles untouched ``y[0]=7, y[2]=7`` into ``14``."""
    i, x = Var("i"), Var("x")

    # Explicit non-zero initial buffer y = [7, 7, 7], y[1] = sum(x), untouched (0, 2).
    naive = RankInvarianceObligation(
        id="mpi:partial_reduce_naive",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        initial_output=(7, 7, 7),
        untouched_elements=(0, 2),
        reduction_strategy="full_allreduce",
    )
    assert naive.is_stateful is True
    assert naive.effective_reduction_strategy == "full_allreduce"

    cert = naive.refute_two_rank()
    assert cert.is_refuted
    assert cert.status == "refuted"
    assert cert.evidence_tier == EvidenceTier.REFUTED.value
    assert cert.counterexample is not None
    cex = cert.counterexample
    assert cex["n_ranks"] == 2
    assert cex["output_index"] == 0
    assert cex["is_untouched"] is True
    assert cex["initial_output"] == [Fraction(7), Fraction(7), Fraction(7)]
    assert cex["serial_output"][0] == Fraction(7)
    assert cex["serial_output"][2] == Fraction(7)
    assert cex["mpi_output"][0] == Fraction(14)
    assert cex["mpi_output"][2] == Fraction(14)
    assert cex["violation"] == "untouched_element_multiplied_by_ranks"

    # Absorbing REFUTED: waiving MUST raise SoundnessError.
    with pytest.raises(SoundnessError, match="REFUTED"):
        waive_obligation(naive, reason="ignore doubled untouched sentinel", prior=cert)

    # Replay hook returns REFUTED immediately without upgrading.
    replayed = replay_proof_ir(naive, check_in_lean=False)
    assert replayed.is_refuted
    assert replayed.evidence_tier == EvidenceTier.REFUTED.value

    # Default reduction_strategy for partial_reduce is full_allreduce, and initial_output=None
    # automatically supplies non-zero prime sentinels [7, 13, 19, ...].
    auto_sentinel = RankInvarianceObligation(
        id="mpi:partial_reduce_auto_sentinel",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        untouched_elements=(0, 2),
    )
    c_auto = auto_sentinel.refute_two_rank()
    assert c_auto.is_refuted
    assert c_auto.counterexample is not None
    assert c_auto.counterexample["initial_output"][:3] == list(DEFAULT_NONZERO_SENTINELS[:3])
    assert c_auto.counterexample["mpi_output"][0] == 2 * DEFAULT_NONZERO_SENTINELS[0]

    # Even if a caller passes all-zero initial_output=(0, 0, 0), variant 1 still probes
    # non-zero prime sentinels so naive full_allreduce never slips through.
    zero_caller = RankInvarianceObligation(
        id="mpi:partial_reduce_zero_caller",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        initial_output=(0, 0, 0),
        untouched_elements=(0, 2),
        reduction_strategy="full_allreduce",
    )
    assert zero_caller.refute_two_rank().is_refuted


def test_accumulate_and_overwrite_naive_full_allreduce_refutes_initial_sentinels() -> None:
    """In-place ``y[i] += x[i]`` and ``y[t] += sum(x)`` under full allreduce are refuted."""
    i, n, x = Var("i"), Var("n"), Var("x")

    # 1. Pointwise y[i] += x[i] with naive full_allreduce sums y_0 P times.
    acc_naive = RankInvarianceObligation(
        id="mpi:accumulate_naive",
        expr=Subscript(x, i),
        write_kind="accumulate",
        initial_output=(7, 13, 19),
        reduction_strategy="full_allreduce",
    )
    c_acc = acc_naive.refute_two_rank()
    assert c_acc.is_refuted
    assert c_acc.counterexample is not None
    assert c_acc.counterexample["violation"] == "initial_accumulator_multiplied_by_ranks"
    assert c_acc.counterexample["mpi_output"][0] != c_acc.counterexample["serial_output"][0]

    # 2. Single-slot y[0] += sum(x) with naive full_allreduce sums initial y[0]=7 twice.
    reduce_acc_naive = RankInvarianceObligation(
        id="mpi:partial_reduce_acc_naive",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        initial_output=(7,),
        accumulate_initial=True,
        reduction_strategy="full_allreduce",
    )
    c_racc = reduce_acc_naive.refute_two_rank()
    assert c_racc.is_refuted
    assert c_racc.counterexample is not None
    assert c_racc.counterexample["violation"] == "initial_accumulator_multiplied_by_ranks"
    assert c_racc.counterexample["mpi_output"][0] - c_racc.counterexample["serial_output"][0] == 7

    # 3. Pointwise overwrite with naive full_allreduce sums non-owner sentinels.
    ow_naive = RankInvarianceObligation(
        id="mpi:overwrite_full_allreduce",
        expr=Subscript(x, i),
        write_kind="overwrite",
        initial_output=(7, 13, 19),
        reduction_strategy="full_allreduce",
    )
    c_ow = ow_naive.refute_two_rank()
    assert c_ow.is_refuted
    assert c_ow.counterexample is not None
    assert c_ow.counterexample["violation"] == "initial_output_multiplied_by_ranks"

    # 4. Partial reduce with no cross-rank reduction at all ("none") is refuted.
    missing_red = RankInvarianceObligation(
        id="mpi:partial_reduce_no_comm",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        initial_output=(7, 13, 19),
        untouched_elements=(0, 2),
        reduction_strategy="none",
    )
    c_miss = missing_red.refute_two_rank()
    assert c_miss.is_refuted
    assert c_miss.counterexample is not None
    assert c_miss.counterexample["violation"] == "missing_cross_rank_reduction"

    # 5. Even with delta_reduce, a non-rank-invariant RHS (x[i] * i or x[i] + n) is refuted!
    bad_rhs = RankInvarianceObligation(
        id="mpi:delta_bad_rhs_index",
        expr=Subscript(x, i) * i,
        write_kind="partial_reduce",
        initial_output=(7, 13, 19),
        untouched_elements=(0, 2),
        reduction_strategy="delta_reduce",
    )
    assert bad_rhs.refute_two_rank().is_refuted

    bad_rhs_size = RankInvarianceObligation(
        id="mpi:rank0_bad_rhs_size",
        expr=Subscript(x, i) + n,
        write_kind="accumulate",
        initial_output=(7, 13, 19),
        reduction_strategy="rank0_init",
    )
    assert bad_rhs_size.refute_two_rank().is_refuted


@pytest.mark.parametrize(
    ("case_id", "write_kind", "strategy", "acc_init", "init_out", "untouched"),
    [
        ("partial_rank0", "partial_reduce", "rank0_init", False, (7, 13, 19), (0, 2)),
        ("partial_delta", "partial_reduce", "delta_reduce", False, (7, 13, 19), (0, 2)),
        ("partial_acc_rank0", "partial_reduce", "rank0_init", True, (7, 13, 19), (0, 2)),
        ("partial_acc_delta", "partial_reduce", "delta_reduce", True, (7, 13, 19), (0, 2)),
        ("acc_disjoint", "accumulate", "none", False, (7, 13, 19), ()),
        ("acc_rank0", "accumulate", "rank0_init", False, (7, 13, 19), (0,)),
        ("acc_delta", "accumulate", "delta_reduce", False, (7, 13, 19), (0,)),
        ("overwrite_rank0", "overwrite", "rank0_init", False, (7, 13, 19), (0,)),
        ("overwrite_delta", "overwrite", "delta_reduce", False, (7, 13, 19), (0,)),
    ],
)
def test_stateful_rank0_init_and_delta_reduce_replay_in_lean4(
    lean_session: object,
    case_id: str,
    write_kind: str,
    strategy: str,
    acc_init: bool,
    init_out: tuple[int, ...],
    untouched: tuple[int, ...],
) -> None:
    """Rank-0-only init, delta-reduction, and disjoint accumulate replay to ``lean-proved``."""
    i, x, alpha = Var("i"), Var("x"), Var("alpha")
    ob = RankInvarianceObligation(
        id=f"mpi:{case_id}",
        expr=alpha * Subscript(x, i) + 2,
        scalar_params=(("alpha", Real),),
        write_kind=write_kind,
        initial_output=init_out,
        untouched_elements=untouched,
        reduction_strategy=strategy,
        accumulate_initial=acc_init,
    )
    tested = ob.refute_two_rank()
    assert tested.status == "tested", tested.metadata
    assert tested.evidence_tier == EvidenceTier.NUMERICALLY_TESTED.value
    assert tested.metadata["write_kind"] == write_kind
    assert tested.metadata["reduction_strategy"] == strategy

    # Rendered standalone zero-Mathlib Lean 4 file includes both expr and state theorems.
    src = render_rank_invariance_lean(ob)
    assert "set_option autoImplicit false in" in src
    assert "_state" in src
    assert "sorry" not in src
    assert src.count("#print axioms _root_.Lanky.") == 2

    # Preview mode never inflates evidence_tier.
    preview = replay_rank_invariance_in_lean(ob, check_in_lean=False)
    assert preview.evidence_tier == EvidenceTier.NUMERICALLY_TESTED.value

    # Live Lean 4 kernel replay mints a valid LeanProofWitness and upgrades to lean-proved.
    replayed = replay_proof_ir(ob, check_in_lean=True, session=lean_session)  # type: ignore[arg-type]
    assert replayed.status == "proved", replayed.metadata
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.has_live_lean_witness is True
    witness = replayed.lean_witness
    assert isinstance(witness, LeanProofWitness)
    assert is_valid_lean_witness(witness) is True
    assert witness.exit_code == 0
    assert witness.has_sorry is False
    assert set(witness.axioms) <= TRUSTED_LEAN_AXIOMS


def test_stateful_buggy_lean_render_is_rejected_by_lean4(lean_session: object) -> None:
    """Even bypassing ``refute_two_rank``, Lean 4 refuses naive ``full_allreduce`` theorems."""
    i, x = Var("i"), Var("x")
    buggy = RankInvarianceObligation(
        id="mpi:buggy_full_allreduce_lean",
        expr=Subscript(x, i),
        write_kind="partial_reduce",
        initial_output=(7, 13, 19),
        untouched_elements=(0, 2),
        reduction_strategy="full_allreduce",
    )
    src = render_rank_invariance_lean(buggy)
    assert "(y0 + (n_other : Rat) * y0) = y0" in src
    witness, reason, answered = verify_lean_source_and_mint_witness(
        src,
        session=lean_session,  # type: ignore[arg-type]
    )
    assert witness is None
    assert answered is True
    assert reason


def test_stateful_rank_invariance_serde_digest_and_backwards_compat() -> None:
    """Backwards-compatible JSON/digest for v0.18.0 + round-trip & validation for stateful."""
    assert WRITE_KINDS == ("overwrite", "accumulate", "partial_reduce")
    assert REDUCTION_STRATEGIES == ("none", "full_allreduce", "rank0_init", "delta_reduce")

    i, x = Var("i"), Var("x")

    # 1. Stateless v0.18.0 obligation omits stateful keys in to_dict() and accepts legacy JSON.
    stateless = RankInvarianceObligation(id="mpi:v018_compat", expr=Subscript(x, i) + 1)
    assert stateless.is_stateful is False
    raw = stateless.to_dict()
    assert "write_kind" not in raw
    assert "initial_output" not in raw
    assert "untouched_elements" not in raw
    rt_stateless = RankInvarianceObligation.from_dict(json.loads(json.dumps(raw, sort_keys=True)))
    assert rt_stateless == stateless
    assert rt_stateless.digest() == stateless.digest()

    # 2. Stateful obligations (tuple init, scalar init, None init) round-trip cleanly.
    for init_val in ((7, Fraction(13, 2), 19), Fraction(7), None):
        ob = RankInvarianceObligation(
            id="mpi:stateful_rt",
            expr=Subscript(x, i),
            write_kind="partial_reduce",
            initial_output=init_val,
            untouched_elements=(0, 2) if init_val != Fraction(7) else (0,),
            reduction_strategy="delta_reduce",
            accumulate_initial=True,
            output_var="out",
        )
        assert ob.is_stateful is True
        d = ob.to_dict()
        rt = RankInvarianceObligation.from_dict(json.loads(json.dumps(d, sort_keys=True)))
        assert rt == ob
        assert rt.digest() == ob.digest()
        # Lowered Obligation carries stateful params and goals.
        lowered = ob.to_obligation()
        param_names = {name for name, _ in lowered.params}
        expected_params = {
            "s_r",
            "n_r",
            "n_total",
            "k",
            "y0",
            "n_other",
            "s0",
            "s1",
            "s_rest",
            "s_global",
        }
        assert expected_params <= param_names

    # 3. Input validation errors.
    with pytest.raises(ValueError, match="write_kind"):
        RankInvarianceObligation(id="bad:wk", expr=Subscript(x, i), write_kind="scatter")
    with pytest.raises(ValueError, match="reduction_strategy"):
        RankInvarianceObligation(id="bad:rs", expr=Subscript(x, i), reduction_strategy="magic")
    with pytest.raises(TypeError, match="bool"):
        RankInvarianceObligation(id="bad:bool_init", expr=Subscript(x, i), initial_output=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        RankInvarianceObligation(id="bad:empty_init", expr=Subscript(x, i), initial_output=())
    with pytest.raises(ValueError, match="out of range"):
        RankInvarianceObligation(
            id="bad:oob_untouched",
            expr=Subscript(x, i),
            initial_output=(7, 13),
            untouched_elements=(2,),
        )
    with pytest.raises(ValueError, match="nonnegative"):
        RankInvarianceObligation(
            id="bad:neg_untouched",
            expr=Subscript(x, i),
            untouched_elements=(-1,),
        )
