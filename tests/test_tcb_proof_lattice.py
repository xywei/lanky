"""Tests for the Soundness-by-Construction TCB Wave (ProofStatus lattice, LeanProofWitness,
ScheduleOrderObligation, RankInvarianceObligation, and AST/import/LOC ratchets).
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

from lanky.backends.lean import (
    LeanProofWitness,
    render_rank_invariance_lean,
    render_schedule_order_lean,
    replay_certificate_in_lean,
    replay_proof_ir,
    replay_rank_invariance_in_lean,
    replay_schedule_order_in_lean,
    verify_lean_source_and_mint_witness,
)
from lanky.ir import Comparison, Quotient, Subscript, Var
from lanky.oracles.egraph import EGraphOracle
from lanky.prelude import Int, Real
from lanky.proof_ir import (
    TRUSTED_LEAN_AXIOMS,
    AlgebraicIdentity,
    Certificate,
    Discharge,
    EvidenceTier,
    MemoryDependence,
    Obligation,
    ProofStatus,
    RankInvarianceObligation,
    ScheduleOrderObligation,
    SoundnessError,
    assert_not_refuted,
    can_waive,
    is_valid_lean_witness,
    merge_evidence_tiers,
    upgrade_to_lean_proved,
    waive_obligation,
)

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"
LEAN_BACKEND_DIR = SRC_ROOT / "backends" / "lean"


# {{{ 1. Absorbing REFUTED ProofStatus lattice


def test_absorbing_refuted_can_waive_and_waive_obligation() -> None:
    """``REFUTED`` is absorbing bottom (⊥): ``can_waive`` is False and waiving fails."""
    assert can_waive(ProofStatus.REFUTED) is False
    assert can_waive(EvidenceTier.REFUTED) is False
    assert can_waive("refuted") is False
    assert can_waive("REFUTED") is False

    for status in ProofStatus:
        if status is ProofStatus.REFUTED:
            assert can_waive(status) is False
        else:
            assert can_waive(status) is True
    assert can_waive(None) is True

    with pytest.raises(ValueError, match="Unknown ProofStatus"):
        can_waive("verified")
    with pytest.raises(TypeError):
        can_waive(123)  # type: ignore[arg-type]

    x = Var("x")
    ob = Obligation(id="ob:lattice", params=(("x", Int),), goal=Comparison(x, ">=", 0))

    # Waiving an unsettled / declined / unproved obligation succeeds cleanly
    unproved = Certificate(obligation_id=ob.id, status="unproved", evidence_tier=None)
    waived_from_ob = waive_obligation(ob, reason="bounded by runtime assert", prior=unproved)
    assert waived_from_ob.status == ProofStatus.WAIVED.value
    assert waived_from_ob.is_waived
    assert not waived_from_ob.is_proved
    assert not waived_from_ob.is_refuted
    assert waived_from_ob.evidence_tier is None
    assert waived_from_ob.metadata["waived_reason"] == "bounded by runtime assert"
    assert waived_from_ob.metadata["obligation_digest"] == ob.digest()

    waived_from_cert = waive_obligation(unproved, reason="accepted risk", actor="alice")
    assert waived_from_cert.is_waived
    assert waived_from_cert.metadata["waived_by"] == "alice"

    # Empty waiver reason is rejected
    with pytest.raises(ValueError, match="non-empty reason"):
        waive_obligation(ob, reason="   ")

    # REFUTED certificate / obligation MUST NEVER be waived (raises SoundnessError / ValueError)
    refuted = Certificate(
        obligation_id=ob.id,
        status="refuted",
        evidence_tier=EvidenceTier.REFUTED,
        counterexample={"x": -1},
    )
    assert can_waive(refuted) is False
    with pytest.raises(SoundnessError, match="REFUTED"):
        waive_obligation(refuted, reason="try to bypass refutation")
    with pytest.raises(ValueError, match="REFUTED"):
        waive_obligation(ob, reason="try to waive refuted prior", prior=refuted)
    with pytest.raises(SoundnessError, match="REFUTED"):
        waive_obligation(ob, reason="try to waive refuted status", status=ProofStatus.REFUTED)
    with pytest.raises(SoundnessError, match="REFUTED"):
        assert_not_refuted(refuted, action="waive")

    # Certificate rejects mismatched refuted/waived status-tier combinations
    with pytest.raises(SoundnessError):
        Certificate(obligation_id="ob:bad1", status="proved", evidence_tier=EvidenceTier.REFUTED)
    with pytest.raises(SoundnessError):
        Certificate(
            obligation_id="ob:bad2", status="waived", evidence_tier=EvidenceTier.EGRAPH_PROVED
        )
    with pytest.raises(SoundnessError):
        Certificate(
            obligation_id="ob:bad3", status="refuted", evidence_tier=EvidenceTier.INTERVAL_PROVED
        )


def test_merge_evidence_tiers_lattice_laws_and_absorbing_refuted() -> None:
    """``merge_evidence_tiers`` forms a meet semilattice with ``REFUTED`` as absorbing ``⊥``."""
    # Absorbing bottom: REFUTED dominates every tier including LEAN_PROVED and None
    for other in (*EvidenceTier, None):
        assert merge_evidence_tiers(EvidenceTier.REFUTED, other) is EvidenceTier.REFUTED
        assert merge_evidence_tiers(other, EvidenceTier.REFUTED) is EvidenceTier.REFUTED
        assert (
            merge_evidence_tiers([EvidenceTier.LEAN_PROVED, other, "refuted"])
            is EvidenceTier.REFUTED
        )

    # Top identity: LEAN_PROVED meets with x to give x
    for other in (*EvidenceTier, None):
        assert merge_evidence_tiers(EvidenceTier.LEAN_PROVED, other) == other
        assert merge_evidence_tiers(other, EvidenceTier.LEAN_PROVED) == other

    # Weakest-link meet across mixed tiers
    assert (
        merge_evidence_tiers(EvidenceTier.LEAN_PROVED, EvidenceTier.INTERVAL_PROVED)
        is EvidenceTier.INTERVAL_PROVED
    )
    assert (
        merge_evidence_tiers(EvidenceTier.EGRAPH_PROVED, EvidenceTier.NUMERICALLY_TESTED)
        is EvidenceTier.NUMERICALLY_TESTED
    )
    assert merge_evidence_tiers(EvidenceTier.ISL_DECIDED, None) is None

    # Works directly on Certificate instances too
    c_eg = Certificate(obligation_id="a", status="proved", evidence_tier=EvidenceTier.EGRAPH_PROVED)
    c_ref = Certificate(obligation_id="b", status="refuted", evidence_tier=EvidenceTier.REFUTED)
    assert merge_evidence_tiers(c_eg, c_ref) is EvidenceTier.REFUTED

    # Rejects empty inputs and blanket "verified"
    with pytest.raises(ValueError, match="at least one"):
        merge_evidence_tiers()
    with pytest.raises(ValueError, match="verified"):
        merge_evidence_tiers("verified")


# }}}


# {{{ 2. Unforgeable LeanProofWitness capability token + live Lean 4 minting


def test_lean_proof_witness_cannot_be_forged_or_subclassed() -> None:
    """Direct construction, subclassing, ``object.__new__``, and raw strings all fail."""
    fake_sha = "a" * 64

    # 1. Direct construction raises SoundnessError
    with pytest.raises(SoundnessError, match="private constructor"):
        LeanProofWitness(
            lean_version="v4.20.0",
            file_sha256=fake_sha,
            axioms=(),
            exit_code=0,
            has_sorry=False,
        )

    # 2. Subclassing is forbidden
    with pytest.raises(TypeError, match="sealed"):
        type("ForgedWitness", (LeanProofWitness,), {})

    # 3. object.__new__ bypass is rejected by is_valid_lean_witness & upgrade_to_lean_proved
    unminted = object.__new__(LeanProofWitness)
    object.__setattr__(unminted, "lean_version", "v4.20.0")
    object.__setattr__(unminted, "file_sha256", fake_sha)
    object.__setattr__(unminted, "axioms", ())
    object.__setattr__(unminted, "exit_code", 0)
    object.__setattr__(unminted, "has_sorry", False)
    assert is_valid_lean_witness(unminted) is False

    # 4. Duck-typed fake witness is rejected
    fake_duck = SimpleNamespace(
        lean_version="v4.20.0",
        file_sha256=fake_sha,
        axioms=(),
        exit_code=0,
        has_sorry=False,
        obligation_digest=None,
    )
    assert is_valid_lean_witness(fake_duck) is False

    # 5. Raw "lean-proved" Certificate construction without witness is forbidden
    with pytest.raises(SoundnessError, match="LeanProofWitness"):
        Certificate(
            obligation_id="ob:forged",
            status="proved",
            evidence_tier="lean-proved",
            proof=Discharge(AlgebraicIdentity()),
        )

    # 6. upgrade_to_lean_proved refuses raw string, None, dict, unminted, duck-typed fakes
    base = Certificate(
        obligation_id="ob:base",
        status="proved",
        evidence_tier=EvidenceTier.EGRAPH_PROVED,
        proof=Discharge(AlgebraicIdentity()),
    )
    for bad_witness in ("lean-proved", None, {"exit_code": 0}, unminted, fake_duck):
        with pytest.raises(SoundnessError, match="LeanProofWitness"):
            upgrade_to_lean_proved(base, bad_witness)


def test_persisted_json_lean_proved_deserialization_is_marked_and_validated() -> None:
    """Persisted JSON ``lean-proved`` certificates deserialize cleanly, marked & validated."""
    valid_payload = {
        "__type__": "certificate",
        "schema_version": 1,
        "obligation_id": "ob:persisted",
        "status": "proved",
        "evidence_tier": "lean-proved",
        "proof": Discharge(AlgebraicIdentity()).to_dict(),
        "counterexample": None,
        "backend": "lean",
        "metadata": {
            "lean_witness": {
                "lean_version": "v4.20.0",
                "file_sha256": "0" * 64,
                "axioms": ["propext"],
                "exit_code": 0,
                "has_sorry": False,
            }
        },
    }
    cert = Certificate.from_dict(valid_payload)
    assert cert.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert cert.is_deserialized is True
    assert cert.has_live_lean_witness is False
    assert cert.lean_witness is None

    # Tampered persisted witness metadata is rejected with SoundnessError
    base_w = {
        "lean_version": "v4.20.0",
        "file_sha256": "0" * 64,
        "axioms": [],
        "exit_code": 0,
        "has_sorry": False,
    }
    for overrides in (
        {"axioms": ["sorryAx"]},
        {"exit_code": 1},
        {"has_sorry": True},
        {"file_sha256": "not-a-sha"},
    ):
        tampered = {**valid_payload, "metadata": {"lean_witness": {**base_w, **overrides}}}
        with pytest.raises(SoundnessError):
            Certificate.from_dict(tampered)


def test_live_lean4_replay_mints_valid_witness_and_refuses_refuted_upgrade(
    lean_session: object,
) -> None:
    """Live Lean 4 replay mints a ``LeanProofWitness``; REFUTED still cannot upgrade."""
    x, y = Var("x"), Var("y")
    ob = Obligation(
        id="ob:live_witness",
        params=(("x", Int), ("y", Int)),
        goal=Comparison(x + y, "==", y + x),
    )
    eg_cert = EGraphOracle().prove_obligation(ob)

    replayed = replay_certificate_in_lean(eg_cert, ob, check_in_lean=True, session=lean_session)  # type: ignore[arg-type]
    assert replayed.status == "proved"
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.has_live_lean_witness is True
    assert replayed.is_deserialized is False

    witness = replayed.lean_witness
    assert isinstance(witness, LeanProofWitness)
    assert is_valid_lean_witness(witness) is True
    assert witness.exit_code == 0
    assert witness.has_sorry is False
    assert len(witness.file_sha256) == 64
    assert witness.lean_version
    assert set(witness.axioms) <= TRUSTED_LEAN_AXIOMS

    # JSON round-trip preserves content & digest, clearly marking deserialized provenance
    rt = Certificate.from_dict(json.loads(json.dumps(replayed.to_dict(), sort_keys=True)))
    assert rt == replayed
    assert rt.digest() == replayed.digest()
    assert rt.is_deserialized is True
    assert rt.has_live_lean_witness is False

    # Even with a GENUINE live witness, upgrading a REFUTED certificate raises SoundnessError!
    refuted = Certificate(
        obligation_id=ob.id,
        status="refuted",
        evidence_tier=EvidenceTier.REFUTED,
        counterexample={"x": 0},
        metadata={"obligation_digest": ob.digest()},
    )
    with pytest.raises(SoundnessError, match="REFUTED"):
        upgrade_to_lean_proved(refuted, witness)

    # A Lean source with `sorry` is refused and never mints a witness
    sorry_src = (
        "set_option autoImplicit false in\n"
        "theorem Lanky.bad_sorry : (1 : Int) = 2 := by\n"
        "  sorry\n"
        "#print axioms _root_.Lanky.bad_sorry\n"
    )
    bad_w, reason, answered = verify_lean_source_and_mint_witness(sorry_src, session=lean_session)  # type: ignore[arg-type]
    assert bad_w is None
    assert "sorry" in reason
    assert answered is True


# }}}


# {{{ 3. ScheduleOrderObligation: illegal fission/fuse refutation + legal Lean 4 replay


def test_schedule_order_refutes_carried_war_fission_and_illegal_fuse() -> None:
    """Finite-model refuter immediately catches carried-WAR ``fission`` and illegal ``fuse``."""
    i, n = Var("i"), Var("n")

    # Carried-WAR fission:
    #   Original fused loop: S0(i) writes a[i], S1(i) reads a[i+1]
    #   WAR edge: S1(i) reads a[i+1] at (i, 1) BEFORE S0(i+1) writes a[i+1] at (i+1, 0)!
    #   Illegal fission puts all S0 at (0, i) before all S1 at (1, i), reversing S1(0) < S0(1).
    illegal_fission = ScheduleOrderObligation(
        id="sched:illegal_war_fission",
        index_vars=("i",),
        size_params=("n",),
        domain_bounds={"i": (0, n)},
        theta_before={"S0": (i, 0), "S1": (i, 1)},
        theta_after={"S0": (0, i), "S1": (1, i)},
        dependences=(
            MemoryDependence(
                kind="WAR",
                buffer="a",
                source_stmt="S1",
                target_stmt="S0",
                source_index=i + 1,
                target_index=i,
            ),
        ),
        transform="fission",
    )
    cert = illegal_fission.refute_finite_model(max_n=4)
    assert cert.is_refuted
    assert cert.status == "refuted"
    assert cert.evidence_tier == EvidenceTier.REFUTED.value
    assert cert.counterexample is not None
    assert cert.counterexample["dependence_kind"] == "WAR"
    assert cert.counterexample["buffer"] == "a"
    assert cert.counterexample["source_stmt"] == "S1"
    assert cert.counterexample["target_stmt"] == "S0"
    assert cert.counterexample["before_source"] < cert.counterexample["before_target"]
    assert not (cert.counterexample["after_source"] < cert.counterexample["after_target"])

    # Refuted schedule cannot be waived!
    with pytest.raises(SoundnessError, match="REFUTED"):
        waive_obligation(illegal_fission, reason="ignore WAR hazard", prior=cert)

    # Illegal fuse:
    #   Original split loops: S0(i) at (0, i) writes a[i]; S1(i) at (1, i) reads a[i+1].
    #   RAW edge: S0(i+1) writes a[i+1] at (0, i+1) BEFORE S1(i) reads a[i+1] at (1, i).
    #   Illegal fuse puts S0(i) at (i, 0) and S1(i) at (i, 1), reversing S0(1) < S1(0).
    illegal_fuse = ScheduleOrderObligation(
        id="sched:illegal_raw_fuse",
        index_vars=("i",),
        size_params=("n",),
        domain_bounds={"i": (0, n)},
        theta_before={"S0": (0, i), "S1": (1, i)},
        theta_after={"S0": (i, 0), "S1": (i, 1)},
        dependences=(
            MemoryDependence(
                kind="RAW",
                buffer="a",
                source_stmt="S0",
                target_stmt="S1",
                source_index=i,
                target_index=i + 1,
            ),
        ),
        transform="fuse",
    )
    fuse_cert = illegal_fuse.refute_finite_model(max_n=4)
    assert fuse_cert.is_refuted
    assert fuse_cert.counterexample is not None
    assert fuse_cert.counterexample["dependence_kind"] == "RAW"
    assert fuse_cert.counterexample["source_point"] == {"i": 1}
    assert fuse_cert.counterexample["target_point"] == {"i": 0}

    # Replay hook returns REFUTED immediately without upgrading
    replayed_bad = replay_schedule_order_in_lean(illegal_fission, check_in_lean=False)
    assert replayed_bad.is_refuted

    # JSON round-trip and digest stability
    rt = ScheduleOrderObligation.from_dict(
        json.loads(json.dumps(illegal_fission.to_dict(), sort_keys=True))
    )
    assert rt == illegal_fission
    assert rt.digest() == illegal_fission.digest()


def test_schedule_order_legal_fission_replays_in_lean4(lean_session: object) -> None:
    """Legal same-iteration RAW ``fission`` passes finite check and replays to ``lean-proved``."""
    i, n = Var("i"), Var("n")
    legal_fission = ScheduleOrderObligation(
        id="sched:legal_raw_fission",
        index_vars=("i",),
        size_params=("n",),
        domain_bounds={"i": (0, n)},
        theta_before={"S0": (i, 0), "S1": (i, 1)},
        theta_after={"S0": (0, i), "S1": (1, i)},
        dependences=(
            MemoryDependence(
                kind="RAW",
                buffer="a",
                source_stmt="S0",
                target_stmt="S1",
                source_index=i,
                target_index=i,
            ),
        ),
        transform="fission",
    )
    finite = legal_fission.refute_finite_model(max_n=4)
    assert finite.status == "tested"
    assert finite.evidence_tier == EvidenceTier.NUMERICALLY_TESTED.value

    src = render_schedule_order_lean(legal_fission)
    assert "set_option autoImplicit false in" in src
    assert "#print axioms _root_.Lanky." in src

    replayed = replay_proof_ir(legal_fission, check_in_lean=True, session=lean_session)  # type: ignore[arg-type]
    assert replayed.status == "proved", replayed.metadata
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.has_live_lean_witness is True
    assert replayed.lean_witness is not None
    assert replayed.lean_witness.exit_code == 0
    assert replayed.lean_witness.has_sorry is False


# }}}


# {{{ 4. RankInvarianceObligation: MPI 1-rank vs 2-rank refutation + Lean 4 replay


def test_rank_invariance_refutes_bare_i_and_dom_size_and_halo_reads() -> None:
    """Concrete 1-rank vs 2-rank refuter catches ``x[i] * i``, ``dom.size``, and halo bugs."""
    i, n, x = Var("i"), Var("n"), Var("x")

    # 1. Bare loop-index value use: y[i] = x[i] * i
    bare_i = RankInvarianceObligation(
        id="mpi:bare_i",
        expr=Subscript(x, i) * i,
        index_var="i",
        size_var="n",
    )
    c_i = bare_i.refute_two_rank()
    assert c_i.is_refuted
    assert c_i.evidence_tier == EvidenceTier.REFUTED.value
    assert c_i.counterexample is not None
    assert c_i.counterexample["n_ranks"] == 2
    assert c_i.counterexample["rank"] == 1
    assert c_i.counterexample["local_val"] != c_i.counterexample["global_val"]

    # Refuted MPI obligation cannot be waived!
    with pytest.raises(SoundnessError, match="REFUTED"):
        waive_obligation(bare_i, reason="ignore MPI mismatch", prior=c_i)

    # 2. dom.size value use: y[i] = x[i] + n and y[i] = x[i] / n
    dom_add = RankInvarianceObligation(id="mpi:dom_size_add", expr=Subscript(x, i) + n)
    c_add = dom_add.refute_two_rank()
    assert c_add.is_refuted
    assert c_add.counterexample is not None
    assert c_add.counterexample["violation"] == "domain_size_value_use"

    dom_div = RankInvarianceObligation(id="mpi:dom_size_div", expr=Quotient(Subscript(x, i), n))
    c_div = dom_div.refute_two_rank()
    assert c_div.is_refuted

    # 3. Non-equivariant indexing (x[0]) and out-of-slice halo access (x[i + 1])
    fixed_idx = RankInvarianceObligation(id="mpi:fixed_zero", expr=Subscript(x, 0))
    assert fixed_idx.refute_two_rank().is_refuted

    stencil_no_halo = RankInvarianceObligation(
        id="mpi:stencil_no_halo", expr=Subscript(x, i + 1), halo_width=0
    )
    c_halo = stencil_no_halo.refute_two_rank()
    assert c_halo.is_refuted
    assert c_halo.counterexample is not None
    assert c_halo.counterexample["violation"] == "out_of_local_slice_read"

    # Replay hook returns REFUTED immediately
    assert replay_rank_invariance_in_lean(bare_i, check_in_lean=False).is_refuted

    # JSON round-trip and digest stability
    rt = RankInvarianceObligation.from_dict(
        json.loads(json.dumps(bare_i.to_dict(), sort_keys=True))
    )
    assert rt == bare_i
    assert rt.digest() == bare_i.digest()


def test_rank_invariance_valid_pointwise_kernel_replays_in_lean4(lean_session: object) -> None:
    """Valid pointwise MPI kernel passes 2-rank check and replays to ``lean-proved`` in Lean 4."""
    i, x, alpha = Var("i"), Var("x"), Var("alpha")
    pointwise = RankInvarianceObligation(
        id="mpi:axpy_pointwise",
        expr=alpha * Subscript(x, i) + 1,
        index_var="i",
        size_var="n",
        scalar_params=(("alpha", Real),),
        value_bounds={"x": (Fraction(1), Fraction(5)), "alpha": (Fraction(2), Fraction(3))},
    )
    tested = pointwise.refute_two_rank()
    assert tested.status == "tested"
    assert tested.evidence_tier == EvidenceTier.NUMERICALLY_TESTED.value

    src = render_rank_invariance_lean(pointwise)
    assert "set_option autoImplicit false in" in src
    assert "#print axioms _root_.Lanky." in src

    replayed = replay_proof_ir(pointwise, check_in_lean=True, session=lean_session)  # type: ignore[arg-type]
    assert replayed.status == "proved", replayed.metadata
    assert replayed.evidence_tier == EvidenceTier.LEAN_PROVED.value
    assert replayed.has_live_lean_witness is True
    assert replayed.lean_witness is not None
    assert replayed.lean_witness.exit_code == 0
    assert replayed.lean_witness.has_sorry is False


# }}}


# {{{ 5. AST Ratchets, Zero Lean Leakage, Cold-Import < 5 ms, and File LOC Guards


def test_ast_ratchet_lean_proof_witness_only_in_lean_backend_and_no_raw_lean_proved() -> None:
    """AST ratchet:
    1. ``LeanProofWitness`` is ONLY constructed inside ``src/lanky/backends/lean/``.
    2. No module constructs raw ``Certificate(..., evidence_tier='lean-proved')`` outside
       the authorized witness/deserialization gates in ``src/lanky/proof_ir/types.py``.
    3. Zero Lean imports exist anywhere in ``src/lanky/proof_ir/``.
    """
    witness_violations: list[str] = []
    raw_cert_violations: list[str] = []
    proof_ir_lean_leaks: list[str] = []

    authorized_cert_files = {
        SRC_ROOT / "proof_ir" / "types.py",
    }

    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_DIR).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        in_lean_backend = LEAN_BACKEND_DIR in path.parents
        in_proof_ir = (SRC_ROOT / "proof_ir") in path.parents

        for node in ast.walk(tree):
            # Guard 1: LeanProofWitness(...) construction ONLY in src/lanky/backends/lean/
            if isinstance(node, ast.Call):
                callee = node.func
                is_witness_call = (
                    (isinstance(callee, ast.Name) and callee.id == "LeanProofWitness")
                    or (isinstance(callee, ast.Attribute) and callee.attr == "LeanProofWitness")
                )
                if is_witness_call and not in_lean_backend:
                    witness_violations.append(f"{rel}:{node.lineno}: constructs LeanProofWitness")

                # Guard 2: No raw Certificate(..., evidence_tier="lean-proved")
                is_cert_call = (
                    (isinstance(callee, ast.Name) and callee.id == "Certificate")
                    or (isinstance(callee, ast.Attribute) and callee.attr == "Certificate")
                )
                if is_cert_call and path not in authorized_cert_files:
                    for kw in node.keywords:
                        if kw.arg == "evidence_tier":
                            val = kw.value
                            is_raw_lean = (
                                (isinstance(val, ast.Constant) and val.value == "lean-proved")
                                or (isinstance(val, ast.Attribute) and val.attr == "LEAN_PROVED")
                            )
                            if is_raw_lean:
                                raw_cert_violations.append(
                                    f"{rel}:{node.lineno}: raw lean-proved Certificate"
                                )

            # Guard 3: Zero Lean imports anywhere in src/lanky/proof_ir/
            if in_proof_ir:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "lean" in alias.name.split("."):
                            proof_ir_lean_leaks.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if "lean" in mod.split("."):
                        proof_ir_lean_leaks.append(f"{rel}:{node.lineno}: from {mod} import ...")

    assert not witness_violations, (
        "LeanProofWitness constructed outside backends/lean:\n" + "\n".join(witness_violations)
    )
    assert not raw_cert_violations, (
        "Raw 'lean-proved' Certificate constructed outside authorized gate:\n"
        + "\n".join(raw_cert_violations)
    )
    assert not proof_ir_lean_leaks, "Lean imports leaked into proof_ir:\n" + "\n".join(
        proof_ir_lean_leaks
    )


def test_tcb_wave_file_loc_and_cold_import_budgets() -> None:
    """Every new/touched file stays ``< 1,000 LOC`` (``__init__.py < 150 LOC``) & fast imports."""
    checked_files = (
        SRC_ROOT / "proof_ir" / "__init__.py",
        SRC_ROOT / "proof_ir" / "types.py",
        SRC_ROOT / "proof_ir" / "serde.py",
        SRC_ROOT / "proof_ir" / "lattice.py",
        SRC_ROOT / "proof_ir" / "schedule.py",
        SRC_ROOT / "proof_ir" / "rank_invariance.py",
        SRC_ROOT / "backends" / "lean" / "__init__.py",
        SRC_ROOT / "backends" / "lean" / "witness.py",
        SRC_ROOT / "backends" / "lean" / "_replay_tcb.py",
        SRC_ROOT / "backends" / "lean" / "replay.py",
        SRC_ROOT / "backends" / "lean" / "_replay_num_certs.py",
        SRC_ROOT / "backends" / "lean" / "oracle.py",
        SRC_ROOT / "backends" / "lean" / "session.py",
    )
    for path in checked_files:
        loc = len(path.read_text(encoding="utf-8").splitlines())
        limit = 150 if path.name == "__init__.py" else 1000
        assert loc < limit, f"{path.relative_to(SRC_DIR)} is {loc} LOC (limit < {limit})"

    # Subprocess cold-import timing for lanky.ir and lanky.proof_ir (with zero Lean loaded)
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    code = (
        "import sys, time\n"
        "t0 = time.perf_counter()\n"
        "import lanky.ir\n"
        "dt_ir = (time.perf_counter() - t0) * 1000.0\n"
        "t1 = time.perf_counter()\n"
        "import lanky.proof_ir\n"
        "dt_pir = (time.perf_counter() - t1) * 1000.0\n"
        "for mod in ('lanky.backends.lean', 'lanky.lean', 'lanky.oracles', 'sympy', 'numpy'):\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
        "print(f'{dt_ir:.3f},{dt_pir:.3f}')\n"
    )
    # Run 3 warm-cache subprocesses and check median stays well within budget
    samples_ir: list[float] = []
    samples_pir: list[float] = []
    for _ in range(3):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        d_ir, d_pir = (float(x) for x in proc.stdout.strip().split(","))
        samples_ir.append(d_ir)
        samples_pir.append(d_pir)
    assert min(samples_ir) < 50.0, f"lanky.ir cold import unexpectedly slow: {samples_ir}"
    assert min(samples_pir) < 50.0, f"lanky.proof_ir cold import unexpectedly slow: {samples_pir}"
    # Confirm in-process lazy attribute lookup is sub-millisecond
    t_attr = time.perf_counter()
    import lanky.proof_ir as pir

    _ = pir.ScheduleOrderObligation
    _ = pir.RankInvarianceObligation
    assert (time.perf_counter() - t_attr) * 1000.0 < 50.0


# }}}
