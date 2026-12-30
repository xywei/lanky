"""Tests for unified backend-agnostic ProofIR, lowering, peer oracles, and isolation ratchets.

PYTEST_DONT_REWRITE
"""

# ruff: noqa: F821

from __future__ import annotations

import ast
import dataclasses
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

import lanky
import lanky.proof_ir as proof_ir
from lanky.backends.lean.lower import lower_proof_node_to_lean
from lanky.backends.lean.oracle import LeanOracle
from lanky.egraph import DEFAULT_RULES, EGraph, replay_proof, var
from lanky.intervals import IEEE754_FP64_U, horner_rounding_bound
from lanky.ir import (
    Abs,
    Comparison,
    Elementary,
    Forall,
    LogicalAnd,
    Power,
    Sum,
    Var,
    structurally_equal,
)
from lanky.oracles.egraph import EGraphOracle
from lanky.oracles.intervals import IntervalOracle, certify_rounding_obligation
from lanky.oracles.known import KnownOracle
from lanky.prelude import Fin, Fn, Int, Nat, Real
from lanky.proof_ir import (
    EVIDENCE_TIERS,
    AlgebraicIdentity,
    AlgebraicRewrite,
    AssertStep,
    CaseSplit,
    Certificate,
    ChainLink,
    ChainStep,
    Discharge,
    EvidenceTier,
    ExternalOracle,
    Hole,
    Induction,
    IntervalCert,
    Justification,
    LemmaRef,
    Obligation,
    Origin,
    ProofNode,
    lower_proof_to_ir,
    obligation_from_claim,
    obligation_from_fact,
    obligation_from_proof,
)
from lanky.proofs import trace_proof
from lanky.surface import by
from lanky.theory import claim

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
SRC_ROOT = SRC_DIR / "lanky"


def _json_roundtrip(obj: Any) -> Any:
    raw = json.dumps(obj.to_dict(), sort_keys=True)
    return type(obj).from_dict(json.loads(raw))


# {{{ 1. Core ADT construction, immutability, digests, and JSON round-trips


def test_obligation_immutability_digest_and_json_roundtrip() -> None:
    """``Obligation`` is frozen, ``Term``-equality safe, content-addressed, and JSON lossless."""
    x, y, n, i = Var("x"), Var("y"), Var("n"), Var("i")
    hyp1 = x >= 0
    hyp2 = y > 0
    goal = Abs(x + y) <= Abs(x) + Abs(y)

    ob1 = Obligation(
        id="ob:triangle",
        params=(("x", Real), ("y", Real), ("n", Nat), ("i", Fin[n]), ("f", Fn[Nat, Real])),
        hypotheses=(hyp1, hyp2),
        goal=goal,
        origin=Origin("claim", line=12, file="demo.py", detail={"owner": "tri"}),
        tags=("algebra", "inequality"),
    )
    ob2 = Obligation(
        id="ob:triangle_other_id",
        params=(("x", Real), ("y", Real), ("n", Nat), ("i", Fin[n]), ("f", Fn[Nat, Real])),
        hypotheses=(hyp1, hyp2),
        goal=goal,
        origin=Origin("claim", line=99, file="other.py"),
        tags=("other",),
    )
    ob_diff = Obligation(
        id="ob:triangle",
        params=(("x", Real), ("y", Real)),
        hypotheses=(hyp1,),
        goal=x + y == y + x,
    )

    # Frozen immutability
    with pytest.raises(dataclasses.FrozenInstanceError):
        ob1.id = "mutated"  # type: ignore[misc]
    assert ob1.origin is not None
    with pytest.raises(TypeError):
        ob1.origin.detail["owner"] = "mutated"  # type: ignore[index]

    # Term-safe structural equality and hashing (never raises SymbolicBoolError)
    assert ob1 == ob1
    assert ob1 != ob2
    assert len({ob1, ob2, ob_diff}) == 3

    # Content-addressed digest depends only on mathematical content (params, hypotheses, goal)
    assert ob1.digest() == ob2.digest()
    assert len(ob1.digest()) == 64
    assert ob1.digest() != ob_diff.digest()

    # Full JSON round-trip preserves structure, Term ASTs, domains, origin, tags, and digest
    rt = _json_roundtrip(ob1)
    assert rt == ob1
    assert rt.digest() == ob1.digest()
    assert structurally_equal(rt.goal, ob1.goal)
    assert all(structurally_equal(a, b) for a, b in zip(rt.hypotheses, ob1.hypotheses, strict=True))
    assert rt.params == ob1.params
    assert rt.tags == ("algebra", "inequality")

    # Complex TermIR nodes (Sum, Forall, Elementary, Power, Fraction) round-trip losslessly
    k = Var("k")
    rich_goal = Forall(
        ((k, Fin[n]),),
        Elementary("exp", x) + Sum(((i, Fin[n]),), Power(x, i) * Fraction(1, 2), i >= 0) >= 0,
        None,
    )
    rich_ob = Obligation(id="ob:rich", params=(("x", Real), ("n", Nat)), goal=rich_goal)
    rich_rt = _json_roundtrip(rich_ob)
    assert rich_rt == rich_ob
    assert rich_rt.digest() == rich_ob.digest()


def test_justification_and_proof_node_adts_and_json_roundtrip() -> None:
    """Every ``Justification`` and ``ProofNode`` ADT variant round-trips cleanly through JSON."""
    # Build a real replayable E-graph EquivalenceProof
    eg = EGraph()
    a, b, x = var("a"), var("b"), var("x")
    lhs = a * x + b * x
    rhs = (a + b) * x
    id_l = eg.add_expr(lhs)
    id_r = eg.add_expr(rhs)
    eg.saturate(DEFAULT_RULES, max_iters=6, max_nodes=1000)
    eq_proof = eg.explain(id_l, id_r)
    assert replay_proof(eq_proof, DEFAULT_RULES)

    xv, yv = Var("x"), Var("y")
    justs: list[Justification] = [
        AlgebraicRewrite(proof=eq_proof, ruleset="default"),
        IntervalCert(
            bounds={"x": (Fraction(0), Fraction(1, 2))},
            scheme="horner",
            error_bound=Fraction(1, 1024),
            domain=(Fraction(0), Fraction(1)),
            subboxes=4,
            output_bounds=(Fraction(-1, 2), Fraction(1, 2)),
            subdivisions=(
                {"x": (Fraction(0), Fraction(1, 4))},
                {"x": (Fraction(1, 4), Fraction(1, 2))},
            ),
            detail="enclosure",
        ),
        LemmaRef(
            citation="log_of_a_product",
            bindings={"x": xv + 1, "y": Fraction(3, 2)},
            module="lanky.known",
            fact_id="claim:lanky.known.log_of_a_product@1",
        ),
        AlgebraicIdentity(
            method="combination",
            detail="linear combination",
            witnesses=(LemmaRef("h1"), LemmaRef("h2")),
        ),
        ExternalOracle(backend="lean", witness="theorem t : True := trivial", tactic="trivial"),
        Hole("by(...)"),
    ]
    for just in justs:
        raw = json.dumps(just.to_dict(), sort_keys=True)
        rt = Justification.from_dict(json.loads(raw))
        assert rt == just
        assert hash(rt) == hash(just)

    # Build a composite ProofNode tree exercising all 5 ProofNode constructors
    leaf_base = Discharge(justs[0], goal=xv == xv, origin=Origin("leaf", 10, "t.py"))
    leaf_hole = Discharge(Hole("by(...)"), goal=xv >= 0, origin=Origin("hole", 12, "t.py"))
    chain = ChainStep(
        links=(
            ChainLink(xv + yv, "==", yv + xv, justs[0], origin=Origin("link", 14)),
            ChainLink(yv + xv, "<=", yv + xv + 1, justs[3], origin=Origin("link", 15)),
        ),
        rest=leaf_base,
        label="step_chain",
        origin=Origin("chain", 14),
    )
    asserted = AssertStep(
        prop=xv >= 0,
        justification=justs[1],
        rest=chain,
        label="nonneg",
        origin=Origin("asserted", 13),
    )
    split = CaseSplit(
        condition=xv == 0,
        then_branch=asserted,
        else_branch=leaf_hole,
        origin=Origin("split", 11),
    )
    ind = Induction(
        var="n",
        measure=("n",),
        base=leaf_base,
        step=split,
        direction="down",
        origin=Origin("induction", 9),
    )

    raw_tree = json.dumps(ind.to_dict(), sort_keys=True)
    rt_tree = ProofNode.from_dict(json.loads(raw_tree))
    assert rt_tree == ind
    assert hash(rt_tree) == hash(ind)

    # Lower ProofNode to Lean 4 tactic sketch via backends.lean.lower
    lean_lines = lower_proof_node_to_lean(ind, {"x": Real, "y": Real, "n": Nat}, mathlib=True)
    text = "\n".join(lean_lines)
    assert "by_cases" in text
    assert "calc" in text
    assert "sorry" in text


def test_certificate_evidence_tiers_reject_blanket_verified_and_roundtrip() -> None:
    """``Certificate`` enforces exact evidence tiers and rejects blanket ``'verified'``."""
    expected_tiers = {
        "lean-proved",
        "egraph-proved",
        "interval-proved",
        "cas-checked",
        "isl-decided",
        "numerically-tested",
        "refuted",
    }
    assert EVIDENCE_TIERS == expected_tiers

    # Blanket "verified" and arbitrary strings are strictly rejected
    with pytest.raises(ValueError, match="evidence_tier"):
        Certificate(obligation_id="ob:1", status="proved", evidence_tier="verified")
    with pytest.raises(ValueError, match="evidence_tier"):
        Certificate(obligation_id="ob:1", status="proved", evidence_tier="maybe-true")
    with pytest.raises(ValueError, match="evidence_tier"):
        Certificate(obligation_id="ob:1", status="proved", evidence_tier=None)
    with pytest.raises(ValueError, match="refuted"):
        Certificate(obligation_id="ob:1", status="refuted", evidence_tier="lean-proved")

    # Direct raw 'lean-proved' construction without a LeanProofWitness is rejected
    with pytest.raises(ValueError, match="LeanProofWitness"):
        Certificate(
            obligation_id="ob:forged",
            status="proved",
            evidence_tier=EvidenceTier.LEAN_PROVED,
            proof=Discharge(AlgebraicIdentity()),
        )

    # Every non-lean-proved tier constructs cleanly and round-trips through JSON
    for tier in EvidenceTier:
        if tier is EvidenceTier.LEAN_PROVED:
            # Persisted JSON 'lean-proved' certificates deserialize cleanly (marked deserialized)
            persisted = Certificate.from_dict(
                {
                    "__type__": "certificate",
                    "schema_version": 1,
                    "obligation_id": f"ob:{tier.value}",
                    "status": "proved",
                    "evidence_tier": tier.value,
                    "proof": Discharge(AlgebraicIdentity()).to_dict(),
                    "counterexample": None,
                    "backend": "lean",
                    "metadata": {"tier_tag": tier.value, "steps": 2},
                }
            )
            assert persisted.is_deserialized
            assert not persisted.has_live_lean_witness
            rt = _json_roundtrip(persisted)
            assert rt == persisted
            assert rt.evidence_tier == tier.value
            assert rt.digest() == persisted.digest()
            continue
        status = "refuted" if tier is EvidenceTier.REFUTED else "proved"
        cert = Certificate(
            obligation_id=f"ob:{tier.value}",
            status=status,
            evidence_tier=tier,
            proof=None if status == "refuted" else Discharge(AlgebraicIdentity()),
            counterexample={"x": Fraction(-1, 2)} if status == "refuted" else None,
            backend="test",
            metadata={"tier_tag": tier.value, "steps": 2},
        )
        rt = _json_roundtrip(cert)
        assert rt == cert
        assert rt.evidence_tier == tier.value
        assert rt.digest() == cert.digest()
        if tier is EvidenceTier.REFUTED:
            assert cert.is_refuted and not cert.is_proved

    # Unsettled certificates may carry evidence_tier=None
    declined = Certificate(
        obligation_id="ob:declined",
        status="declined",
        evidence_tier=None,
        backend="lean",
        metadata={"reason": "outside fragment"},
    )
    assert not declined.is_proved
    assert not declined.is_refuted
    assert _json_roundtrip(declined) == declined


# }}}


# {{{ 2. Lowering written @claim proofs to ProofIR


def test_lower_proof_to_ir_case_split_assert_chain_and_induction() -> None:
    """``lower_proof_to_ir`` lowers case-split, assert, chain, hole, and inductive proofs."""

    @claim
    def case_and_assert(n: Nat) -> (n + 0 == n):
        if n == 0:
            assert n == 0
            return by()
        assert (n + 0 == n)
        return by()

    traced_split = trace_proof(case_and_assert)
    ir_split = lower_proof_to_ir(traced_split)
    assert isinstance(ir_split, CaseSplit)
    assert isinstance(ir_split.then_branch, AssertStep)
    assert isinstance(ir_split.else_branch, AssertStep)
    assert _json_roundtrip(ir_split) == ir_split

    ob_split = obligation_from_proof(traced_split)
    assert ob_split == obligation_from_claim(case_and_assert)
    assert _json_roundtrip(ob_split) == ob_split

    @claim
    def chain_proof(a: Int, b: Int) -> (a + b == b + a):
        assert (a + b == b + a == b + a)
        return by()

    traced_chain = trace_proof(chain_proof)
    ir_chain = lower_proof_to_ir(traced_chain)
    assert isinstance(ir_chain, ChainStep)
    assert len(ir_chain.links) == 2
    assert isinstance(ir_chain.rest, Discharge)
    assert _json_roundtrip(ir_chain) == ir_chain

    @claim
    def open_hole_proof(n: Nat) -> (n == n):
        return by(...)

    ir_hole = lower_proof_to_ir(trace_proof(open_hole_proof))
    assert isinstance(ir_hole, Discharge)
    assert isinstance(ir_hole.justification, Hole)
    assert _json_roundtrip(ir_hole) == ir_hole

    @claim
    def inductive_proof(
        f: Fn[Nat, Int],
        step: all(f[k + 1] == f[k] for k in Nat),
        base: f[0] == 0,
    ) -> all(f[n] == 0 for n in Nat):
        for n in inductive_proof.conclusion.domain:
            if n == 0:
                yield by(base)
            else:
                yield by(step[n - 1], inductive_proof.conclusion[n - 1])

    traced_ind = trace_proof(inductive_proof)
    ir_ind = lower_proof_to_ir(traced_ind)
    assert isinstance(ir_ind, Induction)
    assert ir_ind.var == "n"
    assert ir_ind.measure == ("n",)
    assert ir_ind.direction == "down"
    assert isinstance(ir_ind.base, Discharge)
    assert isinstance(ir_ind.base.justification, LemmaRef)
    assert ir_ind.base.justification.citation == "base"
    assert isinstance(ir_ind.step, Discharge)
    assert isinstance(ir_ind.step.justification, AlgebraicIdentity)
    assert len(ir_ind.step.justification.witnesses) == 2
    assert _json_roundtrip(ir_ind) == ir_ind


# }}}


# {{{ 3. Peer oracle Obligation -> Certificate flows


def test_egraph_oracle_prove_obligation_and_json_roundtrip() -> None:
    """``EGraphOracle.prove_obligation`` emits ``egraph-proved`` certificates with replay proofs."""
    a, b, c, x = map(Var, "abcx")
    oracle = EGraphOracle()

    # Single algebraic identity (Horner equivalence)
    ob = Obligation(
        id="ob:horner",
        params=(("a", Real), ("b", Real), ("c", Real), ("x", Real)),
        goal=Comparison(a * x * x + b * x + c, "==", (a * x + b) * x + c),
        tags=("algebra",),
    )
    cert = oracle.prove_obligation(ob)
    assert cert.status == "proved"
    assert cert.evidence_tier == "egraph-proved"
    assert cert.is_proved
    assert cert.backend == "egraph"
    assert isinstance(cert.proof, Discharge)
    assert isinstance(cert.proof.justification, AlgebraicRewrite)
    assert replay_proof(cert.proof.justification.proof, DEFAULT_RULES)
    assert cert.metadata["obligation_digest"] == ob.digest()

    rt = _json_roundtrip(cert)
    assert rt == cert
    assert isinstance(rt.proof, Discharge)
    assert isinstance(rt.proof.justification, AlgebraicRewrite)
    assert replay_proof(rt.proof.justification.proof, DEFAULT_RULES)

    # Conjunction of equalities + equational hypothesis
    ob_conj = Obligation(
        id="ob:conj_hyp",
        params=(("a", Real), ("b", Real), ("x", Real)),
        hypotheses=(Comparison(a, "==", b),),
        goal=LogicalAnd((Comparison(a + x, "==", b + x), Comparison(a * x, "==", b * x))),
    )
    cert_conj = oracle.prove_obligation(ob_conj)
    assert cert_conj.is_proved
    assert cert_conj.evidence_tier == "egraph-proved"
    assert isinstance(cert_conj.proof, AssertStep)
    assert _json_roundtrip(cert_conj) == cert_conj

    # Inequality is declined cleanly
    ob_ineq = Obligation(id="ob:ineq", params=(("x", Real),), goal=x + 1 > x)
    cert_decl = oracle.prove_obligation(ob_ineq)
    assert cert_decl.status == "declined"
    assert cert_decl.evidence_tier is None

    # False equality is unproved (not falsely proved)
    ob_false = Obligation(id="ob:false_eq", params=(("x", Real),), goal=Comparison(x + 1, "==", x))
    cert_unp = oracle.prove_obligation(ob_false)
    assert cert_unp.status == "unproved"
    assert cert_unp.evidence_tier is None


def test_interval_oracle_prove_refute_bisect_and_rounding_cert() -> None:
    """``IntervalOracle`` emits ``interval-proved`` (incl. bisection/rounding) and ``refuted``."""
    x = Var("x")
    oracle = IntervalOracle()

    # Direct single-box proof: 0 <= x <= 1 => x + 1 >= 1
    ob_direct = Obligation(
        id="ob:iv_direct",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=x + 1 >= 1,
    )
    cert_direct = oracle.prove_obligation(ob_direct)
    assert cert_direct.is_proved
    assert cert_direct.evidence_tier == "interval-proved"
    assert isinstance(cert_direct.proof, Discharge)
    assert isinstance(cert_direct.proof.justification, IntervalCert)
    assert cert_direct.proof.justification.subboxes == 1
    assert _json_roundtrip(cert_direct) == cert_direct

    # Adaptive bisection proof: 0 <= x <= 1 => x * (1 - x) <= 1/3
    # (Single box [0,1]*[0,1] = [0,1] is Undecided; bisection closes all sub-boxes!)
    ob_bisect = Obligation(
        id="ob:iv_bisect",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=x * (1 - x) <= Fraction(1, 3),
    )
    cert_bisect = oracle.prove_obligation(ob_bisect)
    assert cert_bisect.is_proved
    assert cert_bisect.evidence_tier == "interval-proved"
    assert isinstance(cert_bisect.proof, Discharge)
    assert isinstance(cert_bisect.proof.justification, IntervalCert)
    icert_bisect = cert_bisect.proof.justification
    assert icert_bisect.subboxes > 1
    assert len(icert_bisect.subdivisions) == icert_bisect.subboxes
    assert icert_bisect.output_bounds is not None
    assert icert_bisect.output_bounds[1] <= 0
    assert _json_roundtrip(cert_bisect) == cert_bisect

    # Refutation with concrete counterexample: 0 <= x <= 1 => x * (1 - x) <= 1/5
    ob_refute = Obligation(
        id="ob:iv_refute",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=x * (1 - x) <= Fraction(1, 5),
    )
    cert_ref = oracle.prove_obligation(ob_refute)
    assert cert_ref.is_refuted
    assert cert_ref.status == "refuted"
    assert cert_ref.evidence_tier == "refuted"
    assert cert_ref.counterexample is not None
    assert "x" in cert_ref.counterexample
    cx = cert_ref.counterexample["x"]
    assert Fraction(0) <= cx <= Fraction(1)
    assert cx * (1 - cx) > Fraction(1, 5)
    assert _json_roundtrip(cert_ref) == cert_ref

    # Unbounded variable is declined cleanly
    ob_unbounded = Obligation(id="ob:unbounded", params=(("x", Real),), goal=x >= 0)
    cert_unb = oracle.prove_obligation(ob_unbounded)
    assert cert_unb.status == "declined"
    assert cert_unb.evidence_tier is None

    # Lift a certified IEEE-754 RoundingCertificate into ProofIR Certificate
    rcert = horner_rounding_bound([1, Fraction(1, 2), Fraction(1, 6)], (0, 1), u=IEEE754_FP64_U)
    ob_round = Obligation(
        id="ob:horner_round",
        params=(("x", Real),),
        hypotheses=(x >= 0, x <= 1),
        goal=Abs(x) <= 1,
        tags=("rounding",),
    )
    cert_round = certify_rounding_obligation(ob_round, rcert)
    assert cert_round.is_proved
    assert cert_round.evidence_tier == "interval-proved"
    assert isinstance(cert_round.proof, Discharge)
    assert isinstance(cert_round.proof.justification, IntervalCert)
    assert cert_round.proof.justification.error_bound == rcert.bound
    assert _json_roundtrip(cert_round) == cert_round


def test_known_oracle_prove_obligation_with_shipped_receipt() -> None:
    """``KnownOracle`` resolves ``lanky.known`` claims via shipped receipts as ``lean-proved``."""
    from lanky import known
    from lanky.theory import ClaimTheory

    facts = ClaimTheory().facts(known.exp_of_a_sum)
    claim_fact = next(f for f in facts if f.kind == "claim")
    ob = obligation_from_fact(claim_fact)

    oracle = KnownOracle()
    cert = oracle.prove_obligation(ob, fact=claim_fact)
    assert cert.is_proved
    assert cert.status == "proved"
    assert cert.evidence_tier == "lean-proved"
    assert cert.backend == "known"
    assert isinstance(cert.proof, Discharge)
    assert isinstance(cert.proof.justification, LemmaRef)
    assert cert.proof.justification.citation == "exp_of_a_sum"
    assert _json_roundtrip(cert) == cert

    # Unknown obligation is declined cleanly
    n = Var("n")
    unknown_ob = Obligation(id="ob:unknown", params=(("n", Nat),), goal=n + 0 == n)
    declined = oracle.prove_obligation(unknown_ob)
    assert declined.status == "declined"
    assert declined.evidence_tier is None


def test_lean_oracle_prove_obligation_disabled_and_live(monkeypatch: pytest.MonkeyPatch) -> None:
    """``LeanOracle.prove_obligation`` declines when disabled and emits ``lean-proved`` live."""
    n = Var("n")
    ob = Obligation(id="ob:nat_add_zero", params=(("n", Nat),), goal=n + 0 == n)

    # Disabled Lean declines cleanly
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    disabled_oracle = LeanOracle()
    declined = disabled_oracle.prove_obligation(ob)
    assert declined.status == "declined"
    assert declined.evidence_tier is None
    assert declined.backend == "lean"
    monkeypatch.delenv("LANKY_LEAN_DISABLE")

    # Live core-Lean check when Lean & lean_interact are available
    live_oracle = LeanOracle()
    avail, _reason = live_oracle.availability()
    if not avail:
        pytest.skip("Lean not available in this environment")
    cert = live_oracle.prove_obligation(ob)
    assert cert.is_proved
    assert cert.status == "proved"
    assert cert.evidence_tier == "lean-proved"
    assert cert.backend == "lean"
    assert isinstance(cert.proof, Discharge)
    assert isinstance(cert.proof.justification, ExternalOracle)
    assert cert.proof.justification.backend == "lean"
    assert _json_roundtrip(cert) == cert


# }}}


# {{{ 4. Architecture ratchets & zero-pymbolic subprocess isolation


def test_proof_ir_package_has_zero_lean_sympy_numpy_or_pymbolic_imports() -> None:
    """AST ratchet: ``src/lanky/proof_ir/`` never imports Lean, SymPy, NumPy, or pymbolic."""
    forbidden = ("lanky.backends.lean", "lanky.lean", "lanky.oracles", "sympy", "numpy", "pymbolic")
    proof_ir_dir = SRC_ROOT / "proof_ir"
    files = sorted(proof_ir_dir.glob("*.py"))
    assert len(files) >= 4
    violations: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == f or alias.name.startswith(f"{f}.") for f in forbidden):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == f or mod.startswith(f"{f}.") for f in forbidden):
                    violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not violations, f"Forbidden imports in proof_ir: {violations}"


def test_proofs_ir_modules_have_zero_lean_constants_or_imports() -> None:
    """``proofs/_compile_ir.py`` and ``proofs/_compile_emit.py`` contain no Lean constants."""
    forbidden_tokens = (
        "_RINGS",
        "_LEAN_RELATION",
        "STEP_HEARTBEATS",
        "lanky.lean",
        "backends.lean",
    )
    for rel in ("proofs/_compile_ir.py", "proofs/_compile_emit.py"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in text, f"{rel} still contains Lean token {token!r}"


def test_proof_ir_works_without_pymbolic_sympy_or_lean_and_is_lazy_on_lanky() -> None:
    """Fresh subprocess confirms lazy top-level export and zero-pymbolic/sympy/lean execution."""
    code = """
import json, sys
sys.modules['pymbolic'] = None
sys.modules['sympy'] = None
sys.modules['lean_interact'] = None

import lanky
assert 'lanky.proof_ir' not in sys.modules, 'lanky.proof_ir eagerly imported on bare import lanky'

pir = lanky.proof_ir
assert 'lanky.proof_ir' in sys.modules
for forbidden in ('lanky.backends.lean', 'lanky.lean', 'lanky.oracles', 'numpy'):
    assert forbidden not in sys.modules, f'proof_ir pulled in {forbidden}'

from fractions import Fraction
from lanky.ir import Comparison, Var
from lanky.prelude import Real
from lanky.oracles.egraph import EGraphOracle
from lanky.oracles.intervals import IntervalOracle

x, y = Var('x'), Var('y')
ob_eq = pir.Obligation(
    id='sub:eq', params=(('x', Real), ('y', Real)), goal=Comparison(x + y, '==', y + x)
)
cert_eq = EGraphOracle().prove_obligation(ob_eq)
assert cert_eq.evidence_tier == 'egraph-proved'
assert pir.Certificate.from_dict(json.loads(json.dumps(cert_eq.to_dict()))) == cert_eq

ob_iv = pir.Obligation(
    id='sub:iv', params=(('x', Real),), hypotheses=(x >= 0, x <= 1), goal=x + 2 >= 2
)
cert_iv = IntervalOracle().prove_obligation(ob_iv)
assert cert_iv.evidence_tier == 'interval-proved'
assert pir.Certificate.from_dict(json.loads(json.dumps(cert_iv.to_dict()))) == cert_iv
"""
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_top_level_lanky_exports_proof_ir_lazily() -> None:
    """``lanky.proof_ir`` is exported lazily on top-level ``lanky``."""
    assert lanky.proof_ir is proof_ir
    assert "proof_ir" in dir(lanky)
    assert "Obligation" in proof_ir.__all__
    assert "ProofNode" in proof_ir.__all__
    assert "Justification" in proof_ir.__all__
    assert "Certificate" in proof_ir.__all__


# }}}
