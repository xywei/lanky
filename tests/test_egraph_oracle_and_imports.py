"""Tests for ergonomic ``simplify_with_proof``, ``EGraphOracle``, and cold-import hygiene."""

# ruff: noqa: F821

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import lanky
from lanky import Fin, Ledger, Nat, Real, SimplifyResult, Status, claim, simplify_with_proof
from lanky.egraph import (
    DEFAULT_RULES,
    FMA_RULES,
    HORNER_RULES,
    SEMIRING_RULES,
    AstSizeCost,
    EquivalenceProof,
    OpCostModel,
    PatVar,
    RewriteRule,
    expr_cost,
    from_term,
    replay_proof,
    var,
)
from lanky.ledger import Fact
from lanky.oracles.egraph import EGraphOracle
from lanky.plugins import Oracle, registry
from lanky.prelude import Bool, Fn, Int, Sort
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    Var,
    log,
    render,
    sqrt,
)

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


def _fact_of(term, owner: str = "claim") -> Fact:
    return Fact(
        id=f"claim:{owner}",
        kind="claim",
        statement=render(term),
        term=term,
        owner=owner,
    )


# {{{ 1. High-level simplify_with_proof() and SimplifyResult DevEx


def test_simplify_with_proof_on_lanky_terms_horner_and_unpacking() -> None:
    """One-line ``simplify_with_proof`` simplifies ``lanky.terms`` expressions with replay proof."""
    a, b, c, x = map(Var, "abcx")
    poly = a * x * x + b * x + c

    result = simplify_with_proof(poly)
    assert isinstance(result, SimplifyResult)
    simplified, original_cost, new_cost, proof = result

    assert len(result) == 4
    assert result[0] is simplified
    assert result.expr is simplified
    assert result.simplified_expr is simplified
    assert result.original_cost == original_cost
    assert result.new_cost == new_cost
    assert result.proof is proof
    assert result.improved
    assert result.cost_delta == pytest.approx(original_cost - new_cost)
    assert new_cost < original_cost
    assert original_cost == pytest.approx(expr_cost(poly))

    # Preserves lanky.terms representation and reduces multiplications from 3 -> 2.
    assert not isinstance(simplified, type(var("x")))
    assert from_term(simplified).op_counts().get("mul", 0) == 2
    assert isinstance(proof, EquivalenceProof)
    assert result.lemmas_used == proof.lemmas_used
    assert result.lemmas_used & {"poly.horner_step", "ring.mul_distrib_right"}
    assert replay_proof(proof, DEFAULT_RULES)
    assert result.verify(rules=DEFAULT_RULES)
    assert "SimplifyResult(" in str(result)


def test_simplify_with_proof_preserves_egraph_expr_and_supports_custom_rules() -> None:
    """``simplify_with_proof`` keeps pure ``Expr`` inputs and honors custom rules/cost models."""
    a, b, c, x, y = map(var, "abcxy")

    # Pure Expr input -> pure Expr output with FMA grouping
    poly = a * x * x + b * x + c
    rules = HORNER_RULES + FMA_RULES
    cost_model = OpCostModel(mul_cost=4.0, add_cost=1.0, fma_cost=4.0)
    simplified, orig_cost, new_cost, proof = simplify_with_proof(
        poly, rules=rules, cost_model=cost_model, max_iters=8, max_nodes=3000
    )
    assert isinstance(simplified, type(a))
    assert simplified.op_counts().get("fma", 0) == 2
    assert simplified.op_counts().get("mul", 0) == 0
    assert new_cost < orig_cost
    assert replay_proof(proof, rules)

    # Distributive cancellation -> 0 under AstSizeCost
    cancel = (a * x + a * y) - a * (x + y)
    res_cancel = simplify_with_proof(cancel, cost_model=AstSizeCost(), max_iters=5, max_nodes=1500)
    assert res_cancel.simplified_expr == var("x") * 0 or str(res_cancel.simplified_expr) == "0"
    assert res_cancel.new_cost == pytest.approx(1.0)
    assert replay_proof(res_cancel.proof, DEFAULT_RULES)

    # Already minimal expression -> zero steps, no cost increase
    minimal = x + y
    res_min = simplify_with_proof(minimal, cost_model=AstSizeCost(), max_iters=4)
    assert res_min.original_cost == pytest.approx(res_min.new_cost)
    assert not res_min.improved
    assert len(res_min.proof.steps) == 0
    assert replay_proof(res_min.proof, DEFAULT_RULES)


def test_top_level_lazy_export_for_simplify_with_proof() -> None:
    """``lanky.simplify_with_proof`` and ``lanky.SimplifyResult`` are lazily exported."""
    import lanky.egraph as egraph_mod

    assert "simplify_with_proof" in lanky.__all__
    assert "SimplifyResult" in lanky.__all__
    assert "simplify_with_proof" in dir(lanky)
    assert simplify_with_proof is egraph_mod.simplify_with_proof
    assert SimplifyResult is egraph_mod.SimplifyResult


# }}}


# {{{ 2. EGraphOracle protocol, proofs, soundness, and lanky.check integration


def test_egraph_oracle_protocol_registration_and_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``EGraphOracle`` satisfies ``Oracle``, sits with heuristics, and obeys env disable."""
    oracle = EGraphOracle()
    assert isinstance(oracle, Oracle)
    assert oracle.name == "egraph"
    assert oracle.trust_class() == "heuristic"
    assert oracle.availability() == (True, "proof-carrying e-graph")

    monkeypatch.setenv("LANKY_EGRAPH_DISABLE", "1")
    assert oracle.availability() == (False, "disabled by LANKY_EGRAPH_DISABLE")
    monkeypatch.delenv("LANKY_EGRAPH_DISABLE")

    names = [o.name for o in registry.sorted_oracles()]
    assert "egraph" in names
    assert names.index("lean") < names.index("polynomials") < names.index("egraph")
    assert names.index("egraph") < names.index("property-test")


def test_egraph_oracle_proves_foil_horner_diff_of_squares_and_attaches_proof() -> None:
    """``EGraphOracle`` proves algebraic identities and records replayable proof provenance."""
    a, b, c, d, x = map(Var, "abcdx")
    oracle = EGraphOracle()

    cases = [
        (
            "foil",
            Forall(
                ((a, Real), (b, Real), (c, Real), (d, Real)),
                (a + b) * (c + d) == a * c + a * d + b * c + b * d,
            ),
            {"ring.mul_distrib_left", "ring.mul_distrib_right"},
        ),
        (
            "horner",
            Forall(
                ((a, Real), (b, Real), (c, Real), (x, Real)),
                a * x * x + b * x + c == (a * x + b) * x + c,
            ),
            {"poly.horner_step", "ring.mul_distrib_right"},
        ),
        (
            "diff_of_squares",
            Forall(
                ((a, Real), (b, Real)),
                (a + b) * (a - b) == a**2 - b**2,
            ),
            {"poly.pow_two"},
        ),
        (
            "distrib_cancel",
            Forall(
                ((a, Int), (b, Int), (c, Int)),
                (a * b + a * c) - a * (b + c) == 0,
            ),
            {"ring.sub_self", "ring.add_neg_cancel"},
        ),
    ]

    for label, term, expected_lemmas in cases:
        fact = _fact_of(term, owner=label)
        assert oracle.can_establish(fact), label
        verdict = oracle.establish(fact)
        assert verdict is not None, label
        assert verdict.status is Status.DECIDED, label
        assert verdict.decided_by == "egraph"

        proof = verdict.provenance["egraph_proof"]
        assert isinstance(proof, EquivalenceProof)
        assert verdict.provenance["egraph_equations"] == 1
        assert verdict.provenance["egraph_steps"] == len(proof.steps)
        assert set(verdict.provenance["lemmas_used"]) & expected_lemmas, label
        assert set(verdict.provenance["lemmas_used"]) == set(proof.lemmas_used)
        assert replay_proof(proof, DEFAULT_RULES)

        # Ledger JSON serialization handles the attached proof cleanly.
        dumped = Ledger([verdict]).to_json()
        parsed = json.loads(dumped)
        assert parsed[0]["decided_by"] == "egraph"
        assert set(parsed[0]["provenance"]["lemmas_used"]) & expected_lemmas


def test_egraph_oracle_handles_conjunctions_hypotheses_and_nat_semiring() -> None:
    """``EGraphOracle`` supports multi-equation conjunctions, equational guards, and ``Nat``."""
    a, b, c, x = map(Var, "abcx")
    oracle = EGraphOracle()

    # Conjunction of two equations
    conj_term = Forall(
        ((a, Real), (b, Real), (c, Real)),
        LogicalAnd((a + b == b + a, a * (b + c) == a * b + a * c)),
    )
    conj_verdict = oracle.establish(_fact_of(conj_term, owner="conj"))
    assert conj_verdict is not None
    assert conj_verdict.status is Status.DECIDED
    assert conj_verdict.provenance["egraph_equations"] == 2
    assert len(conj_verdict.provenance["egraph_proofs"]) == 2
    for proof in conj_verdict.provenance["egraph_proofs"]:
        assert replay_proof(proof, DEFAULT_RULES)

    # Equational hypothesis in guard
    hyp_term = Forall(
        ((a, Real), (b, Real), (c, Real), (x, Real)),
        a * x + c == c + x * b,
        a == b,
    )
    hyp_verdict = oracle.establish(_fact_of(hyp_term, owner="guarded"))
    assert hyp_verdict is not None
    assert hyp_verdict.status is Status.DECIDED
    assert "hypothesis.eq_0" in hyp_verdict.provenance["lemmas_used"]
    assert replay_proof(hyp_verdict.provenance["egraph_proof"])

    # Nat semiring identity (no subtraction/negation)
    nat_term = Forall(((a, Nat), (b, Nat), (c, Nat)), a * (b + c) == a * b + a * c)
    nat_verdict = oracle.establish(_fact_of(nat_term, owner="nat_distrib"))
    assert nat_verdict is not None
    assert nat_verdict.status is Status.DECIDED
    assert replay_proof(nat_verdict.provenance["egraph_proof"], SEMIRING_RULES)


def test_egraph_oracle_soundness_guards_decline_unsafe_and_false_claims() -> None:
    """``EGraphOracle`` refuses non-numeric sorts, partial ops, Nat subtraction, and false eqs."""
    a, b, x, n, f = map(Var, "abxnf")
    oracle = EGraphOracle()

    # Outside fragment -> can_establish is False
    outside = [
        Forall(((x, Real),), x <= x + 1),
        Forall(((x, Real),), x != x + 1),
        Forall(((a, Bool), (b, Bool)), a == b),
        Forall(((a, Sort("Operator")), (b, Sort("Operator"))), a * b == b * a),
        Forall(((n, Nat), (f, Fn[Fin[n], Nat])), f(n) == f(n)),
        Forall(((a, Real), (b, Real)), (a / b) * 0 == 0),
        Forall(((a, Int), (b, Int)), (a // b) * 0 == 0),
        Forall(((a, Int), (b, Int)), (a % b) * 0 == 0),
        Forall(((x, Real),), log(x) == log(x)),
        Forall(((x, Real),), sqrt(x) == sqrt(x)),
        Forall(((x, Real),), x ** (-1) == x ** (-1)),
        # Nat subtraction is truncated: (a - b) + b == a is FALSE on Nat!
        Forall(((a, Nat), (b, Nat)), (a - b) + b == a),
        LogicalAnd(()),
    ]
    for term in outside:
        fact = _fact_of(term, owner="outside")
        assert not oracle.can_establish(fact), f"should reject {render(term)}"
        assert oracle.establish(fact) is None

    # Inside fragment but false -> establish cleanly returns None (never refutes, no declined noise)
    false_eq = _fact_of(Forall(((a, Real), (b, Real)), a + b == a * b), owner="false_eq")
    assert oracle.can_establish(false_eq)
    assert oracle.establish(false_eq) is None


def test_egraph_oracle_in_lanky_check_and_heuristic_overrule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``EGraphOracle`` settles high-degree identities in ``lanky.check`` and obeys overruling."""

    @claim
    def high_degree_comm(a: Real, b: Real, x: Real, y: Real) -> (
        (a + b + x + y + 1) ** 40 == (1 + y + x + b + a) ** 40
    ):
        pass

    ledger = lanky.check(high_degree_comm, no_lean=True, no_cas=True)
    fact = ledger[high_degree_comm.fact_id]
    assert fact.status is Status.DECIDED
    assert fact.decided_by == "egraph"
    assert fact.is_heuristic
    assert isinstance(fact.provenance["egraph_proof"], EquivalenceProof)
    assert replay_proof(fact.provenance["egraph_proof"], DEFAULT_RULES)

    # Disabling egraph via no_egraph=True falls back cleanly to property testing.
    ledger_off = lanky.check(high_degree_comm, no_lean=True, no_cas=True, no_egraph=True)
    fact_off = ledger_off[high_degree_comm.fact_id]
    assert fact_off.status is Status.TESTED
    assert fact_off.decided_by == "property-test"

    # Heuristic safety net: an unsound custom rule is overruled by property-test counterexample.
    pa, pb = PatVar("a"), PatVar("b")
    bogus_rule = RewriteRule("bogus_add_mul", pa + pb, pa * pb, lemma_ref="bogus.unsound")
    unsound_oracle = EGraphOracle(rules=[bogus_rule])
    from lanky.oracles.test import TestOracle

    monkeypatch.setattr(registry, "oracles", [unsound_oracle, TestOracle()])
    fact_false = _fact_of(
        Forall(
            ((Var("a"), Real), (Var("b"), Real)),
            Comparison(Var("a") + Var("b"), "==", Var("a") * Var("b")),
        ),
        owner="bogus_identity",
    )
    checked = lanky.check(fact_false)
    res = checked[fact_false.id]
    assert res.status is Status.REFUTED
    assert res.decided_by == "property-test"
    assert "egraph, a heuristic" in res.provenance["overruled"]


# }}}


# {{{ 3. Cold-import hygiene and latency regression tests


_ALWAYS_FORBIDDEN = (
    "pymbolic",
    "numpy",
    "sympy",
    "lean_interact",
    "lanky.backends.lean",
    "lanky.oracles",
    "lanky.terms",
)


@pytest.mark.parametrize(
    ("stmt", "extra_forbidden", "max_cpu_ms"),
    [
        ("import lanky", ("lanky.egraph", "lanky.traits", "lanky.visitor", "lanky.theory"), 50.0),
        (
            "from lanky import claim, Nat, Real, Fin",
            ("lanky.check", "importlib.metadata", "zipfile", "traceback", "json", "decimal"),
            200.0,
        ),
        (
            "import lanky.egraph",
            ("fractions", "numbers", "lanky.check", "lanky.theory"),
            200.0,
        ),
        ("import lanky.traits", ("dataclasses", "lanky.check", "lanky.theory"), 100.0),
        ("import lanky.visitor", ("dataclasses", "inspect", "lanky.check", "lanky.theory"), 100.0),
        (
            "import lanky.libraries",
            ("lanky.known", "lanky.hpc", "lanky.algebra", "lanky.series_bounds"),
            50.0,
        ),
        (
            "from lanky import simplify_with_proof, SimplifyResult",
            ("fractions", "numbers", "lanky.check", "lanky.theory"),
            200.0,
        ),
    ],
)
def test_core_entrypoints_have_clean_cold_imports_and_stay_fast(
    stmt: str,
    extra_forbidden: tuple[str, ...],
    max_cpu_ms: float,
) -> None:
    """Core entrypoints never eagerly load heavy deps and stay well within import budgets."""
    forbidden = _ALWAYS_FORBIDDEN + extra_forbidden
    env = {**os.environ, "PYTHONPATH": SRC_DIR}
    code = (
        "import sys, time\n"
        "c0 = time.process_time()\n"
        f"{stmt}\n"
        "cpu_ms = (time.process_time() - c0) * 1000.0\n"
        f"forbidden = {forbidden!r}\n"
        "leaked = [\n"
        "    m for m in sys.modules\n"
        "    if any(m == f or m.startswith(f + '.') for f in forbidden)\n"
        "]\n"
        "assert not leaked, f'eagerly imported forbidden modules: {leaked}'\n"
        f"assert cpu_ms < {max_cpu_ms!r}, "
        f"f'{stmt} took {{cpu_ms:.1f}} ms CPU (>= {max_cpu_ms} ms)'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_importing_egraph_oracle_defers_egraph_and_sympy() -> None:
    """Importing ``EGraphOracle`` keeps ``lanky.egraph`` and ``sympy`` unloaded."""
    env = {**os.environ, "PYTHONPATH": SRC_DIR}
    code = (
        "import sys\n"
        "from lanky.oracles.egraph import EGraphOracle\n"
        "oracle = EGraphOracle()\n"
        "assert oracle.availability() == (True, 'proof-carrying e-graph')\n"
        "for mod in ('lanky.egraph', 'sympy'):\n"
        "    assert mod not in sys.modules, f'eagerly imported {mod}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# }}}
