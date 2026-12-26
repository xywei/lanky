"""Tests for the hash-consed proof-carrying E-graph engine (:mod:`lanky.egraph`)."""

from __future__ import annotations

import ast
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

from lanky.egraph import (
    FMA_RULES,
    HORNER_RULES,
    RING_RULES,
    AstSizeCost,
    EGraph,
    ENode,
    EquivalenceProof,
    Expr,
    NotEquivalentError,
    OpCostModel,
    PatNode,
    PatVar,
    ProofStep,
    RewriteRule,
    const,
    fma,
    from_term,
    render_expr,
    replay_proof,
    to_term,
    var,
    verify_proof_with_lanky,
)

SRC_EGRAPH = Path(__file__).resolve().parents[1] / "src" / "lanky" / "egraph"


def _expr_depth(expr: Expr) -> int:
    if not expr.children:
        return 0
    return 1 + max(_expr_depth(c) for c in expr.children)


# {{{ 1. Congruence closure & union-find invariants


def test_hashcons_deduplicates_identical_nodes_and_separates_bool_from_int() -> None:
    eg = EGraph()
    c1 = eg.add(ENode("const", (), 1))
    c1_dup = eg.add(ENode("const", (), Fraction(1, 1)))
    b_true = eg.add(ENode("const", (), True))
    assert c1 == c1_dup
    assert eg.find(c1) != eg.find(b_true)

    x = eg.add(ENode("var", (), "x"))
    n1 = eg.add(ENode("add", (x, c1)))
    n2 = eg.add(ENode("add", (x, c1_dup)))
    assert n1 == n2
    assert eg.num_classes == 4
    assert eg.num_nodes == 4
    eg.check_invariants()


def test_multi_level_congruence_closure_and_proof_chain() -> None:
    eg = EGraph()
    a = eg.add_expr(var("a"))
    b = eg.add_expr(var("b"))
    c = eg.add_expr(var("c"))

    fa = eg.add(ENode("call", (a,), "f"))
    fb = eg.add(ENode("call", (b,), "f"))
    g1 = eg.add(ENode("call", (fa, c), "g"))
    g2 = eg.add(ENode("call", (fb, c), "g"))

    assert not eg.equivalent(g1, g2)
    eg.union(a, b, rule_name="hyp_ab", lemma_ref="hyp.a_eq_b")
    merges = eg.rebuild()
    assert merges >= 2
    assert eg.equivalent(fa, fb)
    assert eg.equivalent(g1, g2)
    eg.check_invariants()

    proof = eg.explain(g1, g2)
    assert proof.source == eg.expr_of(g1)
    assert proof.target == eg.expr_of(g2)
    assert len(proof.steps) == 1
    assert proof.steps[0].rule_name == "hyp_ab"
    assert proof.steps[0].lemma_ref == "hyp.a_eq_b"
    assert proof.steps[0].path == (0, 0)
    assert proof.steps[0].is_congruence
    assert proof.lemmas_used == frozenset({"hyp.a_eq_b"})
    assert replay_proof(proof)


def test_congruence_for_nodes_added_after_union() -> None:
    eg = EGraph()
    a = eg.add_expr(var("a"))
    b = eg.add_expr(var("b"))
    fa = eg.add(ENode("call", (a,), "f"))
    eg.union(a, b, rule_name="hyp_ab", lemma_ref="hyp.a_eq_b")
    eg.rebuild()

    # Add f(b) AFTER a == b is already known
    fb = eg.add(ENode("call", (b,), "f"))
    assert eg.equivalent(fa, fb)
    eg.check_invariants()

    proof = eg.explain(fa, fb)
    assert len(proof.steps) == 1
    assert proof.steps[0].path == (0,)
    assert proof.steps[0].lemma_ref == "hyp.a_eq_b"
    assert replay_proof(proof)


# }}}


# {{{ 2. Pattern validation & guarded rules


def test_rewrite_rule_validation_enforces_lemma_ref_and_bound_vars() -> None:
    pa, pb = PatVar("a"), PatVar("b")
    with pytest.raises(ValueError, match="lemma_ref"):
        RewriteRule("bad", pa + pb, pb + pa, lemma_ref="")
    with pytest.raises(ValueError, match="name"):
        RewriteRule("  ", pa + pb, pb + pa, lemma_ref="ring.add_comm")
    with pytest.raises(ValueError, match="unbound pattern vars"):
        RewriteRule("unbound", pa, pa + pb, lemma_ref="bad.rule")
    with pytest.raises(ValueError, match="absent from rhs"):
        RewriteRule("bidir_bad", pa + pb, pa, lemma_ref="bad.bidir", bidirectional=True)


def test_guarded_rewrite_rule_only_fires_when_guard_holds() -> None:
    pa = PatVar("a")
    div_self = RewriteRule(
        "div_self_nonzero",
        pa / pa,
        PatNode("const", (), 1),
        lemma_ref="field.div_self",
        guard=lambda g, subst: g.is_nonzero_const(subst["a"]),
    )

    eg = EGraph()
    five_div = eg.add_expr(const(5) / const(5))
    zero_div = eg.add_expr(const(0) / const(0))
    var_div = eg.add_expr(var("x") / var("x"))

    eg.saturate([div_self], max_iters=5, max_nodes=200, fold_constants=False)
    eg.check_invariants()

    best_five, _, proof_five = eg.extract(five_div, AstSizeCost())
    best_zero, _, _ = eg.extract(zero_div, AstSizeCost())
    best_var, _, _ = eg.extract(var_div, AstSizeCost())

    assert best_five == const(1)
    assert proof_five.lemmas_used == frozenset({"field.div_self"})
    assert replay_proof(proof_five, [div_self])
    assert best_zero == const(0) / const(0)
    assert best_var == var("x") / var("x")


# }}}


# {{{ 3. Equality saturation, Horner factoring, FMA, simplification & boundedness


def test_horner_quadratic_factoring_and_proof_verification() -> None:
    a, b, c, x = map(var, "abcx")
    orig = a * x * x + b * x + c
    cost_model = OpCostModel(mul_cost=4.0, add_cost=1.0)

    eg = EGraph()
    rid = eg.add_expr(orig)
    stats = eg.saturate(HORNER_RULES, max_iters=8, max_nodes=2000)
    eg.check_invariants()

    assert stats.saturated
    best, cost, proof = eg.extract(rid, cost_model)
    assert best.op_counts().get("mul", 0) == 2
    assert orig.op_counts().get("mul", 0) == 3
    assert cost < 16.0  # original has 3 muls + 2 adds + 5 vars = 16.5

    assert proof.source == orig
    assert proof.target == best
    assert "poly.horner_step" in proof.lemmas_used
    assert replay_proof(proof, HORNER_RULES)

    verdict = verify_proof_with_lanky(proof, rules=HORNER_RULES)
    assert verdict
    assert verdict.status == "decided"
    assert verdict.steps_checked == len(proof.steps)


def test_horner_cubic_power_lowering_and_proof_verification() -> None:
    a, b, c, d, x = map(var, "abcdx")
    orig = a * (x**3) + b * (x**2) + c * x + d
    cost_model = OpCostModel(mul_cost=4.0, add_cost=1.0, pow_cost=12.0)

    eg = EGraph()
    rid = eg.add_expr(orig)
    stats = eg.saturate(HORNER_RULES, max_iters=10, max_nodes=4000)
    eg.check_invariants()

    assert stats.saturated
    best, _, proof = eg.extract(rid, cost_model)
    assert best.op_counts().get("pow", 0) == 0
    assert best.op_counts().get("mul", 0) == 3
    assert replay_proof(proof, HORNER_RULES)
    assert verify_proof_with_lanky(proof, rules=HORNER_RULES)


def test_horner_plus_fma_grouping_and_lanky_verification() -> None:
    a, b, c, x = map(var, "abcx")
    orig = a * x * x + b * x + c
    rules = HORNER_RULES + FMA_RULES
    cost_model = OpCostModel(mul_cost=4.0, add_cost=1.0, fma_cost=4.0)

    eg = EGraph()
    rid = eg.add_expr(orig)
    stats = eg.saturate(rules, max_iters=8, max_nodes=3000)
    eg.check_invariants()

    assert stats.saturated
    best, cost, proof = eg.extract(rid, cost_model)
    assert best.op_counts().get("fma", 0) == 2
    assert best.op_counts().get("mul", 0) == 0
    assert best.op_counts().get("add", 0) == 0
    assert cost == pytest.approx(10.5)  # 2 fmas (8.0) + 5 var leaves a,x,b,x,c (2.5)

    assert "poly.horner_step" in proof.lemmas_used
    assert "ring.fma_group" in proof.lemmas_used
    assert replay_proof(proof, rules)
    assert verify_proof_with_lanky(proof, rules=rules)


def test_distributive_cancellation_and_constant_folding_with_proofs() -> None:
    a, x, y = map(var, "axy")

    # (a*x + a*y) - a*(x + y) -> 0
    eg = EGraph()
    expr = (a * x + a * y) - a * (x + y)
    rid = eg.add_expr(expr)
    eg.saturate(RING_RULES, max_iters=4, max_nodes=500)
    eg.check_invariants()

    best, _, proof = eg.extract(rid, AstSizeCost())
    assert best == const(0)
    assert replay_proof(proof, RING_RULES)
    assert verify_proof_with_lanky(proof, rules=RING_RULES)

    # Exact integer & rational constant folding: (1/2)*x + (1/2)*x -> x
    eg2 = EGraph()
    half = const(Fraction(1, 2))
    expr2 = half * x + half * x
    rid2 = eg2.add_expr(expr2)
    eg2.saturate(HORNER_RULES, max_iters=6, max_nodes=500)
    eg2.check_invariants()

    best2, _, proof2 = eg2.extract(rid2, AstSizeCost())
    assert best2 == x
    assert "arith.const_eval" in proof2.lemmas_used
    assert replay_proof(proof2, HORNER_RULES)
    assert verify_proof_with_lanky(proof2, rules=HORNER_RULES)


def test_depth_weight_prefers_balanced_expression_tree() -> None:
    a, b, c, d = map(var, "abcd")
    linear = ((a + b) + c) + d
    assert _expr_depth(linear) == 3

    eg = EGraph()
    rid = eg.add_expr(linear)
    eg.saturate(HORNER_RULES, max_iters=6, max_nodes=1000)
    eg.check_invariants()

    best, _, proof = eg.extract(rid, OpCostModel(add_cost=1.0, depth_weight=5.0))
    assert _expr_depth(best) == 2
    assert replay_proof(proof, HORNER_RULES)
    assert verify_proof_with_lanky(proof, rules=HORNER_RULES)


def test_cyclic_expansive_rules_terminate_cleanly_under_max_nodes_and_max_iters() -> None:
    pa = PatVar("a")

    # 1. Self-looping rule a -> a + 0 saturates finitely in an E-graph!
    add_zero_intro = RewriteRule(
        "add_zero_expand",
        pa,
        pa + 0,
        lemma_ref="ring.add_zero_intro",
    )
    eg_cycle = EGraph()
    rid_cycle = eg_cycle.add_expr(var("x"))
    stats_cycle = eg_cycle.saturate(
        [add_zero_intro], max_iters=20, max_nodes=100, fold_constants=False
    )
    eg_cycle.check_invariants()
    assert stats_cycle.saturated
    best_cycle, _, proof_cycle = eg_cycle.extract(rid_cycle, AstSizeCost())
    assert best_cycle == var("x")
    assert len(proof_cycle) == 0

    # 2. Unboundedly growing rule f(a) -> f(g(a)) must stop cleanly on max_nodes / max_iters
    unbounded = RewriteRule(
        "expand_fg",
        PatNode("call", (pa,), "f"),
        PatNode("call", (PatNode("call", (pa,), "g"),), "f"),
        lemma_ref="test.expand_fg",
    )
    seed = Expr("call", (var("x"),), "f")

    eg = EGraph()
    rid = eg.add_expr(seed)
    stats = eg.saturate([unbounded], max_iters=100, max_nodes=30, fold_constants=False)
    eg.check_invariants()
    assert not stats.saturated
    assert stats.stop_reason == "node_limit"
    assert stats.num_nodes <= 35
    best, _, proof = eg.extract(rid, AstSizeCost())
    assert best == seed
    assert len(proof) == 0

    eg2 = EGraph()
    eg2.add_expr(seed)
    stats2 = eg2.saturate([unbounded], max_iters=3, max_nodes=10_000, fold_constants=False)
    eg2.check_invariants()
    assert not stats2.saturated
    assert stats2.stop_reason == "iter_limit"
    assert stats2.iterations == 3


# }}}


# {{{ 4. Proof extraction API, read-only guarantee, and tamper detection


def test_explain_is_readonly_and_handles_reflexive_and_non_equivalent() -> None:
    a, b, c, x = map(var, "abcx")
    orig = a * x * x + b * x + c
    factored = (a * x + b) * x + c

    eg = EGraph()
    eg.add_expr(orig)
    eg.saturate(HORNER_RULES, max_iters=6, max_nodes=1000)

    nodes_before = eg.num_nodes
    classes_before = eg.num_classes

    # Read-only explain between two concrete Exprs
    proof = eg.explain(orig, factored)
    assert eg.num_nodes == nodes_before
    assert eg.num_classes == classes_before
    assert proof.source == orig
    assert proof.target == factored
    assert replay_proof(proof, HORNER_RULES)
    assert verify_proof_with_lanky(proof, rules=HORNER_RULES)
    text = str(proof)
    assert "poly.horner_step" in text
    assert render_expr(orig) in text

    # Reflexive explain
    refl = eg.explain(orig, orig)
    assert refl.steps == ()
    assert refl.lemmas_used == frozenset()
    assert "reflexivity" in str(refl)
    assert replay_proof(refl)

    # Non-equivalent terms raise NotEquivalentError
    with pytest.raises(NotEquivalentError):
        eg.explain(orig, a * x + c)


def test_tampered_proof_fails_replay_and_lanky_verification() -> None:
    a, x = var("a"), var("x")
    bogus = EquivalenceProof(
        source=a * x,
        target=a + x,
        steps=(
            ProofStep(
                before=a * x,
                after=a + x,
                rule_name="mul_comm",
                lemma_ref="ring.mul_comm",
                direction="forward",
            ),
        ),
        lemmas_used=frozenset({"ring.mul_comm"}),
    )
    assert not replay_proof(bogus, RING_RULES)
    res_with_rules = verify_proof_with_lanky(bogus, rules=RING_RULES)
    assert not res_with_rules
    assert res_with_rules.status == "replay_failed"

    # Even without rule_map replay check, PolynomialOracle refutes a*x == a + x
    res_poly = verify_proof_with_lanky(bogus)
    assert not res_poly
    assert res_poly.status == "refuted"


# }}}


# {{{ 5. lanky.terms round-trip interop


def test_lanky_terms_roundtrip_and_end_to_end_horner_optimization() -> None:
    from lanky.terms import (
        Abs,
        BitwiseXor,
        Call,
        Elementary,
        Extremum,
        LeftShift,
        RightShift,
        Subscript,
        Var,
        structurally_equal,
    )

    a, b, c, x, f, arr, i = map(Var, ("a", "b", "c", "x", "f", "arr", "i"))

    samples = [
        a + b,
        a - b,
        a * b,
        a / b,
        a // b,
        a % b,
        x**2,
        Call(f, (x, a)),
        Subscript(arr, i),
        Abs(x),
        BitwiseXor((a, b)),
        LeftShift(a, 2),
        RightShift(a, 1),
        Elementary("exp", x),
        Extremum("max", (a, b)),
    ]
    for term in samples:
        eg = EGraph()
        cid = eg.add_term(term)
        back = eg.extract_term(cid)
        assert structurally_equal(back, term), f"roundtrip mismatch for {term!r} -> {back!r}"

    # End-to-end Horner optimization starting & ending with lanky.terms
    poly_term = a * x * x + b * x + c
    eg = EGraph()
    rid = eg.add_term(poly_term)
    eg.saturate(HORNER_RULES, max_iters=8, max_nodes=2000)
    opt_term, _, proof = eg.extract_term_with_proof(rid, OpCostModel(mul_cost=4.0, add_cost=1.0))
    assert from_term(opt_term).op_counts().get("mul", 0) == 2
    assert structurally_equal(to_term(proof.target), opt_term)
    # explain() accepts lanky.terms objects directly
    direct_proof = eg.explain(poly_term, opt_term)
    assert replay_proof(direct_proof, HORNER_RULES)
    assert verify_proof_with_lanky(direct_proof, rules=HORNER_RULES)

    # FMA round-trip via Call(Var("fma"), ...)
    fma_expr = fma(a, x, b)
    fma_term = to_term(fma_expr)
    assert from_term(fma_term) == fma_expr


# }}}


# {{{ 6. RSI throughput sanity test


def test_rsi_throughput_saturate_and_extract_under_100ms() -> None:
    a, b, c, d, x = map(var, "abcdx")
    expr = a * (x**3) + b * (x**2) + c * x + d
    cost_model = OpCostModel(mul_cost=4.0, add_cost=1.0, pow_cost=12.0, fma_cost=4.0)

    t0 = time.perf_counter()
    eg = EGraph()
    rid = eg.add_expr(expr)
    stats = eg.saturate(HORNER_RULES, max_iters=10, max_nodes=4000)
    best, _, proof = eg.extract(rid, cost_model)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert stats.saturated
    assert best.op_counts().get("mul", 0) == 3
    assert replay_proof(proof, HORNER_RULES)
    assert elapsed_ms < 100.0, f"RSI saturate+extract took {elapsed_ms:.1f} ms (>= 100 ms)"


# }}}


# {{{ 7. Layering check (zero sympy / lean / numpy eager imports)


def test_egraph_module_imports_zero_lean_sympy_numpy() -> None:
    # 1. Runtime check in a clean subprocess
    code = (
        "import sys, lanky.egraph\n"
        "forbidden = ('numpy', 'sympy', 'lean_interact', 'pymbolic', "
        "'lanky.lean', 'lanky.oracles', 'lanky.cas')\n"
        "leaked = [\n"
        "    m for m in sys.modules\n"
        "    if any(m == f or m.startswith(f + '.') for f in forbidden)\n"
        "]\n"
        "assert not leaked, f'eagerly imported forbidden modules: {leaked}'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

    # 2. Static AST check across the entire package (no lean, sympy, or numpy imports anywhere)
    banned = ("sympy", "numpy", "lean_interact", "lanky.lean", "lanky.oracles.lean")
    violations: list[str] = []
    for path in sorted(SRC_EGRAPH.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == b or alias.name.startswith(f"{b}.") for b in banned):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == b or mod.startswith(f"{b}.") for b in banned):
                    violations.append(f"{path.name}:{node.lineno}: from {mod} import ...")
    assert not violations, f"forbidden imports in lanky.egraph: {violations}"


# }}}
