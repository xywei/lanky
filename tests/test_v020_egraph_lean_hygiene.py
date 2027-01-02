"""Unit tests for v0.20 E-graph performance/CSE/cancellation, Lean batch/caching, and hygiene."""

from __future__ import annotations

import time
from fractions import Fraction
from unittest.mock import patch

import pytest

from lanky.backends.lean import replay as lean_replay
from lanky.backends.lean import session as lean_session
from lanky.backends.lean.oracle import LeanOracle
from lanky.egraph import (
    CANCELLATION_RULES,
    HORNER_RULES,
    RING_RULES,
    CseCostModel,
    EGraph,
    Expr,
    OpCostModel,
    const,
    replay_proof,
    var,
)
from lanky.egraph.cancellation import CancellationCostModel, rewrite_cancellation_free
from lanky.egraph.types import EquivalenceProof, ProofStep
from lanky.intervals import Interval
from lanky.ir import Comparison
from lanky.ir import Var as IrVar
from lanky.prelude import Int
from lanky.proof_ir import (
    Certificate,
    EvidenceTier,
    Obligation,
)

# {{{ 1. E-graph DAG memoization, CseCostModel, cancellation rules & const_fold replay


def _call(name: str, *args: Expr) -> Expr:
    return Expr("call", args, name)


def _elem(name: str, *args: Expr) -> Expr:
    return Expr("elementary", args, name)


def test_egraph_expr_of_shared_dag_is_linear() -> None:
    """``expr_of`` memoizes shared term-IDs so deep DAGs avoid exponential blowup."""
    eg = EGraph()
    cur = eg.add_expr(var("x"))
    for _ in range(18):
        cur = eg._add_raw("add", (cur, cur), None)

    t0 = time.perf_counter()
    expr = eg.expr_of(cur)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.25, f"expr_of took {elapsed:.3f}s on depth-18 shared DAG"
    assert expr.op == "add"
    # Structural sharing is preserved in the resulting Expr DAG.
    assert expr.children[0] is expr.children[1]


def test_cse_cost_model_prefers_shared_subexpressions() -> None:
    """``CseCostModel`` bills each unique e-class once so ``x**4`` extracts ``(x*x)*(x*x)``."""
    x = var("x")
    eg = EGraph()
    root = eg.add_expr(x * x * x * x)
    eg.saturate(RING_RULES, max_iters=6, max_nodes=800)

    best, cost, proof = eg.extract(root, CseCostModel(mul_cost=4.0, var_cost=0.5))
    assert best.op == "mul"
    assert best.children[0] == best.children[1] == (x * x)
    # 1 var (0.5) + 2 unique muls (8.0) = 8.5 vs tree cost 13.5+
    assert cost == pytest.approx(8.5)
    assert replay_proof(proof, RING_RULES)


def test_cancellation_rules_cover_all_core_identities() -> None:
    """All core cancellation-avoiding identities rewrite and produce replayable proofs."""
    x, a, b = var("x"), var("a"), var("b")
    cases = [
        (_elem("exp", x) - const(1), "expm1(x)"),
        (_elem("log", const(1) + x), "log1p(x)"),
        (a * a - b * b, "(a - b)*(a + b)"),
        (const(1) - _call("cos", x), "2*sin(x / 2)**2"),
        (
            _elem("sqrt", a + b) - _elem("sqrt", a),
            "b / (elementary[sqrt](a + b) + elementary[sqrt](a))",
        ),
        (a * a + b * b - const(2) * a * b, "(a - b)**2"),
    ]
    rules = RING_RULES + CANCELLATION_RULES
    for src, expected in cases:
        res = rewrite_cancellation_free(src, max_iters=6, max_nodes=3000)
        assert res.changed, f"expected cancellation rewrite for {src}, got {res.rewritten_term}"
        assert str(res.rewritten_term) == expected, f"{src} -> {res.rewritten_term}"
        assert replay_proof(res.proof, rules), f"proof replay failed for {src}"


def test_cancellation_rules_norm_sq_sub() -> None:
    """Squared-norm expansion ``|a|^2 + |b|^2 - 2*a*b`` rewrites to ``|a - b|^2``."""
    a, b = var("a"), var("b")
    src = (Expr("abs", (a,)) ** const(2)) + (Expr("abs", (b,)) ** const(2)) - const(2) * a * b
    res = rewrite_cancellation_free(src, max_iters=6, max_nodes=3000)
    assert res.changed
    assert str(res.rewritten_term) == "abs(a - b)**2"
    assert "real.norm_sq_sub" in res.proof.lemmas_used
    assert replay_proof(res.proof, RING_RULES + CANCELLATION_RULES)


def test_cancellation_cost_model_penalizes_negative_const_bypass() -> None:
    """Negative numeric constants cannot cheat ``sub_cost`` via ``1 + (-1)*cos(x)``."""
    model = CancellationCostModel()
    x = var("x")
    eg = EGraph()
    root = eg.add_expr(const(1) - _call("cos", x))
    eg.saturate(RING_RULES + CANCELLATION_RULES, max_iters=6, max_nodes=3000)
    best, _cost, proof = eg.extract(root, model)
    assert str(best) == "2*sin(x / 2)**2"
    assert replay_proof(proof, RING_RULES + CANCELLATION_RULES)


def test_replay_proof_handles_backward_const_fold_edge() -> None:
    """``replay_proof`` accepts both forward and backward ``const_fold`` steps."""
    src = const(-1)
    tgt = Expr("neg", (const(1),))
    proof = EquivalenceProof(
        source=src,
        target=tgt,
        steps=(
            ProofStep(
                before=src,
                after=tgt,
                rule_name="const_fold",
                lemma_ref="arith.const_fold",
                direction="backward",
                path=(),
            ),
        ),
        lemmas_used=frozenset({"arith.const_fold"}),
    )
    assert replay_proof(proof, ())


def test_op_cost_model_uses_precomputed_table() -> None:
    """``OpCostModel`` precomputes its op table and extracts Horner form cleanly."""
    model = OpCostModel(mul_cost=4.0, add_cost=1.0)
    assert model._op_table["mul"] == 4.0
    assert model._op_table["add"] == 1.0
    a, b, c, x = map(var, "abcx")
    eg = EGraph()
    root = eg.add_expr(a * x * x + b * x + c)
    eg.saturate(HORNER_RULES, max_iters=6, max_nodes=2000)
    best, _cost, proof = eg.extract(root, model)
    assert "x" in str(best)
    assert replay_proof(proof, HORNER_RULES)


# }}}


# {{{ 2. Lean session version caching, diagnostics & batch replay/obligations


def test_lean_version_and_elan_caches_avoid_repeat_subprocesses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_lean_on_path_version`` and ``_elan_versions`` cache subprocess probes."""
    monkeypatch.setattr(lean_session, "_LEAN_VERSION_CACHE", {})
    monkeypatch.setattr(lean_session, "_ELAN_VERSIONS_CACHE", {})

    calls: list[list[str]] = []

    class _FakeCompleted:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    def _fake_run(cmd: list[str], **_kwargs: object) -> _FakeCompleted:
        calls.append(cmd)
        if cmd[0] == "lean":
            return _FakeCompleted("Lean (version 4.29.1, commit abc)\n")
        return _FakeCompleted("leanprover/lean4:v4.29.1 (default)\n")

    monkeypatch.setattr(lean_session.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(lean_session.subprocess, "run", _fake_run)

    assert lean_session._lean_on_path_version() == "v4.29.1"
    assert lean_session._lean_on_path_version() == "v4.29.1"
    assert lean_session._elan_versions() == ["v4.29.1"]
    assert lean_session._elan_versions() == ["v4.29.1"]
    assert len(calls) == 2


def test_answer_with_audit_enriches_unsolved_goals_diagnostic() -> None:
    """Single-line ``unsolved goals`` error includes the goal line ``(⊢ ...)``."""

    class _FakeMessage:
        severity = "error"
        data = "unsolved goals\nx : Int\n⊢ x + 1 = x + 2"

    class _FakeResponse:
        messages = (_FakeMessage(),)
        sorries = ()

    sess = lean_session.LeanSession()
    src = "theorem t : True := by trivial\n#print axioms t\n"
    with patch.object(sess, "_send", return_value=(_FakeResponse(), "")):
        ok, detail, answered, _axioms = sess.answer_with_audit(src)
    assert answered and not ok
    assert "unsolved goals" in detail
    assert "⊢ x + 1 = x + 2" in detail


def test_replay_certificates_in_lean_batch_reuses_session_per_dialect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``replay_certificates_in_lean`` resolves one session per dialect across a batch."""
    x = IrVar("x")
    ob1 = Obligation(id="b1", params=(("x", Int),), goal=Comparison(x, "==", x))
    ob2 = Obligation(id="b2", params=(("x", Int),), goal=Comparison(x + 0, "==", x))
    c1 = Certificate(
        obligation_id="b1",
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        backend="intervals",
    )
    c2 = Certificate(
        obligation_id="b2",
        status="proved",
        evidence_tier=EvidenceTier.INTERVAL_PROVED,
        backend="intervals",
    )

    resolve_calls: list[str] = []
    seen_sessions: list[object] = []
    sentinel = object()

    def _fake_resolve(dialect_kind: str, session: object, timeout: float):
        resolve_calls.append(dialect_kind)
        return sentinel, None

    def _fake_single(cert: Certificate, obligation: Obligation, **kwargs: object) -> Certificate:
        seen_sessions.append(kwargs.get("session"))
        return cert

    monkeypatch.setattr(lean_replay, "_resolve_replay_session", _fake_resolve)
    monkeypatch.setattr(lean_replay, "replay_certificate_in_lean", _fake_single)

    out = lean_replay.replay_certificates_in_lean([(c1, ob1), (c2, ob2)], check_in_lean=True)
    assert len(out) == 2
    assert len(resolve_calls) == 1
    assert seen_sessions == [sentinel, sentinel]
    assert lean_replay.replay_certificates_in_lean([]) == ()


def test_lean_oracle_prove_obligations_batch_dispatches_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``LeanOracle.prove_obligations`` fast-paths disabled mode and dispatches when enabled."""
    oracle = LeanOracle()
    x = IrVar("x")
    obs = [
        Obligation(id=f"ob_{i}", params=(("x", Int),), goal=Comparison(x + i, "==", x + i))
        for i in range(3)
    ]

    # When disabled, fast-path declines every obligation cleanly without starting a session.
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    disabled = oracle.prove_obligations(obs)
    assert len(disabled) == 3
    assert all(c.status == "declined" for c in disabled)

    # When enabled and available, dispatches each obligation through prove_obligation.
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    fake_certs = [
        Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            backend="lean",
        )
        for ob in obs
    ]
    with (
        patch.object(oracle, "availability", return_value=(True, "")),
        patch.object(oracle, "prove_obligation", side_effect=fake_certs) as mocked,
    ):
        result = oracle.prove_obligations(obs)
    assert result == tuple(fake_certs)
    assert mocked.call_count == 3


# }}}


# {{{ 3. Zero id()-cache smells (Interval._uid and Term._eval_cache)


def test_interval_uid_monotonic_and_distinct() -> None:
    """``Interval`` instances receive strictly increasing unique ``_uid`` values."""
    a = Interval(Fraction(1), Fraction(2))
    b = Interval(Fraction(1), Fraction(2))
    c = a + b
    assert a._uid < b._uid < c._uid


def test_term_eval_cache_lives_on_term_slot_without_global_id_dict() -> None:
    """``Term`` caches compiled exact evaluators on its per-instance ``_eval_cache`` slot."""
    from lanky.ir import eval as ir_eval

    assert not hasattr(ir_eval, "_EXACT_COMPILED_CACHE")
    assert not hasattr(ir_eval, "_SEEN_EVAL")

    x = IrVar("x")
    expr = (x + 1) * (x + 2)
    assert getattr(expr, "_eval_cache", None) is None
    val = ir_eval.evaluate(expr, {"x": Fraction(3)})
    assert val == Fraction(20)
    # Second call promotes to compiled evaluator stored on expr._eval_cache.
    assert ir_eval.evaluate(expr, {"x": Fraction(4)}) == Fraction(30)
    assert expr._eval_cache is not None
    assert ir_eval.evaluate(expr, {"x": Fraction(5)}) == Fraction(42)


# }}}
