from lanky.oracles.test import TestOracle
from lanky.prelude import Fin, Fn, Nat
from lanky.terms import Forall, Sum, Var
from lanky.testing import check


def test_high_dimensional_sizes_are_bounded_and_reported_in_the_ledger():
    from lanky.ledger import Fact

    n = Var("n")
    outer = [(Var(name), Fin[n]) for name in ("a", "b", "c")]
    inner = [(Var(name), Fin[n]) for name in ("p", "q", "r")]
    total = Sum(tuple(inner), 1)
    goal = Forall(tuple(outer), total == n**3)
    term = Forall(((n, Nat),), goal)
    stated = Fact(id="sum", kind="claim", statement="sum", term=term)
    fact = TestOracle(samples=24).establish(stated)
    assert fact.status.value == "tested"
    assert fact.provenance["size_limits"] == {"n": 2}
    assert fact.provenance["sampled_sizes"] == {"n": [0, 1, 2]}
    refutation = check([("n", Nat)], [], Forall(tuple(outer), total == n**3 + 1), 24)
    assert not refutation.ok and refutation.counterexample["n"] > 0


def test_hard_cutoff_is_undecided_and_cannot_become_a_partial_sum_or_pass(monkeypatch):
    from lanky import testing

    monkeypatch.setattr(testing, "DRAW_POINTS", 12)
    i, n = Var("i"), Var("n")
    report = check([("n", Nat)], [], Sum(((i, Fin[50]),), 1) >= n, 4)
    assert report.valid == 0 and report.undecided == 1
    assert report.counterexample is None and "12 binder points" in report.reason
    table = check([("f", Fn[Fin[50], Nat])], [], Var("f")(0) >= 0, 4)
    assert table.valid == 0 and table.undecided == 1
    assert check([("n", Nat)], [], n >= 0, 4).valid == 4
