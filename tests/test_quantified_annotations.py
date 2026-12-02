from __future__ import annotations

from lanky.prelude import Fin, Fn, Nat
from lanky.terms import Forall, evaluate, evaluate_annotations


def test_only_the_selected_annotation_keeps_literal_domains_symbolic():
    calls = []

    def parameter():
        cells = tuple(Fin[3])
        calls.append(cells)
        return Nat

    def sample(x: parameter(), f: Fn[Fin[3], Nat]) -> all(f[i] >= x for i in Fin[3]):  # noqa: F821
        pass

    out = evaluate_annotations(sample, {"parameter": parameter}, quantified=("return",))
    assert calls == [(0, 1, 2)]
    goal = out["return"]
    assert isinstance(goal, Forall)
    assert len(goal.binders) == 1 and goal.binders[0][1].bound == 3
    assert evaluate(goal, {"x": 1, "f": [1, 2, 3]})
    assert not evaluate(goal, {"x": 2, "f": [1, 2, 3]})
    assert not isinstance(evaluate_annotations(sample, {"parameter": parameter})["return"], Forall)
