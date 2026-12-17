"""Symbolic dimension tokens (``Dim`` and ``dims``), annotation evaluation, and faithful snapshots.

Note that this file intentionally does NOT disable ruff's ``F821`` rule:
declaring ``n, m = dims("n m")`` binds dimension names in Python so annotations
using them pass static linting cleanly.
"""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path

import pytest

import lanky
from lanky import ConditionNotMet, Dim, Fin, Fn, Nat, Real, Scope, Var, claim, condition, dims
from lanky.check import check_path
from lanky.faithful import _unchanging, capture
from lanky.ledger import Status
from lanky.terms import evaluate, evaluate_annotations, render, structurally_equal

n, m, n_q = dims("n m n_q")


# {{{ Dim and dims construction


def test_dim_and_dims_are_exported_at_top_level() -> None:
    assert lanky.Dim is Dim
    assert lanky.dims is dims
    assert "Dim" in lanky.__all__
    assert "dims" in lanky.__all__


def test_dim_is_an_immutable_var_subclass() -> None:
    d = Dim("n")
    assert isinstance(d, Var)
    assert isinstance(d, Dim)
    assert d.name == "n"
    assert render(d) == "n"
    assert repr(d) == "Dim('n')"
    assert structurally_equal(d, Var("n"))
    assert hash(d) == hash(Var("n"))
    assert Fin[d] == Fin[Var("n")]
    assert Fn[Fin[d + 1], Real] == Fn[Fin[Var("n") + 1], Real]
    assert render(2 * d + 1) == "2*n + 1"
    assert evaluate(2 * d + 1, {"n": 4}) == 9

    with pytest.raises(dataclasses.FrozenInstanceError):
        d.name = "other"  # type: ignore[misc]

    restored = pickle.loads(pickle.dumps(d))
    assert isinstance(restored, Dim)
    assert restored.name == "n"


@pytest.mark.parametrize("bad", ["", "1n", "a+b", "n m", "n-1", "for", "class", "None", "True"])
def test_dim_rejects_invalid_identifier_names(bad: str) -> None:
    with pytest.raises(ValueError, match="valid non-empty Python identifier"):
        Dim(bad)


@pytest.mark.parametrize("bad", [None, 42, ("n",)])
def test_dim_rejects_non_string_names(bad: object) -> None:
    with pytest.raises(TypeError, match="Dim name must be a string"):
        Dim(bad)  # type: ignore[arg-type]


def test_dims_parses_whitespace_commas_and_sequences() -> None:
    for spec in ("n m n_q", "n, m, n_q", "n,m,n_q", "  n,  m   n_q, ", ["n", "m", "n_q"]):
        result = dims(spec)
        assert isinstance(result, tuple)
        assert len(result) == 3
        assert all(isinstance(item, Dim) for item in result)
        assert tuple(item.name for item in result) == ("n", "m", "n_q")

    single = dims("k")
    assert isinstance(single, tuple)
    assert len(single) == 1
    assert isinstance(single[0], Dim)
    assert single[0].name == "k"


@pytest.mark.parametrize("bad", ["", "   ", ",,,", [], ()])
def test_dims_rejects_empty_input(bad: str | list[str] | tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="at least one dimension name"):
        dims(bad)


def test_dims_rejects_duplicates_invalid_names_and_bad_types() -> None:
    with pytest.raises(ValueError, match="duplicate dimension name 'n'"):
        dims("n m n")
    with pytest.raises(ValueError, match="duplicate dimension name 'n'"):
        dims(["n", "n"])
    with pytest.raises(ValueError, match="valid non-empty Python identifier"):
        dims("n 1bad")
    with pytest.raises(TypeError, match="string or sequence of strings"):
        dims(b"nm")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="string or sequence of strings"):
        dims(123)  # type: ignore[arg-type]


# }}}


# {{{ Scope and evaluate_annotations (postponed and eager)


def test_scope_and_arithmetic_with_dims() -> None:
    scope = Scope({"n": n, "m": m, "Fin": Fin, "Fn": Fn, "Real": Real})
    assert eval("Fn[Fin[n + 1], Fin[2 * m], Real]", scope) == Fn[
        Fin[Var("n") + 1], Fin[2 * Var("m")], Real
    ]


def test_postponed_annotations_with_module_level_dims_and_shadowing() -> None:
    def kernel(
        x: Fn[Fin[n + 1], Real], y: Fn[Fin[2 * m], Real]
    ) -> Fn[Fin[n + m], Real]:
        """Unshadowed module-level Dim tokens."""

    symbolic = evaluate_annotations(kernel)
    assert symbolic["x"] == Fn[Fin[Var("n") + 1], Real]
    assert symbolic["y"] == Fn[Fin[2 * Var("m")], Real]
    assert symbolic["return"] == Fn[Fin[Var("n") + Var("m")], Real]

    concrete = evaluate_annotations(kernel, {"n": 3, "m": 5})
    assert concrete["x"] == Fn[Fin[4], Real]
    assert concrete["y"] == Fn[Fin[10], Real]
    assert concrete["return"] == Fn[Fin[8], Real]

    def shadowed(
        n: Nat, x: Fn[Fin[n + 1], Real], y: Fn[Fin[2 * n], Real]
    ) -> all(x[i] == x[i] for i in Fin[n + 1]):  # noqa: F821
        """Parameter n shadows module-level Dim('n')."""

    read = evaluate_annotations(shadowed)
    assert read["n"] is Nat
    assert read["x"] == Fn[Fin[Var("n") + 1], Real]
    assert read["y"] == Fn[Fin[2 * Var("n")], Real]
    # Parameter n shadowed module-level Dim('n') with an ordinary Var('n').
    assert type(read["x"].domain.bound.children[0]) is Var

    rerun = evaluate_annotations(shadowed, {"n": 2, "x": [1.0, 2.0, 3.0], "y": [0.0] * 4})
    assert rerun["x"] == Fn[Fin[3], Real]
    assert rerun["y"] == Fn[Fin[4], Real]
    assert rerun["return"] is True


def test_postponed_annotations_with_local_dim() -> None:
    local_k = Dim("local_k")
    assert local_k.name == "local_k"

    def local_fn(x: Fn[Fin[local_k + 1], Real]) -> Fn[Fin[2 * local_k], Real]:
        """Local Dim in postponed annotation."""

    read = evaluate_annotations(local_fn)
    assert read["x"] == Fn[Fin[Var("local_k") + 1], Real]
    assert read["return"] == Fn[Fin[2 * Var("local_k")], Real]


def test_eager_annotations_with_module_and_local_dims_and_shadowing() -> None:
    source = """
n, m = dims("n m")

def kernel(x: Fn[Fin[n + 1], Real], y: Fn[Fin[2 * m], Real]) -> Fn[Fin[n + m], Real]:
    pass

def shadowed(n: Nat, x: Fn[Fin[n + 1], Real], y: Fn[Fin[2 * n], Real]) -> n >= 0:
    pass

def make_local():
    k = Dim("k")
    def local_fn(x: Fn[Fin[k + 1], Real]) -> Fn[Fin[2 * k], Real]:
        pass
    return local_fn

@claim
def eager_nonneg(n: Nat) -> n + 0 == n:
    '''Eager claim using module-level Dim('n') shadowed by parameter n.'''
"""
    namespace: dict = {
        "Dim": Dim,
        "dims": dims,
        "Fin": Fin,
        "Fn": Fn,
        "Nat": Nat,
        "Real": Real,
        "claim": claim,
    }
    exec(compile(source, "<eager_dims>", "exec", dont_inherit=True), namespace)

    kernel = namespace["kernel"]
    assert not isinstance(kernel.__annotations__["x"], str)
    read_kernel = evaluate_annotations(kernel)
    assert read_kernel["x"] == Fn[Fin[Var("n") + 1], Real]
    assert read_kernel["y"] == Fn[Fin[2 * Var("m")], Real]
    assert read_kernel["return"] == Fn[Fin[Var("n") + Var("m")], Real]

    concrete_kernel = evaluate_annotations(kernel, {"n": 3, "m": 5})
    assert concrete_kernel["x"] == Fn[Fin[4], Real]
    assert concrete_kernel["y"] == Fn[Fin[10], Real]
    assert concrete_kernel["return"] == Fn[Fin[8], Real]

    partial_kernel = evaluate_annotations(kernel, {"n": 3})
    assert partial_kernel["x"] == Fn[Fin[4], Real]
    assert partial_kernel["return"] == Fn[Fin[3 + Var("m")], Real]

    shadowed = namespace["shadowed"]
    assert not isinstance(shadowed.__annotations__["x"], str)
    read_shadowed = evaluate_annotations(shadowed)
    assert read_shadowed["n"] is Nat
    assert read_shadowed["x"] == Fn[Fin[Var("n") + 1], Real]
    assert type(read_shadowed["x"].domain.bound.children[0]) is Var
    assert render(read_shadowed["return"]) == "n >= 0"

    rerun_ok = evaluate_annotations(shadowed, {"n": 4})
    assert rerun_ok["x"] == Fn[Fin[5], Real]
    assert rerun_ok["y"] == Fn[Fin[8], Real]
    assert rerun_ok["return"] is True

    rerun_neg = evaluate_annotations(shadowed, {"n": -1})
    assert rerun_neg["return"] is False

    local_fn = namespace["make_local"]()
    assert not isinstance(local_fn.__annotations__["x"], str)
    assert evaluate_annotations(local_fn)["x"] == Fn[Fin[Var("k") + 1], Real]
    assert evaluate_annotations(local_fn, {"k": 6})["return"] == Fn[Fin[12], Real]

    eager_claim = namespace["eager_nonneg"]
    assert eager_claim(5) is True
    assert eager_claim.report(n=30, seed=1).ok


# }}}


# {{{ refusing Dim misused as a parameter sort annotation


def test_dim_misused_as_parameter_sort_is_refused_postponed() -> None:
    def bare(x: n) -> True:  # type: ignore[valid-type]
        """Bare Dim as sort."""

    def direct(x: Dim("k")) -> True:  # type: ignore[valid-type]
        """Inline Dim as sort."""

    def same_name(n: n) -> n == n:  # type: ignore[valid-type]
        """Parameter annotated with same-named module Dim."""

    def fn_domain(x: Fn[n, Real]) -> True:
        """Dim in Fn domain instead of Fin[n]."""

    def fn_codomain(x: Fn[Fin[m], n]) -> True:
        """Dim in Fn codomain."""

    for fn in (bare, direct, same_name):
        with pytest.raises(TypeError, match="symbolic dimension token and not a sort"):
            evaluate_annotations(fn)
        with pytest.raises(TypeError, match="symbolic dimension token and not a sort"):
            claim(fn)

    for fn in (fn_domain, fn_codomain):
        with pytest.raises(TypeError, match=r"uses Dim\('n'\) as a sort"):
            evaluate_annotations(fn)
        with pytest.raises(TypeError, match=r"uses Dim\('n'\) as a sort"):
            claim(fn)

    def bad_cond(x: n):  # type: ignore[valid-type]
        """Condition with bare Dim sort."""

    with pytest.raises(TypeError, match="symbolic dimension token and not a sort"):
        condition(bad_cond)


def test_dim_misused_as_parameter_sort_is_refused_eager() -> None:
    source = """
n, m = dims("n m")

def bare(x: n) -> True:
    pass

def same_name(n: n) -> True:
    pass

def fn_domain(x: Fn[n, Real]) -> True:
    pass

def fn_codomain(x: Fn[Fin[m], n]) -> True:
    pass
"""
    namespace: dict = {"dims": dims, "Fin": Fin, "Fn": Fn, "Real": Real}
    exec(compile(source, "<eager_bad_dim>", "exec", dont_inherit=True), namespace)

    for name in ("bare", "same_name"):
        with pytest.raises(TypeError, match="symbolic dimension token and not a sort"):
            evaluate_annotations(namespace[name])
        with pytest.raises(TypeError, match="symbolic dimension token and not a sort"):
            claim(namespace[name])

    for name in ("fn_domain", "fn_codomain"):
        with pytest.raises(TypeError, match=r"uses Dim\('n'\) as a sort"):
            evaluate_annotations(namespace[name])
        with pytest.raises(TypeError, match=r"uses Dim\('n'\) as a sort"):
            claim(namespace[name])


# }}}


# {{{ lanky.faithful Snapshot compatibility


def test_faithful_snapshot_treats_dim_as_immutable_library_value(tmp_path: Path) -> None:
    assert _unchanging(n)
    assert _unchanging(Dim("q"))

    @claim
    def shadowed_sum(
        n: Nat, x: Fn[Fin[n + 1], Real]
    ) -> sum(x[i] for i in Fin[n + 1]) == sum(x[i] for i in Fin[n]) + x[n]:  # noqa: F821
        """One more term with module-level Dim('n') shadowed by parameter n."""

    assert shadowed_sum.snapshot.shared == ()
    _, draw_shared = shadowed_sum.snapshot.fresh_copy()
    assert draw_shared == ()
    assert shadowed_sum.faithful_fact().status is Status.TESTED
    assert shadowed_sum(2, [1.0, 2.0, 3.0]) is True

    # Direct capture on a function referencing an unshadowed module-level Dim
    def uses_dim(x: Fn[Fin[n + 1], Real]) -> Fn[Fin[2 * m], Real]:
        return x  # pragma: no cover

    snap = capture(uses_dim)
    assert snap.shared == ()
    assert snap.fresh_copy()[1] == ()

    # End-to-end check_path with module-level dims, sibling module dims, and class dims
    (tmp_path / "sizes.py").write_text('from lanky import dims\na, b = dims("a b")\n')
    module_path = tmp_path / "with_dims.py"
    module_path.write_text(
        "from __future__ import annotations\n"
        "import sizes\n"
        "from lanky import Dim, Fin, Fn, Nat, Real, claim, dims\n\n"
        'n, m = dims("n m")\n'
        'k = Dim("k")\n\n'
        "class Box:\n"
        "    dim = k\n\n"
        "def helper(t: int) -> int:\n"
        "    _ = (m, sizes.a, Box.dim)\n"
        "    return t + 1\n\n"
        "@claim\n"
        "def shadowed_with_helper(\n"
        "    n: Nat, x: Fn[Fin[n + 1], Real]\n"
        ") -> all(x[i] == x[i] for i in Fin[helper(n)]):\n"
        '    """Parameter n shadows module Dim; helper reads other Dims."""\n',
        encoding="utf-8",
    )
    ledger = check_path(module_path)
    faithful_rows = [fact for fact in ledger if fact.kind == "faithful"]
    assert len(faithful_rows) == 1
    assert faithful_rows[0].status is Status.TESTED, faithful_rows[0].provenance
    claim_rows = [fact for fact in ledger if fact.kind == "claim"]
    assert len(claim_rows) == 1
    assert claim_rows[0].status in (Status.TESTED, Status.PROVED)


def test_claim_with_dim_and_condition_checks_cleanly() -> None:
    @claim
    def positive_bound(n: Nat, pos: n > 0, x: Fn[Fin[n], Real]) -> x[0] == x[0]:  # noqa: F821
        """Module-level Dim('n') shadowed by parameter n with a condition."""

    assert positive_bound(2, [3.5, 4.5]) is True
    with pytest.raises(ConditionNotMet):
        positive_bound(0, [])
    assert positive_bound.faithful_fact().status is Status.TESTED


# }}}
