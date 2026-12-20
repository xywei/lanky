"""Tests for PR-U4: reverse-mapped proof-failure diagnostics, missing-hypothesis
synthesis, and the ``lanky explain`` CLI verb & public Python API.
"""

# A lanky statement names its variables in the annotations (see pyproject.toml).
# ruff: noqa: F821

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest

import lanky
import lanky._hyp_suggest as hyp_suggest
import lanky.diagnostics as diagnostics
import lanky.explain as explain_mod
import lanky.plugins as plugins_mod
from lanky import cli
from lanky.check import check_path, establish
from lanky.diagnostics import (
    PROVENANCE_ASSUMPTION,
    PROVENANCE_BRANCH,
    PROVENANCE_KNOWN_LEMMA,
    PROVENANCE_PARAMETER_TYPE,
    PROVENANCE_PRECONDITION,
    FactExplanation,
    explain_fact,
    explain_file,
    suggest_missing_hypotheses,
)
from lanky.ledger import Fact, Ledger, Status
from lanky.plugins import registry
from lanky.prelude import Fin, Fn, Int, Nat, Real
from lanky.proofs.report import Failure, explain_failure
from lanky.terms import Forall, Var, log, sqrt

# {{{ helper files


MIXED_FILE = '''\
"""A file with a proved-or-tested claim and a refuted claim."""

from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Fn, Int, Nat, Real


@claim
def gauss_ok(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Gauss identity."""


@claim
def needs_positive(n: Nat) -> n - 1 >= 0:
    """False at n = 0."""


@claim
def gather_bounds(
    n: Nat,
    m: Nat,
    idx: Fn[Fin[n], Int],
) -> all((0 <= idx[i]) & (idx[i] < m) for i in Fin[n]):
    """Unbounded index family."""
'''


PROVENANCE_FILE = '''\
"""Claim with condition, precondition, branch guard, and uses."""

from __future__ import annotations

from lanky import claim, condition
from lanky.prelude import Fin, Fn, Nat


@condition
def positive_n(n: Nat, n_pos: n > 0):
    """Nonempty size."""


@claim
def helper_lemma(k: Nat) -> k + 0 == k:
    """Helper lemma."""


with positive_n as (n, n_pos):

    @claim(uses=[helper_lemma])
    def guarded_claim(
        a: Fn[Fin[n], Nat],
        h_init: a[0] == 0,
    ) -> all(a[i] >= 0 for i in Fin[n] if i > 0):
        """Exercises every provenance class."""
'''


# }}}


# {{{ reverse-mapped diagnostics for OPEN, REFUTED, and PROVED facts


def test_public_exports_and_acyclic_imports() -> None:
    diagnostic_exports = {
        "CounterexampleInfo",
        "FactExplanation",
        "HypothesisInfo",
        "HypothesisSuggestion",
        "LeanStopInfo",
        "ParameterInfo",
        "explain_fact",
        "explain_file",
        "suggest_missing_hypotheses",
    }
    assert diagnostic_exports <= set(diagnostics.__all__)
    assert diagnostic_exports.isdisjoint(set(lanky.__all__))
    # Direct imports from lanky.explain still work, and suggest <-> explain is acyclic
    for order in (
        "import lanky.suggest, lanky.explain",
        "import lanky.explain, lanky.suggest",
    ):
        done = subprocess.run(
            [sys.executable, "-c", f"{order}; print('ok')"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "ok"


def test_explain_refuted_fact_with_counterexample_and_snippet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    ledger = check_path(path)
    refuted = next(f for f in ledger if f.owner == "needs_positive" and not f.is_reading)
    exp = explain_fact(refuted, ledger=ledger)

    assert isinstance(exp, FactExplanation)
    assert exp.state == "REFUTED"
    assert exp.status == "refuted"
    assert exp.decided_by == "property-test"
    assert exp.is_failure is True
    assert exp.where.startswith("mixed.py:")
    assert exp.snippet is not None
    assert "def needs_positive(n: Nat) -> n - 1 >= 0:" in exp.snippet

    # Parameter reverse-mapping (including Lean erasure Nat -> Int)
    assert len(exp.parameters) == 1
    assert exp.parameters[0].name == "n"
    assert exp.parameters[0].sort == "Nat"
    assert exp.parameters[0].lean_name == "n"
    assert exp.parameters[0].lean_type == "Int"

    # Parameter-type hypothesis mapped to Lean h0
    param_hyps = [h for h in exp.hypotheses if h.provenance == PROVENANCE_PARAMETER_TYPE]
    assert len(param_hyps) == 1
    assert param_hyps[0].proposition == "0 <= n"
    assert param_hyps[0].lean_name == "h0"
    assert "h0" in exp.binder_map

    # Concrete counterexample + violated sub-expression
    assert exp.counterexample is not None
    assert exp.counterexample.assignments == {"n": 0}
    assert exp.counterexample.violated is not None
    assert (
        "n - 1 >= 0" in exp.counterexample.violated
        or "-1 + n >= 0" in exp.counterexample.violated
    )
    assert exp.counterexample.detail is not None
    assert "-1 >= 0" in exp.counterexample.detail
    assert "False" in exp.counterexample.detail

    # Missing positivity suggestion synthesized
    assert any(s.kind == "positivity" and "n > 0" in s.expression for s in exp.suggestions)

    rendered = exp.render()
    assert "EXPLAIN [REFUTED] needs_positive" in rendered
    assert "assignment: n = 0" in rendered
    assert "violated:" in rendered
    assert "[positivity]" in rendered


def test_explain_refuted_quantified_family_localizes_violated_conjunct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    exps = explain_file(path, fact="gather_bounds")
    assert len(exps) == 1
    exp = exps[0]
    assert exp.state == "REFUTED"
    assert exp.counterexample is not None
    assert "idx" in exp.counterexample.assignments
    assert exp.counterexample.violated is not None
    # Localizes to one conjunct (`0 <= idx[i]` or `idx[i] < m`) with `at i = ...`
    assert "idx[i]" in exp.counterexample.violated
    assert exp.counterexample.detail is not None
    assert "at i =" in exp.counterexample.detail

    # Must suggest narrowing idx from Fn[Fin[n], Int] to Fn[Fin[n], Fin[m]]
    unbounded = [s for s in exp.suggestions if s.kind == "unbounded_index"]
    assert unbounded
    assert "Fn[Fin[n], Int]" in unbounded[0].fix
    assert "Fn[Fin[n], Fin[m]]" in unbounded[0].fix
    assert "(0 <= idx[i]) & (idx[i] < m)" in unbounded[0].fix
    assert "0 <= idx[i] < m" not in unbounded[0].fix


def test_explain_open_fact_with_lean_stop_and_reverse_mapped_residual() -> None:
    n = Var("n")
    i = Var("i")
    term = Forall(((n, Nat), (i, Nat)), i < n, guard=None)
    fact = Fact(
        id="claim:demo.open_bound@10",
        kind="claim",
        statement="n : Nat, i : Nat |- i < n",
        term=term,
        status=Status.ASSUMED,
        decided_by=None,
        where="demo.py:10",
        owner="open_bound",
        provenance={
            "lean_tried": True,
            "lean_reason": "omega could not prove the goal from h0, h1\n⊢ i < n",
        },
    )
    exp = explain_fact(fact)
    assert exp.state == "OPEN"
    assert exp.is_failure is False
    assert exp.lean_stop is not None
    assert exp.lean_stop.status == "not proved"
    assert exp.lean_stop.residual_goal == "i < n"
    # Synthetic Lean h0/h1 names should be reverse-mapped to Python parameters in lean_stop.reason
    assert exp.lean_stop.reason is not None
    assert "0 <= n" in exp.lean_stop.reason
    assert "0 <= i" in exp.lean_stop.reason
    assert any(s.kind == "upper_bound" and "i < n" in s.expression for s in exp.suggestions)


def test_explain_proved_fact() -> None:
    n = Var("n")
    term = Forall(((n, Nat),), n + 0 == n, guard=None)
    fact = Fact(
        id="claim:demo.add_zero@5",
        kind="claim",
        statement="n : Nat |- n + 0 == n",
        term=term,
        status=Status.PROVED,
        decided_by="lean",
        where="demo.py:5",
        owner="add_zero",
        provenance={
            "tactic": "omega",
            "found_proof": {"how": "by integer arithmetic"},
        },
    )
    exp = explain_fact(fact)
    assert exp.state == "PROVED"
    assert exp.is_failure is False
    assert exp.lean_stop is not None
    assert exp.lean_stop.status == "proved"
    assert exp.lean_stop.tactic == "omega"
    assert exp.suggestions == ()
    rendered = exp.render()
    assert "EXPLAIN [PROVED] add_zero" in rendered
    assert "by integer arithmetic" in rendered


def test_hypothesis_provenance_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "prov.py"
    path.write_text(PROVENANCE_FILE, encoding="utf-8")

    ledger = check_path(path)
    # Generic assumption fact in rests_on + generic provenance["assumptions"]
    generic_assumption = Fact(
        id="assumption:demo.divisible@1",
        kind="assumption",
        statement="n % 4 == 0",
        status=Status.ASSUMED,
        owner="divisible_check",
        provenance={"label": "n % 4 == 0"},
    )
    ledger.add(generic_assumption)
    target = next(f for f in ledger if f.owner == "guarded_claim" and not f.is_reading)
    target = Fact(
        id=target.id,
        kind=target.kind,
        statement=target.statement,
        term=target.term,
        status=target.status,
        decided_by=target.decided_by,
        provenance={**target.provenance, "assumptions": ["tile_size == 4"]},
        where=target.where,
        owner=target.owner,
        rests_on=(*target.rests_on, generic_assumption.id),
    )
    ledger.add(target)

    exp = explain_fact(target, ledger=ledger)
    provs = {h.provenance for h in exp.hypotheses}
    assert PROVENANCE_PARAMETER_TYPE in provs
    assert PROVENANCE_PRECONDITION in provs
    assert PROVENANCE_BRANCH in provs
    assert PROVENANCE_KNOWN_LEMMA in provs
    assert PROVENANCE_ASSUMPTION in provs

    # Check specific entries
    assert any(
        h.provenance == PROVENANCE_PRECONDITION
        and h.name == "n_pos"
        and "positive_n" in (h.source or "")
        for h in exp.hypotheses
    )
    assert any(
        h.provenance == PROVENANCE_BRANCH and "i > 0" in h.proposition
        for h in exp.hypotheses
    )
    assert any(
        h.provenance == PROVENANCE_KNOWN_LEMMA and h.name == "helper_lemma"
        for h in exp.hypotheses
    )
    assert any(
        h.provenance == PROVENANCE_ASSUMPTION and "n % 4 == 0" in h.proposition
        for h in exp.hypotheses
    )
    assert any(
        h.provenance == PROVENANCE_ASSUMPTION and "tile_size == 4" in h.proposition
        for h in exp.hypotheses
    )

    # Custom plugin ProvenanceClassifier hook classifies plugin assumptions cleanly
    class PluginAssumptionClassifier:
        name = "demo-schedule-classifier"

        def classify(self, dep: Fact, /) -> str | None:
            if dep.provenance.get("plugin_tag") == "schedule":
                return "schedule assumption"
            return None

        def extra_hypotheses(self, fact: Fact, /):
            for idx, item in enumerate(fact.provenance.get("plugin_assumptions") or ()):
                yield (f"plugin_{idx}", item, "schedule assumption", "from plugin")

    plugin_dep = Fact(
        id="plugin:sched.tile@1",
        kind="plugin-check",
        statement="block_size == 16",
        status=Status.ASSUMED,
        owner="sched_tile",
        provenance={"plugin_tag": "schedule"},
    )
    ledger.add(plugin_dep)
    plugin_target = Fact(
        id=target.id,
        kind=target.kind,
        statement=target.statement,
        term=target.term,
        status=target.status,
        decided_by=target.decided_by,
        provenance={**target.provenance, "plugin_assumptions": ["stride == 1"]},
        where=target.where,
        owner=target.owner,
        rests_on=(*target.rests_on, plugin_dep.id),
    )
    monkeypatch.setattr(
        registry,
        "provenance_classifiers",
        [*registry.provenance_classifiers, PluginAssumptionClassifier()],
    )
    plugin_exp = explain_fact(plugin_target, ledger=ledger)
    assert any(
        h.provenance == "schedule assumption" and "block_size == 16" in h.proposition
        for h in plugin_exp.hypotheses
    )
    assert any(
        h.provenance == "schedule assumption" and "stride == 1" in h.proposition
        for h in plugin_exp.hypotheses
    )


def test_explain_written_proof_failure_integration() -> None:
    failure = Failure(
        kind="step",
        line=42,
        headline="a step of its proof does not follow",
        lines=(
            "When a >= 2 (demo.py:40), the step needs   R[a] == D[a]",
            "Left over:",
            "    D[a] - R[a] == 0",
        ),
        fix="yield by(recurrence, pde)",
        branch="a >= 2",
        branch_location="demo.py:40",
        residual="D[a] - R[a] == 0",
    )
    record = failure.to_dict()
    assert record["branch"] == "a >= 2"
    assert record["branch_location"] == "demo.py:40"
    assert record["residual"] == "D[a] - R[a] == 0"
    summary = explain_failure(failure)
    assert summary["branches"] == ["a >= 2"]
    assert summary["residual_goal"] == "D[a] - R[a] == 0"

    fact = Fact(
        id="claim:demo.step_fail@30",
        kind="claim",
        statement="n : Nat |- True",
        term=Forall(((Var("n"), Nat),), Var("n") >= 0),
        status=Status.ASSUMED,
        where="demo.py:30",
        owner="step_fail",
        provenance={
            "proof": {"closed": False, "where": "demo.py:31", "failures": [record]}
        },
    )
    exp = explain_fact(fact)
    assert exp.is_failure is True
    assert exp.lean_stop is not None
    assert exp.lean_stop.status == "written proof failed"
    assert exp.lean_stop.residual_goal == "D[a] - R[a] == 0"
    assert any(
        h.provenance == PROVENANCE_BRANCH
        and h.proposition == "a >= 2"
        and h.source == "proof branch at demo.py:40"
        for h in exp.hypotheses
    )
    assert any(
        s.kind == "written_proof_fix" and "yield by(recurrence, pde)" in s.fix
        for s in exp.suggestions
    )


# }}}


# {{{ missing-hypothesis / guard synthesizer


def test_suggest_unbounded_index_family_to_fin() -> None:
    @lanky.claim
    def idx_in_range(
        n: Nat, m: Nat, idx: Fn[Fin[n], Int]
    ) -> all((0 <= idx[i]) & (idx[i] < m) for i in Fin[n]):
        """Unbounded index family."""

    suggs = suggest_missing_hypotheses(idx_in_range)
    unbounded = [s for s in suggs if s.kind == "unbounded_index"]
    assert len(unbounded) == 1
    assert "Fn[Fin[n], Int]" in unbounded[0].fix
    assert "Fn[Fin[n], Fin[m]]" in unbounded[0].fix
    assert "(0 <= idx[i]) & (idx[i] < m)" in unbounded[0].fix
    assert "0 <= idx[i] < m" not in unbounded[0].fix

    # Also works when idx[i] is used directly to index arr: Fn[Fin[m], Real]
    @lanky.claim
    def indirect_access(
        n: Nat, m: Nat, idx: Fn[Fin[n], Int], arr: Fn[Fin[m], Real]
    ) -> all(arr[idx[i]] == arr[idx[i]] for i in Fin[n]):
        """Indirect gather with unbounded idx."""

    suggs2 = suggest_missing_hypotheses(indirect_access)
    assert any(
        s.kind == "unbounded_index" and "Fn[Fin[n], Fin[m]]" in s.fix for s in suggs2
    )

    # No suggestion once narrowed to Fn[Fin[n], Fin[m]]
    @lanky.claim
    def idx_narrowed(
        n: Nat, m: Nat, idx: Fn[Fin[n], Fin[m]], arr: Fn[Fin[m], Real]
    ) -> all(arr[idx[i]] == arr[idx[i]] for i in Fin[n]):
        """Already narrowed."""

    assert not [s for s in suggest_missing_hypotheses(idx_narrowed) if s.kind == "unbounded_index"]


def test_suggest_missing_positivity() -> None:
    @lanky.claim
    def sub_one(n: Nat) -> n - 1 >= 0:
        """Needs n > 0."""

    suggs = suggest_missing_hypotheses(sub_one)
    assert any(s.kind == "positivity" and "n > 0" in s.expression for s in suggs)

    @lanky.claim
    def first_elem(n: Nat, a: Fn[Fin[n], Real]) -> a[0] == a[0]:
        """Indexing at 0 needs n > 0."""

    suggs_zero = suggest_missing_hypotheses(first_elem)
    assert any(s.kind == "positivity" and "n > 0" in s.expression for s in suggs_zero)

    # Already guarded by n > 0 -> no positivity suggestion
    @lanky.claim
    def sub_one_guarded(n: Nat, pos: n > 0) -> n - 1 >= 0:
        """Guarded."""

    assert not [s for s in suggest_missing_hypotheses(sub_one_guarded) if s.kind == "positivity"]


def test_suggest_missing_nonzero_divisor() -> None:
    @lanky.claim
    def div_mod(x: Int, d: Int) -> (x // d) * d + (x % d) == x:
        """Missing d != 0."""

    suggs = suggest_missing_hypotheses(div_mod)
    nz = [s for s in suggs if s.kind == "nonzero_divisor"]
    assert len(nz) == 1
    assert nz[0].expression == "d != 0"
    assert "h_d_nonzero: d != 0" in nz[0].fix
    assert "@claim" in nz[0].fix
    assert "@requires" not in nz[0].fix
    assert "if d != 0:" not in nz[0].fix

    # Guarded by d != 0 -> no nonzero_divisor suggestion
    @lanky.claim
    def div_mod_guarded(x: Int, d: Int, nz_d: d != 0) -> (x // d) * d + (x % d) == x:
        """Guarded."""

    assert not [
        s for s in suggest_missing_hypotheses(div_mod_guarded) if s.kind == "nonzero_divisor"
    ]


def test_suggest_missing_upper_bound() -> None:
    @lanky.claim
    def missing_lt(n: Nat, i: Nat) -> i < n:
        """i lacks upper bound n."""

    suggs = suggest_missing_hypotheses(missing_lt)
    ub = [s for s in suggs if s.kind == "upper_bound"]
    assert len(ub) == 1
    assert ub[0].expression == "i < n"
    assert "Fin[n]" in ub[0].fix
    assert "i < n" in ub[0].fix

    @lanky.claim
    def array_oob(n: Nat, i: Nat, a: Fn[Fin[n], Real]) -> a[i] == a[i]:
        """a[i] with i: Nat lacks i < n."""

    suggs_arr = suggest_missing_hypotheses(array_oob)
    assert any(s.kind == "upper_bound" and s.expression == "i < n" for s in suggs_arr)

    # Guarded by i: Fin[n] -> no upper_bound suggestion
    @lanky.claim
    def array_in_bounds(n: Nat, i: Fin[n], a: Fn[Fin[n], Real]) -> a[i] == a[i]:
        """Safe."""

    assert not [s for s in suggest_missing_hypotheses(array_in_bounds) if s.kind == "upper_bound"]


def test_suggest_range_ordering_and_domain_guards() -> None:
    @lanky.claim
    def range_len(a: Nat, b: Nat) -> b - a >= 0:
        """Missing a <= b."""

    suggs = suggest_missing_hypotheses(range_len)
    assert any(s.kind == "range_ordering" and s.expression == "a <= b" for s in suggs)

    @lanky.claim
    def real_funcs(x: Real) -> log(x) + sqrt(x) >= 0:
        """Needs x > 0 and x >= 0."""

    suggs_dom = suggest_missing_hypotheses(real_funcs)
    assert any(s.kind == "domain_guard" and s.expression == "x > 0" for s in suggs_dom)
    assert any(s.kind == "domain_guard" and s.expression == "x >= 0" for s in suggs_dom)


# }}}


# {{{ CLI verb: lanky explain


def test_cli_explain_human_output_and_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    # File has refuted facts -> exit code 1
    code = cli.main(["explain", str(path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "EXPLAIN [OPEN] gauss_ok" in out
    assert "EXPLAIN [REFUTED] needs_positive" in out
    assert "EXPLAIN [REFUTED] gather_bounds" in out
    assert "suggestions:" in out

    # Selecting a single non-refuted fact -> exit code 0
    code_ok = cli.main(["explain", str(path), "--fact", "gauss_ok"])
    out_ok = capsys.readouterr().out
    assert code_ok == 0
    assert "EXPLAIN [OPEN] gauss_ok" in out_ok
    assert "needs_positive" not in out_ok

    # Selecting by 0-based index (index 1 is needs_positive) -> exit code 1
    code_idx = cli.main(["explain", str(path), "--fact", "1"])
    out_idx = capsys.readouterr().out
    assert code_idx == 1
    assert "EXPLAIN [REFUTED] needs_positive" in out_idx
    assert "gauss_ok" not in out_idx


def test_cli_explain_json_stdout_and_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    # --format json prints pure JSON to stdout
    code = cli.main(["explain", str(path), "--fact", "needs_positive", "--format", "json"])
    out = capsys.readouterr().out
    assert code == 1
    payload = json.loads(out)
    assert isinstance(payload, list) and len(payload) == 1
    item = payload[0]
    assert item["owner"] == "needs_positive"
    assert item["state"] == "REFUTED"
    assert item["counterexample"]["assignments"] == {"n": 0}
    assert any(s["kind"] == "positivity" for s in item["suggestions"])

    # --format json before path also works without ambiguity
    code2 = cli.main(["explain", "--format", "json", str(path), "--fact", "gauss_ok"])
    out2 = capsys.readouterr().out
    assert code2 == 0
    payload2 = json.loads(out2)
    assert len(payload2) == 1 and payload2[0]["owner"] == "gauss_ok"

    # --json - writes pure JSON to stdout
    code_dash = cli.main(["explain", str(path), "--fact", "gauss_ok", "--json", "-"])
    out_dash = capsys.readouterr().out
    assert code_dash == 0
    payload_dash = json.loads(out_dash)
    assert len(payload_dash) == 1 and payload_dash[0]["owner"] == "gauss_ok"

    # --json OUT writes JSON to OUT and prints human output (matching lanky check)
    json_path = tmp_path / "explain.json"
    code3 = cli.main(["explain", str(path), "--fact", "gauss_ok", "--json", str(json_path)])
    out3 = capsys.readouterr().out
    assert code3 == 0
    assert "EXPLAIN [OPEN] gauss_ok" in out3
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved[0]["owner"] == "gauss_ok"


def test_cli_explain_all_flag_on_proved_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "proved.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from lanky import claim\n"
        "from lanky.prelude import Nat\n\n"
        "@claim\n"
        "def trivial(n: Nat) -> n + 0 == n:\n"
        '    """Trivial."""\n',
        encoding="utf-8",
    )

    proved_fact = Fact(
        id="claim:proved.trivial@6",
        kind="claim",
        statement="n : Nat |- n + 0 == n",
        term=Forall(((Var("n"), Nat),), Var("n") + 0 == Var("n")),
        status=Status.PROVED,
        decided_by="lean",
        where="proved.py:6",
        owner="trivial",
        provenance={"path": str(path), "line": 6, "tactic": "omega"},
    )
    monkeypatch.setattr(cli, "check_path", lambda *_a, **_kw: Ledger([proved_fact]))

    # Without --all: nothing non-proved -> concise summary and exit 0
    code = cli.main(["explain", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "All 1 fact in" in out
    assert "--all" in out

    # With --all: explains the proved fact and exits 0
    code_all = cli.main(["explain", str(path), "--all"])
    out_all = capsys.readouterr().out
    assert code_all == 0
    assert "EXPLAIN [PROVED] trivial" in out_all
    assert "omega" in out_all


def test_cli_explain_error_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")

    # No file
    assert cli.main(["explain"]) == 2
    assert "name a file to explain" in capsys.readouterr().out

    # Missing file
    assert cli.main(["explain", str(tmp_path / "does_not_exist.py")]) == 2
    assert "no such file" in capsys.readouterr().out

    # Invalid --fact selector
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")
    assert cli.main(["explain", str(path), "--fact", "no_such_claim"]) == 2
    assert "no fact matching" in capsys.readouterr().out
    assert cli.main(["explain", str(path), "--fact", "99"]) == 2
    assert "out of range" in capsys.readouterr().out

    # Broken import -> exit code 1
    bad = tmp_path / "broken.py"
    bad.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    assert cli.main(["explain", str(bad)]) == 1
    assert "could not be imported" in capsys.readouterr().out


def test_explain_lean_keyword_binder_and_unproved_parts() -> None:
    kw = Var("fun")
    term = Forall(((kw, Nat),), kw >= 0)
    fact = Fact(
        id="claim:demo.kw_param@1",
        kind="claim",
        statement="fun : Nat |- fun >= 0",
        term=term,
        status=Status.DECIDED,
        decided_by="isl",
        owner="kw_param",
        provenance={
            "lean_parts": [
                {"name": "bounds", "proved": False, "reason": "omega stuck on «fun» and h0"}
            ],
            "lean_reason": "part bounds failed on «fun»",
        },
    )
    exp = explain_fact(fact)
    assert exp.parameters[0].name == "fun"
    assert exp.parameters[0].lean_name == "«fun»"
    assert exp.lean_stop is not None
    assert exp.lean_stop.status == "unproved parts"
    assert exp.lean_stop.failed_parts[0]["name"] == "bounds"
    assert "fun" in exp.lean_stop.failed_parts[0]["reason"]
    assert "«fun»" not in exp.lean_stop.failed_parts[0]["reason"]


def test_suggest_scalar_unbounded_index() -> None:
    @lanky.claim
    def scalar_oob(n: Nat, i: Int, a: Fn[Fin[n], Real]) -> a[i] == a[i]:
        """Signed integer scalar index."""

    suggs = suggest_missing_hypotheses(scalar_oob)
    assert any(
        s.kind == "unbounded_index" and "Fin[n]" in s.fix and "0 <= i < n" in s.expression
        for s in suggs
    )


def test_explain_reexports_hyp_suggest_symbols() -> None:
    """``lanky.explain`` and ``lanky.diagnostics`` preserve backward-compatible re-exports."""
    assert diagnostics.HypothesisSuggestion is explain_mod.HypothesisSuggestion
    assert explain_mod.HypothesisSuggestion is hyp_suggest.HypothesisSuggestion
    assert diagnostics.suggest_missing_hypotheses is explain_mod.suggest_missing_hypotheses
    assert explain_mod.suggest_missing_hypotheses is hyp_suggest.suggest_missing_hypotheses
    for name in (
        "_KnownFacts",
        "_format_sort",
        "_normalize_python_sort",
        "_unrefined",
        "_suggest_nonzero_divisors",
        "_suggest_family_access_bounds",
        "_suggest_from_comparisons",
        "_suggest_fin_difference_ordering",
        "_suggest_domain_guards",
        "_emit_unbounded_index_family",
        "_emit_unbounded_scalar_index",
        "_emit_upper_bound",
        "_emit_positivity",
        "_emit_range_ordering",
    ):
        assert getattr(explain_mod, name) is getattr(hyp_suggest, name), name


def test_explain_file_no_lean_and_no_cas_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``explain_file`` toggles ``LANKY_LEAN_DISABLE`` / ``LANKY_CAS_DISABLE`` transiently."""
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.delenv("LANKY_CAS_DISABLE", raising=False)

    seen_env: list[tuple[str | None, str | None]] = []
    import lanky.check as check_mod

    real_check_path = check_mod.check_path

    def spy_check_path(target, verbose=False, *, fact_filter=None):
        seen_env.append((os.environ.get("LANKY_LEAN_DISABLE"), os.environ.get("LANKY_CAS_DISABLE")))
        return real_check_path(target, verbose=verbose, fact_filter=fact_filter)

    monkeypatch.setattr(check_mod, "check_path", spy_check_path)

    exps = explain_file(path, fact="needs_positive", no_lean=True, no_cas=True)
    assert len(exps) == 1
    assert exps[0].owner == "needs_positive"
    assert seen_env == [("1", "1")]
    assert "LANKY_LEAN_DISABLE" not in os.environ
    assert "LANKY_CAS_DISABLE" not in os.environ


def test_explain_file_forwards_fact_filter_for_string_queries_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``explain_file`` pre-filters string queries, leaving numeric and ``faithful:`` unfiltered."""
    path = tmp_path / "mixed.py"
    path.write_text(MIXED_FILE, encoding="utf-8")

    import lanky.check as check_mod

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    monkeypatch.setattr(check_mod, "establish", spy_establish)

    # Non-numeric, non-faithful string query -> skips unrelated claims before oracle dispatch
    exps = explain_file(path, fact="needs_positive", no_lean=True, no_cas=True)
    assert len(exps) == 1
    assert exps[0].owner == "needs_positive"
    assert "needs_positive" in dispatched
    assert "gauss_ok" not in dispatched
    assert "gather_bounds" not in dispatched

    # Numeric query (int and str) -> does not pre-filter, so 0-based indexing works
    dispatched.clear()
    exps_int = explain_file(path, fact=1, no_lean=True, no_cas=True)
    assert len(exps_int) == 1
    assert exps_int[0].owner == "needs_positive"
    assert {"gauss_ok", "needs_positive", "gather_bounds"} <= set(dispatched)

    dispatched.clear()
    exps_num = explain_file(path, fact="1", no_lean=True, no_cas=True)
    assert len(exps_num) == 1
    assert exps_num[0].owner == "needs_positive"
    assert {"gauss_ok", "needs_positive", "gather_bounds"} <= set(dispatched)

    # faithful:<owner> query -> does not pre-filter, so reading fact is selectable
    seen_filters: list[str | None] = []
    real_check_path = check_mod.check_path

    def spy_check_path(target, verbose=False, *, fact_filter=None):
        seen_filters.append(fact_filter)
        return real_check_path(target, verbose=verbose, fact_filter=fact_filter)

    monkeypatch.setattr(check_mod, "check_path", spy_check_path)
    exps_faithful = explain_file(path, fact="faithful:gauss_ok", no_lean=True, no_cas=True)
    assert len(exps_faithful) == 1
    assert exps_faithful[0].owner == "gauss_ok"
    assert seen_filters == [None]


class _LazyEntryPointClassifier:
    """ProvenanceClassifier discovered lazily via ``lanky.provenance_classifiers``."""

    name = "lazy-ep-classifier"

    def classify(self, dep: Fact, /) -> str | None:
        if dep.provenance.get("lazy_tag") == "schedule":
            return "lazy schedule assumption"
        return None

    def extra_hypotheses(self, fact: Fact, /):
        for idx, item in enumerate(fact.provenance.get("lazy_assumptions") or ()):
            yield (f"lazy_{idx}", item, "lazy schedule assumption", "from lazy ep")


def test_explain_fact_lazily_loads_provenance_classifier_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``explain_fact`` discovers ``lanky.provenance_classifiers`` entry points on demand."""
    ep_group = plugins_mod.PROVENANCE_CLASSIFIER_GROUP
    points = {
        ep_group: [
            EntryPoint(
                name="lazy-ep",
                value=f"{__name__}:_LazyEntryPointClassifier",
                group=ep_group,
            )
        ]
    }
    monkeypatch.setattr(plugins_mod, "entry_points", lambda group: points.get(group, []))
    monkeypatch.setattr(registry, "provenance_classifiers", list(registry.provenance_classifiers))
    monkeypatch.setattr(
        registry, "_loaded_groups", set(registry._loaded_groups) - {ep_group}
    )

    dep = Fact(
        id="plugin:lazy.tile@1",
        kind="plugin-check",
        statement="tile == 8",
        status=Status.ASSUMED,
        owner="lazy_tile",
        provenance={"lazy_tag": "schedule"},
    )
    target = Fact(
        id="claim:demo.lazy_target@5",
        kind="claim",
        statement="n : Nat |- n >= 0",
        term=Forall(((Var("n"), Nat),), Var("n") >= 0),
        status=Status.ASSUMED,
        owner="lazy_target",
        provenance={"lazy_assumptions": ["vec_width == 4"]},
        rests_on=(dep.id,),
    )
    ledger = Ledger([dep, target])

    exp = explain_fact(target, ledger=ledger)
    assert any(
        h.provenance == "lazy schedule assumption" and "tile == 8" in h.proposition
        for h in exp.hypotheses
    )
    assert any(
        h.provenance == "lazy schedule assumption" and "vec_width == 4" in h.proposition
        for h in exp.hypotheses
    )


# }}}
