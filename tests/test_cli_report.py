"""Tests for ``lanky._cli_report`` extraction and ``ExplainVerb`` pre-oracle filtering."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from lanky import _cli_report, cli
from lanky.check import establish
from lanky.ledger import Fact, Ledger, Status

TWO_CLAIMS = """\
from __future__ import annotations

from lanky import Nat, claim


@claim
def alpha_claim(n: Nat) -> n + 0 == n:
    '''First (valid) claim.'''


@claim
def beta_claim(n: Nat) -> n + 1 == n:
    '''Second (false) claim.'''
"""


# {{{ 1. ExplainVerb pre-oracle fact_filter


def test_explain_fact_filter_helper_classifies_selectors() -> None:
    """``_explain_fact_filter`` passes non-numeric, non-``faithful:`` strings through."""
    assert cli._explain_fact_filter(None) is None
    assert cli._explain_fact_filter(0) is None
    assert cli._explain_fact_filter("") is None
    assert cli._explain_fact_filter("   ") is None
    assert cli._explain_fact_filter("0") is None
    assert cli._explain_fact_filter(" 12 ") is None
    assert cli._explain_fact_filter("faithful:alpha_claim") is None
    assert cli._explain_fact_filter("  faithful:alpha_claim  ") is None
    assert cli._explain_fact_filter("alpha_claim") == "alpha_claim"
    assert cli._explain_fact_filter("  alpha_claim  ") == "alpha_claim"
    assert cli._explain_fact_filter("claim:demo.alpha@5") == "claim:demo.alpha@5"


def test_explain_k_filters_before_oracle_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``lanky explain FILE -k NAME`` skips unrelated claims before ``establish`` runs."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    import lanky.check as check_module

    monkeypatch.setattr(check_module, "establish", spy_establish)
    code = cli.main(["explain", str(path), "-k", "alpha_claim", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 0
    assert "EXPLAIN [OPEN] alpha_claim" in out
    assert "beta_claim" not in out
    assert "alpha_claim" in dispatched
    assert "beta_claim" not in dispatched


def test_explain_k_strips_whitespace_before_oracle_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whitespace-padded ``-k`` queries still filter pre-oracle and match the fact."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    import lanky.check as check_module

    monkeypatch.setattr(check_module, "establish", spy_establish)
    code = cli.main(["explain", str(path), "-k", "  beta_claim  ", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 1
    assert "EXPLAIN [REFUTED] beta_claim" in out
    assert "alpha_claim" not in out
    assert "beta_claim" in dispatched
    assert "alpha_claim" not in dispatched


def test_explain_k_numeric_and_faithful_do_not_prefilter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Numeric indices and ``faithful:`` queries pass ``fact_filter=None`` to ``check_path``."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    seen_filters: list[str | None] = []
    real_check_path = cli.check_path

    def spy_check_path(file, *, verbose: bool = False, fact_filter: str | None = None):
        seen_filters.append(fact_filter)
        return real_check_path(file, verbose=verbose, fact_filter=fact_filter)

    monkeypatch.setattr(cli, "check_path", spy_check_path)

    # Numeric 0-based index -> must not pre-filter
    code_idx = cli.main(["explain", str(path), "-k", "1", "--no-lean"])
    out_idx = capsys.readouterr().out
    assert code_idx == 1
    assert "EXPLAIN [REFUTED] beta_claim" in out_idx

    # faithful:<owner> selector -> must not pre-filter
    code_faithful = cli.main(["explain", str(path), "-k", "faithful:alpha_claim", "--no-lean"])
    out_faithful = capsys.readouterr().out
    assert code_faithful == 0
    assert "alpha_claim" in out_faithful

    # Regular name selector -> passes pre-oracle fact_filter
    code_name = cli.main(["explain", str(path), "-k", "alpha_claim", "--no-lean"])
    capsys.readouterr()
    assert code_name == 0

    assert seen_filters == [None, None, "alpha_claim"]


def test_explain_k_nonmatching_skips_all_oracles_and_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unmatched string ``-k`` selector dispatches zero claims and exits 2."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    import lanky.check as check_module

    monkeypatch.setattr(check_module, "establish", spy_establish)
    code = cli.main(["explain", str(path), "-k", "nonexistent_claim", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 2
    assert "no fact matching 'nonexistent_claim'" in out
    assert dispatched == []


def test_explain_k_across_multiple_files_skips_unrelated_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Multi-file ``lanky explain f1.py f2.py -k NAME`` pre-filters each file."""
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text(
        "from __future__ import annotations\n"
        "from lanky import Nat, claim\n\n"
        "@claim\n"
        "def only_in_first(n: Nat) -> n + 0 == n:\n"
        '    """First."""\n',
        encoding="utf-8",
    )
    second.write_text(
        "from __future__ import annotations\n"
        "from lanky import Nat, claim\n\n"
        "@claim\n"
        "def only_in_second(n: Nat) -> n + 1 == n:\n"
        '    """Second."""\n',
        encoding="utf-8",
    )

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    import lanky.check as check_module

    monkeypatch.setattr(check_module, "establish", spy_establish)
    code = cli.main(["explain", str(first), str(second), "-k", "only_in_second", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 1
    assert "EXPLAIN [REFUTED] only_in_second" in out
    assert "only_in_first" not in dispatched
    assert "only_in_second" in dispatched


# }}}


# {{{ 2. Re-export parity & module layering


def test_cli_reexports_all_report_symbols_identically() -> None:
    """Every extracted public and private report symbol is re-exported identically on ``cli``."""
    public_expected = (
        "decline_lines",
        "refutation_lines",
        "report_known",
        "report_lean",
        "report_missing",
        "report_proofs",
        "report_proved",
        "report_raised",
        "report_refused",
        "report_steps",
        "report_unproved",
        "report_written",
    )
    for name in public_expected:
        assert name in cli.__all__
        assert getattr(cli, name) is getattr(_cli_report, name)

    private_expected = (
        "_DECLARATION",
        "_NAME_CHARACTER",
        "_PIECE_NAMES",
        "_SETTLED_BY",
        "_WHY_MISSING",
        "_cached_line",
        "_count",
        "_indented",
        "_lean_lines",
        "_named_apart",
        "_numbered",
        "_print_detail",
        "_proof_lean_messages",
        "_recorded",
        "_renamed",
        "_report_found",
        "_row_lean_lines",
        "_rows_named",
        "_strict_unproved",
        "_wrapped",
    )
    for name in private_expected:
        assert getattr(cli, name) is getattr(_cli_report, name)


def test_cli_report_does_not_import_oracles_lean() -> None:
    """``lanky._cli_report`` preserves core layering (no imports from ``lanky.oracles.lean``)."""
    path = Path(_cli_report.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("lanky.oracles.lean")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("lanky.oracles.lean")


# }}}


# {{{ 3. Terminal report formatting parity


def test_refutation_and_decline_lines_formatting() -> None:
    """``refutation_lines`` and ``decline_lines`` handle multi-line, empty, and fallback inputs."""
    full = Fact(
        id="claim:demo.bad@1",
        kind="claim",
        statement="n : Nat |- n < 0",
        status=Status.REFUTED,
        where="demo.py:1",
        owner="bad",
        provenance={
            "counterexample": {"n": 0},
            "witness": "cell (0, 0)",
            "reason": "line 1\nline 2",
            "suggestion": ["try adding n > 0", "   "],
            "lean_counterexample": "Lean confirmed counterexample",
        },
    )
    assert _cli_report.refutation_lines(full) == [
        "counterexample: {'n': 0}",
        "witness: cell (0, 0)",
        "line 1",
        "line 2",
        "try adding n > 0",
        "Lean confirmed counterexample",
    ]
    assert cli.refutation_lines(full) == _cli_report.refutation_lines(full)

    # Empty counterexample is omitted; bare refutation gets fallback message
    empty_cx = Fact(
        id="claim:demo.closed@2",
        kind="claim",
        statement="|- 1 == 2",
        status=Status.REFUTED,
        where="demo.py:2",
        owner="closed",
        provenance={"counterexample": {}},
    )
    assert _cli_report.refutation_lines(empty_cx) == ["no witness recorded"]

    declined = Fact(
        id="claim:demo.open@3",
        kind="claim",
        statement="x : Real |- x == x",
        status=Status.ASSUMED,
        where="demo.py:3",
        owner="open",
        provenance={"declined": ["oracle-a: out of fragment\nmore detail", "  ", "oracle-b: skip"]},
    )
    assert _cli_report.decline_lines(declined) == [
        "oracle-a: out of fragment",
        "more detail",
        "oracle-b: skip",
    ]
    assert _cli_report.decline_lines(empty_cx) == []


def test_strict_unproved_classification() -> None:
    """``_strict_unproved`` flags unproved claims and assumed readings/conditions, not proved."""
    proved = Fact(id="c1", kind="claim", statement="s1", status=Status.PROVED, owner="p")
    certified = Fact(id="c2", kind="claim", statement="s2", status=Status.CERTIFIED, owner="c")
    refuted = Fact(id="c3", kind="claim", statement="s3", status=Status.REFUTED, owner="r")
    tested_claim = Fact(id="c4", kind="claim", statement="s4", status=Status.TESTED, owner="t")
    assumed_claim = Fact(id="c5", kind="claim", statement="s5", status=Status.ASSUMED, owner="a")
    tested_cond = Fact(id="d1", kind="condition", statement="s6", status=Status.TESTED, owner="cd")
    assumed_cond = Fact(
        id="d2", kind="condition", statement="s7", status=Status.ASSUMED, owner="ca"
    )
    tested_read = Fact(id="f1", kind="faithful", statement="s8", status=Status.TESTED, owner="fr")
    assumed_read = Fact(
        id="f2", kind="faithful", statement="s9", status=Status.ASSUMED, owner="fa"
    )
    ledger = Ledger(
        [
            proved,
            certified,
            refuted,
            tested_claim,
            assumed_claim,
            tested_cond,
            assumed_cond,
            tested_read,
            assumed_read,
        ]
    )
    assert [f.id for f in _cli_report._strict_unproved(ledger)] == ["c4", "c5", "d2", "f2"]


def test_wrapped_and_named_apart_parity() -> None:
    """``_wrapped`` breaks long theorem signatures and ``_named_apart`` disambiguates names."""
    long_line = (
        "theorem Lanky.big (a : Int) (b : Int) (h0 : a >= 0) (h1 : b >= 0) "
        "(h2 : a + b >= 0) : a + b = b + a := by omega"
    )
    wrapped = _cli_report._wrapped(long_line, width=60)
    assert wrapped.splitlines() == [
        "theorem Lanky.big",
        "    (a : Int)",
        "    (b : Int)",
        "    (h0 : a >= 0)",
        "    (h1 : b >= 0)",
        "    (h2 : a + b >= 0)",
        "    : a + b = b + a := by omega",
    ]
    short_line = "theorem Lanky.ok (n : Int) : n = n := rfl"
    assert _cli_report._wrapped(short_line, width=100) == short_line

    bodies = [
        [
            "    theorem Lanky.«fun» (n : Int) : n = n := rfl",
            "    #print axioms _root_.Lanky.«fun»",
        ],
        [
            "    theorem Lanky.«fun» (n : Int) : n = n := rfl",
            "    theorem Lanky.«fun».as_cited : True := trivial",
            "    #print axioms _root_.Lanky.«fun»",
        ],
    ]
    apart = _cli_report._named_apart(bodies)
    assert apart[0] == bodies[0]
    assert apart[1] == [
        "    theorem Lanky.«fun_2» (n : Int) : n = n := rfl",
        "    theorem Lanky.«fun_2».as_cited : True := trivial",
        "    #print axioms _root_.Lanky.«fun_2»",
    ]


def test_report_lean_and_auxiliary_reports(capsys: pytest.CaptureFixture[str]) -> None:
    """``report_lean``, ``report_unproved``, ``report_raised``, ``report_refused``, and
    ``report_written`` render expected terminal blocks cleanly."""
    proved = Fact(
        id="claim:demo.ok@1",
        kind="claim",
        statement="n : Nat |- n == n",
        status=Status.PROVED,
        decided_by="lean",
        where="demo.py:1",
        owner="ok",
        provenance={
            "lean_source": "theorem Lanky.ok (n : Int) : n = n := rfl",
            "tactic": "rfl",
            "lean_parts": [{"name": "main", "proved": True, "cached": True}],
        },
    )
    unproved = Fact(
        id="claim:demo.miss@2",
        kind="claim",
        statement="x : Real |- x == x",
        status=Status.TESTED,
        decided_by="property-test",
        where="demo.py:2",
        owner="miss",
        provenance={
            "lean_declined": "needs Mathlib",
            "raised": ["sympy raised ValueError: cannot simplify"],
            "tactic_refused": {"reason": "forbidden #exit", "fix": "remove #exit"},
            "proof": {
                "closed": "holes",
                "where": "demo.py:3-5",
                "holes": ["demo.py:4"],
            },
        },
    )
    ledger = Ledger([proved, unproved])

    _cli_report.report_lean(ledger)
    out_lean = capsys.readouterr().out
    assert "LEAN ok at demo.py:1" in out_lean
    assert "proved by Lean (rfl)" in out_lean
    assert "its one part was read from the proof cache" in out_lean
    assert "theorem Lanky.ok" in out_lean

    _cli_report.report_lean(ledger, text="does_not_match")
    out_empty = capsys.readouterr().out
    assert "LEAN no row has a Lean form among those matching 'does_not_match'" in out_empty

    _cli_report.report_unproved(ledger, verbose=True)
    out_unproved = capsys.readouterr().out
    assert "NOT PROVED miss at demo.py:2" in out_unproved
    assert "property-test tested it; Lean was not asked: needs Mathlib" in out_unproved

    _cli_report.report_raised(ledger)
    out_raised = capsys.readouterr().out
    assert "RAISED miss at demo.py:2" in out_raised
    assert "sympy raised ValueError: cannot simplify" in out_raised

    assert _cli_report.report_refused(ledger) is True
    out_refused = capsys.readouterr().out
    assert "REFUSED miss at demo.py:2: forbidden #exit." in out_refused
    assert "Fix: remove #exit." in out_refused

    assert _cli_report.report_written(ledger) is False
    out_written = capsys.readouterr().out
    assert "LEFT OPEN miss at demo.py:2" in out_written
    assert "demo.py:4 (by(...))" in out_written


def test_report_citations_declines_hypotheses_unresolved_and_duplicates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Extracted section reporters match ``CheckVerb`` staticmethod behavior."""
    cited = Fact(
        id="axiom:demo.ax@1",
        kind="axiom",
        statement="n : Nat |- n >= 0",
        status=Status.ASSUMED,
        where="demo.py:1",
        owner="ax",
        provenance={"cite": "Standard ref\nSection 2"},
    )
    declined = Fact(
        id="claim:demo.dec@2",
        kind="claim",
        statement="x : Real |- x >= 0",
        status=Status.ASSUMED,
        where="demo.py:2",
        owner="dec",
        rests_on=("claim:other.missing@9",),
        provenance={
            "declined": "custom-oracle: outside fragment",
            "duplicate_claims": ["x : Real |- x > 0"],
        },
    )
    vacuous = Fact(
        id="claim:demo.vac@3",
        kind="claim",
        statement="n : Nat | n < 0 |- n == 0",
        status=Status.PROVED,
        where="demo.py:3",
        owner="vac",
        provenance={
            "vacuous": "hypotheses are inconsistent",
            "unsatisfied": "hypotheses never satisfied in 50 draws",
        },
    )
    ledger = Ledger([cited, declined, vacuous])

    cli.CheckVerb._report_citations(ledger)
    out = capsys.readouterr().out
    assert "CITED ax at demo.py:1: Standard ref" in out
    assert "  Section 2" in out

    cli.CheckVerb._report_declines(ledger)
    out = capsys.readouterr().out
    assert "DECLINED dec at demo.py:2" in out
    assert "  custom-oracle: outside fragment" in out

    assert cli.CheckVerb._report_hypotheses(ledger) is True
    out = capsys.readouterr().out
    assert "VACUOUS vac at demo.py:3" in out
    assert "hypotheses are inconsistent, so the goal is never at stake" in out

    cli.CheckVerb._report_unresolved(ledger)
    out = capsys.readouterr().out
    assert "UNRESOLVED dec at demo.py:2: rests on claim:other.missing@9" in out

    assert cli.CheckVerb._report_duplicates(ledger) is True
    out = capsys.readouterr().out
    assert "DUPLICATE dec at demo.py:2: 2 claims have the id claim:demo.dec@2" in out
    assert "not checked: x : Real |- x > 0" in out


# }}}
