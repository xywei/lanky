"""Tests for DevEx quick wins: Lean errors, explain suggestions, CLI flags, lanky.check, docs."""
# ruff: noqa: F821

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import lanky
from lanky import Fin, Fn, Int, Nat, Real, claim
from lanky.check import check_path, establish
from lanky.cli import CheckVerb, main, report_lean
from lanky.explain import explain_fact, explain_file, suggest_missing_hypotheses
from lanky.ledger import Fact, Ledger, Status
from lanky.proofs.driver import _failed
from lanky.proofs.report import read as read_proof_report
from lanky.terms import SymbolicBoolError, Var

# {{{ 1. Lean error messages on failed written proofs


def test_proof_report_includes_one_line_lean_error_summary() -> None:
    """``proofs.report.read`` includes a concise 1-line Lean error summary on lean failures."""
    proof = SimpleNamespace(theorem=SimpleNamespace(__name__="demo"), claim=None, path="demo.py")
    command = SimpleNamespace(
        declared="Lanky.demo",
        audited=("Lanky.demo",),
        origin_at=lambda line, col: None,
    )
    record = {
        "messages": [
            {
                "severity": "error",
                "line": 12,
                "column": 4,
                "data": "unknown identifier 'foo_bar'\nadditional detail line",
            }
        ],
        "sorries": [],
    }
    closed, failures = read_proof_report(proof, command, record)
    assert not closed
    assert len(failures) == 1
    assert any("Lean said: unknown identifier 'foo_bar'" in line for line in failures[0].lines)
    assert any("--show-lean" in line for line in failures[0].lines)


def test_show_lean_prints_lean_error_messages_for_failed_written_proof(capsys) -> None:
    """``--show-lean`` prints ``record['messages']`` recorded on a failed written proof."""
    fact = Fact(
        id="claim:demo.bad_proof@5",
        kind="claim",
        statement="n : Nat |- n == n + 1",
        status=Status.ASSUMED,
        where="demo.py:5",
        owner="bad_proof",
    )
    command = SimpleNamespace(
        summary="1 step",
        mathlib=False,
        source="theorem Lanky.bad_proof (n : Int) : n = n + 1 := by\n  omega",
    )
    record = {
        "messages": [
            {
                "severity": "error",
                "line": 2,
                "column": 2,
                "data": (
                    "omega could not prove the goal:\n"
                    "a possible counterexample may satisfy the constraints"
                ),
            },
            {
                "severity": "info",
                "line": 3,
                "column": 0,
                "data": "'Lanky.bad_proof' depends on axioms: [propext]",
            },
        ]
    }
    failed_fact = _failed(fact, "demo.py:6-7", command, [], "demo.py", record=record)
    assert "messages" in failed_fact.provenance["proof"]
    assert len(failed_fact.provenance["proof"]["messages"]) == 1

    ledger = Ledger()
    ledger.add(failed_fact)
    report_lean(ledger)
    out = capsys.readouterr().out
    assert "its written proof, demo.py:6-7, not accepted by Lean" in out
    assert "Lean error (line 2:2): omega could not prove the goal:" in out
    assert "a possible counterexample may satisfy the constraints" in out
    assert "theorem Lanky.bad_proof" in out


# }}}


# {{{ 2. explain.py conjunction syntax & @condition suggestions


def test_explain_surfaces_condition_suggestions_from_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``provenance['suggestion']`` from ``@condition`` matching surfaces in ``suggestions``."""
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")
    path = tmp_path / "cfl_demo.py"
    path.write_text(
        """\
from __future__ import annotations

from lanky import Real, claim, condition


@condition
def cfl(nu: Real, stable: (0 <= nu) & (nu <= 1)):
    '''CFL stability.'''


@claim
def upwind(nu: Real, u0: Real, u1: Real) -> (
    min(u0, u1) <= u1 - nu * (u1 - u0)
) & (u1 - nu * (u1 - u0) <= max(u0, u1)):
    '''Bounded under CFL.'''
""",
        encoding="utf-8",
    )
    explanations = explain_file(path, fact="upwind")
    assert len(explanations) == 1
    exp = explanations[0]
    assert exp.state == "REFUTED"
    cond_suggs = [s for s in exp.suggestions if s.kind == "condition"]
    assert cond_suggs, exp.suggestions
    assert "with cfl as" in cond_suggs[0].fix
    rendered = exp.render()
    assert "[condition]" in rendered
    assert "with cfl as" in rendered


def test_explain_unbounded_index_uses_valid_lanky_conjunction() -> None:
    """``unbounded_index`` suggestions use ``(0 <= idx[i]) & (idx[i] < m)``."""

    @claim
    def bad_gather(
        n: Nat, m: Nat, idx: Fn[Fin[n], Int], arr: Fn[Fin[m], Real]
    ) -> all(arr[idx[i]] == arr[idx[i]] for i in Fin[n]):
        """Unbounded index family."""

    suggs = suggest_missing_hypotheses(bad_gather)
    unbounded = [s for s in suggs if s.kind == "unbounded_index"]
    assert len(unbounded) == 1
    assert "(0 <= idx[i]) & (idx[i] < m)" in unbounded[0].expression
    assert "(0 <= idx[i]) & (idx[i] < m)" in unbounded[0].fix
    assert "0 <= idx[i] < m" not in unbounded[0].fix


def test_explain_normalizes_fin_parentheses_in_sequent_fallback() -> None:
    """Fallback ``sequent['variables']`` normalizes ``Fin(n)`` to Python ``Fin[n]``."""
    fact = Fact(
        id="claim:demo.no_term@4",
        kind="claim",
        statement="n : Nat, a : Fn[Fin(n + 1), Real] |- a[0] == a[0]",
        term=None,
        status=Status.ASSUMED,
        where="demo.py:4",
        owner="no_term",
        provenance={
            "sequent": {
                "variables": "n : Nat, a : Fn[Fin(n + 1), Real]",
                "goal": "a[0] == a[0]",
            }
        },
    )
    exp = explain_fact(fact)
    sorts = {p.name: p.sort for p in exp.parameters}
    assert sorts["a"] == "Fn[Fin[n + 1], Real]"
    # Custom/plugin sort objects whose __str__ prints Fin(n) are normalized too.
    from lanky.explain import _format_sort

    class _CustomSort:
        def __str__(self) -> str:
            return "Tile[Fin(n), Fin(m + 1)]"

    assert _format_sort(_CustomSort()) == "Tile[Fin[n], Fin[m + 1]]"


# }}}


# {{{ 3. Unified lanky check & lanky explain CLI ergonomics


TWO_CLAIMS = """\
from __future__ import annotations

from lanky import Fin, Nat, claim


@claim
def alpha_claim(n: Nat) -> n + 0 == n:
    '''First claim.'''


@claim
def beta_claim(n: Nat) -> n + 1 == n:
    '''Second (false) claim.'''
"""


def test_check_k_filters_before_oracle_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """``lanky check -k`` filters claims before ``establish`` is ever called."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    dispatched: list[str] = []
    real_establish = establish

    def spy_establish(fact: Fact, verbose: bool = False) -> Fact:
        dispatched.append(fact.owner)
        return real_establish(fact, verbose=verbose)

    import lanky.check as check_module

    monkeypatch.setattr(check_module, "establish", spy_establish)
    code = main(["check", "--table", str(path), "-k", "alpha", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 0
    assert "alpha_claim" in out
    assert "beta_claim" not in out
    assert "alpha_claim" in dispatched
    assert "beta_claim" not in dispatched


def test_check_explain_reuses_already_computed_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """``lanky check --explain`` explains failing/open facts without re-checking the file."""
    path = tmp_path / "two.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")

    calls = 0
    real_check_path = check_path

    def counting_check_path(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_check_path(*args, **kwargs)

    monkeypatch.setattr("lanky.cli.check_path", counting_check_path)
    code = main(["check", "--table", str(path), "--explain", "--no-lean"])
    out = capsys.readouterr().out
    assert code == 1
    assert calls == 1
    assert "EXPLAIN [REFUTED] beta_claim" in out


def test_check_no_lean_and_no_cas_restore_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """``--no-lean`` and ``--no-cas`` disable the oracles cleanly and restore ``os.environ``."""
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.delenv("LANKY_CAS_DISABLE", raising=False)
    path = tmp_path / "ok.py"
    path.write_text(
        """\
from __future__ import annotations

from lanky import Nat, claim


@claim
def ok_add(n: Nat) -> n + 0 == n:
    '''Trivial identity.'''
""",
        encoding="utf-8",
    )
    code = main(["check", "--table", str(path), "--no-lean", "--no-cas", "--verbose"])
    out = capsys.readouterr().out
    assert code == 0
    assert "disabled by LANKY_LEAN_DISABLE" in out
    assert "disabled by LANKY_CAS_DISABLE" in out
    assert "LANKY_LEAN_DISABLE" not in os.environ
    assert "LANKY_CAS_DISABLE" not in os.environ


def test_check_strict_exits_nonzero_on_unproved_and_zero_on_proved(capsys) -> None:
    """``--strict`` fails on ``assumed``/``tested`` claims and passes when claims are ``proved``."""
    unproved_ledger = Ledger()
    unproved_ledger.add(
        Fact(
            id="claim:demo.open@1",
            kind="claim",
            statement="n : Nat |- n >= 0",
            status=Status.ASSUMED,
            where="demo.py:1",
            owner="open",
        )
    )
    assert CheckVerb._report(unproved_ledger, strict=True) is True
    assert "STRICT:" in capsys.readouterr().out

    proved_ledger = Ledger()
    proved_ledger.add(
        Fact(
            id="cond:demo.cfl@1",
            kind="condition",
            statement="can hold: x : Real | x >= 0",
            status=Status.TESTED,
            decided_by="property-test",
            where="demo.py:1",
            owner="cfl",
        )
    )
    proved_ledger.add(
        Fact(
            id="claim:demo.ok@5",
            kind="claim",
            statement="n : Nat |- n >= 0",
            status=Status.PROVED,
            decided_by="lean",
            rests_on=("faithful:claim:demo.ok@5",),
            where="demo.py:5",
            owner="ok",
        )
    )
    proved_ledger.add(
        Fact(
            id="faithful:claim:demo.ok@5",
            kind="faithful",
            statement="the term computes what the annotations compute",
            status=Status.TESTED,
            decided_by="python",
            where="demo.py:5",
            owner="ok",
        )
    )
    assert CheckVerb._report(proved_ledger, strict=True) is False
    assert "STRICT:" not in capsys.readouterr().out


def test_check_strict_cli_flag_fails_without_lean(tmp_path: Path, capsys) -> None:
    """``lanky check --no-lean --strict`` returns exit code 1 for tested-only claims."""
    path = tmp_path / "strict_demo.py"
    path.write_text(
        """\
from __future__ import annotations

from lanky import Nat, claim


@claim
def id_add(n: Nat) -> n + 0 == n:
    '''Add zero.'''
""",
        encoding="utf-8",
    )
    assert main(["check", "--table", str(path), "--no-lean"]) == 0
    capsys.readouterr()
    assert main(["check", "--table", str(path), "--no-lean", "--strict"]) == 1
    assert "STRICT:" in capsys.readouterr().out


def test_explain_accepts_multiple_files(tmp_path: Path, capsys) -> None:
    """``lanky explain FILE...`` accepts multiple files in text and JSON modes."""
    f1 = tmp_path / "first.py"
    f2 = tmp_path / "second.py"
    f1.write_text(
        """\
from __future__ import annotations

from lanky import Nat, claim


@claim
def first_ok(n: Nat) -> n + 0 == n:
    '''First.'''
""",
        encoding="utf-8",
    )
    f2.write_text(
        """\
from __future__ import annotations

from lanky import Nat, claim


@claim
def second_bad(n: Nat) -> n + 1 == n:
    '''Second.'''
""",
        encoding="utf-8",
    )

    code = main(["explain", str(f1), str(f2), "--no-lean"])
    out = capsys.readouterr().out
    assert code == 1
    assert f"==> {f1} <==" in out
    assert f"==> {f2} <==" in out
    assert "EXPLAIN [OPEN] first_ok" in out
    assert "EXPLAIN [REFUTED] second_bad" in out

    code_json = main(["explain", str(f1), str(f2), "--no-lean", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert code_json == 1
    assert [entry["owner"] for entry in payload] == ["first_ok", "second_bad"]


# }}}


# {{{ 4. Programmatic lanky.check, __all__ cleanup, SymbolicBoolError


def test_programmatic_lanky_check_single_sequence_and_path(tmp_path: Path) -> None:
    """``lanky.check`` accepts a Claim, a sequence of Claims/Conditions, or a Path/str."""

    @claim
    def add_zero(n: Nat) -> n + 0 == n:
        """Add zero."""

    @claim
    def bad_inc(n: Nat) -> n + 1 == n:
        """False claim."""

    single = lanky.check(add_zero, no_lean=True, no_cas=True)
    assert isinstance(single, Ledger)
    assert add_zero.fact_id in single
    assert single[add_zero.fact_id].status is Status.DECIDED
    assert single[add_zero.fact_id].provenance.get("faithful") in single

    seq = lanky.check([add_zero, bad_inc], no_lean=True, no_cas=True)
    assert seq[add_zero.fact_id].status is Status.DECIDED
    assert seq[bad_inc.fact_id].status is Status.REFUTED

    path = tmp_path / "prog.py"
    path.write_text(TWO_CLAIMS, encoding="utf-8")
    by_path = lanky.check(path, no_lean=True, fact_filter="alpha")
    assert any(f.owner == "alpha_claim" for f in by_path)
    assert not any(f.owner == "beta_claim" for f in by_path)

    by_str = lanky.check(str(path), no_lean=True, fact_filter="alpha")
    assert any(f.owner == "alpha_claim" for f in by_str)

    with pytest.raises(TypeError, match=r"lanky\.check\(\) cannot check int"):
        lanky.check(123)


def test_lanky_all_cleanup_and_removed_forms() -> None:
    """``check`` is in ``__all__``; 0.5 ``theorem``/``axiom`` shims are removed."""
    assert "check" in lanky.__all__
    assert callable(lanky.check)
    assert "theorem" not in lanky.__all__
    assert "axiom" not in lanky.__all__
    assert not hasattr(lanky, "theorem")
    assert not hasattr(lanky, "axiom")


def test_symbolic_bool_error_uses_claim_terminology() -> None:
    """``SymbolicBoolError`` references ``@claim`` instead of stale ``Theorem.__call__``."""
    x = Var("x")
    with pytest.raises(SymbolicBoolError) as raised:
        bool(x > 0)
    message = str(raised.value)
    assert "@claim" in message
    assert "Theorem.__call__" not in message
    assert "Theorem.test" not in message


# }}}


# {{{ 5. README snippet and examples/gauss.py sanity


def test_readme_upwind_snippet_is_copy_paste_runnable() -> None:
    """The upwind file in ``README.md`` executes standalone without errors."""
    root = Path(__file__).resolve().parent.parent
    text = (root / "README.md").read_text(encoding="utf-8")
    start = text.index("```python\n", text.index("`upwind.py`")) + len("```python\n")
    end = text.index("\n```", start)
    snippet = text[start:end]
    ns: dict[str, object] = {}
    exec(compile(snippet, "<readme>", "exec"), ns)
    assert "no_new_extremum" in ns
    ledger = lanky.check(ns["no_new_extremum"], no_lean=True, no_cas=True)
    assert any(f.owner == "no_new_extremum" and f.status is Status.TESTED for f in ledger)


def test_gauss_example_preserves_lines_and_fixes_docstring() -> None:
    """``examples/gauss.py`` preserves lines 31/39 and removes the false docstring claim."""
    root = Path(__file__).resolve().parent.parent
    lines = (root / "examples" / "gauss.py").read_text(encoding="utf-8").splitlines()
    assert lines[30].strip() == "@claim"  # line 31
    assert lines[38].strip() == "@claim"  # line 39
    assert "never executed by lanky" not in "\n".join(lines)


def test_proof_of_lazily_loads_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    """``oracles.known.proof_of`` lazily calls ``registry.load_entry_points()``."""
    from lanky.oracles.known import proof_of
    from lanky.plugins import registry

    calls = 0

    def spy_load() -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(registry, "load_entry_points", spy_load)
    fact = Fact(id="claim:demo.unknown@1", kind="claim", statement="True", owner="unknown")
    assert proof_of(fact) is None
    assert calls == 1


# }}}
