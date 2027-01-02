"""``lanky check --only PREFIX`` and ``--report json``, with no Lean to ask."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import lanky
from lanky import cli, costs
from lanky.check import NoSuchClaim, check_path

FILE = '''"""Three claims, and one that uses another."""
from __future__ import annotations

from lanky import by, claim
from lanky.prelude import Int, Nat


@claim
def double_is_even(n: Nat) -> (2 * n) % 2 == 0:
    """A claim."""


@claim
def double_is_a_sum(n: Int) -> 2 * n == n + n:
    """A claim another one cites."""


@claim
def four_times(n: Int) -> 4 * n == 2 * n + 2 * n:
    """A claim whose written proof cites one."""
    return by(double_is_a_sum)


@claim
def is_false(n: Nat) -> n == n + 1:
    """A false claim."""
'''


@pytest.fixture(autouse=True)
def _no_lean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")


@pytest.fixture()
def file(tmp_path: Path) -> Path:
    path = tmp_path / "several.py"
    path.write_text(FILE)
    return path


def _owners(ledger) -> list[str]:
    return [fact.owner for fact in ledger if not fact.is_reading]


def test_only_checks_the_claims_a_prefix_names(file) -> None:
    assert _owners(check_path(file, only="double")) == ["double_is_even", "double_is_a_sum"]
    ledger = check_path(file, only="is_f")
    assert _owners(ledger) == ["is_false"]
    assert ledger.left_out == ["double_is_even", "double_is_a_sum", "four_times"]


def test_only_keeps_the_claims_a_written_proof_cites(file) -> None:
    whole = {fact.id: fact.status for fact in check_path(file)}
    ledger = check_path(file, only="four")
    assert _owners(ledger) == ["double_is_a_sum", "four_times"]
    assert all(whole[fact.id] is fact.status for fact in ledger)


def test_only_adds_what_an_answer_says_it_rests_on() -> None:
    """The rules a rewrite was decided by are known from the answer, not from its statement."""
    path = Path(__file__).parents[1] / "examples" / "pytential_skie.py"
    ledger = check_path(path, only="laplace_dirichlet_dlp")
    assert set(_owners(ledger)) == {"laplace_dirichlet_dlp", "jump_D", "compact_D"}
    assert "jump_S" in ledger.left_out and "jump_D" not in ledger.left_out
    assert all(entry in ledger for fact in ledger for entry in fact.rests_on)


def test_only_is_a_prefix_of_a_name_and_no_part_of_a_statement(file) -> None:
    with pytest.raises(NoSuchClaim, match="double_is_even, double_is_a_sum, four_times"):
        check_path(file, only="even")
    with pytest.raises(NoSuchClaim):
        check_path(file, only="")


def test_the_command_says_what_it_left_out_and_what_there_is(file, capsys) -> None:
    # the false claim is not checked, so the check passes, and says so
    assert cli.main(["check", "--only", "four", str(file)]) == 0
    printed = capsys.readouterr().out
    assert "--only left 2 other claims out: double_is_even, is_false" in printed
    assert cli.main(["check", "--only", "is_false", str(file)]) == 1
    capsys.readouterr()
    assert cli.main(["check", "--only", "nothing", str(file)]) == 2
    assert "no claim whose name starts with 'nothing'; it has double_is_even" in (
        capsys.readouterr().out
    )


def test_only_over_several_files_and_source_roots(file, tmp_path, capsys) -> None:
    other = tmp_path / "elsewhere" / "other.py"
    other.parent.mkdir()
    other.write_text(FILE.replace("four_times", "five_times"))
    assert cli.main(["check", "--only", "four", str(file), str(other)]) == 0
    printed = capsys.readouterr().out
    assert "other.py has no claim whose name starts with 'four'" in printed
    assert cli.main(["check", "--only", "nothing", str(file), str(other)]) == 2


def test_only_from_python(file) -> None:
    ledger = lanky.check(str(file), only="double_is_e")
    assert _owners(ledger) == ["double_is_even"]


def test_the_cost_report_is_json_and_nothing_else(file, tmp_path, capsys) -> None:
    other = tmp_path / "elsewhere" / "other.py"
    other.parent.mkdir()
    other.write_text("raise RuntimeError('not today')\n")
    assert cli.main(["check", "--report", "json", str(file)]) == 1  # one claim is false
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert report["schema"] == costs.SCHEMA
    assert "is_false is false" in out.err
    assert set(report["limits"]["egraph"]) == {"iterations", "nodes"}
    assert report["limits"]["lean"]["heartbeats_per_attempt"] == 200000
    (entry,) = report["files"]
    claims = entry["claims"]
    assert {claim["claim"] for claim in claims} == {
        "double_is_even", "double_is_a_sum", "four_times", "is_false"
    }
    seconds = [claim["seconds"] for claim in claims]
    assert seconds == sorted(seconds, reverse=True)
    for claim in claims:
        parts = claim["reading_seconds"] + sum(fact["seconds"] for fact in claim["facts"])
        assert claim["seconds"] == pytest.approx(parts, abs=1e-3)
        assert claim["seconds"] <= entry["seconds"] + 1e-3
    (even,) = [claim for claim in claims if claim["claim"] == "double_is_even"]
    (fact,) = [fact for fact in even["facts"] if fact["status"] == "tested" and fact["checkers"]]
    assert fact["checkers"]["property-test"]["samples"] == 200

    assert cli.main(["check", "--report", "json", str(file), str(other)]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [Path(entry["file"]).name for entry in report["files"]] == ["several.py", "other.py"]
    assert "not today" in report["files"][1]["error"]


def test_time_inside_a_checker_is_not_counted_twice() -> None:
    with costs.collecting() as spent:
        with costs.spending(fact="f"):
            with costs.spending("outer"):
                with costs.spending("inner"):
                    costs.count("inner", steps=2)
                costs.count("inner", steps=3)
    used = spent.spent["f"]
    assert used["inner"]["steps"] == 5
    assert set(used) == {"lanky", "outer", "inner"}
    assert all(entry["seconds"] >= 0 for entry in used.values())


def test_nothing_is_measured_unless_it_is_asked_for() -> None:
    with costs.spending("lean", fact="f"):
        costs.count("lean", attempts=1)
    with costs.collecting() as spent:
        costs.count("lean", attempts=1)  # of no fact
    assert spent.spent == {}
