"""A step left open, ``by(...)``: what it needs, what is known there, and a line to paste.

The file is the written proof of ``docs/proofs.md``, with one closing line or one step
taken out. None of it asks Lean, but for the last test, which pastes the line and has
Lean check the whole proof.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest

from lanky import cli
from lanky.check import check_path
from lanky.ledger import Status

TABLE = '''"""A harmonic table."""
from __future__ import annotations

from lanky import by, claim
from lanky.prelude import Fn, Int, Nat


@claim
def compressed_taylor(
    D: Fn[Nat, Nat, Int],
    R: Fn[Nat, Nat, Int],
    pde: all(D[a + 2, b] + D[a, b + 2] == 0 for a in Nat for b in Nat),
    stored: all(R[a, b] == D[a, b] for a in Nat for b in Nat if a < 2),
    recurrence: all(R[a + 2, b] == -R[a, b + 2] for a in Nat for b in Nat),
) -> all(R[a, b] == D[a, b] for a in Nat for b in Nat):
    """What is stored of a table, reconstructed, is the table."""
    for a, b in compressed_taylor.conclusion.domain:
        if a < 2:
            yield by(FIRST)
        else:
            STEP
            yield by(SECOND)
'''
SECOND = "recurrence, compressed_taylor.conclusion[a - 2, b + 2], pde"


def _write(tmp_path: Path, name: str, first: str = "stored", step: str = "", second=SECOND) -> Path:
    path = tmp_path / f"{name}.py"
    lines = TABLE.replace("FIRST", first).replace("SECOND", second).splitlines()
    path.write_text(
        "\n".join(
            line.replace("STEP", step) for line in lines if step or line.strip() != "STEP"
        )
        + "\n"
    )
    return path


@pytest.fixture()
def no_lean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")


def _step(path: Path) -> tuple:
    ledger = check_path(path)
    (fact,) = [entry for entry in ledger if not entry.is_reading]
    (step,) = fact.provenance["proof"]["open_steps"]
    return ledger, fact, step


def test_an_open_case_says_its_goal_what_is_known_and_what_to_paste(no_lean, tmp_path) -> None:
    path = _write(tmp_path, "open_case", first="...")
    ledger, fact, step = _step(path)
    line = path.read_text().splitlines().index("            yield by(...)") + 1
    assert step["where"] == f"open_case.py:{line}"
    assert step["source"] == "yield by(...)"
    assert step["goal"] == "R[a, b] == D[a, b]"
    assert step["when"] == [["a < 2", f"open_case.py:{line - 1}"]]
    known = dict(step["known"])
    assert known["stored"] == "all(R[a, b] == D[a, b] for a in Nat for b in Nat if a < 2)"
    assert {"pde", "recurrence", "compressed_taylor.conclusion[...]"} <= set(known)
    if find_spec("sympy"):
        assert (step["enough"], step["paste"]) == (True, "yield by(stored[a, b])")
    else:  # nothing here does the algebra, so no line is said to be enough
        assert step["enough"] is False
        assert "stored" in step["paste"]
    assert fact.status is not Status.PROVED
    assert "is not proved: its proof is left open at" in ledger.sentence(fact)


def test_a_case_no_one_fact_closes_gets_a_line_to_start_from(no_lean, tmp_path) -> None:
    _ledger, _fact, step = _step(_write(tmp_path, "open_else", second="..."))
    assert step["enough"] is False
    assert step["goal"] == "R[a, b] == D[a, b]"
    assert [said for said, _ in step["when"]] == ["a >= 2"]
    assert "recurrence" in step["paste"]
    assert "..." not in step["paste"]


def test_an_open_step_keeps_its_own_goal_and_the_steps_before_it(no_lean, tmp_path) -> None:
    step = "assert R[a, b] == -R[a - 2, b + 2], by(...)"
    _ledger, _fact, found = _step(_write(tmp_path, "open_step", step=step))
    assert found["goal"] == "R[a, b] == -R[a - 2, b + 2]"
    assert found["paste"].startswith("assert R[a, b] == -R[a - 2, b + 2], by(")
    if find_spec("sympy"):
        assert found["paste"].endswith("by(recurrence[a - 2, b])")
        assert found["enough"] is True


def test_the_check_prints_it_and_fails(no_lean, tmp_path, capsys) -> None:
    path = _write(tmp_path, "open_printed", first="...")
    assert cli.main(["check", str(path)]) == 1
    printed = capsys.readouterr().out
    for said in ("LEFT OPEN at open_printed.py:", "It is to show, when a < 2", "Known here:",
                 "    yield by("):
        assert said in printed, printed
    assert cli.main(["check", "--table", str(path)]) == 1
    assert "Known here:" in capsys.readouterr().out
    assert cli.main(["check", "--strict", str(path)]) == 1
    assert "not proved: compressed_taylor" in capsys.readouterr().out


def test_a_claim_the_ladder_proves_still_has_its_open_step(tmp_path, capsys, monkeypatch) -> None:
    """Another proof of the claim does not finish the one that is written."""
    from lanky.ledger import Fact, Ledger

    fact = Fact(
        id="claim:m.f@1",
        kind="claim",
        statement="n == n",
        status=Status.PROVED,
        decided_by="lean",
        where="m.py:1",
        owner="f",
        provenance={"proof": {"closed": None, "holes": ["m.py:4"], "open_steps": []}},
    )
    ledger = Ledger([fact])
    assert "but the proof written here is left open at m.py:4" in ledger.sentence(fact)
    assert cli._failed(ledger)
    assert cli._strict_unproved(ledger) == [fact]


def test_a_false_claim_gets_its_counterexample_and_no_line_to_paste(
    no_lean, tmp_path, capsys
) -> None:
    path = tmp_path / "false_open.py"
    path.write_text(
        "from __future__ import annotations\nfrom lanky import by, claim\n"
        "from lanky.prelude import Int\n\n\n@claim\n"
        "def squares(n: Int) -> n * n == n:\n    assert n == 1, by(...)\n    return by()\n"
    )
    assert cli.main(["check", str(path)]) == 1
    printed = capsys.readouterr().out
    assert "squares is false" in printed
    assert "LEFT OPEN" not in printed


def test_lean_accepts_the_proof_once_the_line_is_pasted(tmp_path, monkeypatch) -> None:
    pytest.importorskip("sympy")
    import os

    from lanky.oracles.lean import LeanOracle

    available, reason = LeanOracle().availability()
    if not available:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"Lean was promised and is not available: {reason}")
        pytest.skip(reason)
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", str(tmp_path / "answers"))
    _ledger, fact, step = _step(_write(tmp_path, "pasted_open", first="..."))
    assert fact.provenance["proof"]["closed"] == "holes"
    assert fact.status is not Status.PROVED
    inside = step["paste"].removeprefix("yield by(").removesuffix(")")
    ledger = check_path(_write(tmp_path, "pasted_closed", first=inside))
    (proved,) = [entry for entry in ledger if not entry.is_reading]
    assert proved.status is Status.PROVED
    assert proved.provenance["proof"]["closed"] is True
