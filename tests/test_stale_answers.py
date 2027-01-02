"""No kept answer stands for a statement, a Lean or a file other than the one it is of.

Each test makes an answer, changes one thing it depends on and asks again. What it must
not get is the old answer.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from lanky import mathlib
from lanky.backends.lean import cache as lean_cache
from lanky.check import check_path, import_path
from lanky.ledger import Fact, Status
from lanky.oracles.lean import LeanOracle, LeanSession, ProofCache
from lanky.prelude import Int, Real
from lanky.sources import SourceChanged
from lanky.terms import Forall, Var

n, k = Var("n"), Var("k")


# {{{ Lean's answers


class Lean:
    """Stands for Lean: answers what a test says it does, and counts what it was asked."""

    def __init__(self) -> None:
        self.accepts = True
        self.asked: list[str] = []

    def answer(self, source: str) -> tuple[bool, str, bool]:
        self.asked.append(source)
        return self.accepts, "" if self.accepts else "no", True


@pytest.fixture
def lean(monkeypatch: pytest.MonkeyPatch) -> Lean:
    """A Lean that proves everything until ``accepts`` is set to ``False``."""
    made = Lean()
    monkeypatch.setenv("LANKY_LEAN_VERSION", "v0.0.0-test")
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    monkeypatch.setattr(LeanOracle, "availability", lambda self: (True, ""))

    def ready(session: LeanSession) -> bool:
        session.server = session.server or object()
        session.version = os.environ["LANKY_LEAN_VERSION"]
        return True

    monkeypatch.setattr(LeanSession, "ready", ready)
    monkeypatch.setattr(
        LeanSession, "answer", lambda self, source, until=None: made.answer(source)
    )
    return made


@pytest.fixture
def check(tmp_path: Path, lean: Lean) -> Any:
    """Ask a new oracle, as a new process would, about a claim named ``succ``."""
    from lanky.backends.lean import session as sessions

    def ask(term: Any) -> Fact:
        sessions._SHARED.clear()
        oracle = LeanOracle()
        oracle.proofs = ProofCache(str(tmp_path / "proofs"))
        return oracle.establish(
            Fact(id="succ", kind="claim", statement="succ", term=term, owner="succ")
        )

    yield ask
    sessions._SHARED.clear()


TRUE = Forall(((n, Int),), n + 1 > n, n >= 0)


def test_the_same_claim_is_read_back(check, lean: Lean) -> None:
    """The control: with nothing changed, the kept answer is used."""
    assert check(TRUE).status is Status.PROVED
    lean.accepts = False
    asked = len(lean.asked)
    assert check(TRUE).status is Status.PROVED
    assert len(lean.asked) == asked


@pytest.mark.parametrize(
    "changed",
    [
        pytest.param(Forall(((n, Int),), n + 1 > n + 1, n >= 0), id="the goal"),
        pytest.param(Forall(((n, Int),), n + 1 > n, n >= 1), id="a hypothesis"),
        pytest.param(Forall(((n, Int),), n + 1 > n), id="no hypothesis"),
        pytest.param(Forall(((n, Int), (k, Int)), n + 1 > n, n >= 0), id="a variable more"),
        pytest.param(Forall(((k, Int),), k + 1 > k, k >= 0), id="a variable's name"),
    ],
)
def test_a_changed_claim_is_asked_again(check, lean: Lean, changed: Any) -> None:
    assert check(TRUE).status is Status.PROVED
    lean.accepts = False
    assert check(changed).status is not Status.PROVED


def test_another_lean_is_asked_again(check, lean: Lean, monkeypatch) -> None:
    assert check(TRUE).status is Status.PROVED
    lean.accepts = False
    monkeypatch.setenv("LANKY_LEAN_VERSION", "v0.0.1-test")
    assert check(TRUE).status is not Status.PROVED


def test_an_answer_judged_by_other_code_is_asked_again(check, lean: Lean, monkeypatch) -> None:
    """The cache keeps a verdict, so a correction to the audit must not inherit it."""
    assert check(TRUE).status is Status.PROVED
    lean.accepts = False
    monkeypatch.setattr(lean_cache, "_JUDGE", "the audit, corrected")
    assert check(TRUE).status is not Status.PROVED


def test_the_judge_is_the_code_of_the_audit(monkeypatch, tmp_path: Path) -> None:
    corrected = tmp_path / "audit.py"
    corrected.write_bytes(Path(lean_cache.audit.__file__).read_bytes() + b"\n# corrected\n")
    monkeypatch.setattr(lean_cache.audit, "__file__", str(corrected))
    assert lean_cache._judge() != lean_cache._JUDGE


@pytest.mark.parametrize("closed", ["false", "true", 1, None])
def test_only_true_reads_as_closed(tmp_path: Path, closed: Any) -> None:
    """A record another program wrote is no proof where it does not say ``true``."""
    kept = ProofCache(str(tmp_path))
    kept.put("v", "theorem t : True := trivial", True, "")
    (path,) = tmp_path.rglob("*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "closed": closed}))
    assert kept.get("v", "theorem t : True := trivial") == (False, "")


# }}}


# {{{ Mathlib


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """The files of a Mathlib project that its answers are kept under."""
    made = tmp_path / "mathlib"
    build = made / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean"
    build.mkdir(parents=True)
    (build / "Mathlib.trace").write_text('{"depHash": "1"}')
    (made / "lean-toolchain").write_text("leanprover/lean4:v4.29.1\n")
    pin = {"packages": [{"name": "mathlib", "inputRev": "v4.29.1", "rev": "abc"}]}
    (made / "lake-manifest.json").write_text(json.dumps(pin))
    return made


def _edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


CHANGES = {
    "the Lean version": ("lean-toolchain", "v4.29.1", "v4.30.0"),
    "another Lean of that version": ("lean-toolchain", "leanprover/", "someone/"),
    "the Mathlib commit": ("lake-manifest.json", "abc", "abd"),
    # a lemma changed in place and built again keeps the commit
    "the build": (
        ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.trace", '"1"', '"2"',
    ),
}


@pytest.mark.parametrize("change", CHANGES.values(), ids=CHANGES)
def test_another_mathlib_has_another_key(project: Path, change: tuple[str, str, str]) -> None:
    before = mathlib.build_key(project)
    assert before is not None
    name, old, new = change
    _edit(project / name, old, new)
    assert mathlib.build_key(project) not in (None, before)


class _Server:
    """A REPL that imports Mathlib; ``during`` runs while it does."""

    def __init__(self, during: Any = None) -> None:
        self.during = during

    def run(self, command: Any, timeout: float) -> Any:
        if self.during is not None:
            self.during()
        return type("Response", (), {"env": 1, "messages": ()})()


def _imported(project: Path, server: _Server) -> LeanSession:
    pytest.importorskip("lean_interact")
    session = LeanSession(mathlib=str(project))
    session.server = server
    assert session._import_mathlib()
    return session


def test_an_answer_is_kept_for_the_mathlib_that_gave_it(project: Path) -> None:
    """A project moved to another Mathlib while Lean runs: Lean still answers from the old."""
    session = _imported(project, _Server())
    old = mathlib.build_key(project)
    _edit(project / "lake-manifest.json", "abc", "abd")
    assert LeanOracle._answer_key(session) == old != mathlib.build_key(project)


def test_an_answer_of_a_mathlib_changed_during_its_import_is_not_kept(project: Path) -> None:
    def rebuild() -> None:
        trace = next(project.rglob("Mathlib.trace"))
        trace.write_text(trace.read_text() + " ")

    assert LeanOracle._answer_key(_imported(project, _Server(rebuild))) is None


def test_a_claim_about_reals_is_asked_again_of_another_build(
    project: Path, check, lean: Lean, monkeypatch
) -> None:
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(project))
    x = Var("x")
    claim = Forall(((x, Real),), x * x >= 0)
    assert check(claim).status is Status.PROVED
    lean.accepts = False
    assert check(claim).status is Status.PROVED
    _edit(next(project.rglob("Mathlib.trace")), '"1"', '"2"')
    assert check(claim).status is not Status.PROVED


# }}}


# {{{ files


HOLDS = (
    "from __future__ import annotations\n\n"
    "from lanky import claim\nfrom lanky.prelude import Nat\n\n"
)
SUCC = HOLDS + "@claim\ndef succ(n: Nat) -> n + 1 > n + 0: ...\n"
#: False, and as long as ``SUCC``.
WRONG = SUCC.replace("> n + 0", "> n + 1")


def _put(path: Path, text: str) -> None:
    """Write ``text`` with the time an earlier write had, as two writes in a second do."""
    path.write_text(text, encoding="utf-8")
    os.utime(path, (1_700_000_000, 1_700_000_000))


def _status(path: Path) -> Status:
    (fact,) = [fact for fact in check_path(path) if not fact.is_reading]
    return fact.status


def _with_bytecode(monkeypatch) -> None:
    monkeypatch.setattr(sys, "dont_write_bytecode", False)


def test_an_edit_python_does_not_notice_is_checked(tmp_path: Path, monkeypatch) -> None:
    """The same length and the same second: Python runs the compiled form of the old text."""
    import py_compile

    _with_bytecode(monkeypatch)
    path = tmp_path / "edited.py"
    _put(path, SUCC)
    py_compile.compile(str(path))
    assert _status(path) is not Status.REFUTED
    _put(path, WRONG)
    assert _status(path) is Status.REFUTED


def test_an_edit_of_an_imported_file_is_checked(tmp_path: Path, monkeypatch) -> None:
    import py_compile

    _with_bytecode(monkeypatch)
    helper = tmp_path / "ra5_shift_by.py"
    _put(helper, "shift = 1\n")
    py_compile.compile(str(helper))
    _put(helper, "shift = 0\n")
    path = tmp_path / "importing.py"
    path.write_text(
        HOLDS + "from ra5_shift_by import shift\n\n"
        "@claim\ndef succ(n: Nat) -> n + shift > n: ...\n"
    )
    try:
        assert _status(path) is Status.REFUTED
    finally:
        sys.modules.pop("ra5_shift_by", None)


def test_an_imported_file_changed_since_it_was_imported_is_said(tmp_path: Path) -> None:
    """A process imports a module once, so a second check would use the old one."""
    helper = tmp_path / "ra5_shift_once.py"
    helper.write_text("shift = 1\n")
    path = tmp_path / "importing.py"
    path.write_text(
        HOLDS + "from ra5_shift_once import shift\n\n"
        "@claim\ndef succ(n: Nat) -> n + shift > n: ...\n"
    )
    try:
        assert _status(path) is not Status.REFUTED
        helper.write_text("shift = 0\n")
        with pytest.raises(SourceChanged, match="ra5_shift_once.py has changed since"):
            check_path(path)
    finally:
        sys.modules.pop("ra5_shift_once", None)


def test_an_imported_link_is_followed(tmp_path: Path) -> None:
    """A link beside the file is one of its files, wherever the text lies."""
    there = tmp_path / "there.py"
    there.write_text("shift = 1\n")
    here = tmp_path / "here"
    here.mkdir()
    (here / "ra5_linked.py").symlink_to(there)
    path = here / "importing.py"
    path.write_text(
        HOLDS + "from ra5_linked import shift\n\n"
        "@claim\ndef succ(n: Nat) -> n + shift > n: ...\n"
    )
    try:
        assert _status(path) is not Status.REFUTED
        there.write_text("shift = 0\n")
        with pytest.raises(SourceChanged, match="ra5_linked.py has changed since"):
            check_path(path)
    finally:
        sys.modules.pop("ra5_linked", None)


@pytest.fixture
def editing(monkeypatch) -> Any:
    """Have a file edited while its facts are being established."""
    import lanky.check as checking

    def during(edit: Any) -> None:
        plain = checking.establish

        def establish(fact: Fact, verbose: bool = False) -> Fact:
            edit()
            return plain(fact, verbose=verbose)

        monkeypatch.setattr(checking, "establish", establish)

    return during


def test_a_file_edited_during_its_check_has_no_answer(tmp_path: Path, editing) -> None:
    path = tmp_path / "moving.py"
    _put(path, SUCC)
    editing(lambda: _put(path, WRONG))
    with pytest.raises(SourceChanged, match="moving.py changed while moving.py was checked"):
        check_path(path)


def test_a_file_removed_during_its_check_has_no_answer(tmp_path: Path, editing) -> None:
    path = tmp_path / "gone.py"
    path.write_text(SUCC)
    editing(lambda: path.unlink(missing_ok=True))
    with pytest.raises(SourceChanged, match="gone.py changed while"):
        check_path(path)


def test_the_command_line_says_so_in_a_sentence(tmp_path: Path, editing, capsys) -> None:
    from lanky.cli import main

    path = tmp_path / "moving.py"
    _put(path, SUCC)
    editing(lambda: _put(path, WRONG))
    assert main(["check", str(path), "--no-lean"]) == 1
    said = capsys.readouterr().out
    assert "there is no answer for it. Check it again" in said
    assert "Traceback" not in said
    assert "succ" not in said


def test_a_file_saved_unchanged_has_its_answer(tmp_path: Path, editing) -> None:
    path = tmp_path / "saved.py"
    path.write_text(SUCC)
    editing(lambda: path.write_text(SUCC))
    assert _status(path) is not Status.REFUTED


def test_a_check_leaves_no_import_hook_and_no_bytecode(tmp_path: Path, monkeypatch) -> None:
    _with_bytecode(monkeypatch)
    before = list(sys.meta_path)
    path = tmp_path / "tidy.py"
    path.write_text(SUCC)
    check_path(path)
    assert sys.meta_path == before
    assert not (tmp_path / "__pycache__").exists()


def test_the_first_check_of_a_process_finds_the_library(tmp_path: Path) -> None:
    """Where Python's library is, is looked up by an import that must not ask for it."""
    import subprocess

    path = tmp_path / "first.py"
    path.write_text(SUCC)
    ran = subprocess.run(
        [sys.executable, "-c", f"from lanky.check import check_path; check_path({str(path)!r})"],
        capture_output=True, text=True, env={**os.environ, "LANKY_LEAN_DISABLE": "1"},
    )
    assert ran.returncode == 0, ran.stderr


def test_an_imported_file_is_imported_from_its_text(tmp_path: Path, monkeypatch) -> None:
    import py_compile

    _with_bytecode(monkeypatch)
    path = tmp_path / "plain.py"
    _put(path, "x = 1\n")
    py_compile.compile(str(path))
    _put(path, "x = 2\n")
    assert import_path(path).x == 2


# }}}


# {{{ certificates


def test_a_certificate_is_not_taken_for_a_changed_obligation() -> None:
    """Its digest is made again from the statement, and not read from the file."""
    from lanky.backends.lean import replay_certificate_in_lean
    from lanky.oracles.egraph import EGraphOracle
    from lanky.proof_ir import Obligation
    from lanky.terms import Comparison

    x, y = Var("x"), Var("y")
    proved = Obligation(
        id="square", params=(("x", Int), ("y", Int)),
        goal=Comparison((x + y) * (x - y), "==", x**2 - y**2),
    )
    certificate = EGraphOracle().prove_obligation(proved)
    wrong = dataclasses.replace(proved, goal=Comparison(x + y, "==", x - y))
    assert wrong.digest() != proved.digest()
    kept = {**wrong.to_dict(), "digest": proved.digest()}
    again = Obligation.from_dict(kept)
    assert again.digest() == wrong.digest()
    with pytest.raises(ValueError):
        replay_certificate_in_lean(certificate, again, check_in_lean=False)


# }}}
