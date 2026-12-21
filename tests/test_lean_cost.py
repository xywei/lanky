"""What Lean costs per part and per process, with what it proves unchanged.

- The proof cache keeps an answer under the declaration's text with the
  declared name taken out, so two parts that state the same thing under two
  names are asked once. Everything else in the text is in the key: a statement
  that differs in one hypothesis is another key, and a record whose kept text
  is not the asked one is not read.
- Linters are switched off in the session's environment, once per REPL, and
  not in the text lanky prints: the replay file reads as before, and a
  ``sorry`` is still caught.
- The memory check reads the REPL's processes from ``/proc``, without walking
  every process on the machine.
- The oracles of a process share its sessions: at most ``LANKY_LEAN_JOBS``
  core REPLs and ``LANKY_LEAN_MATHLIB_JOBS`` (two by default) Mathlib ones,
  however many oracles there are, and :meth:`LeanOracle.close` stops what an
  oracle took, which the next oracle starts again.
- With Mathlib set, a claim of integer arithmetic is tried in core Lean
  first, and goes up Mathlib's ladder only if core Lean does not prove it.
- A row says how its parts were proved, in plain words: by ``omega``, or
  checked at the solver's witness, and how many were read from the proof
  cache.

Each is tested without Lean first, and then against a real Lean, which skips
without one (or fails where ``LANKY_LEAN_TEST_REQUIRED`` promises one). The
seeded wrong facts are ones only Lean can catch: a part mutated to be false,
its decider's verdict left as it was, beside a true sibling whose answer the
cache keeps.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

import lanky.oracles._lean_session as lean_session
import lanky.oracles.lean as lean_module
from lanky import claim as lanky_claim
from lanky import mathlib as mathlib_mode
from lanky.lean import ELABORATION_OPTIONS
from lanky.ledger import Fact, Status
from lanky.obligations import Obligation, Part, attempts, part_statement, theorem_name
from lanky.oracles.lean import LeanOracle, LeanSession, ProofCache, claim_statement
from lanky.prelude import Int, Real
from lanky.terms import Forall, LogicalAnd, Var

n, x, r = Var("n"), Var("x"), Var("r")

VERSION = "v0.0.0-test"


def claim(binders: tuple, hypotheses: list, goal: Any) -> Forall:
    """``∀ binders, hypotheses → goal``, every binder an ``Int``."""
    guard = hypotheses[0] if len(hypotheses) == 1 else LogicalAnd(tuple(hypotheses))
    return Forall(tuple((b, Int) for b in binders), goal, guard)


#: ``0 ≤ x < n`` gives ``x < n + 1``: true.
TRUE = claim((n, x), [n >= 0, x >= 0, x < n], (x >= 0) & (x < n + 1))

#: The same with one hypothesis mutated, ``x < n + 2``: false at ``x = n``.
MUTATED = claim((n, x), [n >= 0, x >= 0, x < n + 2], (x >= 0) & (x < n + 1))


class Stated:
    """A plugin's term that states itself for Lean."""

    def __init__(self, obligation: Obligation) -> None:
        self.obligation = obligation

    def lean_obligation(self) -> Obligation:
        return self.obligation

    def __str__(self) -> str:
        return "a plugin's claim"


def fact_of(obligation: Obligation, owner: str = "kernel") -> Fact:
    """A fact the plugin's solver decided, as isl decides loopty's."""
    return Fact(
        id=f"in-bounds:{owner}@1:S0",
        kind="in-bounds",
        statement="x[i] is in bounds for every instance of S0",
        term=Stated(obligation),
        status=Status.DECIDED,
        decided_by="isl",
        where=f"{owner}.py:1",
        owner=owner,
    )


def source_of(part: Part, owner: str = "kernel") -> str:
    """The declaration of the first attempt at ``part``, as the oracle sends it."""
    statement = part_statement(part, theorem_name(owner, part))
    _how, tactic = attempts(part, statement)[0]
    return statement.source(tactic)


# {{{ the cache key, without Lean


def test_the_cache_reads_an_answer_back_under_another_declared_name(tmp_path) -> None:
    cache = ProofCache(str(tmp_path))
    first = source_of(Part("S0", "x < n + 1", TRUE))
    second = source_of(Part("S1", "x < n + 1", TRUE))
    assert first != second and "Lanky.kernel_S0" in first and "Lanky.kernel_S1" in second
    cache.put(VERSION, first, False, "unsolved goals in Lanky.kernel_S0")
    # Lean's words come back about the theorem that was asked
    assert cache.get(VERSION, second) == (False, "unsolved goals in Lanky.kernel_S1")
    # one record for both, keyed by the version too
    assert len(list(tmp_path.rglob("*.json"))) == 1
    assert cache.get("v0.0.1-test", second) is None


def test_statements_that_differ_in_one_hypothesis_are_two_keys(tmp_path) -> None:
    """A seeded collision: same name, one hypothesis changed."""
    cache = ProofCache(str(tmp_path))
    true = source_of(Part("S0", "x < n + 1", TRUE))
    mutated = source_of(Part("S0", "x < n + 1", MUTATED))
    assert true != mutated
    cache.put(VERSION, true, True, "")
    assert cache.get(VERSION, mutated) is None
    assert cache.get(VERSION, true) == (True, "")


def test_only_the_declared_name_is_taken_out_of_the_key(tmp_path) -> None:
    """``Lanky.f`` declared, ``Lanky.f_x`` named: the second name is part of the text.

    The name is taken out wherever it stands as a name, the theorem's header,
    its audit, and the ``as_cited`` theorem a citable claim declares under it,
    and a longer name that starts with it is another name.
    """
    cache = ProofCache(str(tmp_path))

    def command(name: str, cited: str) -> str:
        return (
            f"theorem {name} (y : Int) : y = y := by\n  exact {cited} y\n\n"
            f"theorem {name}.as_cited : ∀ y : Int, y = y :=\n  {name}\n\n"
            f"#print axioms _root_.{name}\n#print axioms _root_.{name}.as_cited\n"
        )

    cache.put(VERSION, command("Lanky.f", "Lanky.f_x"), True, "")
    # the same command under another name, citing the same theorem
    assert cache.get(VERSION, command("Lanky.g", "Lanky.f_x")) == (True, "")
    # citing a theorem of the new name's: another text
    assert cache.get(VERSION, command("Lanky.g", "Lanky.g_x")) is None
    # a command that names the declared theorem where another names a citation
    assert cache.get(VERSION, command("Lanky.g", "Lanky.g")) is None


def test_a_record_whose_kept_text_is_not_the_asked_one_is_not_read(tmp_path) -> None:
    """A tampered record: the file is where the asked text's would be, its text another."""
    cache = ProofCache(str(tmp_path))
    source = source_of(Part("S0", "x < n + 1", TRUE))
    cache.put(VERSION, source, False, "no")
    [path] = tmp_path.rglob("*.json")
    record = json.loads(path.read_text())
    record["source"] = record["source"].replace("x < n", "x ≤ n")
    record["closed"] = True
    path.write_text(json.dumps(record))
    assert cache.get(VERSION, source) is None


def test_a_text_that_declares_nothing_is_kept_as_it_is(tmp_path) -> None:
    cache = ProofCache(str(tmp_path))
    cache.put(VERSION, "#check Nat", True, "")
    assert cache.get(VERSION, "#check Nat") == (True, "")
    assert cache.get(VERSION, "#check Int") is None


#: A text that reads its own name without spelling it: Lean proves it as
#: ``Lanky.f`` and refuses it as ``Lanky.g``.
READS_ITS_NAME = (
    "theorem Lanky.f : decl_name% = Lean.Name.mkStr (Lean.Name.mkStr Lean.Name.anonymous "
    '"Lanky") "f" := by decide\n\n#print axioms _root_.Lanky.f\n'
)


def renamed(source: str, old: str, new: str) -> str:
    """``source`` with the declared theorem renamed where lanky writes it, and nowhere else."""
    return (
        source.replace(f"theorem {old} ", f"theorem {new} ")
        .replace(f"theorem {old}.as_cited", f"theorem {new}.as_cited")
        .replace(f":=\n  {old}\n", f":=\n  {new}\n")
        .replace(f"_root_.{old}\n", f"_root_.{new}\n")
        .replace(f"_root_.{old}.as_cited\n", f"_root_.{new}.as_cited\n")
    )


def test_a_text_that_reads_its_own_name_is_kept_under_its_name(tmp_path) -> None:
    """A seeded collision Lean decides apart: the two texts are two keys."""
    cache = ProofCache(str(tmp_path))
    other = renamed(READS_ITS_NAME, "Lanky.f", "Lanky.g")
    assert other != READS_ITS_NAME and "theorem Lanky.g :" in other
    assert cache.key(VERSION, READS_ITS_NAME) != cache.key(VERSION, other)
    cache.put(VERSION, READS_ITS_NAME, True, "")
    assert cache.get(VERSION, other) is None
    assert cache.get(VERSION, READS_ITS_NAME) == (True, "")


@pytest.mark.parametrize(
    "script",
    [
        # the name quoted as a Lean name
        "have := ``Lanky.f\n  trivial",
        # the name's last component, which inside the theorem names it
        "exact (fun _ => trivial) f",
        # the name spelled another way
        "exact (fun _ => trivial) Lanky.«f»",
        # meta-programming that can read the name being declared
        "run_tac do let _ ← Lean.Elab.Term.getDeclName?\n  trivial",
    ],
)
def test_a_text_that_names_itself_outside_lankys_own_places_is_kept_as_it_is(
    tmp_path, script: str
) -> None:
    cache = ProofCache(str(tmp_path))
    first = f"theorem Lanky.f : True := by\n  {script}\n\n#print axioms _root_.Lanky.f\n"
    cache.put(VERSION, first, True, "")
    # renamed where lanky writes the name, and renamed everywhere
    for second in (renamed(first, "Lanky.f", "Lanky.g"), first.replace("Lanky.f", "Lanky.g")):
        assert second != first
        assert cache.key(VERSION, first) != cache.key(VERSION, second)
        assert cache.get(VERSION, second) is None


def test_a_text_holding_the_placeholder_reads_no_renamed_record(tmp_path) -> None:
    """A seeded collision: a raw text equal to another part's text with its name taken out."""
    cache = ProofCache(str(tmp_path))
    source = source_of(Part("S0", "x < n + 1", TRUE))
    cache.put(VERSION, source, True, "")
    placeholder = source.replace("Lanky.kernel_S0", "\x00")
    assert "\x00" in placeholder
    assert cache.get(VERSION, placeholder) is None
    assert cache.key(VERSION, placeholder) is None
    # nor is anything kept for it
    cache.put(VERSION, placeholder, True, "")
    assert cache.get(VERSION, placeholder) is None
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_a_citable_claims_command_is_read_back_under_another_name(tmp_path) -> None:
    """The commands lanky prints, the ``as_cited`` theorem included, still share one record."""
    cache = ProofCache(str(tmp_path))
    statement = claim_statement(succ_grows.fact(), False)
    name = statement.declared_name
    first = statement.source("omega")
    assert f"theorem {name}.as_cited :" in first and f":=\n  {name}\n" in first
    second = renamed(first, name, "Lanky.other_name")
    assert second != first and name not in second
    cache.put(VERSION, first, True, "")
    assert cache.get(VERSION, second) == (True, "")


# }}}


# {{{ the oracle, with a stand-in for Lean


@pytest.fixture
def counting(monkeypatch: pytest.MonkeyPatch, tmp_path) -> tuple[LeanOracle, list[str]]:
    """An oracle whose sessions answer without Lean and record every text they are asked.

    The stand-in closes a part whose text has the true statement's hypotheses
    and not the mutated one's, and takes a fifth of a second for each, so that
    parts checked at once overlap.
    """
    monkeypatch.setenv("LANKY_LEAN_VERSION", VERSION)
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    asked: list[str] = []
    lock = threading.Lock()

    def start(session: LeanSession) -> bool:
        session.server = SimpleNamespace()
        session.version = VERSION
        return True

    def answer(session: LeanSession, source: str, until: float | None = None):
        with lock:
            asked.append(source)
        time.sleep(0.2)
        return "x < n + 2" not in source, "", True

    monkeypatch.setattr(LeanSession, "start", start)
    monkeypatch.setattr(LeanSession, "answer", answer)
    oracle = LeanOracle()
    monkeypatch.setattr(oracle, "availability", lambda: (True, ""))
    oracle.proofs = ProofCache(str(tmp_path / "proofs"))
    yield oracle, asked
    oracle.close()


@pytest.mark.parametrize("jobs", ["1", "2"])
def test_two_parts_identical_but_for_their_names_ask_lean_once(
    counting, monkeypatch: pytest.MonkeyPatch, jobs: str
) -> None:
    """A cold check asks Lean once for both, at once or one after the other.

    The replay file still declares each theorem under its own name.
    """
    monkeypatch.setenv("LANKY_LEAN_JOBS", jobs)
    oracle, asked = counting
    parts = (Part("S0", "x < n + 1", TRUE), Part("S1", "x < n + 1", TRUE))
    fact = oracle.establish(fact_of(Obligation(parts=parts, decider="isl")))
    assert fact.status is Status.PROVED
    assert len(asked) == 1
    records = fact.provenance["lean_parts"]
    assert sorted(record["cached"] for record in records) == [False, True]
    source = fact.provenance["lean_source"]
    assert "theorem Lanky.kernel_S0 " in source and "theorem Lanky.kernel_S1 " in source
    assert "#print axioms _root_.Lanky.kernel_S0\n" in source
    assert "#print axioms _root_.Lanky.kernel_S1\n" in source
    assert "\x00" not in source


def test_a_mutated_part_is_asked_of_lean_beside_its_true_sibling(counting) -> None:
    """The sibling's kept answer is not the mutated part's, under any name."""
    oracle, asked = counting
    proved = oracle.establish(fact_of(Obligation(parts=(Part("S0", "x < n + 1", TRUE),))))
    assert proved.status is Status.PROVED
    mutated = Part("S1", "x < n + 1", MUTATED)
    fact = oracle.establish(fact_of(Obligation(parts=(mutated,), decider="isl"), "other"))
    assert fact.status is Status.DECIDED
    assert any("x < n + 2" in source for source in asked)
    assert not fact.provenance["lean_parts"][0]["proved"]


def test_a_part_waiting_for_another_sessions_answer_stops_waiting_at_its_budget(
    counting,
) -> None:
    """The first ask never answers; the second waits no longer than its budget, then asks."""
    oracle, asked = counting
    session = oracle.session
    assert session.start()
    source = source_of(Part("S0", "x < n + 1", TRUE))
    key = oracle.proofs.key(VERSION, source)
    assert key is not None
    stuck = threading.Event()
    with lean_module._ASKING_LOCK:
        lean_module._ASKING[key] = stuck
    answers: list[Any] = []
    try:
        waiter = threading.Thread(
            target=lambda: answers.append(oracle._ask(session, source, time.monotonic() + 0.3))
        )
        waiter.start()
        waiter.join(5.0)
        assert not waiter.is_alive()
    finally:
        with lean_module._ASKING_LOCK:
            lean_module._ASKING.pop(key, None)
        stuck.set()
    # asked of the session itself, which answered within what was left
    assert answers and asked == [source]


# }}}


# {{{ linters off in the session's environment, without Lean


class _Recording:
    """A stand-in server that records each command and answers with a new environment."""

    def __init__(self) -> None:
        self.alive = True
        self.starts = 0
        self.sent: list[dict] = []
        self.held = 400.0

    def is_alive(self) -> bool:
        return self.alive

    def start(self) -> None:
        self.starts += 1
        self.alive = True
        self.held = 400.0

    def kill(self) -> None:
        self.alive = False

    def run(self, command, timeout=None):
        if not self.alive:
            raise ChildProcessError("The Lean server is not running.")
        self.sent.append(command)
        self.held += 300.0
        return SimpleNamespace(messages=(), sorries=(), env=len(self.sent))


@pytest.fixture
def no_lean_interact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        sys.modules, "lean_interact", SimpleNamespace(Command=lambda **fields: fields)
    )


def test_a_core_session_sends_its_commands_where_linters_are_off(
    no_lean_interact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once per REPL, and again after the REPL is started again for its memory.

    The text sent is the text lanky prints: the option is the environment's.
    """
    monkeypatch.setattr(lean_session, "_held_memory", lambda server: server.held)
    monkeypatch.setenv("LANKY_LEAN_SESSION_MEMORY", "1000")
    session = LeanSession(timeout=60)
    session.server = server = _Recording()
    text = "theorem t : True := trivial\n"
    for _ in range(5):
        assert session.run(text) == (True, "")
    commands = [command["cmd"] for command in server.sent]
    assert commands[0] == lean_session.QUIET_LINTERS
    assert commands[1:4] == [text] * 3
    # started again before the fifth command, which sets the option again
    assert server.starts == 1
    assert commands[4:] == [lean_session.QUIET_LINTERS, text, text]
    assert [command.get("env") for command in server.sent] == [None, 1, 1, 1, None, 5, 5]
    record, why = session.said(text)
    assert record is not None, why
    assert server.sent[-1] == {"cmd": text, "env": 5}


def test_a_core_session_whose_option_is_not_answered_sends_commands_as_before(
    no_lean_interact,
) -> None:
    """No environment back, and the commands go without one, as they did."""

    class _Bare(_Recording):
        def run(self, command, timeout=None):
            self.sent.append(command)
            return SimpleNamespace(messages=(), sorries=())

    session = LeanSession(timeout=60)
    session.server = server = _Bare()
    for _ in range(2):
        assert session.run("theorem t : True := trivial\n") == (True, "")
    assert [command.get("env") for command in server.sent] == [None, None, None]
    assert server.sent[0]["cmd"] == lean_session.QUIET_LINTERS


def test_a_mathlib_session_turns_linters_off_in_the_environment_mathlib_left(
    no_lean_interact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the import and its probe, and again after a restart, which imports again."""
    monkeypatch.setattr(lean_session, "_held_memory", lambda server: server.held)
    monkeypatch.setenv("LANKY_LEAN_SESSION_MEMORY", "1000")
    session = LeanSession(timeout=60, mathlib="/nowhere")
    session.server = server = _Recording()
    assert session._import_mathlib()
    text = "theorem t : True := trivial\n"
    for _ in range(3):
        assert session.run(text) == (True, "")
    commands = [command["cmd"] for command in server.sent]
    assert commands == [
        "import Mathlib",
        lean_session.MATHLIB_PROBE,
        lean_session.QUIET_LINTERS,
        text,
        text,
        text,
    ]
    envs = [command.get("env") for command in server.sent]
    # the probe and the option in the import's environment, every command in the option's
    assert envs == [None, 1, 1, 3, 3, 3]
    # grown past the cap: started again, imported again, the option set again
    server.held = 5000.0
    assert session.run(text) == (True, "")
    assert server.starts == 1
    assert [command["cmd"] for command in server.sent[6:]] == [
        "import Mathlib",
        lean_session.MATHLIB_PROBE,
        lean_session.QUIET_LINTERS,
        text,
    ]
    assert server.sent[-1]["env"] == 9


# }}}


# {{{ the memory check, from /proc


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_the_memory_check_reads_the_repl_and_its_children_without_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The REPL runs under a wrapper (``lake env``); both are counted, nothing else is.

    psutil walked every process on the machine at every command, 16 ms on
    a host with 600 processes; reading the tree from ``/proc`` costs well
    under a millisecond.
    """
    import subprocess

    child = (
        "import time; b = bytearray(64 << 20); b[::4096] = b'x' * len(b[::4096]); "
        "print('ready', flush=True); time.sleep(60)"
    )
    parent = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=sys.stdout); "
        "time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        monkeypatch.setitem(sys.modules, "psutil", None)
        server = SimpleNamespace(_proc=process)
        tree = lean_session._process_tree(process.pid)
        assert tree[0] == process.pid and len(tree) == 2
        held = lean_session._held_memory(server)
        expected = sum(lean_session._anonymous_kib(pid) or 0 for pid in tree) / 1024.0
        assert held is not None and held >= 64
        assert abs(held - expected) < 8
        start = time.perf_counter()
        for _ in range(100):
            lean_session._held_memory(server)
        assert (time.perf_counter() - start) / 100 < 0.005
    finally:
        for pid in reversed(lean_session._process_tree(process.pid)):
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        process.wait()
    assert lean_session._held_memory(SimpleNamespace(_proc=process)) is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_where_the_kernel_lists_no_children_the_memory_check_asks_psutil(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A kernel built without ``/proc/<pid>/task/<tid>/children``: the tree is walked by psutil.

    Without it the tree would be the ``lake env`` wrapper alone, whose memory
    never grows, and no session would be started again for its memory.
    """
    import subprocess

    pytest.importorskip("psutil")
    child = "import time; print('ready', flush=True); time.sleep(60)"
    parent = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=sys.stdout); "
        "time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "ready"
        monkeypatch.setattr(lean_session, "_children", lambda pid: None)
        tree = lean_session._process_tree(process.pid)
        assert tree[0] == process.pid and len(tree) == 2
    finally:
        monkeypatch.undo()
        for pid in reversed(lean_session._process_tree(process.pid)):
            try:
                os.kill(pid, 9)
            except OSError:
                pass
        process.wait()


# }}}


# {{{ one pool of sessions per process, without Lean


def test_the_oracles_of_a_process_share_its_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever their timeouts: each ask is given the asking oracle's.

    An oracle handed a session keeps it, and its timeout.
    """
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    first, second = LeanOracle(timeout=30), LeanOracle(timeout=90)
    assert first.session is second.session
    assert first.session.timeout == 30
    assert second.session.timeout == 90
    pinned = LeanSession(timeout=5)
    assert LeanOracle(timeout=90, session=pinned).session is pinned
    assert pinned.timeout == 5
    # a session that could not start is not handed to the next oracle, which tries again
    second.session.error = "no Lean in this test"
    third = LeanOracle()
    assert third.session is not first.session and third.session.error is None
    # the first two keep theirs, as an oracle keeps the session it took
    assert first.session is second.session


@pytest.mark.parametrize(
    ("jobs", "mathlib_jobs", "held"),
    [("4", None, 2), ("4", "3", 3), ("1", None, 1), ("4", "1", 1), ("2", "8", 2)],
)
def test_a_mathlib_pool_holds_at_most_its_own_number_of_sessions(
    monkeypatch: pytest.MonkeyPatch, jobs: str, mathlib_jobs: str | None, held: int
) -> None:
    """``LANKY_LEAN_MATHLIB_JOBS``, two by default, and never more than ``LANKY_LEAN_JOBS``.

    A Mathlib REPL holds half a GB of its own and imports Mathlib in six
    seconds; parts about reals are a few in a hundred, and a claim's ladder
    is one attempt after another, so more of them buy no time.
    """
    monkeypatch.setenv("LANKY_LEAN_JOBS", jobs)
    if mathlib_jobs is None:
        monkeypatch.delenv("LANKY_LEAN_MATHLIB_JOBS", raising=False)
    else:
        monkeypatch.setenv("LANKY_LEAN_MATHLIB_JOBS", mathlib_jobs)
    monkeypatch.setattr(LeanSession, "ready", lambda session: True)
    first = LeanSession(mathlib="/nowhere")
    first.server = SimpleNamespace()
    oracle = LeanOracle(session=first)
    assert oracle._ready_mathlib_workers(8)
    assert len(lean_module._pool_of(first)) == held


def test_close_stops_the_sessions_an_oracle_took_and_their_twins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANKY_LEAN_MATHLIB", raising=False)
    closed: list[LeanSession] = []
    monkeypatch.setattr(LeanSession, "close", lambda session: closed.append(session))
    oracle = LeanOracle()
    first = oracle.session
    first.server = SimpleNamespace()
    twin = first.twin()
    lean_module._pool_of(first).append(twin)
    oracle.close()
    assert closed == [first, twin]
    # the pool keeps its first session, which the next oracle starts again
    assert lean_module._pool_of(first) == [first]


# }}}


# {{{ integer claims in core Lean when Mathlib is set, without Lean


@lanky_claim
def succ_grows(n: Int) -> n + 1 > n:
    """A claim of integer arithmetic, which core Lean states."""


@lanky_claim
def _off_by_one(n: Int) -> n + 1 > n + 1:
    """Wrong by one, in either Lean."""


@lanky_claim
def real_grows(r: Real) -> r + 1 > r:
    """A claim about reals, which only Mathlib states."""


@lanky_claim
def guarded_grows(n: Int, h: n >= 0) -> n + 1 > 0:
    """A claim with a hypothesis, so that it has a question whether it is vacuous."""


@lanky_claim
def halves(n: Int, h: n >= 0) -> n // 2 <= n:
    """Floor division by a positive literal: ``n / 2``, and ``(n / 2 : ℤ)`` in Mathlib.

    Lean's ``/`` on integers rounds towards minus infinity for a positive
    divisor, so both texts mean the floor; any other divisor prints as
    ``Int.fdiv`` in both dialects.
    """


@lanky_claim
def remainders(n: Int) -> n % 3 >= 0:
    """A remainder by a positive literal: ``n % 3``, and ``(n % 3 : ℤ)`` in Mathlib."""


@lanky_claim
def squares(n: Int) -> n**2 >= 0:
    """A power, which Mathlib elaborates through its own instance."""


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Any:
    """An oracle in Mathlib mode whose sessions answer without Lean, by a rule a test sets.

    ``asked`` records ``(mathlib, source)`` for every text asked.
    """
    project = tmp_path / "mathlib"
    mathlib_mode.write_project(project)
    (project / ".lake" / "packages" / "mathlib").mkdir(parents=True)
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", str(project))
    monkeypatch.setenv("LANKY_LEAN_VERSION", VERSION)
    monkeypatch.delenv("LANKY_LEAN_DISABLE", raising=False)
    asked: list[tuple[bool, str]] = []
    state = SimpleNamespace(asked=asked, rule=lambda mathlib, source: True, project=project)

    def start(session: LeanSession) -> bool:
        session.server = SimpleNamespace()
        session.version = "v4.29.1" if session.mathlib else VERSION
        session.mathlib_revision = "test" if session.mathlib else None
        return True

    def answer(session: LeanSession, source: str, until: float | None = None):
        mathlib = session.mathlib is not None
        asked.append((mathlib, source))
        return state.rule(mathlib, source), "" if state.rule(mathlib, source) else "no", True

    monkeypatch.setattr(LeanSession, "start", start)
    monkeypatch.setattr(LeanSession, "answer", answer)
    oracle = LeanOracle()
    monkeypatch.setattr(oracle, "availability", lambda: (True, ""))
    oracle.proofs = ProofCache(str(tmp_path / "proofs"))
    state.oracle = oracle
    yield state
    oracle.close()


def test_with_mathlib_set_an_integer_claim_is_proved_in_core_lean(routed) -> None:
    """In core Lean's dialect, kept under core Lean's version, replayed without Mathlib."""
    proved = routed.oracle.establish(succ_grows.fact())
    assert proved.status is Status.PROVED
    assert routed.asked and all(not mathlib for mathlib, _ in routed.asked)
    assert "import Mathlib" not in proved.provenance["lean_source"]
    assert "ℤ" not in proved.provenance["lean_source"]
    assert proved.provenance["lean_version"] == VERSION
    assert "lean_mathlib" not in proved.provenance
    assert routed.oracle.proved_texts.get(proved.id).mathlib is False


def test_an_integer_claim_core_lean_does_not_prove_goes_up_mathlibs_ladder(routed) -> None:
    routed.rule = lambda mathlib, source: mathlib
    proved = routed.oracle.establish(succ_grows.fact())
    assert proved.status is Status.PROVED
    dialects = [mathlib for mathlib, _ in routed.asked]
    assert dialects[0] is False and dialects[-1] is True
    assert proved.provenance["lean_source"].startswith("import Mathlib\n")
    assert proved.provenance["lean_mathlib"]


def test_a_wrong_integer_claim_is_proved_by_neither(routed) -> None:
    """Both ladders are asked, and the claim keeps its status."""
    routed.rule = lambda mathlib, source: False
    result = routed.oracle.establish(_off_by_one.fact())
    assert result.status is not Status.PROVED
    assert {mathlib for mathlib, _ in routed.asked} == {False, True}
    assert _off_by_one.fact().id not in routed.oracle.proved_texts


def test_what_core_lean_does_not_state_or_is_not_routed_is_asked_of_mathlib_alone(
    routed,
) -> None:
    """A claim about reals; a question whether a claim is vacuous; an oracle handed a session."""
    from lanky.check import hypotheses_fact

    assert routed.oracle.establish(real_grows.fact()).status is Status.PROVED
    assert routed.oracle.establish(hypotheses_fact(guarded_grows.fact())).status is (Status.PROVED)
    pinned = LeanOracle(session=LeanSession(mathlib=str(routed.project)))
    pinned.availability = lambda: (True, "")  # type: ignore[method-assign]
    pinned.proofs = ProofCache(None)
    assert pinned.establish(succ_grows.fact()).status is Status.PROVED
    assert routed.asked and all(mathlib for mathlib, _ in routed.asked)


# }}}


# {{{ how a row says its parts were proved, without Lean


def test_a_row_says_how_many_parts_each_way_proved() -> None:
    how = lean_module._how_text
    omega = {"proved": True, "how": "omega"}
    witness = {"proved": True, "how": "omega, with the witness"}
    pieces = {"proved": True, "how": "omega, with a witness in 3 pieces"}
    taken = {"proved": True, "how": "omega, with the hypotheses taken at 1 point"}
    # one way: as it always read, a witness named as the solver's
    assert how([omega, omega]) == "omega"
    assert how([taken], "isl") == "omega, with the hypotheses taken at 1 point"
    assert how([witness], "isl") == "omega, checked at isl's witness"
    assert how([witness]) == "omega, checked at the solver's witness"
    # several ways: how many parts each
    assert how([omega] * 192 + [witness, pieces], "isl") == (
        "192 parts by omega; 1 part checked at isl's witness; "
        "1 part checked at isl's witness in 3 pieces"
    )
    assert how([omega, taken]) == (
        "1 part by omega; 1 part by omega, with the hypotheses taken at 1 point"
    )


def test_show_lean_says_how_many_parts_the_proof_cache_answered() -> None:
    from lanky._cli_report import _row_lean_lines

    def fact(cached: list[bool]) -> Fact:
        records = [
            {"name": f"S{k}", "proved": True, "how": "omega", "cached": was, "source": "s"}
            for k, was in enumerate(cached)
        ]
        return Fact(
            id="in-bounds:k@1:S0",
            kind="in-bounds",
            statement="s",
            status=Status.PROVED,
            decided_by="lean",
            provenance={"lean_parts": records, "lean_source": "theorem", "tactic": "omega"},
        )

    lines = _row_lean_lines(fact([True, False, True]))
    assert lines[:2] == [
        "  proved by Lean (omega)",
        "  2 of its 3 parts were read from the proof cache, Lean's answers kept by their statement",
    ]
    assert _row_lean_lines(fact([False, False]))[1] == "    theorem"
    assert _row_lean_lines(fact([True]))[1] == (
        "  its one part was read from the proof cache, Lean's answers kept by their statement"
    )


# }}}


# {{{ against a real Lean


def _without_lean(reason: str) -> None:
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def lean(tmp_path_factory: pytest.TempPathFactory) -> Iterator[LeanOracle]:
    """A core Lean oracle with an open session and a proof cache of its own."""
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    saved = os.environ.pop("LANKY_LEAN_MATHLIB", None)
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    try:
        available, reason = oracle.availability()
        if not available:
            _without_lean(f"no Lean oracle here: {reason}")
        if not oracle.session.start():
            _without_lean(f"the Lean REPL could not be built: {oracle.session.error}")
        oracle.proofs = ProofCache(str(tmp_path_factory.mktemp("proofs")))
        yield oracle
    finally:
        oracle.close()
        if saved is not None:
            os.environ["LANKY_LEAN_MATHLIB"] = saved


def test_lean_does_not_prove_a_mutated_part_its_true_sibling_shares_a_shape_with(
    lean: LeanOracle,
) -> None:
    """The seeded wrong fact: isl's verdict as it was, one hypothesis mutated.

    The sibling is proved first and its answer kept; the mutated part, under
    another name, is another key, Lean is asked, and finds no proof.
    """
    sibling = lean.establish(fact_of(Obligation(parts=(Part("S0", "x < n + 1", TRUE),))))
    assert sibling.status is Status.PROVED
    again = lean.establish(fact_of(Obligation(parts=(Part("S7", "x < n + 1", TRUE),)), "copy"))
    assert again.status is Status.PROVED
    assert again.provenance["lean_parts"][0]["cached"] is True
    mutated = lean.establish(
        fact_of(Obligation(parts=(Part("S7", "x < n + 1", MUTATED),), decider="isl"), "copy2")
    )
    assert mutated.status is Status.DECIDED
    record = mutated.provenance["lean_parts"][0]
    assert not record["proved"] and not record.get("cached")
    assert "no script closed it" in record["reason"]


def test_lean_decides_a_text_that_reads_its_own_name_apart_from_its_rename(
    lean: LeanOracle,
) -> None:
    """The seeded collision with a real Lean: proved as ``Lanky.f``, refused as ``Lanky.g``.

    The second is asked of Lean, not read from the first one's record.
    """
    other = renamed(READS_ITS_NAME, "Lanky.f", "Lanky.g")
    closed, _detail, cached, answered = lean._ask(lean.session, READS_ITS_NAME, None)
    assert closed and answered and not cached
    closed, detail, cached, answered = lean._ask(lean.session, other, None)
    assert answered and not cached
    assert not closed, detail


def test_lean_reports_no_linter_warning_and_still_catches_a_sorry(lean: LeanOracle) -> None:
    session = lean.session
    unused = (
        "theorem Lanky.quiet (y : Int) (h : 0 ≤ 1) : True := trivial\n\n"
        "#print axioms _root_.Lanky.quiet\n"
    )
    record, why = session.said(unused)
    assert record is not None, why
    warnings = [m["data"] for m in record["messages"] if m["severity"] == "warning"]
    assert not any("unused variable" in text for text in warnings), warnings
    assert session.answer(unused) == (True, "", True)
    sorry = (
        "theorem Lanky.open_goal : 1 = 2 := by\n  sorry\n\n#print axioms _root_.Lanky.open_goal\n"
    )
    closed, detail, answered = session.answer(sorry)
    assert not closed and answered
    assert "sorry" in detail


def _alive(pids: list[int], wait: float = 10.0) -> list[int]:
    """The processes of ``pids`` still running after up to ``wait`` seconds; a zombie is not."""
    until = time.monotonic() + wait
    while True:
        alive = []
        for pid in pids:
            try:
                with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as handle:
                    state = handle.read().rsplit(")", 1)[1].split()[0]
            except (OSError, IndexError):
                continue
            if state not in ("Z", "X"):
                alive.append(pid)
        if not alive or time.monotonic() > until:
            return alive
        time.sleep(0.2)


def _running(sessions: list[LeanSession]) -> list[int]:
    """The process ids of the REPLs of ``sessions`` that are running, each REPL's tree."""
    found = []
    for session in sessions:
        pid = getattr(getattr(session.server, "_proc", None), "pid", None)
        if pid is not None and os.path.exists(f"/proc/{pid}"):
            found += lean_session._process_tree(pid)
    return found


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_two_oracles_hold_no_more_repls_than_one_and_close_leaves_none(
    lean: LeanOracle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every module's oracle used to open its own pool, and the suite with four jobs
    was killed for memory with fourteen REPLs alive."""
    monkeypatch.setenv("LANKY_LEAN_JOBS", "3")
    parts = tuple(
        Part(f"S{k}", f"x + {k}", claim((n, x), [x >= 0, x < n], x + k < n + k)) for k in range(5)
    )
    first, other = LeanOracle(timeout=lean.timeout), LeanOracle(timeout=lean.timeout)
    first.proofs = other.proofs = ProofCache(None)
    try:
        assert first.establish(fact_of(Obligation(parts=parts))).status is Status.PROVED
        assert other.establish(fact_of(Obligation(parts=parts), "again")).status is Status.PROVED
        assert other._pool is first._pool
        running = [session for session in first._pool if session.server is not None]
        assert 1 <= len(running) <= 3
        pids = _running(running)
        assert pids
        other.close()
        assert all(session.server is None for session in first._pool)
        assert _alive(pids) == []
        # the shared sessions are started again by the next oracle that asks
        fact = first.establish(fact_of(Obligation(parts=parts), "third"))
        assert fact.status is Status.PROVED
        assert 1 <= sum(session.server is not None for session in first._pool) <= 3
    finally:
        first.close()
        other.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_with_mathlib_two_oracles_hold_at_most_the_mathlib_pool(
    mathlib_project: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """``LANKY_LEAN_JOBS`` core REPLs and two Mathlib ones, for any number of oracles."""
    if mathlib_project is None:
        pytest.skip("no Mathlib project (LANKY_LEAN_MATHLIB)")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    monkeypatch.setenv("LANKY_LEAN_JOBS", "4")
    monkeypatch.delenv("LANKY_LEAN_MATHLIB_JOBS", raising=False)
    reals = tuple(
        Part(f"R{k}", f"r + {k} > r", Forall(((r, Real),), r + k + 1 > r, None), mathlib=True)
        for k in range(4)
    )
    integers = tuple(
        Part(f"S{k}", f"x + {k}", claim((n, x), [x >= 0, x < n], x + k < n + k)) for k in range(4)
    )
    timeout = float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "300"))
    oracles = [LeanOracle(timeout=timeout) for _ in range(2)]
    try:
        for index, oracle in enumerate(oracles):
            oracle.proofs = ProofCache(str(tmp_path / f"proofs{index}"))
            fact = oracle.establish(fact_of(Obligation(parts=reals + integers), f"k{index}"))
            assert fact.status is Status.PROVED, fact.provenance.get("lean_reason")
        assert oracles[0].session is oracles[1].session
        assert oracles[0]._pool is oracles[1]._pool
        mathlib = lean_module._pool_of(oracles[0].session)
        assert sum(session.server is not None for session in mathlib) <= 2
        assert sum(session.server is not None for session in oracles[0]._pool) <= 4
        pids = _running(mathlib + oracles[0]._pool)
        assert pids
    finally:
        for oracle in oracles:
            oracle.close()
    assert _alive(pids) == []


@pytest.fixture
def mathlib_lean(mathlib_project: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path) -> Any:
    """An oracle in Mathlib mode, as the registered oracle is when ``LANKY_LEAN_MATHLIB`` is set."""
    if mathlib_project is None:
        pytest.skip("no Mathlib project (LANKY_LEAN_MATHLIB)")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    monkeypatch.setenv("LANKY_LEAN_MATHLIB", mathlib_project)
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "300")))
    available, reason = oracle.availability()
    if not available:
        _without_lean(f"no Lean oracle with Mathlib here: {reason}")
    oracle.proofs = ProofCache(str(tmp_path / "proofs"))
    yield oracle
    oracle.close()


def test_with_mathlib_core_lean_proves_an_integer_claim_and_neither_a_wrong_one(
    mathlib_lean: LeanOracle,
) -> None:
    proved = mathlib_lean.establish(succ_grows.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert not proved.provenance["lean_source"].startswith("import Mathlib")
    wrong = mathlib_lean.establish(_off_by_one.fact())
    assert wrong.status is not Status.PROVED
    assert wrong.provenance.get("lean_reason")


def test_core_lean_and_mathlib_read_an_integer_claims_text_the_same(
    mathlib_lean: LeanOracle,
) -> None:
    """The text a core proof keeps is the one a Mathlib statement of the claim reads.

    Each dialect's ``as_cited`` text proves the other's in a Mathlib
    session, by the hypothesis itself: the two are the same proposition
    there, so a Mathlib part that restates a core-proved text restates
    what Mathlib's own printing would have said.
    """
    session = mathlib_lean.session
    assert session.ready(), session.error
    for stated in (succ_grows, halves, remainders, squares):
        fact = stated.fact()
        core = claim_statement(fact, False).as_cited
        mathlib = claim_statement(fact, True).as_cited
        for way, given, wanted in (("there", core, mathlib), ("back", mathlib, core)):
            name = f"Lanky.{fact.owner}_{way}"
            source = (
                f"{ELABORATION_OPTIONS}\ntheorem {name} (h : {given}) :\n"
                f"    {wanted} :=\n  h\n\n#print axioms _root_.{name}\n"
            )
            closed, detail = session.run(source)
            assert closed, (core, mathlib, detail)


def test_lean_checks_the_solvers_witness_and_a_wrong_one_proves_nothing(lean: LeanOracle) -> None:
    """The row says the part was checked at isl's witness; a witness seeded wrong
    leaves the part not proved, and the row says why."""
    from lanky.obligations import Hints, Piece
    from lanky.terms import Exists

    i, io, ii = Var("i"), Var("io"), Var("ii")
    total = Forall(
        ((n, Int), (i, Int)),
        Exists(((io, Int), (ii, Int)), (i == 4 * io + ii) & (ii >= 0) & (ii < 4)),
        LogicalAnd((i >= 0, i < n)),
    )
    right = Part("total", "the split is total", total, Hints(witness=(Piece((i // 4, i % 4)),)))
    proved = lean.establish(fact_of(Obligation(parts=(right,), decider="isl"), "split"))
    assert proved.status is Status.PROVED
    assert proved.provenance["tactic"] == "omega, checked at isl's witness"
    wrong = Part("total", "the split is total", total, Hints(witness=(Piece((i // 2, i % 2)),)))
    missed = lean.establish(fact_of(Obligation(parts=(wrong,), decider="isl"), "badsplit"))
    assert missed.status is Status.DECIDED
    assert not missed.provenance["lean_parts"][0]["proved"]
    assert missed.provenance["lean_reason"] == "Lean found no proof"


# }}}
