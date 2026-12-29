"""Test configuration: pytest's test-runner fixture, core Lean and no CAS unless asked.

A run of pytest inside a test (``pytester``) loads lanky's plugin through its
``pytest11`` entry point, which only an installed distribution registers, so
with the source tree on ``PYTHONPATH`` and no lanky installed it collected no
theorem (#40). :func:`plugin_arguments` gives the arguments that load it either way.

``LANKY_LEAN_MATHLIB`` switches the Lean oracle to Mathlib mode (see
:mod:`lanky.mathlib`), and the suite is written for core Lean: the documented
ledgers read ``tested`` for Gauss's sum, which Mathlib proves. So the variable
is taken out of the environment before any test runs, whatever the shell that
started the suite exported, and handed to the tests in ``tests/test_mathlib.py``
through the ``mathlib_project`` fixture; those set it again where they want
Mathlib mode, and skip when there is none. Under pytest-xdist the workers start
once it is gone, so it is handed to each of them as well.

The CAS oracle (:mod:`lanky.oracles.cas`) is on wherever sympy imports, and the
suite is written without it for the same reason: the documented ledgers, and
most tests of the property tester, read ``tested`` for identities sympy
decides. So ``LANKY_CAS_DISABLE`` is set before any test runs, for this process
and every one it starts, and the tests of the oracle take it out again through
the ``cas`` fixture, which skips where sympy is not installed.
"""

from __future__ import annotations

import importlib.metadata
import os
import time
from collections.abc import Iterator
from typing import NoReturn

import pytest

pytest_plugins = ["pytester"]

#: The Mathlib project the suite was started with, or ``None``.
MATHLIB_PROJECT = os.environ.pop("LANKY_LEAN_MATHLIB", None) or None


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node) -> None:
    """Hand the Mathlib project to a pytest-xdist worker (#148).

    The workers start with this process's environment, from which the
    variable is gone by then, so each was a run without Mathlib.
    """
    node.workerinput["lanky_mathlib_project"] = MATHLIB_PROJECT


@pytest.fixture(scope="session")
def mathlib_project(request) -> str | None:
    """The Lake project with Mathlib that ``LANKY_LEAN_MATHLIB`` named, or ``None``.

    In a pytest-xdist worker, the one the run was started with.
    """
    workerinput = getattr(request.config, "workerinput", None)
    if workerinput is not None:
        return workerinput.get("lanky_mathlib_project")
    return MATHLIB_PROJECT


os.environ["LANKY_CAS_DISABLE"] = "1"


@pytest.fixture(autouse=True)
def _lean_sessions_of_the_test(monkeypatch) -> None:
    """The oracles a test makes share sessions with each other, and not with other tests'.

    The oracles of a process share its Lean sessions
    (:func:`lanky.oracles.lean._shared_session`). Many tests here stand a fake
    in for Lean on the session an oracle takes, its ``start``, ``ready`` or
    server, and a fake left on a session of the process would answer for
    every test after it. A module's fixture made before its first test still
    shares the process's sessions, and closes them.
    """
    import lanky.oracles._lean_session as lean_session

    monkeypatch.setattr(lean_session, "_SHARED", {})


@pytest.fixture
def cas(monkeypatch):
    """sympy, with the CAS oracle switched on for the test; skipped without sympy."""
    sympy = pytest.importorskip("sympy")
    monkeypatch.delenv("LANKY_CAS_DISABLE", raising=False)
    return sympy


def without_lean(reason: str) -> NoReturn:
    """Skip a test that needs Lean, or fail it where ``LANKY_LEAN_TEST_REQUIRED`` is set."""
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


def lean_or_skip() -> None:
    """Skip a test that needs Lean, or fail it where Lean was promised."""
    from lanky.oracles.lean import LeanOracle

    if os.environ.get("LANKY_LEAN_DISABLE"):
        without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    available, why = LeanOracle().availability()
    if not available:
        without_lean(f"no Lean oracle here: {why}")


@pytest.fixture(scope="module")
def lean_session() -> Iterator[object]:
    """Live core Lean 4 session, skipping only when Lean is genuinely absent (unless required)."""
    from lanky.oracles.lean import LeanOracle

    if os.environ.get("LANKY_LEAN_DISABLE"):
        without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        without_lean(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        without_lean(f"the Lean REPL could not be built: {oracle.session.error}")
    yield oracle.session
    oracle.close()


def claims(ledger) -> list:
    """The facts of a ledger, without the ``faithful`` fact that follows each claim (#91).

    A claim is two facts in a ledger: the claim, and the fact that its term
    computes what its annotations compute (:mod:`lanky.faithful`). A test
    about the claim takes the claims. A ``@condition``'s row, whether its
    conditions can hold, is no claim either. The entries of a ``--json``
    ledger are read the same way.
    """
    return [
        fact
        for fact in ledger
        if (fact["kind"] if isinstance(fact, dict) else fact.kind) not in ("faithful", "condition")
    ]


def without_lean_line(lines: list[str]) -> list[str]:
    """What ``lanky check`` printed, as a machine with Lean prints it: no ``WITHOUT LEAN`` line.

    The line names what Lean would prove, so only a machine without Lean
    prints it. Where it is the only ``WITHOUT`` line, the blank line before
    it goes with it.
    """
    out: list[str] = []
    for index, line in enumerate(lines):
        if line.startswith("WITHOUT LEAN:"):
            follows = index + 1 < len(lines) and lines[index + 1].startswith("WITHOUT ")
            if not follows and out and not out[-1]:
                out.pop()
            continue
        out.append(line)
    return out


def without_not_checked(lines: list[str]) -> list[str]:
    """What ``lanky check`` printed, without its ``NOT CHECKED`` lines.

    Such a line says why a written proof was not checked, and the reason is
    the machine's: no Lean at all, or core Lean without the Mathlib the
    claim needs. The blank line before each goes with it.
    """
    out: list[str] = []
    for line in lines:
        if line.startswith("NOT CHECKED "):
            if out and not out[-1]:
                out.pop()
            continue
        out.append(line)
    return out


def plugin_arguments() -> list[str]:
    """``["-p", "lanky.pytest_plugin"]`` when pytest would not load lanky's plugin itself.

    It loads it through the ``pytest11`` entry point, which is there when lanky
    is installed (``uv sync`` installs it in editable mode), and not when the
    source tree is only importable, from ``PYTHONPATH``, or when
    ``PYTEST_DISABLE_PLUGIN_AUTOLOAD`` turns entry-point plugins off. Naming
    the plugin where the entry point loads it as well would register it twice,
    which pytest refuses.
    """
    if os.environ.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD"):
        return ["-p", "lanky.pytest_plugin"]
    registered = {
        entry.value
        for entry in importlib.metadata.entry_points(group="pytest11")
        if entry.name == "lanky"
    }
    return [] if "lanky.pytest_plugin" in registered else ["-p", "lanky.pytest_plugin"]


#: Whether this system has ``/proc``, where a process's start time is read.
_PROC = os.path.exists("/proc/self/stat")


def _stat_fields(pid: int) -> list[str] | None:
    """The fields of ``/proc/<pid>/stat`` from the third on, or ``None`` if it cannot be read.

    They follow the command's closing bracket, since a command may hold spaces
    and brackets: the state is the first, and the start time, field 22, the
    twentieth.
    """
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return fields if len(fields) > 19 else None


class ProcessWatch:
    """Whether one process has ended, asked so that the answer cannot flip back (#53).

    The child-process tests watched a pid and failed now and then on a busy
    machine, after a run of three seconds, saying that a process had outlived
    its deadline. Their watcher read ``os.kill(pid, 0)`` and then
    ``/proc/<pid>/stat``, and counted a process as alive where the second
    could not be read. A process that ends is a zombie until it is reaped,
    and while it is reaped there is a moment in which ``kill`` still finds it
    and its ``/proc`` entry is already gone: the loop that waited saw the
    zombie and stopped, and the assertion after it asked again, in that
    moment, and read the process as running. Here an entry that cannot be
    read, where there is a ``/proc``, is a process that has gone, and
    :meth:`wait` answers once.

    Two more ways a pid can mislead are closed while at it. A pid another
    user's process took raised ``PermissionError``, and is a process that has
    ended. And one the same user's process took read as the watched one, so
    the start time is read when the watch begins, while the process is known
    to be there, and a pid with another start time since is a process that
    has ended. Where there is no ``/proc`` a process is gone when its pid is.
    """

    def __init__(self, pid: int) -> None:
        self.pid = pid
        fields = _stat_fields(pid) if _PROC else None
        self.started = fields[19] if fields is not None else None

    def gone(self) -> bool:
        """Whether the process has ended; one ended and not yet reaped counts."""
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:  # the pid is another user's process now
            return True
        if not _PROC:  # alive, as far as can be told
            return False
        fields = _stat_fields(self.pid)
        if fields is None:  # reaped while it was looked at
            return True
        return fields[0] == "Z" or (self.started is not None and fields[19] != self.started)

    def wait(self, timeout: float) -> bool:
        """Whether the process ends within ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        while not self.gone():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def kill(self) -> None:
        """End the process, if it has not ended, and nothing else that took its pid."""
        import signal

        if not self.gone():
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
