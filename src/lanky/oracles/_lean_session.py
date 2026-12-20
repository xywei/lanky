"""Lean REPL toolchain probing, session lifecycle, pooling, and reaper."""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from importlib.util import find_spec
from typing import Any

from lanky import mathlib as mathlib_mode
from lanky.audit import audit_failure, audited

__all__ = [
    "BUDGET_SPENT",
    "BUILD_LOCK",
    "DEFAULT_MATHLIB_JOBS",
    "DEFAULT_SESSION_MEMORY",
    "DEFAULT_TIMEOUT",
    "MATHLIB_IMPORT_TIMEOUT",
    "MATHLIB_PROBE",
    "QUIET_LINTERS",
    "QUIET_TIMEOUT",
    "UNAUDITED",
    "LeanSession",
    "candidate_versions",
    "default_cache_dir",
    "kill_servers",
]


def _facade(name: str, fallback: Any) -> Any:
    """Resolve ``name`` through ``lanky.oracles.lean`` when loaded so monkeypatches apply."""
    module = sys.modules.get("lanky.oracles.lean")
    if module is not None and name in module.__dict__:
        return module.__dict__[name]
    return fallback


def _sync_facade(name: str, value: Any) -> None:
    """Mirror a rebound module-level state variable onto ``lanky.oracles.lean`` when loaded."""
    module = sys.modules.get("lanky.oracles.lean")
    if module is not None:
        module.__dict__[name] = value


#: Seconds one tactic attempt may take before the session is asked to give up.
DEFAULT_TIMEOUT = float(os.environ.get("LANKY_LEAN_TIMEOUT", "60"))

#: What :meth:`LeanSession.run` answers for an attempt it did not send, because
#: nothing was left of the budget it was given.
BUDGET_SPENT = "the budget ran out before the attempt was sent"

#: MiB of anonymous memory a REPL may gain over what it held once started
#: before its session starts it again, between two commands, unless
#: ``LANKY_LEAN_SESSION_MEMORY`` says otherwise (``0`` never does). The REPL
#: keeps every command's environment, proof term and info trees until it ends,
#: about 15 MB for a part of a cast, and four sessions checking a file of 900
#: parts grew past 15 GB. A core REPL starts again in under a second, a
#: Mathlib one in the import's six, every few hundred small commands.
DEFAULT_SESSION_MEMORY = 512.0


def _session_memory() -> float:
    """The cap of :data:`DEFAULT_SESSION_MEMORY`, read when it is applied."""
    text = os.environ.get("LANKY_LEAN_SESSION_MEMORY")
    if text:
        try:
            return max(0.0, float(text))
        except ValueError:
            pass
    return _facade("DEFAULT_SESSION_MEMORY", DEFAULT_SESSION_MEMORY)


def _anonymous_kib(pid: int) -> int | None:
    """``RssAnon`` of a process in KiB, from ``/proc``; ``None`` where there is none."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as status:
            for line in status:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _children(pid: int) -> list[int] | None:
    """The processes ``pid``'s threads started, from ``/proc``; ``None`` where it lists none.

    ``[]`` for a process that is gone. ``None`` when the kernel was built
    without the ``children`` files (``CONFIG_PROC_CHILDREN``).
    """
    try:
        threads = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return []
    named: list[int] = []
    listed = False
    for thread in threads:
        try:
            with open(f"/proc/{pid}/task/{thread}/children", encoding="ascii") as handle:
                text = handle.read()
        except FileNotFoundError:
            continue
        except OSError:
            listed = True
            continue
        listed = True
        named.extend(int(child) for child in text.split() if child.isdigit())
    if not listed and os.path.isdir(f"/proc/{pid}/task"):
        return None
    return named


def _process_tree(pid: int) -> list[int]:
    """``pid`` and every process under it, read from ``/proc``; ``[pid]`` where it cannot be.

    Each thread's ``children`` file names the processes it started, so the
    walk reads a few files of the REPL's own, the ``lake env`` wrapper and
    the ``repl`` under it, and never the rest of the machine. A kernel without
    those files has the tree walked by psutil, which looks at every process.
    """
    children = _facade("_children", _children)
    tree = [pid]
    index = 0
    while index < len(tree):
        named = children(tree[index])
        index += 1
        if named is None:
            try:
                import psutil

                below = psutil.Process(pid).children(recursive=True)
            except Exception:
                return [pid]
            return [pid, *(process.pid for process in below)]
        tree.extend(child for child in named if child not in tree)
    return tree


def _held_memory(server: Any) -> float | None:
    """MiB of anonymous memory the REPL's processes hold; ``None`` where it cannot be read.

    Anonymous memory rather than resident: a Mathlib REPL maps six GB of
    compiled library files, pages the kernel shares between sessions and takes
    back under pressure, while what grows with every command is the
    environments the REPL keeps, which are anonymous. Read from ``/proc``, so
    on Linux only; elsewhere no session is started again for its memory. The
    processes are the REPL's own tree (:func:`_process_tree`): psutil's walk
    looked at every process on the machine at every command, 16 ms on a host
    with 600 processes, where this reads a few files.
    """
    pid = getattr(getattr(server, "_proc", None), "pid", None)
    if pid is None:
        return None
    tree_fn = _facade("_process_tree", _process_tree)
    kib_fn = _facade("_anonymous_kib", _anonymous_kib)
    held = [kib for kib in map(kib_fn, tree_fn(pid)) if kib is not None]
    if not held:
        return None
    return sum(held) / 1024.0


def _spent(until: float | None) -> bool:
    """Whether the budget that ends at ``until``, on :func:`time.monotonic`'s clock, is spent."""
    return until is not None and time.monotonic() >= until


def _out_of_time(detail: str) -> bool:
    """Whether an attempt Lean did not answer went unanswered for want of time.

    The budget was spent before it was sent (:data:`BUDGET_SPENT`), or the
    driver stopped the REPL at the attempt's timeout, which it reports as a
    ``TimeoutError`` (:meth:`LeanSession.answer`). A REPL that could not be
    reached is not out of time, and is asked again by the next check.
    """
    return detail == BUDGET_SPENT or detail.startswith("TimeoutError")


#: How long importing Mathlib may take when a session starts, in seconds. The
#: first import on a machine reads several gigabytes; later ones are quicker.
MATHLIB_IMPORT_TIMEOUT = float(os.environ.get("LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT", "600"))

#: A command only an environment with Mathlib elaborates, which a Mathlib
#: session runs after ``import Mathlib`` (#138): a sum over a ``Finset`` of
#: real numbers, written with the notation lanky prints its sums with.
MATHLIB_PROBE = "#check (∑ i ∈ Finset.range 2, (i : ℝ))"

#: What a session runs once in each REPL it starts, and sends every command in
#: the environment it leaves (:meth:`LeanSession._environment`): linters only
#: warn, about an unused variable above all, and running them was 15% of a
#: part's time. The text lanky prints is not touched, so ``lean`` replaying
#: the file runs them as it always did, and nothing a proof is taken on
#: changes: an error, a ``sorry`` and the axiom audit are not linters.
QUIET_LINTERS = "set_option linter.all false"

#: Seconds :data:`QUIET_LINTERS` may take, at least: it is part of starting a
#: REPL, as the Mathlib import is, and not an attempt, whose timeout may be a
#: tenth of a second; the REPL answers it in milliseconds.
QUIET_TIMEOUT = 30.0


# {{{ choosing a Lean version


def _lean_interact_installed() -> bool:
    """Whether the driver is really installed, and not a leftover directory.

    An uninstall can leave an empty package directory behind, which Python
    happily reports as a namespace package with no origin. Asking for the origin
    rather than for the spec keeps the oracle from claiming availability it
    cannot back up.
    """
    try:
        spec = find_spec("lean_interact")
    except (ImportError, ValueError):  # pragma: no cover - a broken installation
        return False
    return spec is not None and spec.origin is not None


def _lean_on_path_version() -> str | None:
    """The version of the ``lean`` on the ``PATH``, as a REPL tag such as ``v4.34.0``."""
    if shutil.which("lean") is None:
        return None
    try:
        output = subprocess.run(
            ["lean", "--version"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"(\d+\.\d+\.\d+(?:-\w+)?)", output)
    return f"v{found.group(1)}" if found else None


def _elan_versions() -> list[str]:
    """Every Lean toolchain elan has already installed, newest first.

    A toolchain that is installed costs nothing to use; one that is not costs a
    download of several hundred megabytes, which an oracle should not start
    behind the user's back.
    """
    if shutil.which("elan") is None:
        return []
    try:
        output = subprocess.run(
            ["elan", "toolchain", "list"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    versions = []
    for line in output.splitlines():
        found = re.search(r"lean4:v?(\d+\.\d+\.\d+(?:-\w+)?)", line)
        if found:
            versions.append(f"v{found.group(1)}")
    return sorted(set(versions), key=_version_key, reverse=True)


def _version_key(version: str) -> tuple:
    """Sort ``v4.29.1`` before ``v4.34.0``, and a release before its candidates."""
    found = re.match(r"v?(\d+)\.(\d+)\.(\d+)(?:-(\w+))?", version)
    if not found:
        return (0, 0, 0, 1, "")
    major, minor, patch, suffix = found.groups()
    return (int(major), int(minor), int(patch), 0 if suffix else 1, suffix or "")


#: The version a session settled on, so that later sessions in this process do
#: not pay again for the versions that turned out to have no REPL build.
_RESOLVED: str | None | tuple[()] = ()


def candidate_versions() -> list[str | None]:
    """The Lean versions to try, in order, when opening a session.

    The REPL lanky drives is built against one toolchain, and the toolchains the
    REPL has a build for are not all of them, so the first choice is the Lean on
    the ``PATH``, then any other toolchain elan has, then ``None``, which lets
    ``lean_interact`` pick the newest version it supports and download it.
    Whatever worked once in this process is tried first from then on: ruling a
    version out costs a git fetch, and a check run opens more than one session.
    """
    pinned = os.environ.get("LANKY_LEAN_VERSION")
    if pinned:
        return [pinned]
    candidates: list[str | None] = []
    resolved = _facade("_RESOLVED", _RESOLVED)
    if resolved != ():
        candidates.append(resolved)
    on_path = _facade("_lean_on_path_version", _lean_on_path_version)()
    if on_path is not None and on_path not in candidates:
        candidates.append(on_path)
    for version in _facade("_elan_versions", _elan_versions)():
        if version not in candidates:
            candidates.append(version)
    if None not in candidates:
        candidates.append(None)
    return candidates


# }}}


# {{{ the session


def _quieten() -> None:
    """Keep the REPL builder's progress chatter out of the ledger.

    ``lean_interact`` logs at warning level about things lanky has already
    decided to tolerate, such as a git pull that failed because the cached REPL
    checkout is a detached tag. ``lanky check`` prints a ledger, so anything
    below an error is noise; ``LANKY_LEAN_VERBOSE`` puts it back.
    """
    if os.environ.get("LANKY_LEAN_VERBOSE"):
        return
    logging.getLogger("lean_interact").setLevel(logging.ERROR)


def default_cache_dir() -> str:
    """Where the built Lean REPL is kept, and why not where the driver puts it.

    ``lean_interact`` defaults to a directory inside its own installed package,
    which means every reinstall of the package throws away a REPL that took a
    minute and a network connection to build. lanky puts it in the user's cache
    directory instead, which survives the virtual environment it was built from:
    ``$LANKY_LEAN_CACHE_DIR`` when it is set, else ``$XDG_CACHE_HOME/lanky`` or
    ``~/.cache/lanky``. The directory is not created here; the driver creates it
    when it first builds anything.
    """
    chosen = os.environ.get("LANKY_LEAN_CACHE_DIR")
    if chosen:
        return chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(base, "lanky", "lean-repl")


#: The file in the REPL cache that a process locks while it sets a REPL up there.
BUILD_LOCK = "build.lock"


@contextlib.contextmanager
def _setting_up(cache_dir: str) -> Iterator[None]:
    """Hold the REPL cache's lock while a REPL is set up in it, so that one process builds it.

    lean_interact builds the REPL with ``lake build`` in the REPL's directory
    in the cache, and locks the checkout but not the build. So processes that
    opened sessions at once in an empty cache, pytest's workers or ``lanky
    check`` runs side by side, built it at once, and some of the builds
    failed (#122). Where the Lean is not pinned, a process whose build failed
    went on to the next Lean on its list (see :func:`candidate_versions`) and
    checked with that one. Now the others wait here while one builds, and
    then find its build.

    The lock is ``flock`` on a file in the cache, which the system lets go of
    when the process ends, however it ends. Where it cannot be had, on Windows
    or on a file system that refuses it, nothing is locked.
    """
    handle = _locked(os.path.join(cache_dir, BUILD_LOCK))
    if handle is None:
        yield
        return
    with handle:  # closing it lets go of the lock
        yield


def _locked(path: str) -> Any:
    """The file at ``path``, open and locked by this process, or ``None`` where it cannot be."""
    try:
        import fcntl

        os.makedirs(os.path.dirname(path), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")  # closed by _setting_up
    except (ImportError, OSError):
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
    except OSError:
        handle.close()
        return None
    except BaseException:  # an interrupt while it waits
        handle.close()
        raise
    return handle


class LeanSession:
    """A Lean REPL, opened on demand and kept for the life of the process.

    Opening one means building the REPL project (minutes, and the network, the
    first time) and then starting a server (a second). Every command lanky sends
    is a whole declaration elaborated in a fresh environment, so attempts cannot
    contaminate each other and a failed tactic leaves nothing behind.

    The REPL driver kills the server when a command runs past its timeout, and
    does not start it again. A session starts it again before the next
    command, so that one slow attempt costs that attempt and not every proof
    after it in the process: the dead server used to answer every later
    command with ``The Lean server is not running``, while the session still
    reported no error and the oracle still reported itself available.

    ``mathlib`` names a Lake project with Mathlib fetched (see
    :mod:`lanky.mathlib`), and makes this a Mathlib session: the REPL runs in
    that project, Mathlib is imported once when the session starts, and every
    command is elaborated in the environment the import left, which is as
    fresh for each attempt as core Lean's empty one. The Lean version is the
    project's, not one chosen from the toolchains installed. A server started
    again after a timeout imports Mathlib again, since the import is part of
    what the session is.

    The REPL keeps every command's environment, proof term and info trees for
    as long as it runs, and has no command that drops one. So a session
    starts its REPL again between two commands once the REPL holds more than
    ``LANKY_LEAN_SESSION_MEMORY`` MiB (:data:`DEFAULT_SESSION_MEMORY`) of
    anonymous memory beyond what it held after starting (:meth:`_recycle`).
    No answer depends on what is dropped: each command is a whole declaration
    elaborated in a fresh environment, or in the environment of the Mathlib
    import, which is made again.
    """

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        cache_dir: str | None = None,
        mathlib: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.cache_dir = cache_dir or _facade("default_cache_dir", default_cache_dir)()
        self.mathlib = mathlib
        self.server: Any = None
        self.version: str | None = None
        self.error: str | None = None
        #: The REPL environment Mathlib was imported into, in a Mathlib session.
        self.environment: int | None = None
        #: The Mathlib revision the project pins, in a Mathlib session.
        self.mathlib_revision: str | None = None
        #: The REPL's process group, while the reaper watches it (see :meth:`_watch`).
        self._group: int | None = None
        #: The configuration of a running session this one is a twin of (see
        #: :meth:`twin`), whose REPL it starts again rather than setting one up.
        self._config: Any = None
        #: MiB of anonymous memory the REPL held at its first command after
        #: starting, against which :meth:`_recycle` measures what it gained.
        self._held_at_start: float | None = None
        #: How many times the REPL was started again for its memory.
        self.restarts = 0
        #: The sessions parts are checked in at once, when this is the first of
        #: them: itself and its twins (:func:`_pool_of`).
        self._pool: list[LeanSession] | None = None
        #: The environment a core session sends its commands in, the one
        #: :data:`QUIET_LINTERS` left, once it was asked in the running REPL
        #: (:meth:`_environment`); ``None`` inside the tuple when the REPL gave none.
        self._quiet: tuple[int | None] | None = None

    def twin(self) -> LeanSession:
        """Another session using this running REPL's configuration and project.

        Parts of an obligation are checked at once, a session each (see
        :meth:`LeanOracle.establish`). Setting a REPL up checks its build
        directory with git, which two sessions doing at once in one cache
        could trip over, so a twin is handed this session's configuration
        and starts a server of its own. A Mathlib twin imports its project's
        compiled modules into that server's own environment once.
        """
        if self.server is None:
            raise ValueError("only a running session has a twin")
        other = LeanSession(self.timeout, self.cache_dir, self.mathlib)
        other._config = getattr(self.server, "config", None)
        other.version = self.version
        other.mathlib_revision = self.mathlib_revision
        return other

    def start(self) -> bool:
        """Open the session, remembering the reason if it cannot be opened."""
        if self.server is not None:
            return True
        if self.error is not None:
            return False
        try:
            from lean_interact import LeanREPLConfig, LeanServer
        except ImportError as exc:  # pragma: no cover - guarded by availability()
            self.error = f"lean_interact does not import ({exc})"
            return False
        _quieten()
        if self._config is not None:
            try:
                self.server = LeanServer(self._config)
            except Exception as exc:  # noqa: BLE001 - a server that will not start is a reason
                self.error = f"the Lean REPL did not start ({exc})"
                return False
            return self._open_project_environment()
        options: dict[str, Any] = {}
        if self.cache_dir:
            options["cache_dir"] = self.cache_dir
        if self.mathlib is not None:
            return self._start_with_mathlib(LeanREPLConfig, LeanServer, options)
        reasons = []
        for version in _facade("candidate_versions", candidate_versions)():
            try:
                with _setting_up(self.cache_dir):
                    config = LeanREPLConfig(lean_version=version, **options)
                self.server = LeanServer(config)
            except Exception as exc:  # noqa: BLE001 - every failure is a reason to move on
                reasons.append(f"{version or 'newest supported'}: {exc}")
                continue
            global _RESOLVED
            _RESOLVED = version
            _sync_facade("_RESOLVED", version)
            self.version = version or getattr(config, "lean_version", None)
            self._opened()
            return True
        self.error = "no Lean REPL could be built (" + "; ".join(reasons[-2:]) + ")"
        return False

    def _start_with_mathlib(self, config_class: Any, server_class: Any, options: dict) -> bool:
        """Open a Mathlib session: the REPL in the project, and Mathlib imported.

        The project is checked cheaply first (:func:`lanky.mathlib.problem`),
        and a pinned ``LANKY_LEAN_VERSION`` that is not the project's toolchain
        is refused rather than ignored: the REPL runs the project's Lean, and a
        pin that says otherwise is a mistake worth a reason. lean-interact is
        told not to build the project, which for a Mathlib project would mean
        fetching the cache and then building: lanky's setup does the first
        (:func:`lanky.mathlib.main`) and nothing should ever do the second.
        """
        from lean_interact import LocalProject

        assert self.mathlib is not None
        reason = mathlib_mode.problem(self.mathlib)
        if reason is not None:
            self.error = reason
            return False
        directory = os.path.expanduser(self.mathlib)
        try:
            with _setting_up(self.cache_dir):
                config = config_class(
                    project=LocalProject(directory=directory, auto_build=False), **options
                )
        except Exception as exc:  # noqa: BLE001 - every failure is a reason to report
            self.error = f"no Lean REPL could be built for the Mathlib project ({exc})"
            return False
        version = getattr(config, "lean_version", None)
        pinned = os.environ.get("LANKY_LEAN_VERSION")
        if pinned and version and pinned.lstrip("v") != str(version).lstrip("v"):
            self.error = (
                f"LANKY_LEAN_VERSION is {pinned}, but the Mathlib project at "
                f"{self.mathlib} runs Lean {version}"
            )
            return False
        self.version = version
        self.mathlib_revision = mathlib_mode.revision(directory)
        try:
            self.server = server_class(config)
        except Exception as exc:  # noqa: BLE001 - every failure is a reason to report
            self.error = f"the Lean REPL did not start in the Mathlib project ({exc})"
            return False
        return self._open_project_environment()

    def _open_project_environment(self) -> bool:
        """Import the configured project in this server before handing it a proof."""
        if self.mathlib is not None:
            self._watch()
            if not self._import_mathlib():
                self.close()
                return False
        self._opened()
        return True

    def _opened(self) -> None:
        """Have the server stopped on the way out of the process, and by :func:`kill_servers`.

        However the process ends: the REPL's process group is handed to this
        process's reaper first (:meth:`_watch`), whose own handler at exit is
        then registered before the session's, so that the session closes
        first, at an exit that runs anything.
        """
        self._watch()
        atexit.register(self.close)
        _facade("_OPENED", _OPENED).add(self)

    def _watch(self) -> None:
        """Hand the running REPL's process group to the reaper, in place of the last one.

        lean-interact starts the REPL in a session of its own, so its process
        group is its pid, and the reaper (see :func:`_reaper`) kills that group
        when this process ends, however it ends. A server that is not the
        leader of a group of its own, and one in this process's group, is not
        handed over: killing the group would kill more than the REPL.
        """
        process = getattr(self.server, "_proc", None)
        pid = getattr(process, "pid", None)
        if pid is not None and pid == self._group:
            return
        self._forget()
        if pid is None:
            return
        try:
            group = os.getpgid(pid)
            own = os.getpgrp()
        except (AttributeError, OSError):
            return
        if group == pid and group != own and _watch_group(group):
            self._group = group

    def _forget(self) -> None:
        """Take this session's REPL group back from the reaper, which then leaves it alone."""
        group, self._group = self._group, None
        if group is not None:
            _forget_group(group)

    def _import_mathlib(self) -> bool:
        """``import Mathlib`` in the running server, keeping the environment it leaves.

        The import is then checked with a command only Mathlib elaborates
        (:data:`MATHLIB_PROBE`). The REPL answers an import that fails with
        an empty environment and no error, so a project whose compiled files
        a ``lake exe cache get`` that stopped half way left damaged started
        a session with no Mathlib in it, and every claim about reals read
        ``not proved by Lean: expected token``, from a ``∑`` that did not
        parse (#138). Lean asked to import Mathlib on its own says why the
        import failed (:func:`_import_failure`), and the session's error, the
        oracle's reason from then on, says that once, with the command that
        fetches the compiled files again::

            Mathlib could not be imported from ~/mathlib: failed to read file
            '.../Batteries/Tactic/Lint/Basic.ir', invalid header; run `lake exe
            cache get!` there

        ``lanky check`` prints it in its ``WITHOUT LEAN`` line, and the claims
        stay ``tested``. An import that takes longer than
        :data:`MATHLIB_IMPORT_TIMEOUT` says so, and how to give it more time.
        A probe the REPL does not answer, one that times out or a REPL that
        stops, is no answer about the import, and the session goes on as it
        does after any command that was not answered.
        """
        from lean_interact import Command

        import_timeout = _facade("MATHLIB_IMPORT_TIMEOUT", MATHLIB_IMPORT_TIMEOUT)
        probe_cmd = _facade("MATHLIB_PROBE", MATHLIB_PROBE)
        try:
            response = self.server.run(
                Command(cmd="import Mathlib"), timeout=import_timeout
            )
        except TimeoutError:
            self.error = (
                f"Mathlib could not be imported from {self.mathlib} in "
                f"{import_timeout:g} s; LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT "
                "gives the import more seconds"
            )
            return False
        except Exception as exc:  # noqa: BLE001 - a failed import is a reason, not a crash
            said = self._import_failure() or f"{type(exc).__name__}: {exc}"
            self.error = self._not_imported(said)
            return False
        except BaseException:
            self._interrupted()
            raise
        problems = _problems(response)
        if problems:
            self.error = self._not_imported(problems[0])
            return False
        environment = getattr(response, "env", None)
        try:
            # the import's time: the first command after it may load what it deferred
            probe = self.server.run(
                Command(cmd=probe_cmd, env=environment), timeout=import_timeout
            )
        except Exception:  # noqa: BLE001 - a probe the REPL did not answer says nothing
            # of the import, which reported no error: the session goes on, and starts
            # the REPL again before its next command if it has to, as after a timeout
            # (Codex)
            failed = []
        except BaseException:
            self._interrupted()
            raise
        else:
            failed = _problems(probe)
        if failed:
            said = self._import_failure()
            if said is not None:
                self.error = self._not_imported(said)
            else:
                # Lean imports it on its own, and it is not the Mathlib lanky writes for
                self.error = (
                    f"Mathlib from {self.mathlib} does not read what lanky prints: "
                    f"Lean answered `{probe_cmd}` with {failed[0]}; "
                    f"`python -m lanky.mathlib {self.mathlib}` sets up the Mathlib "
                    "lanky's statements are written for"
                )
            return False
        self.environment = self._quieted(environment)
        return True

    def _quieted(self, environment: int | None) -> int | None:
        """The environment :data:`QUIET_LINTERS` leaves in ``environment``, or ``environment``.

        An option the REPL does not answer, or answers with an error or with
        no environment, leaves the commands where they were, with the linters on.
        """
        quiet_cmd = _facade("QUIET_LINTERS", QUIET_LINTERS)
        quiet_timeout = _facade("QUIET_TIMEOUT", QUIET_TIMEOUT)
        try:
            from lean_interact import Command

            if environment is None:
                command = Command(cmd=quiet_cmd)
            else:
                command = Command(cmd=quiet_cmd, env=environment)
            response = self.server.run(command, timeout=max(self.timeout, quiet_timeout))
        except Exception:  # noqa: BLE001 - linters left on are no reason to stop
            return environment
        except BaseException:
            self._interrupted()
            raise
        quiet = getattr(response, "env", None)
        if quiet is None or _problems(response):
            return environment
        return quiet

    def _environment(self) -> int | None:
        """The environment the next command is sent in, ``None`` for a fresh one.

        A Mathlib session's is the one its import left, linters off
        (:meth:`_import_mathlib`). A core session asks :data:`QUIET_LINTERS`
        once in each REPL it starts, and sends every command in the
        environment that leaves, which holds no declaration, so each command
        is still elaborated as in a fresh one.
        """
        if self.mathlib is not None:
            return self.environment
        if self._quiet is None:
            self._quiet = (self._quieted(None),)
        return self._quiet[0]

    def _not_imported(self, said: str) -> str:
        """The session's error for a Mathlib Lean could not import, with what Lean said."""
        return (
            f"Mathlib could not be imported from {self.mathlib}: {said}; "
            "run `lake exe cache get!` there"
        )

    def _import_failure(self) -> str | None:
        """What Lean says of importing this project's Mathlib on its own, if it fails."""
        config = getattr(self.server, "config", None)
        lake = str(getattr(config, "lake_path", None) or "lake")
        assert self.mathlib is not None
        return _facade("_import_failure", _import_failure)(os.path.expanduser(self.mathlib), lake)

    def _revive(self) -> bool:
        """Start again a server the driver killed; a Mathlib session imports Mathlib again.

        A server that will not start again leaves its reason in :attr:`error`,
        which the oracle reports from then on, as it does a session that
        could not be opened.
        """
        alive = getattr(self.server, "is_alive", None)
        if alive is None or alive():
            return True
        try:
            self.server.start()
        except Exception as exc:  # noqa: BLE001 - a server that will not start is a reason
            self.error = f"the Lean REPL could not be restarted ({exc})"
            return False
        self._quiet = None
        self._watch()
        if self.mathlib is None:
            return True
        return self._import_mathlib()

    def _recycle(self) -> None:
        """Start the REPL again if it has kept more memory than the cap allows.

        Between two commands, so nothing in flight is lost: the server is
        stopped here and :meth:`_revive`, which the caller runs next, starts
        it, importing Mathlib again in a Mathlib session. The first
        measurement after a start is the baseline, so the cap bounds what the
        kept commands hold and not what the import does.
        """
        cap = _facade("_session_memory", _session_memory)()
        if not cap or self.server is None:
            return
        alive = getattr(self.server, "is_alive", None)
        if alive is not None and not alive():
            self._held_at_start = None
            return
        held = _facade("_held_memory", _held_memory)(self.server)
        if held is None:
            return
        if self._held_at_start is None:
            self._held_at_start = held
            return
        if held - self._held_at_start <= cap:
            return
        self._held_at_start = None
        self._quiet = None
        self.restarts += 1
        try:
            self.server.kill()
        except Exception:  # noqa: BLE001 - a server that will not die is started again anyway
            pass

    def close(self) -> None:
        """Stop the Lean process, if one is running.

        Letting the interpreter collect the server instead works, but the
        collection happens during shutdown, when the modules the server's own
        finalizer uses may already be gone; closing on purpose keeps that noise
        out of a test run. The reaper is told to forget the REPL first, since
        its process group will be gone, and its number may be another's.
        """
        self._forget()
        self._quiet = None
        server, self.server = self.server, None
        if server is not None:
            try:
                server.kill()
            except Exception:  # noqa: BLE001 - a session being closed cannot fail
                pass

    def _interrupted(self) -> None:
        """Stop a REPL whose command was interrupted, by Ctrl-C above all, so the process can end.

        lean-interact reads the REPL's answer in a thread of its own, which the
        interpreter waits for on its way out, before anything registered to
        run at exit, and which reads until the REPL answers. So a
        ``KeyboardInterrupt`` raised while the REPL was busy unwound
        ``lanky check`` and then left the process waiting until the attempt
        finished, a minute for a tactic bounded by heartbeats and as long as
        an unbounded one takes, with the REPL running for no one (#46). The
        REPL is stopped where the command is interrupted, which ends that
        read, and the next command starts another, as after a timeout.
        """
        self.close()

    def ready(self) -> bool:
        """Open the session, or start again the REPL a timeout killed; whether it is running.

        The oracle asks before it starts a fact's budget, so that starting the
        REPL, which in a Mathlib session imports Mathlib, is not counted
        against the first fact, or against the fact after a timeout. A core
        session sets :data:`QUIET_LINTERS` in the REPL here as well.
        """
        if not (self.start() and self._revive()):
            return False
        self._environment()
        return True

    def run(self, source: str, until: float | None = None) -> tuple[bool, str]:
        """Elaborate one declaration; ``(closed, first diagnostic)``.

        A declaration is closed when Lean reports no error and no ``sorry``:
        the kernel accepted the proof term the tactics built. A command
        interrupted by anything but an error, a ``KeyboardInterrupt`` above
        all, stops the REPL (:meth:`_interrupted`) and is raised again.

        ``until`` is a time on :func:`time.monotonic`'s clock, the end of a
        budget (see :class:`LeanOracle`): the command is given what is left of
        it, when that is less than :attr:`timeout`, and is not sent at all
        when nothing is left. What is left is read after the REPL is started
        again, if a timeout killed it.
        """
        closed, detail, _ = self.answer(source, until)
        return closed, detail

    def answer(self, source: str, until: float | None = None) -> tuple[bool, str, bool]:
        """:meth:`run`, and whether the answer is Lean's own.

        The third value is true when Lean elaborated the declaration and
        accepted it or reported an error in it, which the same source will
        get again from the same Lean, and false when the command was not
        answered: it timed out, the budget was spent, or the REPL could not
        be reached. Only an answer of Lean's own may be kept for next time
        (see :class:`ProofCache`).
        """
        from lean_interact import Command

        if not self.start():
            return False, self.error or "no Lean session", False
        self._recycle()
        if not self._revive():
            return False, self.error or "no Lean session", False
        timeout = self.timeout
        if until is not None:
            left = until - time.monotonic()
            if left <= 0:
                return False, BUDGET_SPENT, False
            timeout = min(timeout, left)
        environment = self._environment()
        if environment is not None:
            command = Command(cmd=source, env=environment)
        else:
            command = Command(cmd=source)
        try:
            response = self.server.run(command, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - a timeout must not stop the ladder
            return False, f"{type(exc).__name__}: {exc}", False
        except BaseException:
            self._interrupted()
            raise
        message = getattr(response, "message", None)
        if message is not None:
            return False, str(message), False
        problems = _errors(response)
        if getattr(response, "sorries", ()):
            problems.append("the proof was accepted with a sorry in it")
        if problems:
            lines = problems[0].strip().splitlines()
            return False, lines[0] if lines else "Lean reported an error with no message", True
        failure = _audit(source, response)
        if failure is not None:
            return False, failure, True
        return True, "", True

    def said(self, source: str, until: float | None = None) -> tuple[dict | None, str]:
        """Everything Lean says of one command, each message with where it is.

        :meth:`answer` keeps the first line of the first error, which is
        enough for a ladder's attempt and not for a written proof, whose
        report names the Python line each failing step came from
        (:mod:`lanky.proofs`): one command holds the whole proof, and Lean
        goes on after an error in one step, so it reports every step that
        fails. The record is ``{"messages": [...], "sorries": [...]}``, each
        message a dict of ``severity``, ``line`` and ``column`` (Lean's: the
        line counted from 1 in the command, the column from 0), ``end_line``,
        ``end_column`` and ``data``, and each ``sorry`` its ``line`` and
        ``column``; ``None`` with the reason when the command was not
        answered, as :meth:`answer` says it.
        """
        from lean_interact import Command

        if not self.start():
            return None, self.error or "no Lean session"
        self._recycle()
        if not self._revive():
            return None, self.error or "no Lean session"
        timeout = self.timeout
        if until is not None:
            left = until - time.monotonic()
            if left <= 0:
                return None, BUDGET_SPENT
            timeout = min(timeout, left)
        environment = self._environment()
        if environment is not None:
            command = Command(cmd=source, env=environment)
        else:
            command = Command(cmd=source)
        try:
            response = self.server.run(command, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - a timeout is a reason, not a crash
            return None, f"{type(exc).__name__}: {exc}"
        except BaseException:
            self._interrupted()
            raise
        message = getattr(response, "message", None)
        if message is not None:
            return None, str(message)
        return {
            "messages": [_message_record(item) for item in getattr(response, "messages", ())],
            "sorries": [
                _position_record(getattr(item, "start_pos", None))
                for item in getattr(response, "sorries", ())
            ],
        }, ""


#: Every session that opened, for :func:`kill_servers`.
_OPENED: weakref.WeakSet[LeanSession] = weakref.WeakSet()

#: The answers being asked of Lean now, by where the cache keeps them
#: (:meth:`ProofCache.key`): a session asked the same, under another name or
#: by another part, waits for the first answer and reads it back
#: (:meth:`LeanOracle._ask`), rather than asking Lean again at the same time.
_ASKING: dict[str, threading.Event] = {}
_ASKING_LOCK = threading.Lock()

# {{{ the sessions of a process

#: The session each Lean an oracle may run, core Lean or a Mathlib project, by
#: ``(project, REPL cache)``: every :class:`LeanOracle` of the process that is
#: not handed a session of its own takes it from here (:func:`_shared_session`),
#: and the pool of sessions an obligation's parts are checked in hangs from it
#: (:func:`_pool_of`). Every module of a test suite made an oracle of its own,
#: each oracle opened a pool of its own, and a suite with four jobs was killed
#: for memory with fourteen REPLs alive; now a process holds at most
#: ``LANKY_LEAN_JOBS`` core REPLs and ``LANKY_LEAN_MATHLIB_JOBS`` Mathlib ones.
#: The oracles check facts one at a time, so no two use a session at once.
_SHARED: dict[tuple[str | None, str], LeanSession] = {}
_SHARED_LOCK = threading.Lock()


def _shared_session(project: str | None) -> LeanSession:
    """The process's session for ``project`` (``None``: core Lean), made the first time.

    One that could not be started is not handed to the next oracle, which
    tries again, as an oracle of its own always did.
    """
    key = (project, _facade("default_cache_dir", default_cache_dir)())
    lock = _facade("_SHARED_LOCK", _SHARED_LOCK)
    shared = _facade("_SHARED", _SHARED)
    with lock:
        session = shared.get(key)
        if session is None or (session.error is not None and session.server is None):
            session = shared[key] = LeanSession(mathlib=project)
        return session


def _pool_of(first: LeanSession) -> list[LeanSession]:
    """The pool ``first`` heads: itself, then the twins made of it."""
    with _facade("_SHARED_LOCK", _SHARED_LOCK):
        if first._pool is None:
            first._pool = [first]
        return first._pool


def _jobs() -> int:
    """How many parts of an obligation Lean checks at once: ``LANKY_LEAN_JOBS``, or up to 4."""
    text = os.environ.get("LANKY_LEAN_JOBS")
    if text:
        try:
            return max(1, int(text))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


#: How many Mathlib sessions a process keeps for parts about reals, unless
#: ``LANKY_LEAN_MATHLIB_JOBS`` says otherwise, and never more than
#: ``LANKY_LEAN_JOBS``: each holds half a GB of its own, and imports Mathlib in
#: six seconds, while parts about reals are a few in a hundred and a claim's
#: ladder is one attempt after another.
DEFAULT_MATHLIB_JOBS = 2


def _mathlib_jobs() -> int:
    """How many parts about reals Lean checks at once (:data:`DEFAULT_MATHLIB_JOBS`)."""
    jobs = _facade("_jobs", _jobs)()
    text = os.environ.get("LANKY_LEAN_MATHLIB_JOBS")
    if text:
        try:
            return max(1, min(int(text), jobs))
        except ValueError:
            pass
    return max(1, min(DEFAULT_MATHLIB_JOBS, jobs))


# }}}


# {{{ the reaper

#: The program the reaper runs (see :func:`_reaper`). It reads process groups
#: from its standard input, a line each, a group to forget written with a
#: minus, and when its input ends it kills the groups it still has. It ignores
#: the signals a terminal or a ``kill`` of lanky's process group sends, so that
#: it is there when the input ends, and needs nothing but the standard library.
_REAPER_PROGRAM = """\
import os, signal, sys
for name in ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"):
    signal.signal(getattr(signal, name), signal.SIG_IGN)
groups = set()
for line in sys.stdin.buffer:
    word = line.strip()
    if word.startswith(b"-"):
        groups.discard(int(word[1:]))
    elif word:
        groups.add(int(word))
for group in groups:
    try:
        os.killpg(group, signal.SIGKILL)
    except OSError:
        pass
"""

#: This process's reaper, the pid of the process that started it, and the
#: groups it has been handed and not told to forget.
_REAPER: subprocess.Popen | None = None
_REAPER_OWNER: int | None = None
_WATCHED: set[int] = set()
_REAPER_LOCK = threading.Lock()


def _reaper() -> subprocess.Popen | None:
    """The process that kills this process's Lean REPLs when this process ends, however it ends.

    lean-interact starts the REPL in a session of its own, and the timeout
    of an attempt is kept by this process, so a process ended by a signal,
    which runs nothing on the way out, used to leave its REPL going on with
    the attempt it was given until the attempt finished (#46): within a
    minute for a tactic bounded by heartbeats, much longer for one that is
    not. That was ``lanky check`` of files with one root, or any program that
    calls :func:`lanky.check.check_path` or the oracle, ended by ``kill``, a
    child of ``lanky check`` sent ``SIGKILL``, and one busy in a long call that
    keeps its ``SIGTERM`` handler from running.

    The reaper is a small Python process, one per lanky process and started
    with the first REPL, that reads a pipe from this one (see
    :data:`_REAPER_PROGRAM`). The kernel closes the pipe when this process
    ends, whatever ends it, ``SIGKILL`` included, and the reaper then kills
    every REPL's process group it was handed and not told to forget. It is in
    a session of its own, so a signal sent to this process's group does not
    end it first. A process forked from this one lets go of this one's
    reaper (see :func:`_after_fork`), starts a reaper of its own for the
    REPLs it starts, and hands it none of this one's. ``None`` off
    POSIX, where there are no process groups to kill, and where the reaper
    cannot be started; the sessions then work as they did.
    """
    global _REAPER, _REAPER_OWNER
    if os.name != "posix":  # pragma: no cover - Windows has no process groups
        return None
    pid = os.getpid()
    if _REAPER_OWNER != pid:
        # a fork of the process that started the reaper: its groups are not ours
        _REAPER, _REAPER_OWNER = None, pid
        _sync_facade("_REAPER", _REAPER)
        _sync_facade("_REAPER_OWNER", _REAPER_OWNER)
        _WATCHED.clear()
    if _REAPER is not None and _REAPER.poll() is None:
        return _REAPER
    if not sys.executable:  # pragma: no cover - an embedded interpreter
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", _REAPER_PROGRAM],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:  # pragma: no cover - no interpreter to start
        return None
    _REAPER = process
    _sync_facade("_REAPER", _REAPER)
    atexit.register(_release_reaper, process)
    # a reaper started again after the last one ended is handed what that one had
    if _WATCHED and not _tell(process, "".join(f"{group}\n" for group in _WATCHED)):
        return None
    return process


def _tell(process: subprocess.Popen, text: str) -> bool:
    """Write to the reaper; whether it took it."""
    try:
        assert process.stdin is not None
        process.stdin.write(text.encode("ascii"))
        process.stdin.flush()
    except (OSError, ValueError):
        return False
    return True


def _watch_group(group: int) -> bool:
    """Hand a REPL's process group to the reaper; whether it is watched."""
    with _REAPER_LOCK:
        process = _reaper()
        if process is None or not _tell(process, f"{group}\n"):
            return False
        _WATCHED.add(group)
        return True


def _forget_group(group: int) -> None:
    """Tell the reaper to leave a process group alone: it is being stopped another way."""
    with _REAPER_LOCK:
        if group not in _WATCHED or _REAPER_OWNER != os.getpid():
            return
        _WATCHED.discard(group)
        if _REAPER is not None:
            _tell(_REAPER, f"-{group}\n")


def _after_fork() -> None:
    """In a forked process: let go of the parent's reaper, which the fork would keep waiting.

    A fork inherits the write end of the pipe the reaper reads, and the
    reaper sees the pipe close only when every process that holds it has
    ended, so with the fork still running, a parent ended by ``SIGKILL`` left
    its REPLs running until the fork ended too. The fork's copy of the pipe
    is pointed at ``/dev/null`` (closing the file object could wait on a lock
    a thread of the parent held at the fork, and closing its descriptor
    alone would leave the object to close whatever takes the number next),
    and the fork starts a reaper of its own for the REPLs it starts (see
    :func:`_reaper`). Its lock is a new one, for the same reason.
    """
    global _REAPER_LOCK
    _REAPER_LOCK = threading.Lock()
    _sync_facade("_REAPER_LOCK", _REAPER_LOCK)
    process = _REAPER
    if process is None or process.stdin is None:
        return
    try:
        descriptor = process.stdin.fileno()
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, descriptor, inheritable=False)
        finally:
            os.close(null)
    except (OSError, ValueError):  # pragma: no cover - a pipe already closed
        pass


if hasattr(os, "register_at_fork"):  # pragma: no branch - POSIX
    os.register_at_fork(after_in_child=_after_fork)


def _release_reaper(process: subprocess.Popen) -> None:
    """At an exit that runs anything: close the reaper's input, and wait for it to end.

    The sessions have closed by then and taken their groups back (see
    :meth:`LeanSession._opened`), so it ends without killing anything; a
    session still open has its REPL killed, as the session would have.
    """
    if _REAPER_OWNER != os.getpid():
        return
    try:
        if process.stdin is not None:
            process.stdin.close()
        process.wait(timeout=5)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass


# }}}


def kill_servers() -> None:
    """Kill the Lean process of every session in this process, and everything it started.

    A session stops its own when the interpreter exits, but a process ended by
    a signal runs nothing on the way out, and lean-interact starts the REPL in
    a session of its own, which no signal sent to this process or its process
    group reaches. The REPL then goes on with the attempt it was given, however
    long that runs, since the timeout is kept by the process that is gone, and
    ends only when it next reads its input and finds it closed. A process
    about to end of a signal calls this first: a child of ``lanky check``
    does, on ``SIGTERM`` (see :func:`lanky.cli._terminated`). A process that
    ends of a signal it does not handle, ``SIGKILL`` above all, runs nothing,
    and its REPLs are killed by its reaper instead (see :func:`_reaper`),
    once the kernel has closed the pipe the reaper reads; this is the
    quicker way for one that can run something.

    So this is written for a signal handler: it sends ``SIGKILL`` to the
    REPL's process group and returns, waiting for nothing and taking no lock,
    where :meth:`LeanSession.close` waits for the REPL and closes the pipes a
    thread may be reading. A server already reaped is left alone, since its
    process id may be another process's by now. A session whose server was
    killed and that goes on starts it again before its next command, as it
    does after a timeout.
    """
    opened = _facade("_OPENED", _OPENED)
    if os.name == "nt":
        # The driver can launch the REPL through a wrapper such as lake.
        # Terminating just the wrapper leaves its child computing.
        servers = [getattr(session.server, "_proc", None) for session in list(opened)]
        running = [server for server in servers if server is not None and server.poll() is None]
        if running:
            pids = [value for server in running for value in ("/PID", str(server.pid))]
            try:
                subprocess.run(
                    [
                        os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe"),
                        "/T",
                        "/F",
                        *pids,
                    ],
                    timeout=3,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
            for server in running:
                if server.poll() is None:
                    try:
                        server.kill()
                    except OSError:
                        pass
        return
    for session in list(opened):
        # lean-interact keeps the process it started, ``lake env repl``, there
        process = getattr(session.server, "_proc", None)
        if process is None or getattr(process, "returncode", 0) is not None:
            continue
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError):
            # no process groups here, or the REPL is not the leader of one
            try:
                process.kill()
            except OSError:  # pragma: no cover - ended since it was looked at
                pass
        except OSError:  # pragma: no cover - a group that is not this user's
            pass


def _errors(response: Any) -> list[str]:
    """The error diagnostics in a REPL response."""
    return [
        str(item.data)
        for item in getattr(response, "messages", ())
        if str(getattr(item, "severity", "")).endswith("error")
    ]


def _audit(source: str, response: Any) -> str | None:
    """Why Lean's answer to ``source`` does not pass its axiom audit; ``None`` when it does.

    The theorems audited are the ones lanky's audit at the end of the
    command names (:func:`lanky.audit.audited`), and each needs its positive
    answer among the messages (:func:`lanky.audit.audit_failure`). A command
    with no audit is not audited here: a session runs whatever source it is
    given, and the oracle sends none without one (:meth:`LeanOracle._ask`).
    """
    names = audited(source)
    if not names:
        return None
    messages = [str(getattr(item, "data", "")) for item in getattr(response, "messages", ())]
    return audit_failure(messages, names)


#: What the oracle answers for a command it will not send: one that declares
#: a theorem and does not end with lanky's axiom audit of it.
UNAUDITED = "the command has no axiom audit, so lanky does not send it as a proof"


def _position_record(position: Any) -> dict[str, int | None]:
    """A REPL position as ``{"line": ..., "column": ...}``; ``None`` for each part it lacks."""
    return {
        "line": getattr(position, "line", None),
        "column": getattr(position, "column", None),
    }


def _message_record(item: Any) -> dict[str, Any]:
    """One message of a REPL response as plain data (see :meth:`LeanSession.said`)."""
    start = _position_record(getattr(item, "start_pos", None))
    end = _position_record(getattr(item, "end_pos", None))
    severity = str(getattr(item, "severity", ""))
    return {
        "severity": severity.rsplit(".", 1)[-1],
        "line": start["line"],
        "column": start["column"],
        "end_line": end["line"],
        "end_column": end["column"],
        "data": str(getattr(item, "data", "")),
    }


def _problems(response: Any) -> list[str]:
    """What went wrong with a REPL command: the REPL's own error, or Lean's errors."""
    message = getattr(response, "message", None)
    return [str(message)] if message is not None else _errors(response)


def _import_failure(directory: str, lake: str = "lake") -> str | None:
    """What Lean says when it imports Mathlib on its own in ``directory``; ``None`` for nothing.

    The REPL loses the error of an import that fails (see
    :meth:`LeanSession._import_mathlib`), and Lean run on ``import Mathlib``
    in the project's environment, ``lake env lean --stdin``, reports it:
    ``failed to read file '.../Basic.ir', invalid header``. The first error
    it reports is returned, without the position Lean puts before it.
    ``None`` when it reports none, does not finish in
    :data:`MATHLIB_IMPORT_TIMEOUT`, or cannot be started; the process and
    whatever it started are killed if they have to be.
    """
    import_timeout = _facade("MATHLIB_IMPORT_TIMEOUT", MATHLIB_IMPORT_TIMEOUT)
    try:
        process = subprocess.Popen(
            [lake, "env", "lean", "--stdin"],
            cwd=directory,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except (OSError, ValueError):
        return None

    def kill() -> None:
        killpg = getattr(os, "killpg", None)
        with contextlib.suppress(OSError):
            if killpg is not None:
                killpg(process.pid, signal.SIGKILL)
            else:  # pragma: no cover - Windows, where there is no process group
                process.kill()

    try:
        output, _ = process.communicate("import Mathlib\n", timeout=import_timeout)
    except subprocess.TimeoutExpired:
        kill()
        process.communicate()
        return None
    except BaseException:
        kill()
        raise
    marker = "error: "
    for line in (output or "").splitlines():
        at = line.find(marker)
        if at >= 0 and line[at + len(marker) :].strip():
            return line[at + len(marker) :].strip()
    return None


# }}}
