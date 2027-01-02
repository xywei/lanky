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

from lanky import costs
from lanky import mathlib as mathlib_mode
from lanky.audit import audit_failure, audited, axioms_of
from lanky.plugins import registry

__all__ = [
    "BUDGET_SPENT",
    "BUILD_LOCK",
    "DEFAULT_MATHLIB_JOBS",
    "DEFAULT_SESSION_MEMORY",
    "DEFAULT_HEARTBEATS",
    "DEFAULT_TIMEOUT",
    "MATHLIB_IMPORT_TIMEOUT",
    "MATHLIB_PROBE",
    "QUIET_LINTERS",
    "QUIET_TIMEOUT",
    "UNAUDITED",
    "LeanSession",
    "candidate_versions",
    "default_cache_dir",
    "heartbeats",
    "kill_servers",
    "out_of_heartbeats",
]


#: Lean's own count of steps for one attempt, which stops it at the same point on every
#: machine. ``LANKY_LEAN_HEARTBEATS`` gives an attempt more.
DEFAULT_HEARTBEATS = 200_000
#: Seconds for one attempt: a guard for a tactic that does not count its heartbeats.
DEFAULT_TIMEOUT = float(os.environ.get("LANKY_LEAN_TIMEOUT", "300"))
BUDGET_SPENT = "the budget ran out before the attempt was sent"
DEFAULT_SESSION_MEMORY = 512.0
MATHLIB_IMPORT_TIMEOUT = float(os.environ.get("LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT", "600"))
MATHLIB_PROBE = "#check (∑ i ∈ Finset.range 2, (i : ℝ))"
QUIET_LINTERS = "set_option linter.all false"
QUIET_TIMEOUT = 30.0
BUILD_LOCK = "build.lock"
DEFAULT_MATHLIB_JOBS = 2
UNAUDITED = "the command has no axiom audit, so lanky does not send it as a proof"


def _session_memory() -> float:
    text = os.environ.get("LANKY_LEAN_SESSION_MEMORY")
    if text:
        try:
            return max(0.0, float(text))
        except ValueError:
            pass
    return DEFAULT_SESSION_MEMORY


def _anonymous_kib(pid: int) -> int | None:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as status:
            for line in status:
                if line.startswith("RssAnon:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _children(pid: int) -> list[int] | None:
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
    children = _children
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
    pid = getattr(getattr(server, "_proc", None), "pid", None)
    if pid is None:
        return None
    held = [kib for kib in map(_anonymous_kib, _process_tree(pid)) if kib is not None]
    return sum(held) / 1024.0 if held else None


def _spent(until: float | None) -> bool:
    return until is not None and time.monotonic() >= until


def _out_of_time(detail: str) -> bool:
    return detail == BUDGET_SPENT or detail.startswith("TimeoutError")


def heartbeats() -> int:
    """How many heartbeats Lean gives one attempt (``LANKY_LEAN_HEARTBEATS``)."""
    text = os.environ.get("LANKY_LEAN_HEARTBEATS")
    if text is None or not text.strip():
        return DEFAULT_HEARTBEATS
    if not text.strip().isdecimal() or int(text) == 0:
        raise ValueError(f"LANKY_LEAN_HEARTBEATS is {text!r}, which is not a whole number above 0")
    return int(text)


def out_of_heartbeats(detail: str) -> bool:
    """Whether Lean stopped an attempt at its heartbeats, as it would on any machine."""
    return "deterministic" in detail and "timeout" in detail


# {{{ choosing a Lean version


def _lean_interact_installed() -> bool:
    try:
        spec = find_spec("lean_interact")
    except (ImportError, ValueError):  # pragma: no cover - a broken installation
        return False
    return spec is not None and spec.origin is not None


_LEAN_VERSION_CACHE: dict[str, str | None] = {}
_ELAN_VERSIONS_CACHE: dict[tuple[str, str], tuple[str, ...]] = {}


def _lean_on_path_version() -> str | None:
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        return None
    if lean_bin in _LEAN_VERSION_CACHE:
        return _LEAN_VERSION_CACHE[lean_bin]
    try:
        output = subprocess.run(
            [lean_bin, "--version"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    found = re.search(r"(\d+\.\d+\.\d+(?:-\w+)?)", output)
    version = f"v{found.group(1)}" if found else None
    _LEAN_VERSION_CACHE[lean_bin] = version
    return version


def _elan_versions() -> list[str]:
    elan_bin = shutil.which("elan")
    if elan_bin is None:
        return []
    cache_key = (elan_bin, os.environ.get("ELAN_HOME", ""))
    cached = _ELAN_VERSIONS_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)
    try:
        output = subprocess.run(
            [elan_bin, "toolchain", "list"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    versions = []
    for line in output.splitlines():
        found = re.search(r"lean4:v?(\d+\.\d+\.\d+(?:-\w+)?)", line)
        if found:
            versions.append(f"v{found.group(1)}")
    ordered = sorted(set(versions), key=_version_key, reverse=True)
    _ELAN_VERSIONS_CACHE[cache_key] = tuple(ordered)
    return ordered


def _version_key(version: str) -> tuple:
    found = re.match(r"v?(\d+)\.(\d+)\.(\d+)(?:-(\w+))?", version)
    if not found:
        return (0, 0, 0, 1, "")
    major, minor, patch, suffix = found.groups()
    return (int(major), int(minor), int(patch), 0 if suffix else 1, suffix or "")


_RESOLVED: str | None | tuple[()] = ()


def candidate_versions() -> list[str | None]:
    """Lean versions to try in order when opening a session."""
    pinned = os.environ.get("LANKY_LEAN_VERSION")
    if pinned:
        return [pinned]
    candidates: list[str | None] = []
    if _RESOLVED != ():
        candidates.append(_RESOLVED)
    on_path = _lean_on_path_version()
    if on_path is not None and on_path not in candidates:
        candidates.append(on_path)
    for version in _elan_versions():
        if version not in candidates:
            candidates.append(version)
    if None not in candidates:
        candidates.append(None)
    return candidates


# }}}


# {{{ the session


def _quieten() -> None:
    if not os.environ.get("LANKY_LEAN_VERBOSE"):
        logging.getLogger("lean_interact").setLevel(logging.ERROR)


def default_cache_dir() -> str:
    """REPL cache directory (``$LANKY_LEAN_CACHE_DIR`` or XDG cache)."""
    chosen = os.environ.get("LANKY_LEAN_CACHE_DIR")
    if chosen:
        return chosen
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "lanky", "lean-repl")


@contextlib.contextmanager
def _setting_up(cache_dir: str) -> Iterator[None]:
    handle = _locked(os.path.join(cache_dir, BUILD_LOCK))
    if handle is None:
        yield
        return
    with handle:
        yield


def _locked(path: str) -> Any:
    try:
        import fcntl

        os.makedirs(os.path.dirname(path), exist_ok=True)
        handle = open(path, "a", encoding="utf-8")
    except (ImportError, OSError):
        return None
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
    except OSError:
        handle.close()
        return None
    except BaseException:
        handle.close()
        raise
    return handle


class LeanSession:
    """A Lean REPL opened on demand, restarted on timeout or memory cap."""

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        cache_dir: str | None = None,
        mathlib: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.cache_dir = cache_dir or default_cache_dir()
        self.mathlib = mathlib
        self.server: Any = None
        self.version: str | None = None
        self.error: str | None = None
        self.environment: int | None = None
        self.mathlib_revision: str | None = None
        #: The key of the Mathlib this process imported, in a tuple of its own: ``None``
        #: before an import, and ``(None,)`` where no key names what was imported.
        self.imported: tuple[str | None] | None = None
        self._group: int | None = None
        self._config: Any = None
        self._held_at_start: float | None = None
        self.restarts = 0
        self._pool: list[LeanSession] | None = None
        self._quiet: tuple[int | None] | None = None

    def twin(self) -> LeanSession:
        """Another session sharing this running REPL's configuration and project."""
        if self.server is None:
            raise ValueError("only a running session has a twin")
        other = LeanSession(self.timeout, self.cache_dir, self.mathlib)
        other._config = getattr(self.server, "config", None)
        other.version = self.version
        other.mathlib_revision = self.mathlib_revision
        return other

    def start(self) -> bool:
        """Open the session, recording :attr:`error` on failure."""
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
            except Exception as exc:  # noqa: BLE001
                self.error = f"the Lean REPL did not start ({exc})"
                return False
            return self._open_project_environment()
        options: dict[str, Any] = {"cache_dir": self.cache_dir} if self.cache_dir else {}
        if self.mathlib is not None:
            return self._start_with_mathlib(LeanREPLConfig, LeanServer, options)
        reasons = []
        for version in candidate_versions():
            try:
                with _setting_up(self.cache_dir):
                    config = LeanREPLConfig(lean_version=version, **options)
                self.server = LeanServer(config)
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"{version or 'newest supported'}: {exc}")
                continue
            global _RESOLVED
            _RESOLVED = version
            self.version = version or getattr(config, "lean_version", None)
            self._opened()
            return True
        self.error = "no Lean REPL could be built (" + "; ".join(reasons[-2:]) + ")"
        return False

    def _start_with_mathlib(self, config_class: Any, server_class: Any, options: dict) -> bool:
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
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
            self.error = f"the Lean REPL did not start in the Mathlib project ({exc})"
            return False
        return self._open_project_environment()

    def _open_project_environment(self) -> bool:
        if self.mathlib is not None:
            self._watch()
            if not self._import_mathlib():
                self.close()
                return False
        self._opened()
        return True

    def _opened(self) -> None:
        self._watch()
        atexit.register(self.close)
        _OPENED.add(self)

    def _watch(self) -> None:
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
        group, self._group = self._group, None
        if group is not None:
            _forget_group(group)

    def _import_mathlib(self) -> bool:
        from lean_interact import Command

        import_timeout = MATHLIB_IMPORT_TIMEOUT
        probe_cmd = MATHLIB_PROBE
        # Read before and after: a project changed in between has no key here, and a
        # project changed later is not what this process answers from.
        self.imported = (None,)
        key = mathlib_mode.build_key(self.mathlib)
        try:
            response = self.server.run(Command(cmd="import Mathlib"), timeout=import_timeout)
        except TimeoutError:
            self.error = (
                f"Mathlib could not be imported from {self.mathlib} in "
                f"{import_timeout:g} s; LANKY_LEAN_MATHLIB_IMPORT_TIMEOUT "
                "gives the import more seconds"
            )
            return False
        except Exception as exc:  # noqa: BLE001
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
            probe = self.server.run(
                Command(cmd=probe_cmd, env=environment), timeout=import_timeout
            )
        except Exception:  # noqa: BLE001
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
                self.error = (
                    f"Mathlib from {self.mathlib} does not read what lanky prints: "
                    f"Lean answered `{probe_cmd}` with {failed[0]}; "
                    f"`python -m lanky.mathlib {self.mathlib}` sets up the Mathlib "
                    "lanky's statements are written for"
                )
            return False
        self.environment = self._quieted(environment)
        if key is not None and key == mathlib_mode.build_key(self.mathlib):
            self.imported = (key,)
        return True

    def _quieted(self, environment: int | None) -> int | None:
        try:
            from lean_interact import Command

            options = QUIET_LINTERS
            if (given := heartbeats()) != DEFAULT_HEARTBEATS:
                options += f"\nset_option maxHeartbeats {given}"
            command = (
                Command(cmd=options)
                if environment is None
                else Command(cmd=options, env=environment)
            )
            response = self.server.run(command, timeout=max(self.timeout, QUIET_TIMEOUT))
        except Exception:  # noqa: BLE001
            return environment
        except BaseException:
            self._interrupted()
            raise
        quiet = getattr(response, "env", None)
        return environment if quiet is None or _problems(response) else quiet

    def _environment(self) -> int | None:
        if self.mathlib is not None:
            return self.environment
        if self._quiet is None:
            self._quiet = (self._quieted(None),)
        return self._quiet[0]

    def _not_imported(self, said: str) -> str:
        return (
            f"Mathlib could not be imported from {self.mathlib}: {said}; "
            "run `lake exe cache get!` there"
        )

    def _import_failure(self) -> str | None:
        config = getattr(self.server, "config", None)
        lake = str(getattr(config, "lake_path", None) or "lake")
        assert self.mathlib is not None
        return _import_failure(os.path.expanduser(self.mathlib), lake)

    def _revive(self) -> bool:
        alive = getattr(self.server, "is_alive", None)
        if alive is None or alive():
            return True
        try:
            self.server.start()
        except Exception as exc:  # noqa: BLE001
            self.error = f"the Lean REPL could not be restarted ({exc})"
            return False
        self._quiet = None
        self._watch()
        return True if self.mathlib is None else self._import_mathlib()

    def _recycle(self) -> None:
        cap = _session_memory()
        if not cap or self.server is None:
            return
        alive = getattr(self.server, "is_alive", None)
        if alive is not None and not alive():
            self._held_at_start = None
            return
        held = _held_memory(self.server)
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
        with contextlib.suppress(Exception):
            self.server.kill()

    def close(self) -> None:
        """Stop the Lean process if running."""
        self._forget()
        self._quiet = None
        self.imported = None
        server, self.server = self.server, None
        if server is not None:
            with contextlib.suppress(Exception):
                server.kill()

    def _interrupted(self) -> None:
        self.close()

    def ready(self) -> bool:
        """Ensure the session is started, alive, and has linters quieted."""
        if not (self.start() and self._revive()):
            return False
        self._environment()
        return True

    def _send(self, source: str, until: float | None) -> tuple[Any | None, str]:
        """Send ``source`` to the REPL; return ``(response, "")`` or ``(None, reason)``."""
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
        command = (
            Command(cmd=source, env=environment)
            if environment is not None
            else Command(cmd=source)
        )
        costs.count("lean", attempts=1)
        try:
            response = self.server.run(command, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        except BaseException:
            self._interrupted()
            raise
        message = getattr(response, "message", None)
        if message is not None:
            return None, str(message)
        if any(out_of_heartbeats(said) for said in _errors(response)):
            costs.count("lean", out_of_heartbeats=1)
        return response, ""

    def run(self, source: str, until: float | None = None) -> tuple[bool, str]:
        """Elaborate one declaration; return ``(closed, first_diagnostic)``."""
        closed, detail, _ = self.answer(source, until)
        return closed, detail

    def answer(self, source: str, until: float | None = None) -> tuple[bool, str, bool]:
        """Like :meth:`run`, also returning whether Lean itself answered."""
        closed, detail, answered, _ = self.answer_with_audit(source, until)
        return closed, detail, answered

    def answer_with_audit(
        self, source: str, until: float | None = None
    ) -> tuple[bool, str, bool, tuple[str, ...]]:
        """Elaborate ``source`` and return ``(closed, detail, answered, audited_axioms)``."""
        response, reason = self._send(source, until)
        if response is None:
            return False, reason, False, ()
        problems = _errors(response)
        if getattr(response, "sorries", ()):
            problems.append("the proof was accepted with a sorry in it")
        if problems:
            lines = problems[0].strip().splitlines()
            first = lines[0] if lines else "Lean reported an error with no message"
            if first.strip() == "unsolved goals" and len(lines) > 1:
                goal_line = next((ln.strip() for ln in lines[1:] if "⊢" in ln), None)
                if goal_line:
                    first = f"{first} ({goal_line})"
            return (
                False,
                first,
                True,
                (),
            )
        failure = _audit(source, response)
        if failure is not None:
            return False, failure, True, ()
        names = audited(source)
        found_axioms: list[str] = []
        if names:
            messages = [
                str(getattr(item, "data", "")) for item in getattr(response, "messages", ())
            ]
            parsed = axioms_of(messages)
            for name in names:
                plain = name.replace("«", "").replace("»", "")
                for group in parsed.get(plain, ()):
                    found_axioms.extend(group)
        return True, "", True, tuple(sorted(set(found_axioms)))

    def said(self, source: str, until: float | None = None) -> tuple[dict | None, str]:
        """Return every message and sorry position from one command, or ``(None, reason)``."""
        response, reason = self._send(source, until)
        if response is None:
            return None, reason
        return {
            "messages": [_message_record(item) for item in getattr(response, "messages", ())],
            "sorries": [
                _position_record(getattr(item, "start_pos", None))
                for item in getattr(response, "sorries", ())
            ],
        }, ""


_OPENED: weakref.WeakSet[LeanSession] = weakref.WeakSet()
_ASKING: dict[str, threading.Event] = {}
_ASKING_LOCK = threading.Lock()
_SHARED: dict[tuple[str | None, str], LeanSession] = {}
_SHARED_LOCK = threading.Lock()


def _shared_session(project: str | None) -> LeanSession:
    key = (project, default_cache_dir())
    with _SHARED_LOCK:
        session = _SHARED.get(key)
        if session is None or (session.error is not None and session.server is None):
            session = _SHARED[key] = LeanSession(mathlib=project)
        return session


def _pool_of(first: LeanSession) -> list[LeanSession]:
    with _SHARED_LOCK:
        if first._pool is None:
            first._pool = [first]
        return first._pool


def _jobs() -> int:
    text = os.environ.get("LANKY_LEAN_JOBS")
    if text:
        try:
            return max(1, int(text))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


def _mathlib_jobs() -> int:
    jobs = _jobs()
    text = os.environ.get("LANKY_LEAN_MATHLIB_JOBS")
    if text:
        try:
            return max(1, min(int(text), jobs))
        except ValueError:
            pass
    return max(1, min(DEFAULT_MATHLIB_JOBS, jobs))


# {{{ the reaper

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

_REAPER: subprocess.Popen | None = None
_REAPER_OWNER: int | None = None
_WATCHED: set[int] = set()
_REAPER_LOCK = threading.Lock()


def _reaper() -> subprocess.Popen | None:
    global _REAPER, _REAPER_OWNER
    if os.name != "posix":  # pragma: no cover
        return None
    pid = os.getpid()
    if _REAPER_OWNER != pid:
        _REAPER, _REAPER_OWNER = None, pid
        _WATCHED.clear()
    if _REAPER is not None and _REAPER.poll() is None:
        return _REAPER
    if not sys.executable:  # pragma: no cover
        return None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", _REAPER_PROGRAM],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:  # pragma: no cover
        return None
    _REAPER = process
    atexit.register(_release_reaper, process)
    if _WATCHED and not _tell(process, "".join(f"{group}\n" for group in _WATCHED)):
        return None
    return process


def _tell(process: subprocess.Popen, text: str) -> bool:
    try:
        assert process.stdin is not None
        process.stdin.write(text.encode("ascii"))
        process.stdin.flush()
    except (OSError, ValueError):
        return False
    return True


def _watch_group(group: int) -> bool:
    with _REAPER_LOCK:
        process = _reaper()
        if process is None or not _tell(process, f"{group}\n"):
            return False
        _WATCHED.add(group)
        return True


def _forget_group(group: int) -> None:
    with _REAPER_LOCK:
        if group not in _WATCHED or _REAPER_OWNER != os.getpid():
            return
        _WATCHED.discard(group)
        if _REAPER is not None:
            _tell(_REAPER, f"-{group}\n")


def _after_fork() -> None:
    global _REAPER_LOCK
    _REAPER_LOCK = threading.Lock()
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
    except (OSError, ValueError):  # pragma: no cover
        pass


if hasattr(os, "register_at_fork"):  # pragma: no branch
    os.register_at_fork(after_in_child=_after_fork)


def _release_reaper(process: subprocess.Popen) -> None:
    if _REAPER_OWNER != os.getpid():
        return
    with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
        if process.stdin is not None:
            process.stdin.close()
        process.wait(timeout=5)


# }}}


def kill_servers() -> None:
    """Kill the Lean REPL process group of every session opened in this process."""
    opened = _OPENED
    if os.name == "nt":
        servers = [getattr(session.server, "_proc", None) for session in list(opened)]
        running = [server for server in servers if server is not None and server.poll() is None]
        if running:
            pids = [value for server in running for value in ("/PID", str(server.pid))]
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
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
            for server in running:
                if server.poll() is None:
                    with contextlib.suppress(OSError):
                        server.kill()
        return
    for session in list(opened):
        process = getattr(session.server, "_proc", None)
        if process is None or getattr(process, "returncode", 0) is not None:
            continue
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError):
            with contextlib.suppress(OSError):
                process.kill()
        except OSError:  # pragma: no cover
            pass


def _errors(response: Any) -> list[str]:
    return [
        str(item.data)
        for item in getattr(response, "messages", ())
        if str(getattr(item, "severity", "")).endswith("error")
    ]


def _audit(source: str, response: Any) -> str | None:
    names = audited(source)
    if not names:
        return None
    messages = [str(getattr(item, "data", "")) for item in getattr(response, "messages", ())]
    return audit_failure(messages, names)


def _position_record(position: Any) -> dict[str, int | None]:
    return {
        "line": getattr(position, "line", None),
        "column": getattr(position, "column", None),
    }


def _message_record(item: Any) -> dict[str, Any]:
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
    message = getattr(response, "message", None)
    return [str(message)] if message is not None else _errors(response)


def _import_failure(directory: str, lake: str = "lake") -> str | None:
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
            else:  # pragma: no cover
                process.kill()

    try:
        output, _ = process.communicate("import Mathlib\n", timeout=MATHLIB_IMPORT_TIMEOUT)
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


registry.register_cleanup(kill_servers)
