"""Low-level child-process lifecycle and pipe-streaming helpers for ``lanky check``.

Checking files across multiple source roots spawns one child interpreter per
source root so modules with identical names (e.g. two ``helpers.py`` files) do
not collide in ``sys.modules``. This private module isolates the OS-specific
plumbing behind that:

- Parent-death monitoring (Linux ``PR_SET_PDEATHSIG``, POSIX ppid polling,
  Windows inheritable stop pipe) and ``SIGTERM`` cleanup of child Lean REPLs.
- Interpreter flag forwarding (``-O``, ``-W``, ``-X``, ``-P``) and child launch.
- Non-blocking, encoding-safe pipe streaming that stops at the last byte written
  before child exit even when a descendant inherits and holds the pipe open
  (POSIX ``selectors`` + ``fcntl.ioctl(..., FIONREAD)``; Windows
  ``_winapi.PeekNamedPipe``).
"""

from __future__ import annotations

import codecs
import functools
import json
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, TextIO

#: Bootstrap program run by a child process to check the files of one source
#: root. It reads its spec from ``sys.argv[1]`` and installs the parent's
#: ``sys.path`` and ``sys.argv`` before importing anything of lanky's, so it
#: finds lanky, plugins, and every module a checked file imports where the
#: parent would. ``-P`` keeps the working directory off ``sys.path`` until then,
#: so a local ``json.py`` cannot shadow the standard library.
CHILD_BOOTSTRAP = """\
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    spec = json.load(handle)
if len(sys.argv) == 3:
    spec["stop_handle"] = int(sys.argv[2])
sys.path[:] = spec["path"]
sys.argv[:] = spec["argv"]
from lanky.cli import _check_in_child
raise SystemExit(_check_in_child(spec))
"""

#: ``PR_SET_PDEATHSIG``, the ``prctl`` option that has Linux signal a process
#: when the thread that started it ends.
_PR_SET_PDEATHSIG = 1

#: How often a child without ``PR_SET_PDEATHSIG`` asks who its parent is, in seconds.
_PARENT_POLL = 0.5

#: How often a thread copying a stream looks at whether the child has exited,
#: in seconds, while the stream is quiet.
_POLL = 0.1

#: The most a thread copying a stream reads at once, in bytes.
_CHUNK = 65536

#: How long a child sent ``SIGTERM`` has to end before it is sent ``SIGKILL``,
#: in seconds (see :func:`stop`).
DEFAULT_STOP_GRACE = 5.0


def end_with_parent(parent: int, stop_handle: int | None = None) -> None:
    """Have this child sent ``SIGTERM`` when the ``lanky check`` that started it ends.

    A ``SIGTERM`` or a ``SIGKILL`` sent to the command's process alone, and not
    to its process group, ends it at once with nothing run on the way out, so
    it cannot pass the signal on. On Linux the kernel is asked to send the
    child ``SIGTERM`` when its parent ends (``PR_SET_PDEATHSIG``); elsewhere,
    or where that is refused, a daemon thread asks for the parent's pid twice
    a second and sends it when the parent is no longer the one that started
    the child. ``SIGTERM`` ends a child, whose checked files have not been
    imported yet, once it has killed the Lean REPLs it started (see
    :func:`_terminated`), and leaves a checked file that handles it to handle
    it.

    ``parent`` is the pid of the command's process, which the spec hands
    down: a parent that ended before either of the two was in place is
    already gone, and the child ends at once. On Windows the parent owns the
    only writer of a dedicated pipe. Cancellation or process exit closes it.
    """
    if stop_handle is not None:
        import msvcrt

        os.set_handle_inheritable(stop_handle, False)
        descriptor = msvcrt.open_osfhandle(stop_handle, os.O_RDONLY | os.O_BINARY)
        threading.Thread(target=_watch_stop_pipe, args=(descriptor,), daemon=True).start()
        return
    signal.signal(signal.SIGTERM, functools.partial(_terminated, os.getpid()))
    if not (sys.platform.startswith("linux") and _signal_at_parent_death()):
        threading.Thread(target=_watch_parent, args=(parent,), daemon=True).start()
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGTERM)


def _watch_stop_pipe(descriptor: int) -> None:
    """End this Windows root check and its Lean processes when the parent lets go."""
    try:
        with os.fdopen(descriptor, "rb", buffering=0) as pipe:
            try:
                pipe.read(1)
            except BrokenPipeError:
                pass
        lean = sys.modules.get("lanky.oracles.lean")
        if lean is not None:
            lean.kill_servers()
    finally:
        os._exit(1)


def _terminated(child: int, signum: int, frame: Any) -> None:
    """End this child on ``SIGTERM``, once the Lean REPLs it started are killed.

    No signal that ends this process reaches a REPL, which would go on with
    the attempt it was given for as long as that runs (see
    :func:`lanky.oracles.lean.kill_servers`). Nothing else is run on the way
    out: the child then ends of the signal, as it would with no handler.

    Further ``SIGTERM`` is ignored meanwhile, because more can come: Linux
    sends the parent-death signal each time the thread the child is attached
    to ends, and the child is attached to the next thread of the command's
    process until the last one has ended. A process forked from the child
    (``multiprocessing``, say) inherits this handler with copies of the
    sessions, whose REPLs are the child's, and ``child``, the child's pid,
    keeps it from killing them.
    """
    signal.signal(signum, signal.SIG_IGN)
    try:
        lean = sys.modules.get("lanky.oracles.lean")
        if lean is not None and os.getpid() == child:
            lean.kill_servers()
    finally:
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)


def _signal_at_parent_death() -> bool:
    """Ask Linux to send this process ``SIGTERM`` when its parent ends; whether it agreed."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0) == 0
    except (ImportError, OSError, AttributeError):  # pragma: no cover - a libc without prctl
        return False


def _watch_parent(parent: int) -> None:  # pragma: no cover - the fallback off Linux
    """Send this process ``SIGTERM`` once its parent is no longer ``parent``.

    An orphan is handed to another parent on macOS and the other POSIX
    systems, so its parent's pid changes.
    """
    while os.getppid() == parent:
        time.sleep(_PARENT_POLL)
    os.kill(os.getpid(), signal.SIGTERM)


def interpreter_flags() -> list[str]:
    """This interpreter's command-line options, for a child to be started with.

    ``subprocess._args_from_interpreter_flags`` is what ``multiprocessing``
    starts its workers with: the options that ``sys.flags`` and
    ``sys.warnoptions`` record (``-O``, ``-B``, ``-E``, ``-s``, ``-W`` and the
    rest) and the ``-X`` options it knows. It is private, so a Python without
    it gets none of those, and so does a program that took out of
    ``sys.warnoptions`` an entry ``sys.flags`` implies, which the function
    refuses. Every other ``-X`` option in ``sys._xoptions``
    (``int_max_str_digits``, say, which changes what ``int`` does) is added
    after them, as it was given.
    """
    from_flags = getattr(subprocess, "_args_from_interpreter_flags", None)
    try:
        options: list[str] = list(from_flags()) if from_flags is not None else []
    except ValueError:  # pragma: no cover - sys.warnoptions edited by the program
        options = []
    for name, value in getattr(sys, "_xoptions", {}).items():
        option = name if value is True else f"{name}={value}"
        if option not in options:
            options += ["-X", option]
    return options


def start_child(spec_path: Path) -> subprocess.Popen:
    """Start :data:`CHILD_BOOTSTRAP` on a spec, with both its output streams piped here.

    The child's interpreter is this one, with its command-line options (see
    :func:`interpreter_flags`), and ``-P``, whose reason is at :data:`CHILD_BOOTSTRAP`.

    Raises:
        OSError: If the child cannot be started.
    """
    options = interpreter_flags()
    if "-P" not in options and "-I" not in options:
        options.append("-P")
    command = [sys.executable, *options, "-c", CHILD_BOOTSTRAP, str(spec_path)]
    if os.name != "nt":
        return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    import msvcrt

    read_fd, write_fd = os.pipe()
    writer = os.fdopen(write_fd, "wb", buffering=0)
    try:
        handle = msvcrt.get_osfhandle(read_fd)
        os.set_handle_inheritable(handle, True)
        startup = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [handle]})
        child = subprocess.Popen(
            [*command, str(handle)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            startupinfo=startup,
            close_fds=True,
        )
        child._lanky_stop_pipe = writer
        return child
    except BaseException:
        writer.close()
        raise
    finally:
        os.close(read_fd)


def follow(child: subprocess.Popen, *, stop_grace: float = DEFAULT_STOP_GRACE) -> int:
    """Copy a child's output here as it comes, wait for it, and return its exit code.

    Its standard output is copied to ``sys.stdout`` and its standard error to
    ``sys.stderr``, each line as the child prints it, so the ledgers appear
    as they are checked and wherever this process's output goes, which need
    not be the terminal the child would write to directly (a test capturing
    ``sys.stdout``, say). Each stream is read by a thread of its own, and
    this one waits for the child. The thread copying standard error keeps
    reading even when ``sys.stderr`` fails, so that a child writing a lot to
    it never blocks on a full pipe.

    Once the child has exited, everything it wrote is in the pipes, and a
    stream is copied up to the last byte it held then, which is the end of
    the stream unless a process the child started still has it. Such a
    process, a server a checked file left running with the child's output as
    its own, say, keeps the stream from ending, and used to hold this process
    up until it closed it. What it writes after the child has exited is read
    and dropped, never copied, so that it neither blocks on a full pipe nor
    lands among the ledgers of the roots after this one. However often it
    writes, nothing written after the child exited is waited for, and
    however slowly this process's own output takes what is copied (a pager's,
    say), nothing the child wrote is lost.

    When copying fails here, because this process's own output is closed, the
    child is stopped (see :func:`stop`), and the exception is raised here
    once the child has been reaped and the rest of what it wrote copied; so
    is an interrupt (a ``KeyboardInterrupt`` that reached this process and
    not the child) while the child is waited for. The child would otherwise
    keep checking for no one.
    """
    assert child.stdout is not None and child.stderr is not None
    exited = threading.Event()
    failures: list[BaseException] = []
    copies: list[threading.Event] = []
    for source, sink, keep_reading in (
        (child.stdout, sys.stdout, False),
        (child.stderr, sys.stderr, True),
    ):
        copied = threading.Event()
        threading.Thread(
            target=_copy_from_child,
            args=(child, source, sink, keep_reading, exited, copied, failures, stop_grace),
            daemon=True,
        ).start()
        copies.append(copied)
    try:
        returncode = child.wait()
    except BaseException:
        stop(child, stop_grace=stop_grace)
        raise
    finally:
        exited.set()
        if pipe := getattr(child, "_lanky_stop_pipe", None):
            pipe.close()
        for copied in copies:
            copied.wait()
    if failures:
        raise failures[0]
    return returncode


def _copy_from_child(
    child: subprocess.Popen,
    source: BinaryIO,
    sink: TextIO | None,
    keep_reading: bool,
    exited: threading.Event,
    copied: threading.Event,
    failures: list[BaseException],
    stop_grace: float = DEFAULT_STOP_GRACE,
) -> None:
    """Copy one of a child's streams, in a thread of its own (see :func:`follow`).

    A failure to copy is kept in ``failures`` for :func:`follow` to raise,
    and stops the child, which :func:`follow` is waiting for. ``copied`` is
    set once nothing more will be copied, and the stream is closed once
    nothing more will be read from it.
    """
    try:
        copy_lines(source, sink, keep_reading=keep_reading, exited=exited, copied=copied)
    except BaseException as exc:  # noqa: BLE001 - raised again by follow
        failures.append(exc)
        stop(child, stop_grace=stop_grace)
    finally:
        copied.set()
        try:
            source.close()
        except OSError:  # pragma: no cover - a pipe that cannot be closed is closed at exit
            pass


def stop(child: subprocess.Popen, *, stop_grace: float = DEFAULT_STOP_GRACE) -> None:
    """End a child, and reap it: ``SIGTERM`` first, then ``SIGKILL`` if it is still there.

    ``SIGTERM`` has the child kill the Lean REPLs it started before it ends
    (see :func:`_terminated`), which ``SIGKILL`` would leave running; a child
    that is not gone ``stop_grace`` seconds later, because a checked file
    handles the signal, say, is killed. A Windows root check receives the
    request through its dedicated stop pipe before the hard-kill fallback.
    """
    if pipe := getattr(child, "_lanky_stop_pipe", None):
        pipe.close()
    else:
        child.terminate()
    try:
        child.wait(timeout=stop_grace)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def copy_lines(
    source: BinaryIO,
    sink: TextIO | None,
    *,
    keep_reading: bool = False,
    exited: threading.Event | None = None,
    copied: threading.Event | None = None,
) -> None:
    """Copy lines from a child's stream to one of this process's, as they arrive.

    The child writes UTF-8. A byte that is not UTF-8, which a checked file can
    still write to the stream underneath, is copied as its escape (``\\xff``),
    and so is a character this process's stream cannot encode (an accented
    letter where it writes ASCII), rather than failing the write, which would
    end the check here and leave the roots after this one unchecked. Line
    endings are passed on as they are, so a ``\\r`` a checked file prints stays
    one. A sink of ``None``, which is what ``sys.stderr`` is where a program
    runs with no console, drains the stream without writing it anywhere.

    With ``keep_reading``, a sink that fails for any other reason (a closed
    pipe, say) is dropped and the stream is still read to its end: the
    thread copying a child's standard error must not stop while the child
    may still write to it, or the child blocks on a full pipe while this
    process waits for it.

    ``exited`` is set once the child has exited. The stream is then copied
    up to the last byte it held at that point; ``copied`` is set, and the
    rest is read to the end of the stream without being copied (see
    :func:`follow`). A stream with no descriptor is copied to its end.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="backslashreplace")
    pending = ""
    for chunk in _chunks(source, exited):
        text = pending + decoder.decode(chunk)
        cut = max(text.rfind("\n"), text.rfind("\r")) + 1
        text, pending = text[:cut], text[cut:]
        if text and sink is not None:
            sink = _write_or_drop(sink, text, keep_reading)
    pending += decoder.decode(b"", final=True)
    if pending and sink is not None:
        _write_or_drop(sink, pending, keep_reading)
    if copied is not None:
        copied.set()
    _drain(source)


def _write_or_drop(sink: TextIO, text: str, keep_reading: bool) -> TextIO | None:
    """Write to a sink, and return it; with ``keep_reading``, ``None`` for one that failed."""
    try:
        _write_escaped(sink, text)
    except Exception:
        if not keep_reading:
            raise
        return None
    return sink


def _descriptor(source: BinaryIO) -> int | None:
    """The descriptor for a stream, or ``None`` for an in-memory stream."""
    try:
        return source.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _chunks(source: BinaryIO, exited: threading.Event | None) -> Iterator[bytes]:
    """What a child writes to a stream, as it arrives, until the last of it is read.

    Without ``exited``, or without a descriptor to wait on, until the stream
    ends. Otherwise also until the bytes the stream held when ``exited`` was
    first seen set have been read: the child had exited by then, so they are
    the last it wrote, and what comes after them was written by a process it
    left running. Where the stream cannot say how many bytes it holds, until
    it ends.
    """
    descriptor = None if exited is None else _descriptor(source)
    if exited is None or descriptor is None:
        read = getattr(source, "read1", source.read)
        while chunk := read(_CHUNK):
            yield chunk
        return
    if os.name == "nt":
        yield from _windows_chunks(descriptor, exited)
        return
    left: int | None = None  # the bytes left of the child's, once it has exited
    seen = False
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_READ)
        while left is None or left > 0:
            if not seen and exited.is_set():
                seen = True
                left = _unread(descriptor)
                continue
            if not selector.select(_POLL):
                continue
            chunk = os.read(descriptor, _CHUNK if left is None else min(left, _CHUNK))
            if not chunk:
                return
            if left is not None:
                left -= len(chunk)
            yield chunk


def _windows_chunks(descriptor: int, exited: threading.Event) -> Iterator[bytes]:
    """Copy the bytes in a Windows pipe, snapshotting the last batch at child exit."""
    import _winapi
    import msvcrt

    handle = msvcrt.get_osfhandle(descriptor)
    while True:
        last = exited.is_set()
        try:
            available, _ = _winapi.PeekNamedPipe(handle, 0)
        except BrokenPipeError:
            return
        while available:
            chunk = os.read(descriptor, min(available, _CHUNK))
            if not chunk:
                return
            available -= len(chunk)
            yield chunk
        if last:
            return
        exited.wait(_POLL)


def _unread(descriptor: int) -> int | None:
    """How many bytes the pipe ``descriptor`` reads holds, or ``None`` where it cannot say."""
    try:
        import fcntl
        import termios

        held = fcntl.ioctl(descriptor, termios.FIONREAD, b"\0\0\0\0")
    except (ImportError, AttributeError, OSError):  # pragma: no cover - no FIONREAD
        return None
    return int.from_bytes(held, sys.byteorder, signed=True)


def _drain(source: BinaryIO) -> None:
    """Read a stream to its end, dropping what it holds."""
    descriptor = _descriptor(source)
    if descriptor is None:
        return
    try:
        while os.read(descriptor, _CHUNK):
            pass
    except OSError:  # pragma: no cover - a stream closed under the reader
        pass


def _write_escaped(sink: TextIO, line: str) -> None:
    """Write a line, escaping what the sink's encoding cannot carry (see :func:`copy_lines`)."""
    try:
        sink.write(line)
    except UnicodeEncodeError:
        encoding = getattr(sink, "encoding", None) or "ascii"
        sink.write(line.encode(encoding, "backslashreplace").decode(encoding))


def read_report(path: Path) -> dict[str, Any] | None:
    """What a child reported, or ``None`` when it stopped before it wrote a report."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def how_it_ended(returncode: int) -> str:
    """A child's exit status in words: its exit code, or the signal that ended it."""
    if returncode < 0:
        return f"signal {-returncode}"
    return f"exit code {returncode}"
