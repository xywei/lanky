"""A cancellable process for the native steps of a faithful reading."""

from __future__ import annotations

import functools
import marshal
import multiprocessing
import os
import signal
from collections.abc import Callable
from fractions import Fraction
from multiprocessing.connection import Connection, Pipe
from pathlib import Path
from typing import Any


def _wire(value: Any, *, decode: bool = False) -> Any:
    """Keep exact witnesses, including rational numbers and integer table keys, as plain data."""
    if isinstance(value, dict):
        return {key: _wire(item, decode=decode) for key, item in value.items()}
    if isinstance(value, list):
        return [_wire(item, decode=decode) for item in value]
    if decode and isinstance(value, tuple):
        tag, items = value
        if tag == "rational":
            return Fraction(*items)
        if tag == "tuple":
            return tuple(_wire(item, decode=True) for item in items)
        raise ValueError(f"unknown witness type {tag!r}")
    if isinstance(value, Fraction):
        return ("rational", (value.numerator, value.denominator))
    if isinstance(value, tuple):
        return ("tuple", [_wire(item) for item in value])
    return value


def _send(pipe: Connection, label: str, value: Any) -> None:
    pipe.send_bytes(marshal.dumps((label, _wire(value))))


def _bound_memory() -> None:
    """Leave a Linux draw 256 MiB beyond its inherited virtual address space."""
    try:
        import resource

        pages = int(Path("/proc/self/statm").read_text().split()[0])
        current = pages * os.sysconf("SC_PAGE_SIZE")
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        budget = current + 256 * 1024**2
        caps = [bound for bound in (budget, soft, hard) if bound != resource.RLIM_INFINITY]
        resource.setrlimit(resource.RLIMIT_AS, (min(caps), hard))
    except (AttributeError, ImportError, OSError, ValueError):
        pass  # other platforms still enforce the wall-clock deadline outside the worker


def _work(pipe: Connection, compare: Any, skipped: dict[str, str], seconds: float) -> None:
    try:
        if isinstance(compare, bytes):
            import cloudpickle

            compare = cloudpickle.loads(compare)
        _bound_memory()
        # The spawned interpreter starts with the configured budget of its parent.
        from lanky import faithful
        faithful.DRAW_SECONDS = seconds
        result = compare(functools.partial(_send, pipe, "draw"), skipped)
        _send(pipe, "complete", result)
    except BaseException as exc:
        try:
            _send(pipe, "error", f"{type(exc).__name__}: {exc}")
        except (OSError, ValueError, MemoryError):
            pass
    finally:
        pipe.close()


def _forked(compare: Any, receive: Connection, send: Connection, skipped: dict, seconds: float):
    pid = os.fork()
    if pid == 0:
        receive.close()
        try:
            _work(send, compare, skipped, seconds)
        finally:
            os._exit(0)

    def stop() -> None:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.waitpid(pid, 0)

    return stop


def _spawned(compare: Any, receive: Connection, send: Connection, skipped: dict, seconds: float):
    import cloudpickle

    worker = multiprocessing.get_context("spawn").Process(
        target=_work, args=(send, cloudpickle.dumps(compare), skipped, seconds),
    )
    worker.start()

    def stop() -> None:
        if worker.is_alive():
            worker.kill()
        worker.join()
        worker.close()

    return stop


def isolated(
    compare: Callable[[Callable[[str], None], dict[str, str]], Any], seconds: float
) -> Any:
    """Finish a reading in a worker; retry around a native step that overruns its draw.

    A normal claim uses one fork. After a timeout a fresh worker deterministically
    replays earlier draws and gives up the expired one. This preserves the random
    state of lazily sampled functions and reaches written witnesses past a slow
    one. The ordinary per-claim slow-draw limit bounds the number of replays.
    """
    skipped: dict[str, str] = {}
    while True:
        receive, send = Pipe(duplex=False)
        try:
            start = _forked if hasattr(os, "fork") else _spawned
            stop = start(compare, receive, send, skipped, seconds)
        except BaseException:
            send.close()
            receive.close()
            raise
        send.close()
        label = None
        try:
            while receive.poll(max(seconds, 5.0) if label is None else seconds + 0.1):
                try:
                    kind, value = marshal.loads(receive.recv_bytes(8 * 1024**2))
                except EOFError:
                    break
                value = _wire(value, decode=True)
                if kind == "draw":
                    label = value
                elif kind == "complete":
                    return value
                elif kind == "error":
                    raise ValueError(value)
            if label is None or label in skipped:
                raise ValueError("the isolated reader stopped while making a draw")
            skipped[label] = (
                f"the isolated reader exceeded {seconds:g} seconds or its memory budget"
            )
        finally:
            receive.close()
            stop()
