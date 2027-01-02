"""What a clock stops, and the label of every verdict it leaves.

A checker stops at a count of steps where it has one: Lean's heartbeats, the e-graph's
iterations and nodes, the points of a draw. Such a stop is the same on every machine. A
clock is the last resort, and :data:`TIMED_OUT` marks what it left unsettled.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["ON_WRITTEN_PROOF", "TIMED_OUT", "Expired", "deadline", "ran_late"]

#: The label of a verdict that a clock decided: another machine may give another.
TIMED_OUT = "timed out (machine-dependent)"
#: What the mark of a written proof says it ran out of time on.
ON_WRITTEN_PROOF = "on its written proof"


def ran_late(provenance: dict[str, Any], checker: str, said: str) -> dict[str, list[str]]:
    """The mark for a fact on which ``checker`` ran out of time, beside the marks it has."""
    entry = f"{checker}: {said}"
    before = list(provenance.get("timed_out") or ())
    return {"timed_out": before if entry in before else [*before, entry]}


class Expired(BaseException):
    """The work ran past its deadline."""

    def __init__(self, owner: Any = None) -> None:
        super().__init__(owner)
        #: The ``owner`` the deadline was set with (see :func:`deadline`).
        self.owner = owner


@contextmanager
def deadline(seconds: float | None, owner: Any = None) -> Iterator[None]:
    """Raise :class:`Expired` in the block once ``seconds`` have passed, where that can be done."""
    if (
        not seconds
        or seconds <= 0
        or not hasattr(signal, "setitimer")
        or threading.current_thread() is not threading.main_thread()
        or signal.getitimer(signal.ITIMER_REAL)[0] > 0
    ):
        yield
        return

    def expire(signum: int, frame: Any) -> None:
        raise Expired(owner)

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
    except (OverflowError, ValueError, OSError):
        signal.signal(signal.SIGALRM, previous)
        yield
        return
    try:
        yield
    finally:
        try:
            # the handler runs here if the timer went off as the block ended
            signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.signal(signal.SIGALRM, previous)
