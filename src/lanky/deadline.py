"""A deadline for Python work an oracle does, kept by an interval timer."""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

__all__ = ["Expired", "deadline"]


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
