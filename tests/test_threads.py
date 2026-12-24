"""Generators read in two threads at once."""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from lanky.prelude import Fin
from lanky.terms import Var, current_trace, render, sum_

n, m, x = Var("n"), Var("m"), Var("x")


def test_each_sum_keeps_its_own_clauses() -> None:
    begun, inside, taken = (threading.Event() for _ in range(3))

    def second_clause() -> Any:
        begun.set()
        assert inside.wait(20)
        return Fin[m]

    def factor() -> int:
        inside.set()
        assert taken.wait(20)
        return 2

    def two() -> Any:
        try:
            return sum_(x[i, j] for i in Fin[n] for j in second_clause())
        finally:
            taken.set()

    def one() -> Any:
        assert begun.wait(20)
        return sum_(factor() * x[k] for k in Fin[n])

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.submit(two), pool.submit(one)
        assert [var.name for var, _ in first.result(30).binders] == ["i", "j"]
        assert [var.name for var, _ in second.result(30).binders] == ["k"]


@pytest.fixture
def switching() -> Iterator[None]:
    """Change the thread every few bytecodes."""
    before = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(before)


def test_many_sums_on_many_threads(switching) -> None:
    def ask(depth: int) -> str:
        if depth == 0:
            return render(sum_(x[i, j] for i in Fin[n] for j in Fin[m] if i < j))
        inner = sum_(x[i, j] * sum_(x[j, k] for k in Fin[m]) for i in Fin[n] for j in Fin[m])
        return render(inner)

    alone = [ask(0), ask(1)]
    with ThreadPoolExecutor(6) as pool:
        said = list(pool.map(ask, [0, 1] * 300))
    assert said == alone * 300
    assert current_trace() is None
