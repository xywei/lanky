import pytest

from lanky.derivation import Derivation, derive


def test_reconstruct():
    def path(target, **limits):
        return derive(0, target, [0, 1, 2], key=int, apply=int.__add__, **limits)

    assert path(0, attempts=0) == Derivation(0, ())
    assert path(3) == Derivation(3, (1, 2))
    assert path(3, depth=1) is None
    assert path(3, attempts=5) is None
    assert path(3, attempts=6) == Derivation(3, (1, 2))
    with pytest.raises(ValueError):
        path(1, depth=-1)


def test_rejection_and_cycle_are_bounded():
    calls = []

    def step(value, rule):
        calls.append(rule)
        return value if rule == "same" else None

    assert derive("a", "b", ["skip", "same"], apply=step, key=str) is None
    assert calls == ["skip", "same"]
