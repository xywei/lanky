"""The pytest plugin: theorems in a test module are collected and run.

Each test runs twice: as pytest finds the plugin where lanky is installed,
through its entry point, and with entry-point plugins turned off, where the
plugin is named on the command line, as it is with the source tree on
``PYTHONPATH`` and no lanky installed (#40; see ``conftest.plugin_arguments``).
"""

from __future__ import annotations

import numpy as _np  # noqa: F401 - keep C extension loaded across pytester sys.modules resets
import pytest

import lanky.theory as _theory  # noqa: F401 - keep Claim class identity stable across pytester runs
from conftest import plugin_arguments


@pytest.fixture(params=["entry point", "named"], autouse=True)
def _how_the_plugin_is_found(request, monkeypatch) -> None:
    """Find the plugin through its entry point, or with entry-point plugins turned off."""
    if request.param == "named":
        monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")


def run(pytester, *arguments: str):
    """``pytester.runpytest``, with what it needs to load lanky's plugin."""
    return pytester.runpytest(*plugin_arguments(), *arguments)


MODULE = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim
def true_claim(n: Nat) -> 2 * sum(i for i in Fin[n + 1]) == n * (n + 1):
    """Gauss."""


@claim
def false_claim(n: Nat) -> sum(i for i in Fin[n + 1]) == n:
    """False as soon as n is at least two."""


@claim
def vacuous(n: Nat, h: n < 0) -> n == n:
    """No draw satisfies the hypothesis, so nothing is tested."""
'''


def test_theorems_are_collected_as_items(pytester) -> None:
    """A true theorem passes, a false one fails with its counterexample, a
    theorem no draw could satisfy is skipped rather than reported as passing."""
    pytester.makepyfile(test_claims=MODULE)
    result = run(pytester, "-v")
    result.assert_outcomes(passed=1, failed=1, skipped=1)
    result.stdout.fnmatch_lines(["*counterexample*"])


OPEN = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def short_circuited(n: Nat) -> (n >= 0) | (m > 0):
    """m is bound by nothing, and the tester never asked for it."""
'''


def test_a_theorem_with_a_free_name_fails_naming_it(pytester) -> None:
    """#67: a statement that mentions a name nothing binds fails, and does not pass.

    ``(n >= 0) | (m > 0)`` never asks for ``m``, and passed. No draw gives
    ``m`` a value, so the statement cannot be tested, and the item fails with
    the statement and the name, without a traceback.
    """
    pytester.makepyfile(test_open=OPEN)
    result = run(pytester, "-v")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*the statement mentions m, which no parameter or binder*"])
    result.stdout.no_fnmatch_line("*Traceback*")


PRIVATE = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim
def _false_on_purpose(n: Nat) -> sum(i for i in Fin[n + 1]) == n:
    """Kept as an example of a false statement, and not run."""


def test_the_statement_is_still_readable() -> None:
    assert "sum" in _false_on_purpose.statement
'''


def test_a_private_theorem_is_not_collected(pytester) -> None:
    """A module may keep a theorem it does not want run: underscore it."""
    pytester.makepyfile(test_private=PRIVATE)
    result = run(pytester, "-v")
    result.assert_outcomes(passed=1)


ONE = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Nat


@claim
def claim(n: Nat) -> n + 0 == n:
    """Addition of zero, module one."""
'''

TWO = ONE.replace("module one", "module two")


def test_theorems_do_not_leak_between_modules(pytester) -> None:
    """Two modules, one theorem name: each module reports its own, once.

    The decorators register into one process-wide registry, so the question is
    worth asking: collection has to follow the module, not the registry.
    """
    pytester.makepyfile(test_one=ONE, test_two=TWO)
    result = run(pytester, "-v")
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(["*test_one.py::claim*", "*test_two.py::claim*"])


AXIOMS = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim(cite="Nicomachus of Gerasa, Introduction to Arithmetic")
def nicomachus(n: Nat) -> sum(i**3 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
    """The sum of the first cubes is the square of the sum of the first numbers."""


@claim(cite="the same, copied down wrong")
def miscopied(n: Nat) -> sum(i**2 for i in Fin[n + 1]) == sum(i for i in Fin[n + 1]) ** 2:
    """A square where the reference has a cube."""
'''


def test_axioms_are_collected_and_sampled(pytester) -> None:
    """An axiom is a statement, and a test run is where a miscopied one shows up."""
    pytester.makepyfile(test_axioms=AXIOMS)
    result = run(pytester, "-v", "-rA")
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*test_axioms.py::nicomachus PASSED*", "*counterexample*"])


GUARDED = '''
from __future__ import annotations

from lanky import claim
from lanky.prelude import Fin, Nat


@claim
def ordered(n: Nat) -> all(a <= b for a in Fin[n] for b in Fin[n] if a <= b):
    """The guard holds at a = b, whenever n is positive."""


@claim
def flipped(n: Nat) -> all(a <= b for a in Fin[n] for b in Fin[n] if (a < b) & (a > b)):
    """The guard holds nowhere, so the goal holds at every draw for no reason."""
'''


def test_a_goal_whose_guard_never_held_is_skipped(pytester) -> None:
    """A pass of a goal no draw got through the guard of is not evidence either.

    Every draw is valid, and ``flipped`` held at each because its guard held
    at no point; it is skipped with the guard in the reason, as a theorem
    whose hypotheses no draw satisfied is.
    """
    pytester.makepyfile(test_guarded=GUARDED)
    result = run(pytester, "-v", "-rs")
    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(
        ["*the goal's guard a < b and a > b never held in 200 valid draws: flipped*"]
    )
