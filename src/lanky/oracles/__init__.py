"""The oracles lanky ships, and their registration.

The design idea. An oracle is the only thing that can improve a fact's status,
and it must say how much it should be trusted. lanky ships six: a Lean oracle
(kernel evidence, available only when Lean is installed), the library proofs Lean
checked at release (kernel evidence too, asked after Lean itself), exact expansion of
polynomials and bounds on ``exp``, ``cos`` and ``sin`` (two decision procedures, always
there), a computer-algebra oracle (a heuristic, available only when sympy is installed)
and the property tester (evidence, not proof). A plugin such as loopty adds a decision
procedure of its own.
``lanky check`` tries them from the strongest trust class that is willing to take the
fact to the weakest, so a proved fact is never merely tested.

Importing this package registers the six in :data:`lanky.plugins.registry`.
Neither Lean's driver nor sympy is imported with it.
"""

from __future__ import annotations

from lanky.algebra import AlgebraOracle
from lanky.oracles import hpc as _hpc  # noqa: F401 - registers the lanky.hpc lemma library
from lanky.oracles.cas import CasOracle
from lanky.oracles.egraph import EGraphOracle
from lanky.oracles.intervals import IntervalOracle, certify_higham_rounding
from lanky.oracles.known import KnownOracle
from lanky.oracles.lean import LeanOracle
from lanky.oracles.polynomials import PolynomialOracle
from lanky.oracles.release import ReleaseOracle
from lanky.oracles.series import SeriesOracle
from lanky.oracles.test import TestOracle
from lanky.plugins import Registry, registry

__all__ = [
    "AlgebraOracle",
    "CasOracle",
    "EGraphOracle",
    "IntervalOracle",
    "KnownOracle",
    "LeanOracle",
    "PolynomialOracle",
    "ReleaseOracle",
    "SeriesOracle",
    "TestOracle",
    "certify_higham_rounding",
    "register_builtins",
]


def register_builtins(target: Registry | None = None) -> None:
    """Register the built-in oracles on ``target`` (defaulting to :data:`registry`)."""
    reg = registry if target is None else target
    reg.register_oracle(LeanOracle())
    reg.register_oracle(ReleaseOracle())
    reg.register_oracle(PolynomialOracle())
    reg.register_oracle(AlgebraOracle())
    reg.register_oracle(SeriesOracle())
    reg.register_oracle(CasOracle())
    reg.register_oracle(EGraphOracle())
    reg.register_oracle(TestOracle())


register_builtins()
