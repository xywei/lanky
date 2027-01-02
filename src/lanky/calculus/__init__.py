"""Pure-Python verified symbolic calculus and multivariate Taylor expansion over ``lanky.ir``.

Provides exact symbolic differentiation (:func:`diff`, :func:`grad`, :func:`jacobian`,
:func:`hessian`, :func:`laplacian`) with automatic constant/zero simplification and
optional proof-carrying E-graph CSE/cancellation optimization, plus exact symbolic
univariate & multivariate Taylor expansion (:func:`taylor_expand`, :func:`taylor_series`,
:func:`taylor_coefficients`) with algebraic & ProofIR verification
(:func:`verify_taylor_identity`, :class:`TaylorIdentityResult`).

Pure Python at import time — zero eager ``sympy``, ``numpy``, ``pymbolic``, or Lean imports.
"""

from __future__ import annotations

from lanky.calculus.diff import (
    DifferentiationError,
    diff,
    grad,
    hessian,
    jacobian,
    laplacian,
)
from lanky.calculus.taylor import (
    TaylorExpansion,
    TaylorIdentityResult,
    taylor_coefficients,
    taylor_expand,
    taylor_identity_obligation,
    taylor_series,
    verify_taylor_identity,
)

__all__ = [
    "DifferentiationError",
    "TaylorExpansion",
    "TaylorIdentityResult",
    "diff",
    "grad",
    "hessian",
    "jacobian",
    "laplacian",
    "taylor_coefficients",
    "taylor_expand",
    "taylor_identity_obligation",
    "taylor_series",
    "verify_taylor_identity",
]
