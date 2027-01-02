"""Exact symbolic univariate & multivariate Taylor expansion with algebraic verification.

Computes exact Taylor polynomials around symbolic or numeric expansion points:

.. math::

    T_N(f; x_0)(x) = \\sum_{|\\alpha| \\le N} \\frac{1}{\\alpha!}
        \\left(\\partial^\\alpha f\\right)(x_0) \\, (x - x_0)^\\alpha

with exact rational multi-index coefficients ``1 / alpha!`` and incremental
multi-index derivative caching (one single-variable derivative per multi-index).

Verification integrates with :class:`~lanky.oracles.egraph.EGraphOracle`,
:class:`~lanky.oracles.polynomials.PolynomialOracle`, and any ProofIR oracle
(such as :class:`~lanky.backends.lean.oracle.LeanOracle` via ``oracle=...`` or
:func:`~lanky.backends.lean.replay_proof_ir`) while keeping :mod:`lanky.calculus`
strictly backend-independent (zero Lean, SymPy, NumPy, or ``pymbolic`` imports).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from lanky.calculus._simplify import (
    is_zero,
    normalize_scalar,
    s_add,
    s_mul,
    s_pow,
    s_sub,
    substitute_term_exact,
)
from lanky.calculus.diff import _diff_once, _egraph_simplify_term
from lanky.ir.errors import NamedNumber, as_term
from lanky.ir.nodes import Comparison, Term, Var
from lanky.ir.pretty import free_variables, render

if TYPE_CHECKING:
    from lanky.egraph.types import CostModel, RewriteRule
    from lanky.proof_ir.types import Certificate, Obligation

__all__ = [
    "TaylorExpansion",
    "TaylorIdentityResult",
    "taylor_coefficients",
    "taylor_expand",
    "taylor_identity_obligation",
    "taylor_series",
    "verify_taylor_identity",
]

PointSpec = Mapping[Var | str, Any] | tuple[Var | str, Any]


def _normalize_point(point: PointSpec) -> tuple[tuple[Var, ...], dict[str, Any]]:
    """Normalize ``point`` into ``(ordered_vars, {var_name: center_term})``."""
    entries: list[tuple[Var | str, Any]]
    if isinstance(point, Mapping):
        entries = list(point.items())
    elif isinstance(point, tuple) and len(point) == 2 and isinstance(point[0], (Var, str)):
        entries = [(point[0], point[1])]
    else:
        raise TypeError(
            "taylor_expand point must be a Mapping[Var | str, center] or a (var, center) 2-tuple, "
            f"got {point!r}"
        )
    if not entries:
        raise ValueError("taylor_expand point must specify at least one expansion variable")

    ordered_vars: list[Var] = []
    centers: dict[str, Any] = {}
    for raw_var, raw_center in entries:
        if isinstance(raw_var, Var):
            v = raw_var
        elif isinstance(raw_var, str) and raw_var.strip():
            v = Var(raw_var)
        else:
            raise TypeError(f"expansion variable must be Var or non-empty str, got {raw_var!r}")
        if v.name in centers:
            raise ValueError(f"duplicate expansion variable {v.name!r} in point")
        center = as_term(raw_center) if isinstance(raw_center, NamedNumber) else raw_center
        centers[v.name] = normalize_scalar(center)
        ordered_vars.append(v)
    return tuple(ordered_vars), centers


def _multi_indices_of_degree(dim: int, degree: int) -> Iterator[tuple[int, ...]]:
    """Yield all multi-indices ``alpha in N^dim`` with ``sum(alpha) == degree``."""
    if dim == 1:
        yield (degree,)
        return
    for head in range(degree, -1, -1):
        for tail in _multi_indices_of_degree(dim - 1, degree - head):
            yield (head, *tail)


def _alpha_factorial(alpha: tuple[int, ...]) -> int:
    acc = 1
    for k in alpha:
        if k > 1:
            acc *= math.factorial(k)
    return acc


@dataclass(frozen=True)
class TaylorExpansion:
    """Structured result of symbolic multivariate Taylor expansion."""

    source: Any
    variables: tuple[Var, ...]
    point: Mapping[str, Any]
    order: int
    polynomial: Any
    coefficients: Mapping[tuple[int, ...], Any]
    derivatives: Mapping[tuple[int, ...], Any]


@dataclass(frozen=True)
class TaylorIdentityResult:
    """Verified Taylor identity ``expanded == target`` bundling its ProofIR obligation & cert."""

    expanded: Any
    target: Any
    obligation: Obligation
    certificate: Certificate

    @property
    def status(self) -> str:
        """Verdict status from :attr:`certificate`."""
        return self.certificate.status

    @property
    def evidence_tier(self) -> str | None:
        """Exact evidence tier from :attr:`certificate` (never a blanket label)."""
        return self.certificate.evidence_tier

    @property
    def is_proved(self) -> bool:
        """Whether the identity was proved or decided by an exact algebraic/proof backend."""
        return self.certificate.status in ("proved", "decided")

    @property
    def counterexample(self) -> Any:
        """Counterexample mapping if the polynomial identity was refuted."""
        return self.certificate.counterexample

    def __bool__(self) -> bool:
        return self.is_proved


def taylor_series(
    term: Any,
    point: PointSpec,
    order: int,
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> TaylorExpansion:
    """Compute the full multivariate Taylor expansion metadata and polynomial term.

    Returns a :class:`TaylorExpansion` containing the symbolic ``polynomial``,
    exact multi-index ``coefficients`` ``(1 / alpha!) * D^alpha f(point)``,
    and evaluated ``derivatives`` ``D^alpha f(point)`` for all ``|alpha| <= order``.
    """
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError(f"Taylor expansion order must be a nonnegative int, got {order!r}")
    if order < 0:
        raise ValueError(f"Taylor expansion order must be >= 0, got {order}")

    ordered_vars, centers = _normalize_point(point)
    dim = len(ordered_vars)
    var_names = tuple(v.name for v in ordered_vars)
    src = as_term(term) if isinstance(term, NamedNumber) else term

    zero_idx = (0,) * dim
    raw_derivs: dict[tuple[int, ...], Any] = {zero_idx: src}
    eval_derivs: dict[tuple[int, ...], Any] = {}
    coeffs: dict[tuple[int, ...], Any] = {}
    poly_terms: list[Any] = []

    deltas = tuple(s_sub(v, centers[v.name]) for v in ordered_vars)

    for deg in range(order + 1):
        for alpha in _multi_indices_of_degree(dim, deg):
            if deg > 0:
                # Differentiate once from a predecessor multi-index of degree (deg - 1).
                j = max(idx for idx, k in enumerate(alpha) if k > 0)
                prev = (*alpha[:j], alpha[j] - 1, *alpha[j + 1 :])
                prev_deriv = raw_derivs[prev]
                raw_derivs[alpha] = (
                    0 if is_zero(prev_deriv) else _diff_once(prev_deriv, var_names[j])
                )

            deriv_at_pt = substitute_term_exact(raw_derivs[alpha], centers)
            eval_derivs[alpha] = deriv_at_pt
            if is_zero(deriv_at_pt):
                coeffs[alpha] = 0
                continue

            fact = _alpha_factorial(alpha)
            coeff = deriv_at_pt if fact == 1 else s_mul(Fraction(1, fact), deriv_at_pt)
            coeffs[alpha] = coeff

            monomial_factors = [
                s_pow(deltas[idx], k) for idx, k in enumerate(alpha) if k > 0
            ]
            if monomial_factors:
                poly_terms.append(s_mul(coeff, *monomial_factors))
            else:
                poly_terms.append(coeff)

    polynomial = s_add(*poly_terms) if poly_terms else 0
    if simplify:
        polynomial = _egraph_simplify_term(
            polynomial,
            cost_model=cost_model,
            rules=rules,
            max_iters=max_iters,
            max_nodes=max_nodes,
        )

    return TaylorExpansion(
        source=src,
        variables=ordered_vars,
        point=MappingProxyType(dict(centers)),
        order=order,
        polynomial=polynomial,
        coefficients=MappingProxyType(coeffs),
        derivatives=MappingProxyType(eval_derivs),
    )


def taylor_expand(
    term: Any,
    point: PointSpec,
    order: int,
    *,
    simplify: bool = False,
    cost_model: CostModel | None = None,
    rules: Sequence[RewriteRule] | None = None,
    max_iters: int = 8,
    max_nodes: int = 2_000,
) -> Any:
    """Return the exact symbolic univariate or multivariate Taylor polynomial of ``term``.

    ``point`` may be a mapping ``{x: x0, y: y0}`` (keys as :class:`~lanky.ir.Var` or
    ``str``, centers symbolic or numeric) or a univariate 2-tuple ``(x, x0)``.
    """
    return taylor_series(
        term,
        point,
        order,
        simplify=simplify,
        cost_model=cost_model,
        rules=rules,
        max_iters=max_iters,
        max_nodes=max_nodes,
    ).polynomial


def taylor_coefficients(
    term: Any,
    point: PointSpec,
    order: int,
) -> dict[tuple[int, ...], Any]:
    """Return exact multi-index Taylor coefficients ``{alpha: (1/alpha!) * D^alpha f(point)}``."""
    return dict(taylor_series(term, point, order).coefficients)


def taylor_identity_obligation(
    term: Any,
    point: PointSpec,
    order: int,
    *,
    expected: Any = None,
    sort: Any = None,
    obligation_id: str | None = None,
) -> tuple[Obligation, Any]:
    """Build a ProofIR :class:`~lanky.proof_ir.Obligation` for ``taylor_expand(...) == target``.

    Returns ``(obligation, expanded_polynomial)``. When ``expected`` is ``None``,
    ``target`` defaults to ``term`` (exact polynomial Taylor-shift / binomial identity).
    """
    from lanky.prelude import Real
    from lanky.proof_ir.types import Obligation

    expanded = taylor_expand(term, point, order)
    target = (
        (as_term(term) if isinstance(term, NamedNumber) else term)
        if expected is None
        else (as_term(expected) if isinstance(expected, NamedNumber) else expected)
    )
    var_sort = Real if sort is None else sort
    names: set[str] = set()
    if isinstance(expanded, Term):
        names.update(free_variables(expanded))
    if isinstance(target, Term):
        names.update(free_variables(target))
    params = tuple((name, var_sort) for name in sorted(names))
    goal = Comparison(expanded, "==", target)
    ob_id = obligation_id or f"taylor_identity:{render(goal)}"
    ob = Obligation(
        id=ob_id,
        params=params,
        hypotheses=(),
        goal=goal,
        tags=("calculus", "taylor"),
    )
    return ob, expanded


def verify_taylor_identity(
    term: Any,
    point: PointSpec,
    order: int,
    *,
    expected: Any = None,
    backend: Literal["auto", "egraph", "polynomials"] = "auto",
    oracle: Any = None,
    sort: Any = None,
    obligation_id: str | None = None,
    max_iters: int = 10,
    max_nodes: int = 4_000,
) -> TaylorIdentityResult:
    """Verify ``taylor_expand(term, point, order) == target`` via EGraph, Polynomials, or oracle.

    * ``oracle=...``: dispatches directly to ``oracle.prove_obligation(obligation)``
      (for example :class:`~lanky.backends.lean.oracle.LeanOracle` for live Lean 4
      proofs, without coupling :mod:`lanky.calculus` to any backend).
    * ``backend="egraph"``: uses :class:`~lanky.oracles.egraph.EGraphOracle` (``egraph-proved``).
    * ``backend="polynomials"``: uses :class:`~lanky.oracles.polynomials.PolynomialOracle`
      (``cas-checked`` or ``refuted`` with counterexample).
    * ``backend="auto"``: tries ``EGraphOracle`` first (for a replayable step-by-step
      :class:`~lanky.egraph.EquivalenceProof`), falling back to ``PolynomialOracle`` for
      higher-degree or rational-coefficient polynomial identities.

    Pass the returned :class:`TaylorIdentityResult` to
    :func:`lanky.backends.lean.replay_proof_ir` to upgrade the certificate to
    ``lean-proved`` in the Lean 4 kernel.
    """
    from lanky.ledger import Fact, Status
    from lanky.oracles.egraph import EGraphOracle
    from lanky.oracles.polynomials import PolynomialOracle
    from lanky.proof_ir.lower import obligation_to_term
    from lanky.proof_ir.types import (
        AlgebraicIdentity,
        Certificate,
        Discharge,
        EvidenceTier,
    )

    ob, expanded = taylor_identity_obligation(
        term, point, order, expected=expected, sort=sort, obligation_id=obligation_id
    )
    target = ob.goal.right

    if oracle is not None:
        prove_ob = getattr(oracle, "prove_obligation", None)
        if not callable(prove_ob):
            raise TypeError(
                f"oracle must implement prove_obligation(obligation), got {type(oracle).__name__}"
            )
        cert = prove_ob(ob)
        return TaylorIdentityResult(
            expanded=expanded, target=target, obligation=ob, certificate=cert
        )

    if backend not in ("auto", "egraph", "polynomials"):
        raise ValueError(f"backend must be 'auto', 'egraph', or 'polynomials', got {backend!r}")

    def _run_egraph() -> Certificate:
        eg_oracle = EGraphOracle(max_iters=max_iters, max_nodes=max_nodes)
        return eg_oracle.prove_obligation(ob)

    def _run_polynomials() -> Certificate:
        full_term = obligation_to_term(ob)
        fact = Fact(
            id=f"claim:calculus:{ob.id}",
            kind="claim",
            statement=render(full_term),
            term=full_term,
            owner="calculus",
        )
        poly_oracle = PolynomialOracle()
        if not poly_oracle.can_establish(fact):
            return Certificate(
                obligation_id=ob.id,
                status="declined",
                evidence_tier=None,
                proof=None,
                backend="polynomials",
                metadata={
                    "obligation_digest": ob.digest(),
                    "reason": "goal outside exact polynomial fragment",
                },
            )
        verdict = poly_oracle.establish(fact)
        if verdict is None:
            return Certificate(
                obligation_id=ob.id,
                status="unproved",
                evidence_tier=None,
                proof=None,
                backend="polynomials",
                metadata={"obligation_digest": ob.digest()},
            )
        if verdict.status is Status.DECIDED:
            return Certificate(
                obligation_id=ob.id,
                status="decided",
                evidence_tier=EvidenceTier.CAS_CHECKED,
                proof=Discharge(
                    justification=AlgebraicIdentity(method="polynomial_expansion"),
                    goal=ob.goal,
                ),
                backend="polynomials",
                metadata={
                    "obligation_digest": ob.digest(),
                    "expanded_polynomial": render(expanded),
                },
            )
        if verdict.status is Status.REFUTED:
            return Certificate(
                obligation_id=ob.id,
                status="refuted",
                evidence_tier=EvidenceTier.REFUTED,
                proof=None,
                counterexample=verdict.provenance.get("counterexample"),
                backend="polynomials",
                metadata={
                    "obligation_digest": ob.digest(),
                    "reason": str(verdict.provenance.get("reason", "polynomials differ")),
                },
            )
        return Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            proof=None,
            backend="polynomials",
            metadata={"obligation_digest": ob.digest()},
        )

    if backend == "egraph":
        cert = _run_egraph()
    elif backend == "polynomials":
        cert = _run_polynomials()
    else:
        cert = _run_egraph()
        if cert.status != "proved":
            poly_cert = _run_polynomials()
            if poly_cert.status in ("decided", "refuted"):
                cert = poly_cert

    return TaylorIdentityResult(
        expanded=expanded,
        target=target,
        obligation=ob,
        certificate=cert,
    )
