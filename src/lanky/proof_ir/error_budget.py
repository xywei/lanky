"""Backend-agnostic ProofIR truncation error-budget certificates.

Provides exact outward-rounded interval-certified :class:`ErrorBudgetCert` nodes
for classical analytical truncation error envelopes:

* :func:`trapezoidal_strip_bound`: periodic trapezoidal decay
  ``2 * M * exp(-2 * pi * a * N)`` on an analyticity strip of half-width ``a``.
* :func:`bernstein_ellipse_bound`: Chebyshev / Legendre truncation
  ``2 * M * rho**(-p) / (rho - 1)`` on a Bernstein ellipse of parameter ``rho > 1``.
* :func:`multipole_truncation_bound`: FMM / local-ball truncation
  ``M * (r / R)**(p + 1) / (1 - r / R)`` for separation ratio ``0 <= r / R < 1``.

This module imports no Lean backend, SymPy, NumPy, or ``pymbolic``.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from lanky.proof_ir.types import (
    Certificate,
    Discharge,
    EvidenceTier,
    Justification,
    Obligation,
    Origin,
)

__all__ = [
    "ERROR_BUDGET_MODELS",
    "ErrorBudgetCert",
    "bernstein_ellipse_bound",
    "multipole_truncation_bound",
    "trapezoidal_strip_bound",
]

#: Canonical set of supported analytical error-budget model names.
ERROR_BUDGET_MODELS: frozenset[str] = frozenset(
    {
        "trapezoidal_strip",
        "bernstein_ellipse",
        "multipole_truncation",
    }
)


def _to_exact_fraction(value: Any, label: str) -> Fraction:
    """Convert a finite real scalar to an exact :class:`fractions.Fraction`."""
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a finite real number, got bool {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        return Fraction(value)
    if isinstance(value, numbers.Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, numbers.Real):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"{label} must be finite, got {value!r}")
        return Fraction(fval)
    raise TypeError(f"{label} must be a finite real number, got {type(value).__name__}")


def _require_nonneg_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    return value


def _freeze_params(params: Mapping[str, Any]) -> Mapping[str, Fraction | int]:
    norm: dict[str, Fraction | int] = {}
    for key, val in params.items():
        k = str(key)
        if isinstance(val, bool):
            raise TypeError(f"ErrorBudgetCert.params[{k!r}] cannot be bool")
        if isinstance(val, int):
            norm[k] = val
        elif isinstance(val, Fraction):
            norm[k] = val
        else:
            norm[k] = _to_exact_fraction(val, f"ErrorBudgetCert.params[{k!r}]")
    return MappingProxyType(norm)


def _enclose_neg_exp(mag_lo: Fraction, mag_hi: Fraction) -> tuple[Fraction, Fraction]:
    """Rigorous outward-rounded enclosure ``(lo, hi)`` of ``exp(-x)`` for ``x in [mag_lo, mag_hi]``.

    Handles arbitrarily large ``mag_hi > EXP_LIMIT`` by factoring ``x = k * (x / k)``
    and raising the interval enclosure to the integer power ``k``.
    """
    from lanky.intervals.core import EXP_LIMIT, _bounds, _integer_power
    from lanky.intervals.elem import exp_value

    if mag_lo < 0 or mag_hi < mag_lo:
        raise ValueError(f"expected 0 <= mag_lo <= mag_hi, got [{mag_lo}, {mag_hi}]")
    if mag_hi == 0:
        return Fraction(1), Fraction(1)

    chunk_limit = EXP_LIMIT // 2
    if mag_hi <= chunk_limit:
        # exp(-x) is strictly decreasing: exp(-mag_hi) <= exp(-x) <= exp(-mag_lo)
        lo_iv = exp_value(-mag_hi)
        hi_iv = exp_value(-mag_lo)
        lo_pair = _bounds(lo_iv)
        hi_pair = _bounds(hi_iv)
        assert lo_pair is not None and hi_pair is not None
        return lo_pair[0], hi_pair[1]

    # Split exponent into k equal pieces so each piece satisfies |piece| <= chunk_limit.
    k = int(math.ceil(float(mag_hi / chunk_limit))) + 1
    piece_lo_iv = exp_value(-mag_hi / k)
    piece_hi_iv = exp_value(-mag_lo / k)
    piece_lo_pair = _bounds(piece_lo_iv)
    piece_hi_pair = _bounds(piece_hi_iv)
    assert piece_lo_pair is not None and piece_hi_pair is not None
    pow_lo = _integer_power((piece_lo_pair[0], piece_lo_pair[1]), k)
    pow_hi = _integer_power((piece_hi_pair[0], piece_hi_pair[1]), k)
    final_lo = _bounds(pow_lo)
    final_hi = _bounds(pow_hi)
    assert final_lo is not None and final_hi is not None
    return final_lo[0], final_hi[1]


def _power_enclosure(base: Fraction, exp: int) -> tuple[Fraction, Fraction]:
    """Exact or outward-rounded enclosure ``(lo, hi)`` of ``base ** exp`` for ``base >= 0``."""
    if exp == 0:
        return Fraction(1), Fraction(1)
    if base == 0:
        return Fraction(0), Fraction(0)
    # Keep exact rational arithmetic when bit-length stays compact.
    est_bits = exp * (base.numerator.bit_length() + base.denominator.bit_length())
    if est_bits <= 4096:
        exact = base**exp
        return exact, exact
    from lanky.intervals.core import _power_bound

    return _power_bound(base, exp, False), _power_bound(base, exp, True)


@dataclass(frozen=True, eq=False)
class ErrorBudgetCert(Justification):
    """Exact outward-rounded ProofIR certificate for analytical truncation error envelopes.

    When to use / Gotchas:
        * Construct via :func:`trapezoidal_strip_bound`,
          :func:`bernstein_ellipse_bound`, or :func:`multipole_truncation_bound`
          (never hand-roll floats — inputs convert to exact ``Fraction``s).
        * Call :meth:`meets_tolerance` for an exact ``bound <= tol`` check or
          :meth:`to_certificate` to wrap in a ProofIR :class:`Certificate`.
        * Exceeding ``tol`` emits an honest ``status="unproved"`` (not
          ``"refuted"``), since an upper bound above ``tol`` does not refute the
          true error.

    Example:
        >>> from fractions import Fraction
        >>> from lanky.proof_ir import multipole_truncation_bound
        >>> eb = multipole_truncation_bound(Fraction(1, 2), order=12, M_bound=1)
        >>> eb.meets_tolerance(Fraction(1, 1000))
        True

    Trust / Evidence:
        ``interval-proved`` (exact outward-rounded rational enclosure);
        upgradeable to ``lean-proved`` via :func:`lanky.backends.lean.replay_proof_ir`.
    """

    model: str
    params: Mapping[str, Fraction | int] = field(default_factory=lambda: MappingProxyType({}))
    bound: Fraction = Fraction(0)
    bound_lo: Fraction | None = None
    detail: str = ""

    def __post_init__(self) -> None:
        if self.model not in ERROR_BUDGET_MODELS:
            raise ValueError(
                f"ErrorBudgetCert.model must be one of {sorted(ERROR_BUDGET_MODELS)}, "
                f"got {self.model!r}"
            )
        object.__setattr__(self, "params", _freeze_params(self.params))
        b_hi = _to_exact_fraction(self.bound, "ErrorBudgetCert.bound")
        if b_hi < 0:
            raise ValueError(f"ErrorBudgetCert.bound must be >= 0, got {b_hi}")
        object.__setattr__(self, "bound", b_hi)
        if self.bound_lo is None:
            object.__setattr__(self, "bound_lo", b_hi)
        else:
            b_lo = _to_exact_fraction(self.bound_lo, "ErrorBudgetCert.bound_lo")
            if b_lo < 0 or b_lo > b_hi:
                raise ValueError(
                    f"ErrorBudgetCert.bound_lo must satisfy 0 <= bound_lo <= bound, "
                    f"got bound_lo={b_lo}, bound={b_hi}"
                )
            object.__setattr__(self, "bound_lo", b_lo)

    @property
    def bound_float(self) -> float:
        """Float approximation of :attr:`bound` (safe for arbitrarily small/large rationals)."""
        try:
            return float(self.bound)
        except OverflowError:
            return math.inf

    def meets_tolerance(self, tol: Any) -> bool:
        """Return ``True`` iff the certified upper bound is ``<= tol`` (exact comparison)."""
        tol_q = _to_exact_fraction(tol, "tol")
        if tol_q < 0:
            raise ValueError(f"tol must be >= 0, got {tol_q}")
        return self.bound <= tol_q

    def digest(self) -> str:
        """Deterministic SHA-256 content-addressed digest of this error-budget certificate."""
        cached: str | None = self.__dict__.get("_cached_digest")
        if cached is not None:
            return cached
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "_cached_digest", computed)
        return computed

    def to_certificate(
        self,
        *,
        obligation_id: str | None = None,
        tol: Any = None,
        origin: Origin | None = None,
    ) -> Certificate:
        """Wrap this bound in a full :class:`~lanky.proof_ir.Certificate`.

        When ``tol`` is omitted or ``self.bound <= tol``, returns a proved
        ``interval-proved`` certificate discharging ``truncation_error <= target``.
        When ``tol`` is stricter than ``self.bound``, returns an honest
        ``status="unproved"`` certificate (an upper bound exceeding ``tol`` does
        not refute the true truncation error).
        """
        from lanky.ir.nodes import Abs, Comparison, Var
        from lanky.prelude import Real

        target = self.bound if tol is None else _to_exact_fraction(tol, "tol")
        if target < 0:
            raise ValueError(f"tol must be >= 0, got {target}")

        err_var = Var("truncation_error")
        goal = Comparison(Abs(err_var), "<=", target)
        ob_id = obligation_id or f"error_budget:{self.model}:{self.digest()[:12]}"
        ob = Obligation(
            id=ob_id,
            params=(("truncation_error", Real),),
            hypotheses=(Comparison(Abs(err_var), "<=", self.bound),),
            goal=goal,
            origin=origin,
            tags=("error_budget", self.model),
        )
        meta: dict[str, Any] = {
            "obligation_digest": ob.digest(),
            "model": self.model,
            "params": dict(self.params),
            "bound": self.bound,
            "bound_lo": self.bound_lo,
            "tol": target if tol is not None else None,
        }
        if self.bound <= target:
            return Certificate(
                obligation_id=ob.id,
                status="proved",
                evidence_tier=EvidenceTier.INTERVAL_PROVED,
                proof=Discharge(justification=self, goal=ob.goal, origin=origin),
                counterexample=None,
                backend="error_budget",
                metadata=meta,
            )
        meta["reason"] = (
            f"certified {self.model} upper bound ({self.bound_float:.3e}) exceeds "
            f"requested tolerance ({float(target):.3e})"
        )
        return Certificate(
            obligation_id=ob.id,
            status="unproved",
            evidence_tier=None,
            proof=None,
            counterexample=None,
            backend="error_budget",
            metadata=meta,
        )


def trapezoidal_strip_bound(
    strip_halfwidth: Any,
    n_nodes: int,
    M_bound: Any,
) -> ErrorBudgetCert:
    """Certify the periodic trapezoidal truncation bound ``2 * M * exp(-2 * pi * a * N)``.

    Evaluates ``pi`` and ``exp`` with exact outward-rounded interval arithmetic
    (:mod:`lanky.intervals.elem`) so the returned :attr:`ErrorBudgetCert.bound` is
    a rigorous exact-rational upper bound on ``2 * M * exp(-2 * pi * a * N)``.

    Args:
        strip_halfwidth: Analyticity strip half-width ``a > 0``.
        n_nodes: Number of equispaced trapezoidal nodes ``N >= 1``.
        M_bound: Uniform supremum bound ``M >= 0`` on the analyticity strip.
    """
    from lanky.intervals.elem import pi_value

    a_q = _to_exact_fraction(strip_halfwidth, "strip_halfwidth")
    if a_q <= 0:
        raise ValueError(f"strip_halfwidth must be > 0, got {a_q}")
    n_int = _require_nonneg_int(n_nodes, "n_nodes", minimum=1)
    m_q = _to_exact_fraction(M_bound, "M_bound")
    if m_q < 0:
        raise ValueError(f"M_bound must be >= 0, got {m_q}")

    if m_q == 0:
        return ErrorBudgetCert(
            model="trapezoidal_strip",
            params={"strip_halfwidth": a_q, "n_nodes": n_int, "M_bound": m_q},
            bound=Fraction(0),
            bound_lo=Fraction(0),
            detail=f"2 * 0 * exp(-2*pi*{a_q}*{n_int}) = 0",
        )

    pi_iv = pi_value()
    factor = 2 * a_q * n_int
    mag_lo = factor * pi_iv.lo
    mag_hi = factor * pi_iv.hi
    exp_lo, exp_hi = _enclose_neg_exp(mag_lo, mag_hi)
    two_m = 2 * m_q
    bound_lo = two_m * exp_lo
    bound_hi = two_m * exp_hi
    return ErrorBudgetCert(
        model="trapezoidal_strip",
        params={"strip_halfwidth": a_q, "n_nodes": n_int, "M_bound": m_q},
        bound=bound_hi,
        bound_lo=bound_lo,
        detail=(
            f"periodic trapezoidal strip bound: 2 * M * exp(-2*pi*a*N) <= "
            f"{float(bound_hi):.3e} (a={float(a_q):g}, N={n_int}, M={float(m_q):g})"
        ),
    )


def bernstein_ellipse_bound(
    rho: Any,
    degree: int,
    M_bound: Any,
) -> ErrorBudgetCert:
    """Certify the Bernstein ellipse truncation bound ``2 * M * rho**(-p) / (rho - 1)``.

    Args:
        rho: Bernstein ellipse parameter ``rho > 1`` (sum of semi-axes).
        degree: Polynomial / Chebyshev / Legendre truncation degree ``p >= 0``.
        M_bound: Uniform bound ``M >= 0`` on the Bernstein ellipse ``E_rho``.
    """
    rho_q = _to_exact_fraction(rho, "rho")
    if rho_q <= 1:
        raise ValueError(f"rho must be > 1, got {rho_q}")
    deg = _require_nonneg_int(degree, "degree", minimum=0)
    m_q = _to_exact_fraction(M_bound, "M_bound")
    if m_q < 0:
        raise ValueError(f"M_bound must be >= 0, got {m_q}")

    if m_q == 0:
        return ErrorBudgetCert(
            model="bernstein_ellipse",
            params={"rho": rho_q, "degree": deg, "M_bound": m_q},
            bound=Fraction(0),
            bound_lo=Fraction(0),
            detail=f"2 * 0 * {rho_q}**(-{deg}) / ({rho_q} - 1) = 0",
        )

    pow_lo, pow_hi = _power_enclosure(rho_q, deg)
    denom_factor = rho_q - 1
    two_m = 2 * m_q
    # Dividing by a positive interval [pow_lo, pow_hi] swaps endpoints outward.
    bound_lo = two_m / (pow_hi * denom_factor)
    bound_hi = two_m / (pow_lo * denom_factor)
    return ErrorBudgetCert(
        model="bernstein_ellipse",
        params={"rho": rho_q, "degree": deg, "M_bound": m_q},
        bound=bound_hi,
        bound_lo=bound_lo,
        detail=(
            f"Bernstein ellipse bound: 2 * M * rho**(-p) / (rho - 1) <= "
            f"{float(bound_hi):.3e} (rho={float(rho_q):g}, p={deg}, M={float(m_q):g})"
        ),
    )


def multipole_truncation_bound(
    ratio: Any,
    order: int,
    M_bound: Any,
) -> ErrorBudgetCert:
    """Certify the multipole / local-ball truncation bound ``M * (r/R)**(p+1) / (1 - r/R)``.

    Args:
        ratio: Separation ratio ``r / R`` satisfying ``0 <= ratio < 1``.
        order: Expansion order ``p >= 0``.
        M_bound: Scale bound ``M >= 0`` (e.g. total charge / source strength).
    """
    ratio_q = _to_exact_fraction(ratio, "ratio")
    if ratio_q < 0 or ratio_q >= 1:
        raise ValueError(f"ratio must satisfy 0 <= ratio < 1, got {ratio_q}")
    ord_p = _require_nonneg_int(order, "order", minimum=0)
    m_q = _to_exact_fraction(M_bound, "M_bound")
    if m_q < 0:
        raise ValueError(f"M_bound must be >= 0, got {m_q}")

    if m_q == 0 or ratio_q == 0:
        return ErrorBudgetCert(
            model="multipole_truncation",
            params={"ratio": ratio_q, "order": ord_p, "M_bound": m_q},
            bound=Fraction(0),
            bound_lo=Fraction(0),
            detail=f"M * ({ratio_q})**({ord_p + 1}) / (1 - {ratio_q}) = 0",
        )

    pow_lo, pow_hi = _power_enclosure(ratio_q, ord_p + 1)
    denom = Fraction(1) - ratio_q
    bound_lo = (m_q * pow_lo) / denom
    bound_hi = (m_q * pow_hi) / denom
    return ErrorBudgetCert(
        model="multipole_truncation",
        params={"ratio": ratio_q, "order": ord_p, "M_bound": m_q},
        bound=bound_hi,
        bound_lo=bound_lo,
        detail=(
            f"multipole truncation bound: M * (r/R)**(p+1) / (1 - r/R) <= "
            f"{float(bound_hi):.3e} (r/R={float(ratio_q):g}, p={ord_p}, M={float(m_q):g})"
        ),
    )
