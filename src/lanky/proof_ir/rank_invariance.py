"""Backend-agnostic ProofIR obligation for MPI rank-partition invariance.

Models distributed 1D domain decomposition where a global array domain ``[0, n)``
with ``n = sum(n_r)`` is partitioned into contiguous per-rank local slices
``[s_r, s_r + n_r)`` indexed locally on ``[0, n_r)``.

A kernel expression ``y[i] = expr(i, n, x, ...)`` is rank-partition invariant
iff evaluating ``expr`` on rank ``r``'s local slice ``[0, n_r)`` with local
index ``k`` and local length ``n_r`` (where ``x_local[j] = x_global[s_r + j]``)
agrees identically with evaluating ``expr`` globally at ``i = s_r + k`` with
global length ``n``:

    eval_local(k, n_r, x_global[s_r + .]) == eval_global(s_r + k, n, x_global)

Provides a fast 1-rank vs 2-rank concrete/symbolic/interval counterexample
refuter (:meth:`RankInvarianceObligation.refute_two_rank`) that immediately
catches bare loop-index value uses (e.g. ``y[i] = x[i] * i``), ``dom.size``
value uses (e.g. ``y[i] = x[i] + n`` or ``x[i] / n``), non-shift-equivariant
subscripts (e.g. ``x[0]``, ``x[2 * i]``), and out-of-slice halo reads.

This module imports no Lean backend, SymPy, NumPy, or ``pymbolic``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any

from lanky.ir.nodes import (
    Abs,
    Add,
    Comparison,
    FloorDiv,
    Power,
    Product,
    Quotient,
    Remainder,
    Subscript,
    Term,
    Var,
)
from lanky.ir.pretty import render
from lanky.prelude import Fn, Int, Nat, Real
from lanky.proof_ir._rank_invariance_stateful import (
    DEFAULT_NONZERO_SENTINELS,
    REDUCTION_STRATEGIES,
    WRITE_KINDS,
    normalize_initial_output,
    normalize_untouched_elements,
    refute_stateful_two_rank,
    resolve_reduction_strategy,
    stateful_obligation_components,
)
from lanky.proof_ir.types import (
    Certificate,
    EvidenceTier,
    Obligation,
    Origin,
    _StructuralDataclass,
)

__all__ = [
    "DEFAULT_NONZERO_SENTINELS",
    "REDUCTION_STRATEGIES",
    "RankInvarianceObligation",
    "WRITE_KINDS",
]


def _collect_array_names(node: Any, out: set[str]) -> None:
    if isinstance(node, Subscript):
        if isinstance(node.aggregate, Var):
            out.add(node.aggregate.name)
        _collect_array_names(node.aggregate, out)
        if isinstance(node.index, tuple):
            for idx in node.index:
                _collect_array_names(idx, out)
        else:
            _collect_array_names(node.index, out)
        return
    if isinstance(node, Term):
        for child in node.children():
            _collect_array_names(child, out)


def _rewrite_for_view(
    node: Any,
    *,
    index_var: str,
    size_var: str,
    index_term: Any,
    size_term: Any,
    array_vars: frozenset[str],
    shift_term: Any | None,
) -> Any:
    """Substitute ``index_var``/``size_var`` and optionally shift array subscripts."""
    if isinstance(node, (bool, int, float, Fraction)):
        return node
    if isinstance(node, Var):
        if node.name == index_var:
            return index_term
        if node.name == size_var:
            return size_term
        return node
    if isinstance(node, Subscript):
        agg = node.aggregate
        if isinstance(node.index, tuple):
            rewritten_idx: Any = tuple(
                _rewrite_for_view(
                    el,
                    index_var=index_var,
                    size_var=size_var,
                    index_term=index_term,
                    size_term=size_term,
                    array_vars=array_vars,
                    shift_term=shift_term,
                )
                for el in node.index
            )
            if shift_term is not None and isinstance(agg, Var) and agg.name in array_vars:
                rewritten_idx = (shift_term + rewritten_idx[0], *rewritten_idx[1:])
        else:
            rewritten_idx = _rewrite_for_view(
                node.index,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            )
            if shift_term is not None and isinstance(agg, Var) and agg.name in array_vars:
                rewritten_idx = shift_term + rewritten_idx
        return Subscript(agg, rewritten_idx)
    if isinstance(node, Add):
        return Add(
            tuple(
                _rewrite_for_view(
                    c,
                    index_var=index_var,
                    size_var=size_var,
                    index_term=index_term,
                    size_term=size_term,
                    array_vars=array_vars,
                    shift_term=shift_term,
                )
                for c in node.children
            )
        )
    if isinstance(node, Product):
        return Product(
            tuple(
                _rewrite_for_view(
                    c,
                    index_var=index_var,
                    size_var=size_var,
                    index_term=index_term,
                    size_term=size_term,
                    array_vars=array_vars,
                    shift_term=shift_term,
                )
                for c in node.children
            )
        )
    if isinstance(node, Quotient):
        return Quotient(
            _rewrite_for_view(
                node.numerator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
            _rewrite_for_view(
                node.denominator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
        )
    if isinstance(node, FloorDiv):
        return FloorDiv(
            _rewrite_for_view(
                node.numerator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
            _rewrite_for_view(
                node.denominator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
        )
    if isinstance(node, Remainder):
        return Remainder(
            _rewrite_for_view(
                node.numerator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
            _rewrite_for_view(
                node.denominator,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
        )
    if isinstance(node, Power):
        return Power(
            _rewrite_for_view(
                node.base,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
            _rewrite_for_view(
                node.exponent,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            ),
        )
    if isinstance(node, Abs):
        return Abs(
            _rewrite_for_view(
                node.operand,
                index_var=index_var,
                size_var=size_var,
                index_term=index_term,
                size_term=size_term,
                array_vars=array_vars,
                shift_term=shift_term,
            )
        )
    raise TypeError(f"Unsupported Term node in RankInvarianceObligation: {type(node).__name__}")


class _SliceOutOfBoundsError(Exception):
    def __init__(self, array_name: str, index: int, lo: int, hi: int) -> None:
        super().__init__(f"{array_name}[{index}] outside local slice [{lo}, {hi})")
        self.array_name = array_name
        self.index = index
        self.lo = lo
        self.hi = hi


def _eval_exact(
    node: Any,
    scalars: Mapping[str, Fraction],
    arrays: Mapping[str, Sequence[Fraction]],
    *,
    slice_offset: int,
    slice_len: int,
    halo_width: int,
    enforce_local_slice: bool,
) -> Fraction:
    if isinstance(node, bool):
        raise TypeError("Unexpected bool in arithmetic kernel expression")
    if isinstance(node, Fraction):
        return node
    if isinstance(node, int):
        return Fraction(node)
    if isinstance(node, float):
        return Fraction(node)
    if isinstance(node, Var):
        if node.name not in scalars:
            raise KeyError(f"Unbound scalar {node.name!r} in RankInvarianceObligation")
        return scalars[node.name]
    if isinstance(node, Subscript):
        if not isinstance(node.aggregate, Var):
            raise TypeError(f"Unsupported subscript aggregate {node.aggregate!r}")
        arr_name = node.aggregate.name
        if arr_name not in arrays:
            raise KeyError(f"Unbound array {arr_name!r} in RankInvarianceObligation")
        raw_idx = node.index[0] if isinstance(node.index, tuple) else node.index
        idx_q = _eval_exact(
            raw_idx,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        if idx_q.denominator != 1:
            raise ValueError(f"Non-integer array index {idx_q} for {arr_name}")
        idx = int(idx_q.numerator)
        if enforce_local_slice:
            lo, hi = -halo_width, slice_len + halo_width
            if idx < lo or idx >= hi:
                raise _SliceOutOfBoundsError(arr_name, idx, lo, hi)
            g_idx = slice_offset + idx
        else:
            g_idx = idx
        arr = arrays[arr_name]
        if g_idx < 0 or g_idx >= len(arr):
            raise _SliceOutOfBoundsError(arr_name, g_idx, 0, len(arr))
        return arr[g_idx]
    if isinstance(node, Add):
        acc = Fraction(0)
        for c in node.children:
            acc += _eval_exact(
                c,
                scalars,
                arrays,
                slice_offset=slice_offset,
                slice_len=slice_len,
                halo_width=halo_width,
                enforce_local_slice=enforce_local_slice,
            )
        return acc
    if isinstance(node, Product):
        acc = Fraction(1)
        for c in node.children:
            acc *= _eval_exact(
                c,
                scalars,
                arrays,
                slice_offset=slice_offset,
                slice_len=slice_len,
                halo_width=halo_width,
                enforce_local_slice=enforce_local_slice,
            )
        return acc
    if isinstance(node, Quotient):
        num = _eval_exact(
            node.numerator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        den = _eval_exact(
            node.denominator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        if den == 0:
            raise ZeroDivisionError("division by zero in RankInvarianceObligation")
        return num / den
    if isinstance(node, FloorDiv):
        num = _eval_exact(
            node.numerator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        den = _eval_exact(
            node.denominator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        return Fraction(int(num // den))
    if isinstance(node, Remainder):
        num = _eval_exact(
            node.numerator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        den = _eval_exact(
            node.denominator,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        return num % den
    if isinstance(node, Power):
        base = _eval_exact(
            node.base,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        exp_q = _eval_exact(
            node.exponent,
            scalars,
            arrays,
            slice_offset=slice_offset,
            slice_len=slice_len,
            halo_width=halo_width,
            enforce_local_slice=enforce_local_slice,
        )
        if exp_q.denominator != 1:
            raise ValueError(f"Non-integer exponent {exp_q} in RankInvarianceObligation")
        return base ** int(exp_q.numerator)
    if isinstance(node, Abs):
        return abs(
            _eval_exact(
                node.operand,
                scalars,
                arrays,
                slice_offset=slice_offset,
                slice_len=slice_len,
                halo_width=halo_width,
                enforce_local_slice=enforce_local_slice,
            )
        )
    raise TypeError(f"Unsupported expression node {type(node).__name__}")


def _classify_violation(
    expr: Any,
    index_var: str,
    size_var: str,
    local_term: Any,
    global_term: Any,
) -> str:
    """Heuristically tag the root cause of a confirmed rank-invariance counterexample."""
    text = render(expr)
    local_s = render(local_term)
    global_s = render(global_term)
    if size_var in text and "n_r" in local_s and "n_total" in global_s:
        return "domain_size_value_use"
    if "s_r" in global_s and index_var in text:
        return "bare_index_or_non_equivariant_access"
    return "rank_partition_mismatch"


@dataclass(frozen=True, eq=False)
class RankInvarianceObligation(_StructuralDataclass):
    """Backend-agnostic ProofIR obligation for MPI rank-partition invariance.

    Verifies that evaluating ``expr`` on per-rank local slices ``[0, n_r)``
    matches global evaluation on ``[s_r, s_r + n_r)`` with ``n = sum(n_r)``,
    optionally modeling stateful output buffers (non-zero ``initial_output``),
    in-place accumulation (``write_kind="accumulate"``), and partial reductions
    with ``untouched_elements`` (``write_kind="partial_reduce"``).

    When to use / Gotchas:
        * Use ``write_kind="overwrite"`` (default) for pointwise ``y[i] = expr``.
        * Use ``write_kind="accumulate"`` for in-place ``y[i] += expr`` and
          ``write_kind="partial_reduce"`` with ``untouched_elements`` for
          ``y[t] = sum(expr)`` / ``y[t] += sum(expr)`` (``accumulate_initial=True``).
        * Naive ``reduction_strategy="full_allreduce"`` sums untouched elements
          and initial accumulators ``P`` times and is immediately refuted with
          non-zero sentinels ``[7, 13, 19, ...]``; use ``"rank0_init"`` or
          ``"delta_reduce"`` for rank-invariant MPI execution.

    Example:
        >>> from lanky.ir import Subscript, Var
        >>> from lanky.proof_ir import RankInvarianceObligation
        >>> i, x = Var("i"), Var("x")
        >>> bad = RankInvarianceObligation(
        ...     id="mpi:partial_naive",
        ...     expr=Subscript(x, i),
        ...     write_kind="partial_reduce",
        ...     initial_output=(7, 13, 19),
        ...     untouched_elements=(0, 2),
        ...     reduction_strategy="full_allreduce",
        ... )
        >>> bad.refute_two_rank().status
        'refuted'

    Trust / Evidence:
        :meth:`refute_two_rank` emits ``refuted`` on any 1-rank vs 2-rank
        counterexample or ``numerically-tested`` when all partitions agree.
        Replay via :func:`lanky.backends.lean.replay_proof_ir` upgrades valid
        obligations to ``lean-proved`` in zero-Mathlib core Lean 4.
    """

    id: str
    expr: Any
    index_var: str = "i"
    size_var: str = "n"
    array_vars: tuple[str, ...] = ()
    scalar_params: tuple[tuple[str, Any], ...] = ()
    value_bounds: Mapping[str, tuple[Fraction, Fraction]] = field(
        default_factory=lambda: MappingProxyType({})
    )
    halo_width: int = 0
    origin: Origin | None = None
    tags: tuple[str, ...] = field(default=("rank-invariance",))
    write_kind: str = "overwrite"
    initial_output: Fraction | tuple[Fraction, ...] | None = None
    untouched_elements: tuple[int, ...] = ()
    reduction_strategy: str | None = None
    accumulate_initial: bool = False
    output_var: str = "y"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"RankInvarianceObligation.id must be non-empty str, got {self.id!r}")
        if not isinstance(self.index_var, str) or not self.index_var:
            raise ValueError("RankInvarianceObligation.index_var must be non-empty str")
        if not isinstance(self.size_var, str) or not self.size_var:
            raise ValueError("RankInvarianceObligation.size_var must be non-empty str")
        if self.index_var == self.size_var:
            raise ValueError("index_var and size_var must be distinct")
        if (
            isinstance(self.halo_width, bool)
            or not isinstance(self.halo_width, int)
            or self.halo_width < 0
        ):
            raise ValueError(f"halo_width must be a nonnegative int, got {self.halo_width!r}")
        if self.write_kind not in WRITE_KINDS:
            raise ValueError(
                f"write_kind must be one of {WRITE_KINDS!r}, got {self.write_kind!r}"
            )
        if (
            self.reduction_strategy is not None
            and self.reduction_strategy not in REDUCTION_STRATEGIES
        ):
            raise ValueError(
                f"reduction_strategy must be None or one of {REDUCTION_STRATEGIES!r}, "
                f"got {self.reduction_strategy!r}"
            )
        if not isinstance(self.accumulate_initial, bool):
            raise TypeError(
                f"accumulate_initial must be bool, got {type(self.accumulate_initial).__name__}"
            )
        if not isinstance(self.output_var, str) or not self.output_var.strip():
            raise ValueError(f"output_var must be non-empty str, got {self.output_var!r}")

        norm_init = normalize_initial_output(self.initial_output)
        object.__setattr__(self, "initial_output", norm_init)
        norm_untouched = normalize_untouched_elements(self.untouched_elements, norm_init)
        object.__setattr__(self, "untouched_elements", norm_untouched)

        inferred: set[str] = set()
        _collect_array_names(self.expr, inferred)
        arrays = tuple(sorted(set(self.array_vars) | inferred))
        object.__setattr__(self, "array_vars", arrays)

        norm_scalars: list[tuple[str, Any]] = []
        for entry in self.scalar_params:
            if not isinstance(entry, tuple | list) or len(entry) != 2:
                raise TypeError(f"scalar_params entries must be (name, domain), got {entry!r}")
            name, dom = entry
            if not isinstance(name, str) or not name:
                raise TypeError(f"scalar param name must be non-empty str, got {name!r}")
            norm_scalars.append((name, dom))
        object.__setattr__(self, "scalar_params", tuple(norm_scalars))

        norm_bounds: dict[str, tuple[Fraction, Fraction]] = {}
        for name, pair in self.value_bounds.items():
            lo = pair[0] if isinstance(pair[0], Fraction) else Fraction(pair[0])
            hi = pair[1] if isinstance(pair[1], Fraction) else Fraction(pair[1])
            if lo > hi:
                raise ValueError(f"value_bounds[{name!r}] has lo > hi: ({lo}, {hi})")
            norm_bounds[str(name)] = (lo, hi)
        object.__setattr__(self, "value_bounds", MappingProxyType(norm_bounds))
        object.__setattr__(self, "tags", tuple(str(t) for t in self.tags))

    @property
    def effective_reduction_strategy(self) -> str:
        """Resolved MPI reduction strategy (``'full_allreduce'`` default for partial reduce)."""
        return resolve_reduction_strategy(self.write_kind, self.reduction_strategy)

    @property
    def is_stateful(self) -> bool:
        """True when modeling stateful output initialization, accumulation, or partial writes."""
        return (
            self.write_kind != "overwrite"
            or self.initial_output is not None
            or bool(self.untouched_elements)
            or self.effective_reduction_strategy != "none"
            or self.accumulate_initial
        )

    def local_and_global_terms(
        self,
        *,
        shift_var: str = "s_r",
        local_size_var: str = "n_r",
        global_size_var: str = "n_total",
        local_index_var: str = "k",
    ) -> tuple[Any, Any]:
        """Return ``(local_expr, global_expr)`` TermIR expressions over the global arrays."""
        s_r = Var(shift_var)
        n_r = Var(local_size_var)
        n_tot = Var(global_size_var)
        k = Var(local_index_var)
        arr_set = frozenset(self.array_vars)

        local_expr = _rewrite_for_view(
            self.expr,
            index_var=self.index_var,
            size_var=self.size_var,
            index_term=k,
            size_term=n_r,
            array_vars=arr_set,
            shift_term=s_r,
        )
        global_expr = _rewrite_for_view(
            self.expr,
            index_var=self.index_var,
            size_var=self.size_var,
            index_term=s_r + k,
            size_term=n_tot,
            array_vars=arr_set,
            shift_term=None,
        )
        return local_expr, global_expr

    def _sample_scalar(self, name: str, variant: int) -> Fraction:
        if name in self.value_bounds:
            lo, hi = self.value_bounds[name]
            mid = (lo + hi) / 2
            candidates = (mid, lo, hi)
            return candidates[variant % len(candidates)]
        return Fraction(2 + variant)

    def _sample_array(self, name: str, length: int, variant: int) -> list[Fraction]:
        if name in self.value_bounds:
            lo, hi = self.value_bounds[name]
            if lo == hi:
                return [lo for _ in range(length)]
            step = (hi - lo) / max(1, length)
            return [lo + step * ((idx + variant) % max(1, length)) for idx in range(length)]
        if variant == 0:
            return [Fraction(1) for _ in range(length)]
        if variant == 1:
            return [Fraction(idx + 1) for idx in range(length)]
        return [Fraction(2 * idx + 3) for idx in range(length)]

    def refute_two_rank(
        self,
        *,
        partitions: Sequence[tuple[int, int]] = ((1, 1), (2, 2), (1, 3), (2, 3)),
    ) -> Certificate:
        """Concrete 1-rank vs 2-rank refuter catching bare ``i``, ``dom.size``, and halo bugs.

        Returns:
            * ``Certificate(status="refuted", evidence_tier="refuted", counterexample=...)``
              immediately upon finding any 1-rank vs 2-rank discrepancy or
              out-of-slice local read.
            * ``Certificate(status="tested", evidence_tier="numerically-tested")``
              if every tested 2-rank partition matches 1-rank evaluation.
        """
        local_term, global_term = self.local_and_global_terms()
        checked = 0

        for n0, n1 in partitions:
            if n0 < 1 or n1 < 1:
                raise ValueError(f"Partition sizes must be >= 1, got {(n0, n1)!r}")
            n_total = n0 + n1
            slices = ((0, 0, n0), (1, n0, n1))

            for variant in range(3):
                arrays = {
                    name: self._sample_array(name, n_total, variant) for name in self.array_vars
                }
                base_scalars = {
                    name: self._sample_scalar(name, variant) for name, _ in self.scalar_params
                }

                for rank, s_r, n_r in slices:
                    for k in range(n_r):
                        g_idx = s_r + k
                        local_scalars = {
                            **base_scalars,
                            self.index_var: Fraction(k),
                            self.size_var: Fraction(n_r),
                        }
                        global_scalars = {
                            **base_scalars,
                            self.index_var: Fraction(g_idx),
                            self.size_var: Fraction(n_total),
                        }
                        try:
                            global_val = _eval_exact(
                                self.expr,
                                global_scalars,
                                arrays,
                                slice_offset=0,
                                slice_len=n_total,
                                halo_width=0,
                                enforce_local_slice=False,
                            )
                        except (ZeroDivisionError, _SliceOutOfBoundsError):
                            continue

                        try:
                            local_val = _eval_exact(
                                self.expr,
                                local_scalars,
                                arrays,
                                slice_offset=s_r,
                                slice_len=n_r,
                                halo_width=self.halo_width,
                                enforce_local_slice=True,
                            )
                        except _SliceOutOfBoundsError as exc:
                            cex = {
                                "n_ranks": 2,
                                "partition": [n0, n1],
                                "n_total": n_total,
                                "rank": rank,
                                "slice_offset": s_r,
                                "slice_len": n_r,
                                "local_index": k,
                                "global_index": g_idx,
                                "violation": "out_of_local_slice_read",
                                "detail": str(exc),
                                "local_expr": render(local_term),
                                "global_expr": render(global_term),
                            }
                            return Certificate(
                                obligation_id=self.id,
                                status="refuted",
                                evidence_tier=EvidenceTier.REFUTED,
                                proof=None,
                                counterexample=cex,
                                backend="two-rank-refuter",
                                metadata={
                                    "obligation_digest": self.digest(),
                                    "violation": "out_of_local_slice_read",
                                    "reason": str(exc),
                                },
                            )
                        except ZeroDivisionError:
                            cex = {
                                "n_ranks": 2,
                                "partition": [n0, n1],
                                "n_total": n_total,
                                "rank": rank,
                                "slice_offset": s_r,
                                "slice_len": n_r,
                                "local_index": k,
                                "global_index": g_idx,
                                "violation": "local_division_by_zero",
                                "global_val": global_val,
                                "local_expr": render(local_term),
                                "global_expr": render(global_term),
                            }
                            return Certificate(
                                obligation_id=self.id,
                                status="refuted",
                                evidence_tier=EvidenceTier.REFUTED,
                                proof=None,
                                counterexample=cex,
                                backend="two-rank-refuter",
                                metadata={
                                    "obligation_digest": self.digest(),
                                    "violation": "local_division_by_zero",
                                    "reason": (
                                        "local slice evaluation divided by zero "
                                        "while global succeeded"
                                    ),
                                },
                            )

                        checked += 1
                        if local_val != global_val:
                            kind = _classify_violation(
                                self.expr, self.index_var, self.size_var, local_term, global_term
                            )
                            cex = {
                                "n_ranks": 2,
                                "partition": [n0, n1],
                                "n_total": n_total,
                                "rank": rank,
                                "slice_offset": s_r,
                                "slice_len": n_r,
                                "local_index": k,
                                "global_index": g_idx,
                                "local_val": local_val,
                                "global_val": global_val,
                                "arrays": {a: list(vals) for a, vals in arrays.items()},
                                "scalars": dict(base_scalars),
                                "violation": kind,
                                "local_expr": render(local_term),
                                "global_expr": render(global_term),
                            }
                            return Certificate(
                                obligation_id=self.id,
                                status="refuted",
                                evidence_tier=EvidenceTier.REFUTED,
                                proof=None,
                                counterexample=cex,
                                backend="two-rank-refuter",
                                metadata={
                                    "obligation_digest": self.digest(),
                                    "violation": kind,
                                    "reason": (
                                        f"1-rank vs 2-rank mismatch on rank {rank} "
                                        f"(partition={(n0, n1)}, local_i={k}, global_i={g_idx}): "
                                        f"local={local_val} != global={global_val}"
                                    ),
                                },
                            )

        if self.is_stateful:
            stateful_refuted = refute_stateful_two_rank(
                self,
                partitions=partitions,
                eval_exact=_eval_exact,
                slice_oob_exc=_SliceOutOfBoundsError,
                local_term=local_term,
                global_term=global_term,
            )
            if stateful_refuted is not None:
                return stateful_refuted

        meta: dict[str, Any] = {
            "obligation_digest": self.digest(),
            "partitions": [list(p) for p in partitions],
            "checked_points": checked,
            "local_expr": render(local_term),
            "global_expr": render(global_term),
        }
        if self.is_stateful:
            meta["write_kind"] = self.write_kind
            meta["reduction_strategy"] = self.effective_reduction_strategy
            meta["untouched_elements"] = list(self.untouched_elements)
            meta["accumulate_initial"] = self.accumulate_initial
        return Certificate(
            obligation_id=self.id,
            status="tested",
            evidence_tier=EvidenceTier.NUMERICALLY_TESTED,
            proof=None,
            counterexample=None,
            backend="two-rank-refuter",
            metadata=meta,
        )

    def to_obligation(self) -> Obligation:
        """Lower to a universally quantified :class:`Obligation` for Lean 4 replay."""
        local_expr, global_expr = self.local_and_global_terms()
        s_r, n_r, n_total, k = Var("s_r"), Var("n_r"), Var("n_total"), Var("k")
        params: list[tuple[str, Any]] = [
            ("s_r", Nat),
            ("n_r", Nat),
            ("n_total", Nat),
            ("k", Nat),
            *((name, Fn[Int, Real]) for name in self.array_vars),
            *self.scalar_params,
        ]
        hyps: tuple[Any, ...] = (
            Comparison(0, "<", n_r),
            Comparison(k, "<", n_r),
            Comparison(s_r + n_r, "<=", n_total),
        )
        goal: Any = Comparison(local_expr, "==", global_expr)
        if self.is_stateful:
            extra_params, extra_hyps, goal = stateful_obligation_components(
                self, local_expr, global_expr
            )
            params.extend(extra_params)
            hyps = (*hyps, *extra_hyps)
        return Obligation(
            id=self.id,
            params=tuple(params),
            hypotheses=hyps,
            goal=goal,
            origin=self.origin,
            tags=self.tags,
        )

    def digest(self) -> str:
        """Deterministic SHA-256 content-addressed digest of this obligation."""
        cached: str | None = self.__dict__.get("_cached_digest")
        if cached is not None:
            return cached
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        object.__setattr__(self, "_cached_digest", computed)
        return computed

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        from lanky.proof_ir.serde import (
            SCHEMA_VERSION,
            origin_to_dict,
            serialize_domain,
            serialize_term,
        )

        payload: dict[str, Any] = {
            "__type__": "rank_invariance_obligation",
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "expr": serialize_term(self.expr),
            "index_var": self.index_var,
            "size_var": self.size_var,
            "array_vars": list(self.array_vars),
            "scalar_params": [[name, serialize_domain(dom)] for name, dom in self.scalar_params],
            "value_bounds": {
                k: [str(lo), str(hi)] for k, (lo, hi) in self.value_bounds.items()
            },
            "halo_width": self.halo_width,
            "origin": None if self.origin is None else origin_to_dict(self.origin),
            "tags": list(self.tags),
        }
        if self.is_stateful:
            if self.initial_output is None:
                init_val: Any = None
            elif isinstance(self.initial_output, Fraction):
                init_val = str(self.initial_output)
            else:
                init_val = [str(v) for v in self.initial_output]
            payload.update(
                {
                    "write_kind": self.write_kind,
                    "initial_output": init_val,
                    "untouched_elements": list(self.untouched_elements),
                    "reduction_strategy": self.reduction_strategy,
                    "accumulate_initial": self.accumulate_initial,
                    "output_var": self.output_var,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RankInvarianceObligation:
        """Reconstruct a :class:`RankInvarianceObligation` from :meth:`to_dict` output."""
        from lanky.proof_ir.serde import deserialize_domain, deserialize_term, origin_from_dict

        raw_origin = data.get("origin")
        raw_init = data.get("initial_output")
        if raw_init is None:
            parsed_init: Fraction | tuple[Fraction, ...] | None = None
        elif isinstance(raw_init, list | tuple):
            parsed_init = tuple(Fraction(v) for v in raw_init)
        else:
            parsed_init = Fraction(raw_init)
        raw_strategy = data.get("reduction_strategy")
        return cls(
            id=str(data["id"]),
            expr=deserialize_term(data["expr"]),
            index_var=str(data.get("index_var", "i")),
            size_var=str(data.get("size_var", "n")),
            array_vars=tuple(str(a) for a in data.get("array_vars", ())),
            scalar_params=tuple(
                (str(name), deserialize_domain(dom))
                for name, dom in data.get("scalar_params", ())
            ),
            value_bounds={
                str(k): (Fraction(pair[0]), Fraction(pair[1]))
                for k, pair in (data.get("value_bounds") or {}).items()
            },
            halo_width=int(data.get("halo_width", 0)),
            origin=None if raw_origin is None else origin_from_dict(raw_origin),
            tags=tuple(str(t) for t in data.get("tags", ("rank-invariance",))),
            write_kind=str(data.get("write_kind", "overwrite")),
            initial_output=parsed_init,
            untouched_elements=tuple(int(u) for u in data.get("untouched_elements", ())),
            reduction_strategy=None if raw_strategy is None else str(raw_strategy),
            accumulate_initial=bool(data.get("accumulate_initial", False)),
            output_var=str(data.get("output_var", "y")),
        )
