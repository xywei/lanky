"""Stateful output-buffer and partial-write helpers for ``RankInvarianceObligation``.

Models 1-rank (serial) vs 2-rank (MPI) execution of stateful output buffers:
- ``write_kind="overwrite"``: ``y[i] = expr(i, n, x)`` on owned slices
- ``write_kind="accumulate"``: ``y[i] += expr(i, n, x)`` in-place accumulation
- ``write_kind="partial_reduce"``: ``y[t] = sum_i expr(i, n, x)`` or
  ``y[t] += sum_i expr(i, n, x)`` with untouched output slots ``untouched_elements``

Evaluates with deterministic non-zero prime sentinels (``7, 13, 19, 23, 29, ...``)
so naive ``full_allreduce`` over a pre-initialized output buffer is immediately
refuted when untouched elements or initial accumulators are summed ``P`` times,
while ``rank0_init`` and ``delta_reduce`` are verified rank-invariant.

This module imports no Lean backend, SymPy, NumPy, or ``pymbolic``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from lanky.ir.nodes import Comparison, LogicalAnd, Var
from lanky.ir.pretty import render
from lanky.prelude import Nat, Real
from lanky.proof_ir.types import Certificate, EvidenceTier

WRITE_KINDS: tuple[str, ...] = ("overwrite", "accumulate", "partial_reduce")
REDUCTION_STRATEGIES: tuple[str, ...] = (
    "none",
    "full_allreduce",
    "rank0_init",
    "delta_reduce",
)
DEFAULT_NONZERO_SENTINELS: tuple[Fraction, ...] = (
    Fraction(7),
    Fraction(13),
    Fraction(19),
    Fraction(23),
    Fraction(29),
    Fraction(31),
    Fraction(37),
    Fraction(41),
)
_ALT_NONZERO_SENTINELS: tuple[Fraction, ...] = (
    Fraction(11),
    Fraction(17),
    Fraction(23),
    Fraction(29),
    Fraction(31),
    Fraction(37),
    Fraction(41),
    Fraction(43),
)


def resolve_reduction_strategy(write_kind: str, reduction_strategy: str | None) -> str:
    """Resolve optional ``reduction_strategy`` to a concrete strategy name."""
    if reduction_strategy is not None:
        return reduction_strategy
    if write_kind == "partial_reduce":
        return "full_allreduce"
    return "none"


def normalize_initial_output(
    initial_output: Any,
) -> Fraction | tuple[Fraction, ...] | None:
    """Validate and normalize ``initial_output`` to ``None``, ``Fraction``, or tuple."""
    if initial_output is None:
        return None
    if isinstance(initial_output, bool):
        raise TypeError("initial_output must not be a bool")
    if isinstance(initial_output, (int, float, Fraction)):
        return initial_output if isinstance(initial_output, Fraction) else Fraction(initial_output)
    if isinstance(initial_output, Sequence) and not isinstance(initial_output, (str, bytes)):
        items: list[Fraction] = []
        for idx, item in enumerate(initial_output):
            if isinstance(item, bool) or not isinstance(item, (int, float, Fraction)):
                raise TypeError(
                    f"initial_output[{idx}] must be int, float, or Fraction, got {item!r}"
                )
            items.append(item if isinstance(item, Fraction) else Fraction(item))
        if not items:
            raise ValueError("initial_output sequence must be non-empty")
        return tuple(items)
    raise TypeError(
        "initial_output must be None, int/float/Fraction, or a non-empty sequence of numbers, "
        f"got {type(initial_output).__name__}"
    )


def normalize_untouched_elements(
    untouched_elements: Sequence[int],
    initial_output: Fraction | tuple[Fraction, ...] | None,
) -> tuple[int, ...]:
    """Validate and normalize ``untouched_elements`` to a sorted tuple of nonnegative ints."""
    out: set[int] = set()
    for elem in untouched_elements:
        if isinstance(elem, bool) or not isinstance(elem, int) or elem < 0:
            raise ValueError(f"untouched_elements entries must be nonnegative ints, got {elem!r}")
        out.add(elem)
    normalized = tuple(sorted(out))
    if isinstance(initial_output, tuple):
        limit = len(initial_output)
        for idx in normalized:
            if idx >= limit:
                raise ValueError(
                    f"untouched_elements index {idx} out of range for initial_output of len {limit}"
                )
    return normalized


def _prime_sentinel_at(index: int, variant: int) -> Fraction:
    table = DEFAULT_NONZERO_SENTINELS if variant % 2 == 0 else _ALT_NONZERO_SENTINELS
    if index < len(table):
        return table[index]
    base = table[index % len(table)]
    return base + Fraction(2 * (index // len(table) + 1))


def build_sentinel_buffer(
    initial_output: Fraction | tuple[Fraction, ...] | None,
    length: int,
    variant: int,
) -> list[Fraction]:
    """Build an output buffer of ``length`` initialized from ``initial_output`` or sentinels."""
    if initial_output is None:
        return [_prime_sentinel_at(j, variant) for j in range(length)]
    if isinstance(initial_output, Fraction):
        if variant == 0:
            return [initial_output for _ in range(length)]
        if initial_output == 0:
            return [_prime_sentinel_at(j, variant) for j in range(length)]
        return [initial_output for _ in range(length)]
    # Explicit tuple of per-element initial values.
    if variant == 0:
        buf = list(initial_output[:length])
        while len(buf) < length:
            buf.append(_prime_sentinel_at(len(buf), 0))
        return buf
    if all(v == 0 for v in initial_output):
        return [_prime_sentinel_at(j, variant) for j in range(length)]
    buf = list(initial_output[:length])
    while len(buf) < length:
        buf.append(_prime_sentinel_at(len(buf), variant))
    return buf


def _output_length_and_slots(
    write_kind: str,
    n_total: int,
    initial_output: Fraction | tuple[Fraction, ...] | None,
    untouched: frozenset[int],
) -> tuple[int, tuple[int, ...]]:
    """Determine output buffer length and written target slot indices."""
    min_untouched = (max(untouched) + 1) if untouched else 0
    if write_kind == "partial_reduce":
        if isinstance(initial_output, tuple):
            out_len = max(len(initial_output), min_untouched)
        else:
            out_len = max(1, min_untouched)
        written = tuple(j for j in range(out_len) if j not in untouched)
        if not written:
            # Ensure at least one reduction target slot exists beyond untouched indices.
            written = (out_len,)
            out_len += 1
        elif not untouched and out_len > 1:
            # Multi-element partial reduction without explicit untouched_elements targets slot 0.
            written = (0,)
        return out_len, written

    # Pointwise overwrite / accumulate: output covers at least [0, n_total) plus untouched slots.
    explicit_len = len(initial_output) if isinstance(initial_output, tuple) else 0
    out_len = max(n_total, explicit_len, min_untouched)
    written = tuple(j for j in range(n_total) if j not in untouched)
    return out_len, written


def _classify_stateful_violation(
    write_kind: str,
    strategy: str,
    output_index: int,
    untouched: frozenset[int],
    accumulate_initial: bool,
) -> str:
    if write_kind == "partial_reduce" and strategy == "none":
        return "missing_cross_rank_reduction"
    if output_index in untouched and strategy == "full_allreduce":
        return "untouched_element_multiplied_by_ranks"
    if strategy == "full_allreduce" and (write_kind == "accumulate" or accumulate_initial):
        return "initial_accumulator_multiplied_by_ranks"
    if strategy == "full_allreduce":
        return "initial_output_multiplied_by_ranks"
    return "stateful_rank_partition_mismatch"


def refute_stateful_two_rank(
    ob: Any,
    *,
    partitions: Sequence[tuple[int, int]],
    eval_exact: Callable[..., Fraction],
    slice_oob_exc: type[Exception],
    local_term: Any,
    global_term: Any,
) -> Certificate | None:
    """Simulate 1-rank vs 2-rank stateful output buffers using non-zero sentinels.

    Returns a ``REFUTED`` :class:`Certificate` immediately on the first output-buffer
    mismatch, or ``None`` if every tested stateful partition agrees with serial execution.
    """
    write_kind: str = ob.write_kind
    strategy: str = ob.effective_reduction_strategy
    untouched = frozenset(ob.untouched_elements)
    accumulate_initial: bool = ob.accumulate_initial

    for n0, n1 in partitions:
        n_total = n0 + n1
        slices = ((0, 0, n0), (1, n0, n1))
        out_len, written_slots = _output_length_and_slots(
            write_kind, n_total, ob.initial_output, untouched
        )
        written_set = frozenset(written_slots)
        effective_untouched = frozenset(j for j in range(out_len) if j not in written_set)

        for variant in range(3):
            arrays = {name: ob._sample_array(name, n_total, variant) for name in ob.array_vars}
            base_scalars = {name: ob._sample_scalar(name, variant) for name, _ in ob.scalar_params}
            y_init = build_sentinel_buffer(ob.initial_output, out_len, variant)

            # Evaluate global and per-rank local expression values for every domain point.
            global_vals: list[Fraction] = []
            local_vals_by_rank: list[list[Fraction]] = [[], []]
            skip_case = False
            for rank, s_r, n_r in slices:
                for k in range(n_r):
                    g_idx = s_r + k
                    g_scalars = {
                        **base_scalars,
                        ob.index_var: Fraction(g_idx),
                        ob.size_var: Fraction(n_total),
                    }
                    l_scalars = {
                        **base_scalars,
                        ob.index_var: Fraction(k),
                        ob.size_var: Fraction(n_r),
                    }
                    try:
                        gv = eval_exact(
                            ob.expr,
                            g_scalars,
                            arrays,
                            slice_offset=0,
                            slice_len=n_total,
                            halo_width=0,
                            enforce_local_slice=False,
                        )
                        lv = eval_exact(
                            ob.expr,
                            l_scalars,
                            arrays,
                            slice_offset=s_r,
                            slice_len=n_r,
                            halo_width=ob.halo_width,
                            enforce_local_slice=True,
                        )
                    except (ZeroDivisionError, slice_oob_exc):
                        skip_case = True
                        break
                    global_vals.append(gv)
                    local_vals_by_rank[rank].append(lv)
                if skip_case:
                    break
            if skip_case:
                continue

            # 1-rank serial reference execution.
            y_serial = list(y_init)
            if write_kind == "overwrite":
                for j in written_slots:
                    y_serial[j] = global_vals[j]
            elif write_kind == "accumulate":
                for j in written_slots:
                    y_serial[j] = y_init[j] + global_vals[j]
            else:  # partial_reduce
                s_global = sum(global_vals, Fraction(0))
                for t in written_slots:
                    y_serial[t] = (y_init[t] + s_global) if accumulate_initial else s_global

            # 2-rank MPI execution under ``strategy``.
            if write_kind == "partial_reduce":
                s0 = sum(local_vals_by_rank[0], Fraction(0))
                s1 = sum(local_vals_by_rank[1], Fraction(0))
                if strategy == "none":
                    y_mpi = list(y_init)
                    for t in written_slots:
                        y_mpi[t] = (y_init[t] + s0) if accumulate_initial else s0
                elif strategy == "full_allreduce":
                    y_r0 = list(y_init)
                    y_r1 = list(y_init)
                    for t in written_slots:
                        y_r0[t] = (y_init[t] + s0) if accumulate_initial else s0
                        y_r1[t] = (y_init[t] + s1) if accumulate_initial else s1
                    y_mpi = [y_r0[j] + y_r1[j] for j in range(out_len)]
                elif strategy == "rank0_init":
                    y_r0 = list(y_init)
                    y_r1 = [Fraction(0) for _ in range(out_len)]
                    for t in written_slots:
                        y_r0[t] = (y_init[t] + s0) if accumulate_initial else s0
                        y_r1[t] = s1
                    y_mpi = [y_r0[j] + y_r1[j] for j in range(out_len)]
                else:  # delta_reduce
                    dy0 = [Fraction(0) for _ in range(out_len)]
                    dy1 = [Fraction(0) for _ in range(out_len)]
                    for t in written_slots:
                        dy0[t] = s0
                        dy1[t] = s1
                    dy = [dy0[j] + dy1[j] for j in range(out_len)]
                    y_mpi = list(y_init)
                    for t in written_slots:
                        y_mpi[t] = (y_init[t] + dy[t]) if accumulate_initial else dy[t]
            else:
                # Pointwise overwrite or accumulate across disjoint owned slices.
                is_acc = write_kind == "accumulate"
                if strategy == "none":
                    y_mpi = list(y_init)
                    for rank, s_r, n_r in slices:
                        for k in range(n_r):
                            g_idx = s_r + k
                            if g_idx in written_set:
                                lv = local_vals_by_rank[rank][k]
                                y_mpi[g_idx] = (y_init[g_idx] + lv) if is_acc else lv
                elif strategy == "full_allreduce":
                    y_ranks = [list(y_init), list(y_init)]
                    for rank, s_r, n_r in slices:
                        for k in range(n_r):
                            g_idx = s_r + k
                            if g_idx in written_set:
                                lv = local_vals_by_rank[rank][k]
                                y_ranks[rank][g_idx] = (y_init[g_idx] + lv) if is_acc else lv
                    y_mpi = [y_ranks[0][j] + y_ranks[1][j] for j in range(out_len)]
                elif strategy == "rank0_init":
                    # Rank 0 holds y_init for untouched slots; each slot's owner holds y_init
                    # for accumulate and writes its contribution; non-owners hold 0.
                    y_ranks = [[Fraction(0) for _ in range(out_len)] for _ in range(2)]
                    for j in effective_untouched:
                        y_ranks[0][j] = y_init[j]
                    for rank, s_r, n_r in slices:
                        for k in range(n_r):
                            g_idx = s_r + k
                            if g_idx in written_set:
                                lv = local_vals_by_rank[rank][k]
                                y_ranks[rank][g_idx] = (y_init[g_idx] + lv) if is_acc else lv
                    y_mpi = [y_ranks[0][j] + y_ranks[1][j] for j in range(out_len)]
                else:  # delta_reduce
                    dy_ranks = [[Fraction(0) for _ in range(out_len)] for _ in range(2)]
                    for rank, s_r, n_r in slices:
                        for k in range(n_r):
                            g_idx = s_r + k
                            if g_idx in written_set:
                                lv = local_vals_by_rank[rank][k]
                                dy_ranks[rank][g_idx] = lv if is_acc else (lv - y_init[g_idx])
                    dy = [dy_ranks[0][j] + dy_ranks[1][j] for j in range(out_len)]
                    y_mpi = [y_init[j] + dy[j] for j in range(out_len)]

            # Check every element of the output buffer (both untouched and written).
            for j in range(out_len):
                if y_mpi[j] != y_serial[j]:
                    kind = _classify_stateful_violation(
                        write_kind, strategy, j, effective_untouched, accumulate_initial
                    )
                    cex: dict[str, Any] = {
                        "n_ranks": 2,
                        "partition": [n0, n1],
                        "n_total": n_total,
                        "write_kind": write_kind,
                        "reduction_strategy": strategy,
                        "accumulate_initial": accumulate_initial,
                        "output_var": ob.output_var,
                        "output_index": j,
                        "is_untouched": j in effective_untouched,
                        "untouched_elements": sorted(effective_untouched),
                        "written_elements": list(written_slots),
                        "initial_output": list(y_init),
                        "serial_output": list(y_serial),
                        "mpi_output": list(y_mpi),
                        "local_val": y_mpi[j],
                        "global_val": y_serial[j],
                        "arrays": {a: list(vals) for a, vals in arrays.items()},
                        "scalars": dict(base_scalars),
                        "violation": kind,
                        "local_expr": render(local_term),
                        "global_expr": render(global_term),
                    }
                    return Certificate(
                        obligation_id=ob.id,
                        status="refuted",
                        evidence_tier=EvidenceTier.REFUTED,
                        proof=None,
                        counterexample=cex,
                        backend="two-rank-refuter",
                        metadata={
                            "obligation_digest": ob.digest(),
                            "violation": kind,
                            "write_kind": write_kind,
                            "reduction_strategy": strategy,
                            "reason": (
                                f"stateful 1-rank vs 2-rank mismatch at {ob.output_var}[{j}] "
                                f"(write_kind={write_kind}, strategy={strategy}, "
                                f"partition={(n0, n1)}): "
                                f"mpi={y_mpi[j]} != serial={y_serial[j]} "
                                f"(initial={y_init[j]})"
                            ),
                        },
                    )

    return None


def stateful_obligation_components(
    ob: Any,
    local_expr: Any,
    global_expr: Any,
) -> tuple[tuple[tuple[str, Any], ...], tuple[Any, ...], Any]:
    """Return extra ``(params, hypotheses, goal)`` capturing stateful output semantics."""
    y0 = Var("y0")
    n_other = Var("n_other")
    s0, s1, s_rest, s_global = Var("s0"), Var("s1"), Var("s_rest"), Var("s_global")
    write_kind: str = ob.write_kind
    strategy: str = ob.effective_reduction_strategy
    acc_init: bool = ob.accumulate_initial
    has_untouched = bool(ob.untouched_elements) or (
        write_kind == "partial_reduce"
        and isinstance(ob.initial_output, tuple)
        and len(ob.initial_output) > 1
    )

    extra_params: list[tuple[str, Any]] = [("y0", Real), ("n_other", Nat)]
    extra_hyps: list[Any] = []
    clauses: list[Any] = [Comparison(local_expr, "==", global_expr)]

    if write_kind == "partial_reduce":
        extra_params.extend([("s0", Real), ("s1", Real), ("s_rest", Real), ("s_global", Real)])
        extra_hyps.append(Comparison(s0 + s1 + s_rest, "==", s_global))
        if strategy == "none":
            written_lhs = (y0 + s0) if acc_init else s0
            written_rhs = (y0 + s_global) if acc_init else s_global
            clauses.append(Comparison(written_lhs, "==", written_rhs))
        elif strategy == "full_allreduce":
            if has_untouched:
                clauses.append(Comparison(y0 + n_other * y0, "==", y0))
            if acc_init:
                clauses.append(
                    Comparison(
                        (y0 + s0) + (y0 + s1) + (n_other - 1) * y0 + s_rest,
                        "==",
                        y0 + s_global,
                    )
                )
            else:
                clauses.append(Comparison(s0 + s1 + s_rest, "==", s_global))
        elif strategy == "rank0_init":
            if has_untouched:
                clauses.append(Comparison(y0 + n_other * 0, "==", y0))
            written_lhs = ((y0 + s0) + s1 + s_rest) if acc_init else (s0 + s1 + s_rest)
            written_rhs = (y0 + s_global) if acc_init else s_global
            clauses.append(Comparison(written_lhs, "==", written_rhs))
        else:  # delta_reduce
            if has_untouched:
                clauses.append(Comparison(y0 + (0 + n_other * 0), "==", y0))
            written_lhs = (y0 + (s0 + s1 + s_rest)) if acc_init else (s0 + s1 + s_rest)
            written_rhs = (y0 + s_global) if acc_init else s_global
            clauses.append(Comparison(written_lhs, "==", written_rhs))
    else:
        is_acc = write_kind == "accumulate"
        if strategy == "none":
            if is_acc:
                clauses.append(Comparison(y0 + local_expr, "==", y0 + global_expr))
            if has_untouched:
                clauses.append(Comparison(y0, "==", y0))
        elif strategy == "full_allreduce":
            if has_untouched:
                clauses.append(Comparison(y0 + n_other * y0, "==", y0))
            written_lhs = (
                ((y0 + local_expr) + n_other * y0) if is_acc else (local_expr + n_other * y0)
            )
            written_rhs = (y0 + global_expr) if is_acc else global_expr
            clauses.append(Comparison(written_lhs, "==", written_rhs))
        elif strategy == "rank0_init":
            if has_untouched:
                clauses.append(Comparison(y0 + n_other * 0, "==", y0))
            written_lhs = (
                ((y0 + local_expr) + n_other * 0) if is_acc else (local_expr + n_other * 0)
            )
            written_rhs = (y0 + global_expr) if is_acc else global_expr
            clauses.append(Comparison(written_lhs, "==", written_rhs))
        else:  # delta_reduce
            if has_untouched:
                clauses.append(Comparison(y0 + (0 + n_other * 0), "==", y0))
            written_lhs = (
                (y0 + (local_expr + n_other * 0))
                if is_acc
                else (y0 + ((local_expr - y0) + n_other * 0))
            )
            written_rhs = (y0 + global_expr) if is_acc else global_expr
            clauses.append(Comparison(written_lhs, "==", written_rhs))

    goal = clauses[0] if len(clauses) == 1 else LogicalAnd(tuple(clauses))
    return tuple(extra_params), tuple(extra_hyps), goal
