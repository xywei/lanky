"""Reusable formal proof library for HPC indexing, radix trees, octrees, and dual-tree traversal.

Every claim in this module is stated in core integer/quantifier logic (no Mathlib
required) so that core Lean 4 kernel-checks every theorem directly, while remaining
executable as a Python predicate and property test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lanky.prelude import Fin, Fn, Int, Nat
from lanky.theory import claim

if TYPE_CHECKING:
    from lanky.proof_ir.types import Certificate, Origin

__all__ = [
    "colleague_symmetry_1d",
    "colleague_symmetry_3d",
    "csr_monotone_disjoint_writes",
    "csr_partition_bijection",
    "csr_range_in_bounds",
    "exclusive_scan_matches_total",
    "exclusive_scan_monotone",
    "i32_overflow_guard",
    "i32_overflow_guard_3d",
    "karras_internal_node_count",
    "karras_internal_node_count_by_splits",
    "karras_split_in_range",
    "linear_stride_3d_in_bounds",
    "linear_stride_in_bounds",
    "list1_list2_disjoint_and_bounded",
    "mac_separation_monotone",
    "mac_squared_separation_monotone",
    "octree_dfs_stack_depth_bound",
    "octree_dfs_stack_depth_bound_3d",
    "parent_colleague_covers_child_colleagues",
    "parent_colleague_covers_child_colleagues_3d",
    "radix_bucket_counts_sum",
    "tiled_remainder_coverage",
    "triangular_pack_bijection",
    "triangular_pack_surjective",
]


# {{{ 1. HPC indexing & scan lemmas


@claim
def exclusive_scan_monotone(
    n: Nat,
    cnt: Fn[Fin[n], Nat],
    off: Fn[Fin[n + 1], Nat],
    h0: off(0) == 0,
    hs: all(off(r + 1) == off(r) + cnt(r) for r in Fin[n]),
) -> all(
    (off(a) <= off(b)) & (off(b) <= off(n))
    for a in Fin[n + 1]
    for b in Fin[n + 1]
    if a <= b
):
    """Exclusive scan offsets over non-negative counts are monotone and bounded by the total."""


@claim
def exclusive_scan_matches_total(
    n: Nat,
    cnt: Fn[Fin[n], Nat],
    off: Fn[Fin[n + 1], Nat],
    tot: Fn[Fin[n + 1], Nat],
    h0: (off(0) == 0) & (tot(0) == 0),
    h_off: all(off(r + 1) == off(r) + cnt(r) for r in Fin[n]),
    h_tot: all(tot(r + 1) == tot(r) + cnt(r) for r in Fin[n]),
) -> all(off(a) == tot(a) for a in Fin[n + 1]):
    """Any two exclusive-scan accumulations over the same counts agree everywhere,
    including the total."""


@claim
def csr_range_in_bounds(
    nb: Nat,
    cnt: Fn[Fin[nb], Nat],
    starts: Fn[Fin[nb + 1], Nat],
    ends: Fn[Fin[nb], Nat],
    h_zero: starts(0) == 0,
    h_scan: all(starts(b + 1) == starts(b) + cnt(b) for b in Fin[nb]),
    h_ends: all(ends(b) == starts(b + 1) for b in Fin[nb]),
) -> all((0 <= starts(b)) & (starts(b) <= ends(b)) & (ends(b) <= starts(nb)) for b in Fin[nb]):
    """Every CSR range [starts(b), ends(b)) is well-ordered and stays inside [0, starts(nb)]."""


@claim
def csr_monotone_disjoint_writes(
    nb: Nat,
    cnt: Fn[Fin[nb], Nat],
    rowptr: Fn[Fin[nb + 1], Nat],
    h_zero: rowptr(0) == 0,
    h_scan: all(rowptr(r + 1) == rowptr(r) + cnt(r) for r in Fin[nb]),
) -> all(
    (rowptr(i + 1) <= rowptr(j)) | (rowptr(j + 1) <= rowptr(i))
    for i in Fin[nb]
    for j in Fin[nb]
    if i != j
):
    """Monotonic CSR row pointers give strictly non-overlapping write ranges
    [rowptr(i), rowptr(i+1)) and [rowptr(j), rowptr(j+1)) for distinct rows i != j."""


def certify_csr_disjoint_writes(
    rowptr_var: Any,
    i_var: Any,
    j_var: Any,
    *,
    n_var: Any = "n",
    ki_var: Any = "ki",
    kj_var: Any = "kj",
    buffers: Sequence[str] = (),
    obligation_id: str | None = None,
    origin: Origin | None = None,
    lean_witness: Any = None,
) -> Certificate:
    """One-call helper certifying pairwise write disjointness for a monotonic CSR ``rowptr``.

    Combines monotonicity of ``rowptr`` (``rowptr[r] <= rowptr[r + 1]``) with the
    CSR segment bounds ``rowptr[i] <= ki < rowptr[i + 1]`` and
    ``rowptr[j] <= kj < rowptr[j + 1]`` for ``i != j`` to emit a backend-agnostic
    :class:`lanky.proof_ir.Certificate` citing the core-Lean-proved lemma
    :func:`csr_monotone_disjoint_writes`.

    Ready to be consumed directly as a ``DisjointWriteContract`` witness by
    downstream ragged-CSR parallelizers (e.g. ``LIRSchedule.parallelize_disjoint``).
    """
    from lanky.ir.nodes import Comparison, Forall, LogicalAnd, LogicalOr, Subscript, Var
    from lanky.proof_ir.types import (
        AlgebraicIdentity,
        AssertStep,
        CaseSplit,
        Certificate,
        Discharge,
        EvidenceTier,
        LemmaRef,
        Obligation,
    )

    def _as_var(v: Any, label: str) -> Var:
        if isinstance(v, Var):
            return v
        if isinstance(v, str) and v.strip():
            return Var(v.strip())
        raise ValueError(f"{label} must be a non-empty variable name or Var, got {v!r}")

    rp = _as_var(rowptr_var, "rowptr_var")
    iv = _as_var(i_var, "i_var")
    jv = _as_var(j_var, "j_var")
    nv = _as_var(n_var, "n_var")
    ki = _as_var(ki_var, "ki_var")
    kj = _as_var(kj_var, "kj_var")

    if iv.name == jv.name:
        raise ValueError(f"i_var and j_var must be distinct loop variables, both got {iv.name!r}")
    if ki.name == kj.name:
        raise ValueError(
            f"ki_var and kj_var must be distinct index variables, both got {ki.name!r}"
        )

    r_idx = Var("r")
    h_mono = Forall(
        ((r_idx, Fin[nv]),),
        Comparison(Subscript(rp, r_idx), "<=", Subscript(rp, r_idx + 1)),
    )
    h_distinct = Comparison(iv, "!=", jv)
    h_ki = LogicalAnd(
        (
            Comparison(Subscript(rp, iv), "<=", ki),
            Comparison(ki, "<", Subscript(rp, iv + 1)),
        )
    )
    h_kj = LogicalAnd(
        (
            Comparison(Subscript(rp, jv), "<=", kj),
            Comparison(kj, "<", Subscript(rp, jv + 1)),
        )
    )
    goal = Comparison(ki, "!=", kj)

    ob_id = obligation_id or f"hpc:csr_disjoint_writes:{rp.name}:{iv.name}:{jv.name}"
    ob = Obligation(
        id=ob_id,
        params=(
            (nv.name, Nat),
            (rp.name, Fn[Fin[nv + 1], Nat]),
            (iv.name, Fin[nv]),
            (jv.name, Fin[nv]),
            (ki.name, Nat),
            (kj.name, Nat),
        ),
        hypotheses=(h_mono, h_distinct, h_ki, h_kj),
        goal=goal,
        origin=origin,
        tags=("hpc", "csr", "disjoint_writes"),
    )

    sep_prop = LogicalOr(
        (
            Comparison(Subscript(rp, iv + 1), "<=", Subscript(rp, jv)),
            Comparison(Subscript(rp, jv + 1), "<=", Subscript(rp, iv)),
        )
    )
    lemma_just = LemmaRef(
        citation="csr_monotone_disjoint_writes",
        bindings={"nb": nv, "rowptr": rp, "i": iv, "j": jv},
        module="lanky.hpc",
        fact_id=csr_monotone_disjoint_writes.fact_id,
    )
    proof_tree = AssertStep(
        prop=sep_prop,
        justification=lemma_just,
        label="csr_range_separation",
        origin=origin,
        rest=CaseSplit(
            condition=Comparison(iv, "<", jv),
            then_branch=Discharge(
                justification=AlgebraicIdentity(
                    method="linear_arithmetic",
                    detail=(
                        f"{ki.name} < {rp.name}[{iv.name}+1] <= {rp.name}[{jv.name}] <= {kj.name}"
                    ),
                    witnesses=(lemma_just,),
                ),
                goal=goal,
                origin=origin,
            ),
            else_branch=Discharge(
                justification=AlgebraicIdentity(
                    method="linear_arithmetic",
                    detail=(
                        f"{kj.name} < {rp.name}[{jv.name}+1] <= {rp.name}[{iv.name}] <= {ki.name}"
                    ),
                    witnesses=(lemma_just,),
                ),
                goal=goal,
                origin=origin,
            ),
            origin=origin,
        ),
    )

    statement = (
        f"monotonic({rp.name}) & ({iv.name} != {jv.name}) & "
        f"({rp.name}[{iv.name}] <= {ki.name} < {rp.name}[{iv.name} + 1]) & "
        f"({rp.name}[{jv.name}] <= {kj.name} < {rp.name}[{jv.name} + 1]) => "
        f"{ki.name} != {kj.name}"
    )
    cert = Certificate(
        obligation_id=ob.id,
        status="proved",
        evidence_tier=EvidenceTier.ISL_DECIDED,
        proof=proof_tree,
        counterexample=None,
        backend="hpc",
        metadata={
            "obligation_digest": ob.digest(),
            "contract_kind": "disjoint_writes",
            "loop_var": iv.name,
            "other_loop_var": jv.name,
            "rowptr_var": rp.name,
            "index_vars": (ki.name, kj.name),
            "buffers": tuple(str(b) for b in buffers),
            "claim": "csr_monotone_disjoint_writes",
            "fact_id": csr_monotone_disjoint_writes.fact_id,
            "statement": statement,
        },
    )
    if lean_witness is not None:
        from lanky.proof_ir.lattice import upgrade_to_lean_proved

        return upgrade_to_lean_proved(cert, lean_witness, proof=proof_tree, backend="hpc")
    return cert


@claim
def csr_partition_bijection(
    nb: Nat,
    cnt: Fn[Fin[nb], Nat],
    starts: Fn[Fin[nb + 1], Nat],
    ends: Fn[Fin[nb], Nat],
    h_zero: starts(0) == 0,
    h_scan: all(starts(b + 1) == starts(b) + cnt(b) for b in Fin[nb]),
    h_ends: all(ends(b) == starts(b + 1) for b in Fin[nb]),
) -> all(
    any(
        (starts(b) <= p)
        & (p < ends(b))
        & all((b2 == b) | (p < starts(b2)) | (ends(b2) <= p) for b2 in Fin[nb])
        for b in Fin[nb]
    )
    for p in Fin[starts(nb)]
):
    """CSR ranges [starts(b), ends(b)) partition [0, starts(nb)) with zero gaps
    and zero overlaps."""


@claim
def triangular_pack_bijection(
    p: Nat,
    m1: Nat,
    n1: Nat,
    m2: Nat,
    n2: Nat,
    h1: (m1 <= n1) & (n1 <= p),
    h2: (m2 <= n2) & (n2 <= p),
) -> (
    (0 <= n1 * (n1 + 1) // 2 + m1)
    & (n1 * (n1 + 1) // 2 + m1 < (p + 1) * (p + 2) // 2)
    & ((n1 * (n1 + 1) // 2 + m1 != n2 * (n2 + 1) // 2 + m2) | ((m1 == m2) & (n1 == n2)))
):
    """Triangular (m, n) with 0 <= m <= n <= p maps strictly in-bounds and injectively
    into [0, (p + 1) * (p + 2) // 2)."""


@claim
def triangular_pack_surjective(
    p: Nat,
    k: Nat,
    in_range: k < (p + 1) * (p + 2) // 2,
) -> any(
    (m <= n) & (n <= p) & (n * (n + 1) // 2 + m == k)
    for n in Fin[p + 1]
    for m in Fin[n + 1]
):
    """Every packed slot k in [0, (p + 1) * (p + 2) // 2) is hit by a triangular pair
    (m, n) with 0 <= m <= n <= p."""


@claim
def tiled_remainder_coverage(
    N: Nat,
    tile_k: Nat,
    pos: tile_k > 0,
) -> (
    ((N // tile_k) * tile_k + (N % tile_k) == N)
    & (0 <= N % tile_k)
    & (N % tile_k < tile_k)
    & all(
        (
            (k < (N // tile_k) * tile_k)
            & (k // tile_k < N // tile_k)
            & (k % tile_k < tile_k)
            & ((k // tile_k) * tile_k + (k % tile_k) == k)
        )
        | (
            ((N // tile_k) * tile_k <= k)
            & (0 <= k - (N // tile_k) * tile_k)
            & (k - (N // tile_k) * tile_k < N % tile_k)
        )
        for k in Fin[N]
    )
):
    """Main tile_k chunks and the remainder tail partition [0, N) cleanly with zero
    gaps and zero overlaps."""


@claim
def linear_stride_in_bounds(
    i: Nat,
    j: Nat,
    M: Nat,
    N: Nat,
    hi: i < M,
    hj: j < N,
) -> (0 <= i * N + j) & (i * N + j < M * N):
    """A 2D row-major strided offset i * N + j stays strictly within [0, M * N)."""


@claim
def linear_stride_3d_in_bounds(
    i: Nat,
    j: Nat,
    k: Nat,
    M: Nat,
    N: Nat,
    K: Nat,
    hi: i < M,
    hj: j < N,
    hk: k < K,
) -> (0 <= (i * N + j) * K + k) & ((i * N + j) * K + k < M * N * K):
    """A 3D row-major strided offset (i * N + j) * K + k stays strictly within [0, M * N * K)."""


@claim
def i32_overflow_guard(
    i: Nat,
    j: Nat,
    M: Nat,
    N: Nat,
    hi: i < M,
    hj: j < N,
    fits: M * N <= 2**31,
) -> (0 <= i * N + j) & (i * N + j < 2**31):
    """A 2D row-major offset i * N + j stays strictly below 2^31 when M * N <= 2^31."""


@claim
def i32_overflow_guard_3d(
    i: Nat,
    j: Nat,
    k: Nat,
    M: Nat,
    N: Nat,
    K: Nat,
    hi: i < M,
    hj: j < N,
    hk: k < K,
    fits: M * N * K <= 2**31,
) -> (0 <= (i * N + j) * K + k) & ((i * N + j) * K + k < 2**31):
    """A 3D row-major offset (i * N + j) * K + k stays strictly below 2^31 when
    M * N * K <= 2^31."""


# }}}


# {{{ 2. Stage 1 — Karras (2012) parallel binary-radix-tree & radix-sort lemmas


@claim
def radix_bucket_counts_sum(
    N: Nat,
    b: Nat,
    B: Nat,
    h_radix: B == 2**b,
    digit: Fn[Fin[N], Fin[B]],
    H: Fn[Fin[N + 1], Fin[B], Nat],
    S: Fn[Fin[N + 1], Fin[B + 1], Nat],
    h_init: all(H[0, r] == 0 for r in Fin[B]),
    h_hit: all(H[k + 1, digit(k)] == H[k, digit(k)] + 1 for k in Fin[N]),
    h_miss: all(H[k + 1, r] == H[k, r] for k in Fin[N] for r in Fin[B] if r != digit(k)),
    h_scan_zero: all(S[k, 0] == 0 for k in Fin[N + 1]),
    h_scan_step: all(S[k, r + 1] == S[k, r] + H[k, r] for k in Fin[N + 1] for r in Fin[B]),
) -> S[N, B] == N:
    """Summing histogram counts across all B = 2^b radix buckets after inserting N keys equals N."""


@claim
def karras_internal_node_count(
    N: Nat,
    internal_nodes: Nat,
    edges: Nat,
    nonempty: N >= 1,
    out_degree: edges == 2 * internal_nodes,
    tree_edges: edges + 1 == N + internal_nodes,
) -> (internal_nodes == N - 1) & (N + internal_nodes == 2 * N - 1):
    """A full binary tree with N >= 1 leaves has exactly N - 1 internal nodes
    and 2 * N - 1 total nodes."""


@claim
def karras_internal_node_count_by_splits(
    steps: Nat,
    leaves: Fn[Fin[steps + 1], Nat],
    internals: Fn[Fin[steps + 1], Nat],
    h_init: (leaves(0) == 1) & (internals(0) == 0),
    h_split: all(
        (leaves(t + 1) == leaves(t) + 1) & (internals(t + 1) == internals(t) + 1)
        for t in Fin[steps]
    ),
) -> all((leaves(t) >= 1) & (internals(t) == leaves(t) - 1) for t in Fin[steps + 1]):
    """Inductive construction of a full binary tree by leaf splits preserves I == N - 1."""


@claim
def karras_split_in_range(
    i: Nat,
    j: Nat,
    steps: Nat,
    split: Fn[Fin[steps + 1], Nat],
    nonempty_range: i < j,
    h_start: split(0) == i,
    h_advance: all(
        (split(s + 1) == split(s)) | ((split(s) < split(s + 1)) & (split(s + 1) < j))
        for s in Fin[steps]
    ),
) -> (
    (i <= split(steps))
    & (split(steps) < j)
    & (split(steps) - i < j - i)
    & (j - (split(steps) + 1) < j - i)
    & ((split(steps) - i + 1) + (j - (split(steps) + 1) + 1) == j - i + 1)
):
    """Karras binary-search split gamma = split(steps) lies in [i, j) and partitions
    [i, j] into two strictly smaller non-empty subranges."""


# }}}


# {{{ 3. Stage 2 — 2:1 octree colleague[27] & List-1/List-2 completeness and disjointness


@claim
def colleague_symmetry_1d(
    a: Int,
    b: Int,
    adj: max(a - b, b - a) <= 1,
) -> (max(b - a, a - b) <= 1) & (max(a - a, a - a) <= 1):
    """1D colleague adjacency |a - b| <= 1 is symmetric and reflexive."""


@claim
def colleague_symmetry_3d(
    ax: Int,
    ay: Int,
    az: Int,
    bx: Int,
    by: Int,
    bz: Int,
    adj: max(max(ax - bx, bx - ax), max(ay - by, by - ay), max(az - bz, bz - az)) <= 1,
) -> (
    (max(max(bx - ax, ax - bx), max(by - ay, ay - by), max(bz - az, az - bz)) <= 1)
    & (max(max(ax - ax, ax - ax), max(ay - ay, ay - ay), max(az - az, az - az)) <= 1)
):
    """3D colleague adjacency (Chebyshev distance <= 1) is symmetric and reflexive."""


@claim
def parent_colleague_covers_child_colleagues(
    c1: Nat,
    c2: Nat,
    adj: max(c1 - c2, c2 - c1) <= 1,
) -> max(c1 // 2 - c2 // 2, c2 // 2 - c1 // 2) <= 1:
    """If children c1, c2 satisfy |c1 - c2| <= 1, their parents satisfy
    |c1 // 2 - c2 // 2| <= 1."""


@claim
def parent_colleague_covers_child_colleagues_3d(
    x1: Nat,
    y1: Nat,
    z1: Nat,
    x2: Nat,
    y2: Nat,
    z2: Nat,
    adj: max(max(x1 - x2, x2 - x1), max(y1 - y2, y2 - y1), max(z1 - z2, z2 - z1)) <= 1,
) -> (
    max(
        max(x1 // 2 - x2 // 2, x2 // 2 - x1 // 2),
        max(y1 // 2 - y2 // 2, y2 // 2 - y1 // 2),
        max(z1 // 2 - z2 // 2, z2 // 2 - z1 // 2),
    )
    <= 1
):
    """Top-down colleague[27] completeness in 3D: adjacent children always have adjacent parents."""


@claim
def list1_list2_disjoint_and_bounded(
    cx: Nat,
    cy: Nat,
    cz: Nat,
    sx: Nat,
    sy: Nat,
    sz: Nat,
    parent_colleague: max(
        max(sx // 2 - cx // 2, cx // 2 - sx // 2),
        max(sy // 2 - cy // 2, cy // 2 - sy // 2),
        max(sz // 2 - cz // 2, cz // 2 - sz // 2),
    )
    <= 1,
) -> (
    (max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)) <= 3)
    & (2 * (cx // 2) - 2 <= sx)
    & (sx < 2 * (cx // 2) + 4)
    & (2 * (cy // 2) - 2 <= sy)
    & (sy < 2 * (cy // 2) + 4)
    & (2 * (cz // 2) - 2 <= sz)
    & (sz < 2 * (cz // 2) + 4)
    & (
        (max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)) <= 1)
        | (
            (2 <= max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)))
            & (max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)) <= 3)
        )
    )
    & ~(
        (max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)) <= 1)
        & (2 <= max(max(sx - cx, cx - sx), max(sy - cy, cy - sy), max(sz - cz, cz - sz)))
    )
):
    """Children of a parent's colleagues satisfy |s - c|_inf <= 3, lie in a 6x6x6 box,
    and partition disjointly and exhaustively into List-1 (<= 1, <= 27) and
    List-2 (2..3, <= 189)."""


# }}}


# {{{ 4. Stage 3 — Warp-cooperative dual-tree walk stack-depth & MAC bounds


@claim
def octree_dfs_stack_depth_bound(
    d: Nat,
    L: Nat,
    sp: Fn[Fin[L + 1], Nat],
    h_root: sp(0) <= 1,
    h_step: all(sp(r + 1) <= sp(r) + (2**d - 1) for r in Fin[L]),
) -> all((sp(k) <= (2**d - 1) * k + 1) & (sp(k) <= (2**d - 1) * L + 1) for k in Fin[L + 1]):
    """DFS of a 2^d-ary tree of depth L pushing at most 2^d - 1 siblings per level
    never exceeds (2^d - 1) * L + 1 stack entries."""


@claim
def octree_dfs_stack_depth_bound_3d(
    L: Nat,
    sp: Fn[Fin[L + 1], Nat],
    h_depth: L <= 20,
    h_root: sp(0) <= 1,
    h_step: all(sp(r + 1) <= sp(r) + 7 for r in Fin[L]),
) -> all((sp(k) <= 7 * L + 1) & (sp(k) <= 141) & (4 * sp(k) < 1024) for k in Fin[L + 1]):
    """For a 3D octree of depth L <= 20, DFS stack depth never exceeds 141 int32
    entries (< 1 KiB/warp)."""


@claim
def mac_separation_monotone(
    theta_num: Nat,
    theta_den: Nat,
    r_src: Nat,
    r_tgt: Nat,
    dist1: Nat,
    dist2: Nat,
    widen: dist1 <= dist2,
    mac1: theta_den * (r_src + r_tgt) <= theta_num * dist1,
) -> theta_den * (r_src + r_tgt) <= theta_num * dist2:
    """Widening center distance preserves the multipole acceptance criterion
    (r_src + r_tgt) / dist <= theta."""


@claim
def mac_squared_separation_monotone(
    theta_num: Nat,
    theta_den: Nat,
    r_src: Nat,
    r_tgt: Nat,
    dist1: Nat,
    dist2: Nat,
    widen: dist1 <= dist2,
    mac1: theta_den * theta_den * (r_src + r_tgt) * (r_src + r_tgt)
    <= theta_num * theta_num * dist1 * dist1,
) -> (
    theta_den * theta_den * (r_src + r_tgt) * (r_src + r_tgt)
    <= theta_num * theta_num * dist2 * dist2
):
    """Widening center distance preserves the squared-distance multipole acceptance criterion."""


# }}}
