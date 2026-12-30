# HPC indexing, radix trees, and octree traversal (`lanky.hpc`)

`lanky.hpc` ships reusable, parameterized `@claim` lemmas for discrete index
safety, parallel radix-tree construction, 2:1 octree interaction lists, and
warp-cooperative dual-tree traversal.

Every claim in `lanky.hpc` is stated in core integer and quantifier logic
(no Mathlib required), so core Lean 4 kernel-checks every theorem directly
via `lanky check src/lanky/hpc.py` while every claim also runs natively as a
Python predicate and property test.

## Groups of lemmas

### 1. HPC indexing & prefix scans

| Claim | What it proves |
| --- | --- |
| `exclusive_scan_monotone` | Exclusive scan offsets over non-negative counts are monotone (`off(a) <= off(b)`) and bounded by `off(n)`. |
| `exclusive_scan_matches_total` | Any two exclusive-scan accumulations over the same counts agree everywhere, including the total `off(n) == tot(n)`. |
| `csr_range_in_bounds` | Every CSR range `[starts(b), ends(b))` is well-ordered and stays inside `[0, starts(nb)]`. |
| `csr_partition_bijection` | CSR ranges `[starts(b), ends(b))` partition `[0, starts(nb))` with zero gaps and zero overlaps. |
| `triangular_pack_bijection` | Triangular `(m, n)` with `0 <= m <= n <= p` maps strictly in-bounds and injectively into `[0, (p + 1) * (p + 2) // 2)`. |
| `triangular_pack_surjective` | Every packed slot `k < (p + 1) * (p + 2) // 2` is hit by a triangular pair `(m, n)` with `0 <= m <= n <= p`. |
| `tiled_remainder_coverage` | `tile_k` main chunks and the remainder tail partition `[0, N)` cleanly with zero gaps and zero overlaps. |
| `linear_stride_in_bounds` | 2D row-major offset `i * N + j` stays in `[0, M * N)`. |
| `linear_stride_3d_in_bounds` | 3D row-major offset `(i * N + j) * K + k` stays in `[0, M * N * K)`. |
| `i32_overflow_guard` | 2D row-major offset stays strictly `< 2^31` when `M * N <= 2^31`. |
| `i32_overflow_guard_3d` | 3D row-major offset stays strictly `< 2^31` when `M * N * K <= 2^31`. |

### 2. Karras (2012) parallel binary-radix-tree & radix sort

| Claim | What it proves |
| --- | --- |
| `radix_bucket_counts_sum` | Summing histogram counts across all `B = 2^b` radix buckets after inserting `N` keys equals `N`. |
| `karras_internal_node_count` | A full binary tree with `N >= 1` leaves has exactly `N - 1` internal nodes and `2 * N - 1` total nodes. |
| `karras_internal_node_count_by_splits` | Inductive leaf splitting preserves `I == N - 1` at every tree size `N >= 1`. |
| `karras_split_in_range` | Karras binary search produces `gamma` in `[i, j)`, partitioning `[i, j]` into two strictly smaller non-empty subranges `[i, gamma]` and `[gamma + 1, j]`. |

### 3. 2:1 octree `colleague[27]` & List-1/List-2 geometry

| Claim | What it proves |
| --- | --- |
| `colleague_symmetry_1d` | 1D colleague adjacency `|a - b| <= 1` is symmetric and reflexive. |
| `colleague_symmetry_3d` | 3D Chebyshev colleague adjacency `|a - b|_inf <= 1` is symmetric and reflexive. |
| `parent_colleague_covers_child_colleagues` | Adjacent children (`|c1 - c2| <= 1`) always have adjacent parents (`|c1 // 2 - c2 // 2| <= 1`). |
| `parent_colleague_covers_child_colleagues_3d` | Top-down `colleague[27]` construction from the parent's 27 colleagues is 100% complete in 3D. |
| `list1_list2_disjoint_and_bounded` | Every child `s` of a colleague of `parent(c)` satisfies `|s - c|_inf <= 3`, lies in the `6 x 6 x 6` candidate box around `parent(c)`, and partitions disjointly and exhaustively into List-1 (`<= 1`, at most `3^3 = 27`) and List-2 (`2..3`, at most `6^3 - 3^3 = 189`). |

### 4. Warp-cooperative dual-tree walk stack bounds & MAC

| Claim | What it proves |
| --- | --- |
| `octree_dfs_stack_depth_bound` | DFS of a `2^d`-ary tree of depth `L` pushing at most `2^d - 1` siblings per level never exceeds `(2^d - 1) * L + 1` entries. |
| `octree_dfs_stack_depth_bound_3d` | For a 3D octree of depth `L <= 20`, DFS stack depth never exceeds `141` `int32` entries (`564 bytes < 1 KiB/warp`). |
| `mac_separation_monotone` | Widening center distance preserves the multipole acceptance criterion `(r_src + r_tgt) / dist <= theta`. |
| `mac_squared_separation_monotone` | Widening center distance preserves the squared-distance MAC used in `sqrt`-free GPU traversal kernels. |

## Programmatic HPC & distributed ProofIR helpers

- **`certify_csr_disjoint_writes(offsets, ...)` (`lanky.hpc` / `lanky.libraries.hpc`)**:
  checks CSR segment disjointness and emits an honest `EvidenceTier.ISL_DECIDED`
  certificate by default, upgrading to `EvidenceTier.LEAN_PROVED` only when
  supplied a genuine live-minted `LeanProofWitness` via `lean_witness=...`.
- **Loop schedules & stateful MPI rank invariance (`lanky.proof_ir`)**:
  use `ScheduleOrderObligation` (`MemoryDependence` RAW/WAR/WAW) to refute
  illegal loop fission/fusion/tiling and replay legal transforms in core Lean 4
  (`omega`), and `RankInvarianceObligation` (including stateful `initial_output`,
  `write_kind`, `untouched_elements`, and `reduction_strategy`) to refute naive
  full-buffer MPI allreduces with non-zero sentinels and prove `rank0_init` /
  `delta_reduce` invariance in core Lean 4 (`grind`). See
  [API cheatsheet](cheatsheet.md) and [Trust boundary](trust-boundary.md).

## Checking the module

```sh
lanky check --table src/lanky/hpc.py
```

With core Lean 4 installed (no Mathlib needed), every claim reads `proved` by `lean`.
