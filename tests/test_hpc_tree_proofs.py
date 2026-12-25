"""Formal proof library tests for ``lanky.hpc``: indexing, Karras radix trees, octrees, and DFS."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import lanky
import lanky.hpc as hpc
from lanky import ConditionNotMet, claim
from lanky.audit import TRUSTED_AXIOMS, screen
from lanky.check import check_path
from lanky.lean import claim_statement, statement_of
from lanky.ledger import Status
from lanky.oracles import hpc as hpc_table
from lanky.oracles.lean import LeanOracle
from lanky.prelude import Fin, Fn, Nat
from lanky.theory import Claim

ROOT = Path(__file__).resolve().parent.parent
HPC_MODULE = ROOT / "src" / "lanky" / "hpc.py"
ENTRIES = [getattr(hpc, name) for name in hpc.__all__]


# {{{ structural & screening checks


def test_every_hpc_claim_is_exported_sorted_and_well_formed() -> None:
    assert list(hpc.__all__) == sorted(hpc.__all__)
    assert all(isinstance(entry, Claim) for entry in ENTRIES)
    defined = {name for name, value in vars(hpc).items() if isinstance(value, Claim)}
    assert defined == set(hpc.__all__)
    assert set(hpc_table.PROOFS) <= set(hpc.__all__)
    assert lanky.hpc is hpc


@pytest.mark.parametrize("entry", ENTRIES, ids=hpc.__all__)
def test_every_hpc_claim_prints_for_core_lean_with_no_side_conditions(entry: Claim) -> None:
    assert entry.__doc__ and entry.__doc__.strip()
    assert entry.fact_id.startswith(f"claim:lanky.hpc.{entry.__name__}@")
    statement = statement_of(entry.term, entry.__name__, mathlib=False)
    assert statement.declared_name == f"Lanky.{entry.__name__}"
    assert not statement.side_conditions
    # Also prints cleanly in citable form for downstream proofs.
    citable = claim_statement(entry.fact(), mathlib=False)
    assert citable.declared_name == f"Lanky.{entry.__name__}"


@pytest.mark.parametrize("name", sorted(hpc_table.PROOFS))
def test_every_hpc_library_proof_passes_audit_screen(name: str) -> None:
    assert screen(hpc_table.PROOFS[name], library=True) is None


@pytest.mark.parametrize("entry", ENTRIES, ids=hpc.__all__)
def test_no_property_test_draw_refutes_any_hpc_claim(entry: Claim) -> None:
    report = entry.report(n=60, seed=1)
    assert report.ok, report.counterexample
    assert report.valid > 0, f"{entry.__name__} had 0 valid draws"


def test_importing_hpc_is_lazy_and_starts_no_lean() -> None:
    program = (
        "import sys, lanky\n"
        "before = set(sys.modules)\n"
        "import lanky.hpc\n"
        "new = sorted(set(sys.modules) - before)\n"
        "assert 'lanky.hpc' in new, new\n"
        "forbidden = ('lanky.oracles', 'lean_interact', 'sympy')\n"
        "assert not [name for name in new if name.startswith(forbidden)], new\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_hpc_proof_table_does_not_import_hpc_claims() -> None:
    program = (
        "import sys, lanky.oracles.hpc\n"
        "assert 'lanky.hpc' not in sys.modules\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


# }}}


# {{{ 1. HPC indexing & scan concrete execution


def test_exclusive_scan_and_csr_partition_concrete() -> None:
    cnt = [2, 0, 3, 0, 1]
    starts = [0, 2, 2, 5, 5, 6]
    ends = [2, 2, 5, 5, 6]

    assert hpc.exclusive_scan_monotone(5, cnt, starts)
    assert hpc.exclusive_scan_matches_total(5, cnt, starts, starts)
    assert hpc.csr_range_in_bounds(5, cnt, starts, ends)
    assert hpc.csr_partition_bijection(5, cnt, starts, ends)

    # Empty CSR (0 buckets, 0 elements) and all-empty buckets
    assert hpc.csr_partition_bijection(0, [], [0], [])
    assert hpc.csr_partition_bijection(3, [0, 0, 0], [0, 0, 0, 0], [0, 0, 0])

    # Misaligned ends violate precondition
    with pytest.raises(ConditionNotMet):
        hpc.csr_partition_bijection(2, [1, 2], [0, 1, 3], [2, 3])


def test_triangular_pack_bijection_and_surjectivity_exhaustive() -> None:
    for p in range(6):
        size = (p + 1) * (p + 2) // 2
        pairs = [(m, n) for n in range(p + 1) for m in range(n + 1)]
        seen = set()
        for m1, n1 in pairs:
            slot = n1 * (n1 + 1) // 2 + m1
            assert 0 <= slot < size
            seen.add(slot)
            for m2, n2 in pairs:
                assert hpc.triangular_pack_bijection(p, m1, n1, m2, n2)
        assert seen == set(range(size))
        for k in range(size):
            assert hpc.triangular_pack_surjective(p, k)

    with pytest.raises(ConditionNotMet):
        hpc.triangular_pack_surjective(3, 10)


def test_tiled_remainder_and_linear_strides_concrete() -> None:
    for N in (0, 1, 7, 8, 9, 15, 16, 23):
        for tile_k in (1, 2, 4, 8, 16):
            assert hpc.tiled_remainder_coverage(N, tile_k)

    with pytest.raises(ConditionNotMet):
        hpc.tiled_remainder_coverage(8, 0)

    assert hpc.linear_stride_in_bounds(3, 5, 4, 6)
    assert hpc.linear_stride_3d_in_bounds(2, 3, 4, 3, 4, 5)
    assert hpc.i32_overflow_guard(1023, 2047, 1024, 2048)
    assert hpc.i32_overflow_guard_3d(127, 127, 127, 128, 128, 128)

    with pytest.raises(ConditionNotMet):
        hpc.i32_overflow_guard(0, 0, 65536, 65536)


# }}}


# {{{ 2. Stage 1 — Karras radix tree & radix sort


def test_radix_bucket_counts_sum_concrete() -> None:
    for b, digits in [
        (0, [0, 0, 0]),
        (1, [0, 1, 1, 0, 1]),
        (2, [3, 0, 2, 3, 1, 0, 2]),
        (3, [7, 2, 0, 5, 7, 1, 4, 3, 6]),
    ]:
        B = 2**b
        N = len(digits)
        H = [[0] * B]
        for d in digits:
            nxt = list(H[-1])
            nxt[d] += 1
            H.append(nxt)
        S = []
        for row in H:
            scan = [0]
            for val in row:
                scan.append(scan[-1] + val)
            S.append(scan)
        assert hpc.radix_bucket_counts_sum(N, b, B, digits, H, S)


def test_karras_internal_node_count_and_split_concrete() -> None:
    for N in range(1, 12):
        internal_nodes = N - 1
        edges = 2 * internal_nodes
        assert hpc.karras_internal_node_count(N, internal_nodes, edges)

    leaves = [1, 2, 3, 4, 5]
    internals = [0, 1, 2, 3, 4]
    assert hpc.karras_internal_node_count_by_splits(4, leaves, internals)

    # Simulate Karras binary-search split steps on range [i, j] = [2, 11]
    assert hpc.karras_split_in_range(2, 11, 4, [2, 6, 8, 8, 9])
    assert hpc.karras_split_in_range(5, 6, 1, [5, 5])

    with pytest.raises(ConditionNotMet):
        hpc.karras_split_in_range(5, 5, 0, [5])


# }}}


# {{{ 3. Stage 2 — 2:1 octree colleague[27] & List-1 / List-2


def test_colleague_symmetry_and_parent_coverage_concrete() -> None:
    for a in range(-2, 5):
        for b in range(a - 1, a + 2):
            assert hpc.colleague_symmetry_1d(a, b)
    for c1 in range(8):
        for c2 in range(max(0, c1 - 1), c1 + 2):
            assert hpc.parent_colleague_covers_child_colleagues(c1, c2)

    assert hpc.colleague_symmetry_3d(3, 4, 5, 4, 3, 5)
    assert hpc.parent_colleague_covers_child_colleagues_3d(3, 4, 5, 4, 3, 6)


def test_list1_list2_exact_27_and_189_partition_in_3d() -> None:
    # For an interior box c = (4, 5, 6), enumerate all 6^3 = 216 children of its
    # parent's 3^3 = 27 colleagues and verify exact List-1 (27) + List-2 (189) partition.
    cx, cy, cz = 4, 5, 6
    px, py, pz = cx // 2, cy // 2, cz // 2
    list1 = 0
    list2 = 0
    for qx in range(px - 1, px + 2):
        for qy in range(py - 1, py + 2):
            for qz in range(pz - 1, pz + 2):
                for ox in (0, 1):
                    for oy in (0, 1):
                        for oz in (0, 1):
                            sx, sy, sz = 2 * qx + ox, 2 * qy + oy, 2 * qz + oz
                            assert hpc.list1_list2_disjoint_and_bounded(cx, cy, cz, sx, sy, sz)
                            d_inf = max(abs(sx - cx), abs(sy - cy), abs(sz - cz))
                            if d_inf <= 1:
                                list1 += 1
                            else:
                                assert 2 <= d_inf <= 3
                                list2 += 1
    assert list1 == 27
    assert list2 == 189
    assert list1 + list2 == 216


# }}}


# {{{ 4. Stage 3 — Warp dual-tree DFS stack bounds & MAC


def test_octree_dfs_stack_and_mac_concrete() -> None:
    for d in (1, 2, 3, 4):
        branch = 2**d
        L = 5
        worst_sp = [1 + (branch - 1) * k for k in range(L + 1)]
        assert hpc.octree_dfs_stack_depth_bound(d, L, worst_sp)

    # 3D octree worst-case depth L = 20: 141 int32 entries = 564 bytes < 1 KiB
    worst_3d = [1 + 7 * k for k in range(21)]
    assert worst_3d[-1] == 141
    assert 4 * worst_3d[-1] == 564 < 1024
    assert hpc.octree_dfs_stack_depth_bound_3d(20, worst_3d)

    assert hpc.mac_separation_monotone(1, 2, 3, 4, 14, 20)
    assert hpc.mac_squared_separation_monotone(1, 2, 3, 4, 14, 20)


def test_broken_hpc_claims_are_refuted() -> None:
    @claim
    def bad_triangular_in_bounds(
        p: Nat, m: Nat, n: Nat, valid: (m <= n) & (n <= p)
    ) -> n * (n + 1) // 2 + m < p * (p + 1) // 2:
        """Off-by-one buffer size: drops the last row n == p."""

    @claim
    def bad_list2_bound(
        cx: Nat,
        sx: Nat,
        parent_colleague: max(sx // 2 - cx // 2, cx // 2 - sx // 2) <= 1,
    ) -> max(sx - cx, cx - sx) <= 2:
        """Too tight: a child of a parent's colleague can be at distance 3."""

    @claim
    def bad_stack_budget_3d(
        L: Nat,
        sp: Fn[Fin[L + 1], Nat],
        h_depth: L <= 20,
        h_root: sp(0) <= 1,
        h_step: all(sp(r + 1) <= sp(r) + 7 for r in Fin[L]),
    ) -> all(sp(k) <= L + 1 for k in Fin[L + 1]):
        """Too tight: 7 siblings per level exceed L + 1."""

    assert not bad_stack_budget_3d(1, [1, 8])
    for broken in (bad_triangular_in_bounds, bad_list2_bound, bad_stack_budget_3d):
        report = broken.report(n=200, seed=1)
        assert not report.ok, broken.__name__
        assert report.counterexample is not None


# }}}


# {{{ Core Lean 4 kernel verification


@pytest.fixture(scope="module")
def core_lean_oracle() -> Iterator[LeanOracle]:
    """Core Lean 4 session (no Mathlib required), or skip if Lean is unavailable."""

    def without(reason: str) -> None:
        if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
            pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
        pytest.skip(reason)

    pytest.importorskip("lean_interact", reason="the Lean oracle needs lean-interact")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        without("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "120")))
    available, reason = oracle.availability()
    if not available:
        without(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        without(f"the Lean REPL could not be built: {oracle.session.error}")
    yield oracle
    oracle.session.close()


@pytest.mark.parametrize("entry", ENTRIES, ids=hpc.__all__)
def test_core_lean_proves_every_hpc_claim(
    core_lean_oracle: LeanOracle, entry: Claim, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every claim in lanky.hpc is kernel-proved by core Lean 4 with only trusted axioms."""
    monkeypatch.setenv("LANKY_LEAN_PROOF_CACHE", "off")
    proved = core_lean_oracle.establish(entry.fact())
    assert proved.status is Status.PROVED, proved.provenance.get("lean_reason")
    assert proved.decided_by == "lean"
    axioms = set(proved.provenance.get("lean_axioms", ()))
    assert axioms <= TRUSTED_AXIOMS, f"unexpected axioms for {entry.__name__}: {axioms}"


def test_lanky_check_hpc_module_proves_all_claims(core_lean_oracle: LeanOracle) -> None:
    """End-to-end ``check_path(src/lanky/hpc.py)`` proves every claim with zero issues."""
    ledger = check_path(HPC_MODULE)
    claim_facts = [fact for fact in ledger if fact.kind == "claim"]
    reading_facts = [fact for fact in ledger if fact.kind == "faithful"]
    assert len(claim_facts) == len(hpc.__all__)
    assert len(reading_facts) == len(hpc.__all__)
    for fact in claim_facts:
        assert fact.status is Status.PROVED, (fact.owner, fact.status, fact.provenance)
        assert fact.decided_by == "lean", (fact.owner, fact.decided_by)
        assert "vacuous" not in fact.provenance, (fact.owner, fact.provenance)
        assert "unsatisfied" not in fact.provenance, (fact.owner, fact.provenance)
    for fact in reading_facts:
        assert fact.status is Status.TESTED, (fact.owner, fact.status, fact.provenance)


# }}}
