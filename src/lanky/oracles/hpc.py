"""Pre-proved core Lean 4 tactic proofs for :mod:`lanky.hpc`.

Every proof in :data:`PROOFS` uses only core Lean 4 (no Mathlib imports) and is
screened by :func:`lanky.audit.screen` before execution, so :mod:`lanky.hpc`
verifies cleanly in both core Lean and Mathlib environments.
"""

from __future__ import annotations

from lanky.oracles.known import register_lemma_library

__all__ = ["MODULE", "PROOFS"]

#: The module whose claims this table proves.
MODULE = "lanky.hpc"

#: Core Lean 4 tactic proofs for :mod:`lanky.hpc`, keyed by claim name.
PROOFS: dict[str, str] = {
    # {{{ 1. HPC indexing & scan lemmas
    "exclusive_scan_monotone": """\
have mono : ∀ a : Int, 0 ≤ a → ∀ d : Nat, a + (d : Int) ≤ n →
    (off a : Int) ≤ (off (a + (d : Int)) : Int) := by
  intro a ha d
  induction d with
  | zero =>
    intro _
    simp
  | succ k ih =>
    intro hle
    have hstep := hs (a + (k : Int)) (by omega) (by omega)
    have hih := ih (by omega)
    have hassoc : a + ((k + 1 : Nat) : Int) = a + (k : Int) + 1 := by omega
    rw [hassoc]
    omega
intro a ha han b hb hbn hab
constructor
· have h1 := mono a ha (b - a).toNat (by omega)
  have heq : a + ((b - a).toNat : Int) = b := by omega
  rw [heq] at h1
  exact h1
· have h2 := mono b hb (n - b).toNat (by omega)
  have heq : b + ((n - b).toNat : Int) = n := by omega
  rw [heq] at h2
  exact h2""",
    "csr_range_in_bounds": """\
have mono : ∀ a : Int, 0 ≤ a → ∀ d : Nat, a + (d : Int) ≤ nb →
    (starts a : Int) ≤ (starts (a + (d : Int)) : Int) := by
  intro a ha d
  induction d with
  | zero =>
    intro _
    simp
  | succ k ih =>
    intro hle
    have hstep := h_scan (a + (k : Int)) (by omega) (by omega)
    have hih := ih (by omega)
    have hassoc : a + ((k + 1 : Nat) : Int) = a + (k : Int) + 1 := by omega
    rw [hassoc]
    omega
intro b hb hbn
have hend := h_ends b hb hbn
have hstep := h_scan b hb hbn
have htail := mono (b + 1) (by omega) (nb - (b + 1)).toNat (by omega)
have heq : b + 1 + ((nb - (b + 1)).toNat : Int) = nb := by omega
rw [heq] at htail
omega""",
    "csr_monotone_disjoint_writes": """\
have mono : ∀ a : Int, 0 ≤ a → ∀ d : Nat, a + (d : Int) ≤ nb →
    (rowptr a : Int) ≤ (rowptr (a + (d : Int)) : Int) := by
  intro a ha d
  induction d with
  | zero =>
    intro _
    simp
  | succ k ih =>
    intro hle
    have hstep := h_scan (a + (k : Int)) (by omega) (by omega)
    have hih := ih (by omega)
    have hassoc : a + ((k + 1 : Nat) : Int) = a + (k : Int) + 1 := by omega
    rw [hassoc]
    omega
have mono_le : ∀ a b : Int, 0 ≤ a → a ≤ b → b ≤ nb →
    (rowptr a : Int) ≤ (rowptr b : Int) := by
  intro a b ha hab hbn
  have h1 := mono a ha (b - a).toNat (by omega)
  have heq : a + ((b - a).toNat : Int) = b := by omega
  rw [heq] at h1
  exact h1
intro i hi hin j hj hjn hne
by_cases hlt : i < j
· left
  exact mono_le (i + 1) j (by omega) (by omega) (by omega)
· right
  exact mono_le (j + 1) i (by omega) (by omega) (by omega)""",
    "csr_partition_bijection": """\
have mono : ∀ a : Int, 0 ≤ a → ∀ d : Nat, a + (d : Int) ≤ nb →
    (starts a : Int) ≤ (starts (a + (d : Int)) : Int) := by
  intro a ha d
  induction d with
  | zero =>
    intro _
    simp
  | succ k ih =>
    intro hle
    have hstep := h_scan (a + (k : Int)) (by omega) (by omega)
    have hih := ih (by omega)
    have hassoc : a + ((k + 1 : Nat) : Int) = a + (k : Int) + 1 := by omega
    rw [hassoc]
    omega
have mono_le : ∀ a b : Int, 0 ≤ a → a ≤ b → b ≤ nb →
    (starts a : Int) ≤ (starts b : Int) := by
  intro a b ha hab hbn
  have h1 := mono a ha (b - a).toNat (by omega)
  have heq : a + ((b - a).toNat : Int) = b := by omega
  rw [heq] at h1
  exact h1
have exists_bucket : ∀ m : Nat, (m : Int) ≤ nb → ∀ p : Int, 0 ≤ p → p < (starts (m : Int) : Int) →
    ∃ b : Int, 0 ≤ b ∧ b < (m : Int) ∧ (starts b : Int) ≤ p ∧ p < (starts (b + 1) : Int) := by
  intro m
  induction m with
  | zero =>
    intro _ p hp hlt
    have hcast : ((0 : Nat) : Int) = 0 := rfl
    rw [hcast] at hlt
    omega
  | succ k ih =>
    intro hle p hp hlt
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast] at hlt
    by_cases hprev : p < (starts (k : Int) : Int)
    · obtain ⟨b, hb0, hbk, hlo, hhi⟩ := ih (by omega) p hp hprev
      exact ⟨b, hb0, by omega, hlo, hhi⟩
    · exact ⟨(k : Int), by omega, by omega, by omega, hlt⟩
intro p hp hplt
have hnb_eq : (nb.toNat : Int) = nb := by omega
obtain ⟨b, hb0, hbn, hlo, hhi⟩ :=
  exists_bucket nb.toNat (by omega) p hp (by rw [hnb_eq]; exact hplt)
rw [hnb_eq] at hbn
have hend := h_ends b hb0 hbn
refine ⟨b, hb0, hbn, ⟨hlo, by omega⟩, ?_⟩
intro b2 hb20 hb2n
have hend2 := h_ends b2 hb20 hb2n
by_cases heq : b2 = b
· left; left; exact heq
· by_cases hlt : b2 < b
  · have hsep := mono_le (b2 + 1) b (by omega) (by omega) (by omega)
    right
    omega
  · have hsep := mono_le (b + 1) b2 (by omega) (by omega) (by omega)
    left; right
    omega""",
    "triangular_pack_bijection": """\
have half : ∀ t : Int, 2 * (t * (t + 1) / 2) = t * (t + 1) := by
  intro t
  by_cases hev : t % 2 = 0
  · have ht : t = 2 * (t / 2) := by omega
    have hprod : t * (t + 1) = 2 * ((t / 2) * (t + 1)) := by
      have h1 : t * (t + 1) = (2 * (t / 2)) * (t + 1) := congrArg (· * (t + 1)) ht
      rw [h1, Int.mul_assoc]
    rw [hprod]
    omega
  · have ht1 : t + 1 = 2 * (t / 2 + 1) := by omega
    have hprod : t * (t + 1) = 2 * (t * (t / 2 + 1)) := by
      have h1 : t * (t + 1) = t * (2 * (t / 2 + 1)) := congrArg (t * ·) ht1
      rw [h1, Int.mul_left_comm]
    rw [hprod]
    omega
have tri_step : ∀ a b : Int, 0 ≤ a → a < b →
    a * (a + 1) / 2 + a < b * (b + 1) / 2 := by
  intro a b ha hab
  have ha2 := half a
  have hb2 := half b
  have hm1 : (a + 1) * (a + 2) ≤ b * (a + 2) :=
    Int.mul_le_mul_of_nonneg_right (by omega) (by omega)
  have hm2 : b * (a + 2) ≤ b * (b + 1) :=
    Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
  have hle : (a + 1) * (a + 2) ≤ b * (b + 1) := Int.le_trans hm1 hm2
  have hexp : (a + 1) * (a + 2) = a * (a + 1) + 2 * (a + 1) := by
    rw [Int.mul_add, Int.mul_comm (a + 1) a, Int.mul_comm (a + 1) 2]
  omega
constructor
· constructor
  · have hnn : 0 ≤ n1 * (n1 + 1) := Int.mul_nonneg (by omega) (by omega)
    omega
  · have hstep := tri_step n1 (p + 1) (by omega) (by omega)
    have hre : (p + 1) * (p + 1 + 1) = (p + 1) * (p + 2) :=
      congrArg ((p + 1) * ·) (by omega)
    rw [hre] at hstep
    omega
· by_cases heq : n1 * (n1 + 1) / 2 + m1 = n2 * (n2 + 1) / 2 + m2
  · right
    by_cases hn : n1 = n2
    · subst hn
      exact ⟨by omega, rfl⟩
    · exfalso
      by_cases hlt : n1 < n2
      · have hs := tri_step n1 n2 (by omega) hlt
        omega
      · have hs := tri_step n2 n1 (by omega) (by omega)
        omega
  · left
    exact heq""",
    "triangular_pack_surjective": """\
have half : ∀ t : Int, 2 * (t * (t + 1) / 2) = t * (t + 1) := by
  intro t
  by_cases hev : t % 2 = 0
  · have ht : t = 2 * (t / 2) := by omega
    have hprod : t * (t + 1) = 2 * ((t / 2) * (t + 1)) := by
      have h1 : t * (t + 1) = (2 * (t / 2)) * (t + 1) := congrArg (· * (t + 1)) ht
      rw [h1, Int.mul_assoc]
    rw [hprod]
    omega
  · have ht1 : t + 1 = 2 * (t / 2 + 1) := by omega
    have hprod : t * (t + 1) = 2 * (t * (t / 2 + 1)) := by
      have h1 : t * (t + 1) = t * (2 * (t / 2 + 1)) := congrArg (t * ·) ht1
      rw [h1, Int.mul_left_comm]
    rw [hprod]
    omega
have row_step : ∀ t : Int, (t + 1) * (t + 2) / 2 = t * (t + 1) / 2 + (t + 1) := by
  intro t
  have h1 := half t
  have h2 := half (t + 1)
  have hre : (t + 1) * (t + 1 + 1) = (t + 1) * (t + 2) :=
    congrArg ((t + 1) * ·) (by omega)
  rw [hre] at h2
  have hexp : (t + 1) * (t + 2) = t * (t + 1) + 2 * (t + 1) := by
    rw [Int.mul_add, Int.mul_comm (t + 1) t, Int.mul_comm (t + 1) 2]
  omega
have find_pair : ∀ r : Nat, ∀ k : Int, 0 ≤ k → k < (r : Int) * ((r : Int) + 1) / 2 →
    ∃ n : Int, 0 ≤ n ∧ n < (r : Int) ∧ ∃ m : Int, 0 ≤ m ∧ m < n + 1 ∧
      ((m ≤ n ∧ n ≤ (r : Int) - 1) ∧ n * (n + 1) / 2 + m = k) := by
  intro r
  induction r with
  | zero =>
    intro k hk hlt
    have h0 : ((0 : Nat) : Int) * (((0 : Nat) : Int) + 1) / 2 = 0 := by decide
    rw [h0] at hlt
    omega
  | succ r ih =>
    intro k hk hlt
    have hcast : ((r + 1 : Nat) : Int) = (r : Int) + 1 := by omega
    rw [hcast] at hlt
    have hre : ((r : Int) + 1) * ((r : Int) + 1 + 1) = ((r : Int) + 1) * ((r : Int) + 2) :=
      congrArg (((r : Int) + 1) * ·) (by omega)
    rw [hre, row_step (r : Int)] at hlt
    by_cases hprev : k < (r : Int) * ((r : Int) + 1) / 2
    · obtain ⟨n, hn0, hnr, m, hm0, hmn, ⟨hmn2, _⟩, heq⟩ := ih k hk hprev
      exact ⟨n, hn0, by omega, m, hm0, hmn, ⟨hmn2, by omega⟩, heq⟩
    · exact ⟨(r : Int), by omega, by omega,
        k - (r : Int) * ((r : Int) + 1) / 2, by omega, by omega,
        ⟨by omega, by omega⟩, by omega⟩
have hp_eq : ((p + 1).toNat : Int) = p + 1 := by omega
have hlt2 : k < ((p + 1).toNat : Int) * (((p + 1).toNat : Int) + 1) / 2 := by
  rw [hp_eq]
  have hre : (p + 1) * (p + 1 + 1) = (p + 1) * (p + 2) :=
    congrArg ((p + 1) * ·) (by omega)
  rw [hre]
  exact in_range
obtain ⟨n, hn0, hnp, m, hm0, hmn, ⟨hmn2, hnp2⟩, heq⟩ := find_pair (p + 1).toNat k h1 hlt2
rw [hp_eq] at hnp hnp2
exact ⟨n, hn0, hnp, m, hm0, hmn, ⟨hmn2, by omega⟩, heq⟩""",
    "tiled_remainder_coverage": """\
have hpos : 0 < tile_k := pos
have hfdN : Int.fdiv N tile_k = N / tile_k := Int.fdiv_eq_ediv_of_nonneg N (by omega)
have hfmN : Int.fmod N tile_k = N % tile_k := Int.fmod_eq_emod_of_nonneg N (by omega)
have hdivN : tile_k * (N / tile_k) + N % tile_k = N := Int.ediv_add_emod N tile_k
have hmulN : (N / tile_k) * tile_k = tile_k * (N / tile_k) := Int.mul_comm (N / tile_k) tile_k
have hmodN_nn : 0 ≤ N % tile_k := Int.emod_nonneg N (by omega)
have hmodN_lt : N % tile_k < tile_k := Int.emod_lt_of_pos N hpos
constructor
· rw [hfdN, hfmN]
  omega
· intro k hk hkn
  have hfdk : Int.fdiv k tile_k = k / tile_k := Int.fdiv_eq_ediv_of_nonneg k (by omega)
  have hfmk : Int.fmod k tile_k = k % tile_k := Int.fmod_eq_emod_of_nonneg k (by omega)
  have hdivk : tile_k * (k / tile_k) + k % tile_k = k := Int.ediv_add_emod k tile_k
  have hmulk : (k / tile_k) * tile_k = tile_k * (k / tile_k) := Int.mul_comm (k / tile_k) tile_k
  have hmodk_nn : 0 ≤ k % tile_k := Int.emod_nonneg k (by omega)
  have hmodk_lt : k % tile_k < tile_k := Int.emod_lt_of_pos k hpos
  rw [hfdN, hfmN, hfdk, hfmk]
  by_cases hmain : k < N / tile_k * tile_k
  · left
    have hq_lt : k / tile_k < N / tile_k := by
      by_cases hge : N / tile_k ≤ k / tile_k
      · exfalso
        have hmul_le : (N / tile_k) * tile_k ≤ (k / tile_k) * tile_k :=
          Int.mul_le_mul_of_nonneg_right hge (by omega)
        omega
      · omega
    omega
  · right
    omega""",
    "linear_stride_in_bounds": """\
have hnn : 0 ≤ i * N := Int.mul_nonneg h0 h3
have hle : (i + 1) * N ≤ M * N := Int.mul_le_mul_of_nonneg_right (by omega) h3
have hexp : (i + 1) * N = i * N + N := by
  rw [Int.add_mul, Int.one_mul]
omega""",
    "linear_stride_3d_in_bounds": """\
have hnn1 : 0 ≤ i * N := Int.mul_nonneg h0 h4
have hle1 : (i + 1) * N ≤ M * N := Int.mul_le_mul_of_nonneg_right (by omega) h4
have hexp1 : (i + 1) * N = i * N + N := by
  rw [Int.add_mul, Int.one_mul]
have h2d_nn : 0 ≤ i * N + j := by omega
have h2d_lt : i * N + j < M * N := by omega
have hnn2 : 0 ≤ (i * N + j) * K := Int.mul_nonneg h2d_nn h5
have hle2 : (i * N + j + 1) * K ≤ (M * N) * K := Int.mul_le_mul_of_nonneg_right (by omega) h5
have hexp2 : (i * N + j + 1) * K = (i * N + j) * K + K := by
  rw [Int.add_mul, Int.one_mul]
omega""",
    "i32_overflow_guard": """\
have hnn : 0 ≤ i * N := Int.mul_nonneg h0 h3
have hle : (i + 1) * N ≤ M * N := Int.mul_le_mul_of_nonneg_right (by omega) h3
have hexp : (i + 1) * N = i * N + N := by
  rw [Int.add_mul, Int.one_mul]
omega""",
    "i32_overflow_guard_3d": """\
have hnn1 : 0 ≤ i * N := Int.mul_nonneg h0 h4
have hle1 : (i + 1) * N ≤ M * N := Int.mul_le_mul_of_nonneg_right (by omega) h4
have hexp1 : (i + 1) * N = i * N + N := by
  rw [Int.add_mul, Int.one_mul]
have h2d_nn : 0 ≤ i * N + j := by omega
have h2d_lt : i * N + j < M * N := by omega
have hnn2 : 0 ≤ (i * N + j) * K := Int.mul_nonneg h2d_nn h5
have hle2 : (i * N + j + 1) * K ≤ (M * N) * K := Int.mul_le_mul_of_nonneg_right (by omega) h5
have hexp2 : (i * N + j + 1) * K = (i * N + j) * K + K := by
  rw [Int.add_mul, Int.one_mul]
omega""",
    # }}}
    # {{{ 2. Stage 1 — Karras (2012) radix tree & radix sort
    "radix_bucket_counts_sum": """\
have hzero_scan : ∀ r : Nat, (r : Int) ≤ B → (S 0 (r : Int) : Int) = 0 := by
  intro r
  induction r with
  | zero =>
    intro _
    exact h_scan_zero 0 (by omega) (by omega)
  | succ r ih =>
    intro hle
    have hcast : ((r + 1 : Nat) : Int) = (r : Int) + 1 := by omega
    rw [hcast]
    have hstep := h_scan_step 0 (by omega) (by omega) (r : Int) (by omega) (by omega)
    have hinit := h_init (r : Int) (by omega) (by omega)
    have hih := ih (by omega)
    omega
have hstep_scan : ∀ k : Int, 0 ≤ k → k < N → ∀ r : Nat, (r : Int) ≤ B →
    (S (k + 1) (r : Int) : Int) =
      if (digit k : Int) < (r : Int) then (S k (r : Int) : Int) + 1 else (S k (r : Int) : Int) := by
  intro k hk hkn r
  induction r with
  | zero =>
    intro _
    have h0a := h_scan_zero (k + 1) (by omega) (by omega)
    have h0b := h_scan_zero k (by omega) (by omega)
    have hd_nn : (0 : Int) ≤ (digit k : Int) := by omega
    have hnot : ¬((digit k : Int) < ((0 : Nat) : Int)) := by omega
    rw [if_neg hnot]
    have hcast : ((0 : Nat) : Int) = 0 := rfl
    rw [hcast]
    omega
  | succ r ih =>
    intro hle
    have hcast : ((r + 1 : Nat) : Int) = (r : Int) + 1 := by omega
    have hih := ih (by omega)
    have hs1 := h_scan_step (k + 1) (by omega) (by omega) (r : Int) (by omega) (by omega)
    have hs0 := h_scan_step k (by omega) (by omega) (r : Int) (by omega) (by omega)
    rw [hcast]
    by_cases heq : (r : Int) = (digit k : Int)
    · have hhit := h_hit k hk hkn
      rw [← heq] at hhit
      have hlt1 : (digit k : Int) < (r : Int) + 1 := by omega
      have hnot0 : ¬((digit k : Int) < (r : Int)) := by omega
      rw [if_neg hnot0] at hih
      rw [if_pos hlt1]
      omega
    · have hmiss := h_miss k hk hkn (r : Int) (by omega) (by omega) heq
      by_cases hlt0 : (digit k : Int) < (r : Int)
      · have hlt1 : (digit k : Int) < (r : Int) + 1 := by omega
        rw [if_pos hlt0] at hih
        rw [if_pos hlt1]
        omega
      · have hnot1 : ¬((digit k : Int) < (r : Int) + 1) := by omega
        rw [if_neg hlt0] at hih
        rw [if_neg hnot1]
        omega
have htotal : ∀ k : Nat, (k : Int) ≤ N → (S (k : Int) B : Int) = (k : Int) := by
  intro k
  induction k with
  | zero =>
    intro _
    have hB : (B.toNat : Int) = B := by omega
    have hz := hzero_scan B.toNat (by omega)
    rw [hB] at hz
    exact hz
  | succ k ih =>
    intro hle
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast]
    have hB : (B.toNat : Int) = B := by omega
    have hst := hstep_scan (k : Int) (by omega) (by omega) B.toNat (by omega)
    rw [hB] at hst
    have hdig := h3 (k : Int) (by omega) (by omega)
    rw [if_pos hdig] at hst
    have hih := ih (by omega)
    omega
have hN : (N.toNat : Int) = N := by omega
have hres := htotal N.toNat (by omega)
rw [hN] at hres
exact hres""",
    "karras_split_in_range": """\
have hinv : ∀ s : Nat, (s : Int) ≤ steps →
    i ≤ (split (s : Int) : Int) ∧ (split (s : Int) : Int) < j := by
  intro s
  induction s with
  | zero =>
    intro _
    have hcast : ((0 : Nat) : Int) = 0 := rfl
    rw [hcast]
    omega
  | succ k ih =>
    intro hle
    have hih := ih (by omega)
    have hstep := h_advance (k : Int) (by omega) (by omega)
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast]
    rcases hstep with heq | ⟨hgt, hlt⟩
    · omega
    · omega
have hN : (steps.toNat : Int) = steps := by omega
have hfin := hinv steps.toNat (by omega)
rw [hN] at hfin
omega""",
    # }}}
    # {{{ 3. Stage 2 — 2:1 octree colleague[27] & List-1/List-2
    "colleague_symmetry_3d": """\
rw [Int.max_le, Int.max_le, Int.max_le, Int.max_le, Int.max_le] at adj
obtain ⟨⟨⟨hx1, hx2⟩, ⟨hy1, hy2⟩⟩, ⟨hz1, hz2⟩⟩ := adj
constructor <;> (rw [Int.max_le, Int.max_le, Int.max_le, Int.max_le, Int.max_le]; omega)""",
    "parent_colleague_covers_child_colleagues_3d": """\
rw [Int.max_le, Int.max_le, Int.max_le, Int.max_le, Int.max_le] at adj ⊢
obtain ⟨⟨⟨hx1, hx2⟩, ⟨hy1, hy2⟩⟩, ⟨hz1, hz2⟩⟩ := adj
refine ⟨⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩, ⟨by omega, by omega⟩⟩""",
    "list1_list2_disjoint_and_bounded": """\
rw [Int.max_le, Int.max_le, Int.max_le, Int.max_le, Int.max_le] at parent_colleague
obtain ⟨⟨⟨hx1, hx2⟩, ⟨hy1, hy2⟩⟩, ⟨hz1, hz2⟩⟩ := parent_colleague
let d := max (max (max (sx - cx) (cx - sx)) (max (sy - cy) (cy - sy))) (max (sz - cz) (cz - sz))
have hd3 : d ≤ 3 := by
  dsimp only [d]
  rw [Int.max_le, Int.max_le, Int.max_le, Int.max_le, Int.max_le]
  omega
change (((((((d ≤ 3 ∧ 2 * (cx / 2) - 2 ≤ sx) ∧ sx < 2 * (cx / 2) + 4) ∧
  2 * (cy / 2) - 2 ≤ sy) ∧ sy < 2 * (cy / 2) + 4) ∧ 2 * (cz / 2) - 2 ≤ sz) ∧
  sz < 2 * (cz / 2) + 4) ∧ (d ≤ 1 ∨ d ≥ 2 ∧ d ≤ 3)) ∧ ¬(d ≤ 1 ∧ d ≥ 2)
refine ⟨⟨⟨⟨⟨⟨⟨⟨hd3, by omega⟩, by omega⟩, by omega⟩, by omega⟩,
  by omega⟩, by omega⟩, by omega⟩, by omega⟩""",
    # }}}
    # {{{ 4. Stage 3 — Warp-cooperative dual-tree walk stack-depth & MAC bounds
    "octree_dfs_stack_depth_bound": """\
have hpow : (1 : Int) ≤ (2 : Int) ^ d.toNat := by
  have hn : 1 ≤ 2 ^ d.toNat := Nat.one_le_two_pow
  have hcast : ((2 ^ d.toNat : Nat) : Int) = (2 : Int) ^ d.toNat := by
    induction d.toNat with
    | zero => rfl
    | succ m ih =>
      rw [Nat.pow_succ, Int.pow_succ]
      push_cast
      rfl
  omega
have hbound : ∀ k : Nat, (k : Int) ≤ L →
    (sp (k : Int) : Int) ≤ ((2 : Int) ^ d.toNat - 1) * (k : Int) + 1 := by
  intro k
  induction k with
  | zero =>
    intro _
    have h0 : ((0 : Nat) : Int) = 0 := rfl
    rw [h0, Int.mul_zero]
    omega
  | succ k ih =>
    intro hle
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast]
    have hih := ih (by omega)
    have hst := h_step (k : Int) (by omega) (by omega)
    have hexp : ((2 : Int) ^ d.toNat - 1) * ((k : Int) + 1) =
        ((2 : Int) ^ d.toNat - 1) * (k : Int) + ((2 : Int) ^ d.toNat - 1) := by
      rw [Int.mul_add, Int.mul_one]
    omega
intro k hk hkl
have hk_eq : (k.toNat : Int) = k := by omega
have h1 := hbound k.toNat (by omega)
rw [hk_eq] at h1
have h2 : ((2 : Int) ^ d.toNat - 1) * k ≤ ((2 : Int) ^ d.toNat - 1) * L :=
  Int.mul_le_mul_of_nonneg_left (by omega) (by omega)
omega""",
    "octree_dfs_stack_depth_bound_3d": """\
have hbound : ∀ k : Nat, (k : Int) ≤ L → (sp (k : Int) : Int) ≤ 7 * (k : Int) + 1 := by
  intro k
  induction k with
  | zero =>
    intro _
    have h0 : ((0 : Nat) : Int) = 0 := rfl
    rw [h0]
    omega
  | succ k ih =>
    intro hle
    have hcast : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hcast]
    have hih := ih (by omega)
    have hst := h_step (k : Int) (by omega) (by omega)
    omega
intro k hk hkl
have hk_eq : (k.toNat : Int) = k := by omega
have h1 := hbound k.toNat (by omega)
rw [hk_eq] at h1
omega""",
    "mac_separation_monotone": """\
have hmul : theta_num * dist1 ≤ theta_num * dist2 :=
  Int.mul_le_mul_of_nonneg_left widen h0
exact Int.le_trans mac1 hmul""",
    "mac_squared_separation_monotone": """\
have hsq_num : 0 ≤ theta_num * theta_num := Int.mul_nonneg h0 h0
have hd1 : dist1 * dist1 ≤ dist2 * dist1 :=
  Int.mul_le_mul_of_nonneg_right widen h4
have hd2 : dist2 * dist1 ≤ dist2 * dist2 :=
  Int.mul_le_mul_of_nonneg_left widen h5
have hdsq : dist1 * dist1 ≤ dist2 * dist2 := Int.le_trans hd1 hd2
have hmul : (theta_num * theta_num) * (dist1 * dist1) ≤
    (theta_num * theta_num) * (dist2 * dist2) :=
  Int.mul_le_mul_of_nonneg_left hdsq hsq_num
rw [Int.mul_assoc (theta_num * theta_num) dist1 dist1] at mac1
rw [Int.mul_assoc (theta_num * theta_num) dist2 dist2]
exact Int.le_trans mac1 hmul""",
    # }}}
}

_HPC_LIBRARY = register_lemma_library(MODULE, PROOFS, name=MODULE)
