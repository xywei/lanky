"""Extended Lean tactic proofs for :mod:`lanky.known` (Horner/Estrin, scaling, buffers)."""

from __future__ import annotations

EXTRA_PROOFS: dict[str, str] = {
    # {{{ rounding of Horner and Estrin polynomial evaluation
    "horner_rounding_bound": """have so_far : ∀ m : ℕ, (m : ℤ) ≤ n →
    |h 0 - p 0 - x ^ m * (h m - p m)|
      ≤ eps * ∑ k ∈ Finset.Ico (0 : ℤ) m, |x| ^ k.toNat * size k := by
  intro m
  induction m with
  | zero =>
    intro _
    simp
  | succ m earlier =>
    intro within
    push_cast at within ⊢
    have last : Finset.Ico (0 : ℤ) (m + 1) = insert (m : ℤ) (Finset.Ico (0 : ℤ) m) := by
      ext k
      simp only [Finset.mem_Ico, Finset.mem_insert]
      omega
    rw [last, Finset.sum_insert (by simp), Int.toNat_natCast]
    have step_e := exact_step m (by omega) (by omega)
    have step_r := rounded m (by omega) (by omega)
    have made : |x ^ m * (h m - (a m + x * h (m + 1)))| ≤ |x| ^ m * (eps * size m) := by
      rw [abs_mul, abs_pow]
      exact mul_le_mul_of_nonneg_left step_r (pow_nonneg (abs_nonneg x) m)
    have both := (abs_add_le _ _).trans (add_le_add (earlier (by omega)) made)
    rw [step_e] at both
    calc _ = _ := by congr 1; ring
      _ ≤ _ := both
      _ = _ := by ring
have whole := so_far n.toNat (by omega)
rw [Int.toNat_of_nonneg h0, starts, exact_start] at whole
simpa using whole""",
    "estrin_rounding_bound": """have inv : ∀ lvl : ℕ, (lvl : ℤ) ≤ L →
    ∀ j : ℤ, 0 ≤ j → j < (2 : Int) ^ L.toNat →
    j * (2 : Int) ^ lvl < (2 : Int) ^ L.toNat → |Q lvl j - P lvl j| ≤ E lvl j := by
  intro lvl
  induction lvl with
  | zero =>
    intro _ j hj0 hjL _
    exact leaves j hj0 hjL
  | succ lvl earlier =>
    intro within j hj0 hjL hbound
    push_cast at within ⊢
    have hpow_eq : ((lvl : ℤ) + 1).toNat = lvl + 1 := by omega
    have hbound' : j * (2 : Int) ^ ((lvl : ℤ) + 1).toNat < (2 : Int) ^ L.toNat := by
      rw [hpow_eq]; exact hbound
    have h2j_bound : (2 * j) * (2 : Int) ^ lvl < (2 : Int) ^ L.toNat := by
      have : (2 * j) * (2 : Int) ^ lvl = j * (2 : Int) ^ (lvl + 1) := by ring
      linarith
    have h2j1_bound : (2 * j + 1) * (2 : Int) ^ lvl < (2 : Int) ^ L.toNat := by
      have hdiv : (2 : Int) ^ (lvl + 1) = 2 * (2 : Int) ^ lvl := by ring
      have hpos : (0 : Int) < (2 : Int) ^ lvl := by positivity
      have hdvd : (2 : Int) ^ (lvl + 1) ∣ (2 : Int) ^ L.toNat :=
        pow_dvd_pow (2 : Int) (by omega : lvl + 1 ≤ L.toNat)
      obtain ⟨q, hq⟩ := hdvd
      have hq_gt : j < q := by nlinarith [show (0 : Int) < (2 : Int) ^ (lvl + 1) by positivity]
      nlinarith
    have h2j_lt : 2 * j < (2 : Int) ^ L.toNat := by
      have h1 : (1 : Int) ≤ (2 : Int) ^ lvl := one_le_pow₀ (by omega)
      nlinarith
    have h2j1_lt : 2 * j + 1 < (2 : Int) ^ L.toNat := by
      have h1 : (1 : Int) ≤ (2 : Int) ^ lvl := one_le_pow₀ (by omega)
      nlinarith
    have ih0 := earlier (by omega) (2 * j) (by omega) h2j_lt h2j_bound
    have ih1 := earlier (by omega) (2 * j + 1) (by omega) h2j1_lt h2j1_bound
    have hp := exact_tree lvl (by omega) (by omega) j hj0 hjL hbound'
    have hq := rounded_tree lvl (by omega) (by omega) j hj0 hjL hbound'
    have hpe := pow_err lvl (by omega) (by omega)
    have hb := bounds lvl (by omega) (by omega) j hj0 hjL hbound'
    have split : Q (lvl + 1) j - P (lvl + 1) j =
        (Q (lvl + 1) j - (Q lvl (2 * j) + Xhat lvl * Q lvl (2 * j + 1)))
        + (Q lvl (2 * j) - P lvl (2 * j))
        + X lvl * (Q lvl (2 * j + 1) - P lvl (2 * j + 1))
        + (Xhat lvl - X lvl) * Q lvl (2 * j + 1) := by
      rw [hp]; ring
    rw [split]
    have t1 := abs_add_le
      ((Q (lvl + 1) j - (Q lvl (2 * j) + Xhat lvl * Q lvl (2 * j + 1)))
        + (Q lvl (2 * j) - P lvl (2 * j))
        + X lvl * (Q lvl (2 * j + 1) - P lvl (2 * j + 1)))
      ((Xhat lvl - X lvl) * Q lvl (2 * j + 1))
    have t2 := abs_add_le
      ((Q (lvl + 1) j - (Q lvl (2 * j) + Xhat lvl * Q lvl (2 * j + 1)))
        + (Q lvl (2 * j) - P lvl (2 * j)))
      (X lvl * (Q lvl (2 * j + 1) - P lvl (2 * j + 1)))
    have t3 := abs_add_le
      (Q (lvl + 1) j - (Q lvl (2 * j) + Xhat lvl * Q lvl (2 * j + 1)))
      (Q lvl (2 * j) - P lvl (2 * j))
    have m1 : |X lvl * (Q lvl (2 * j + 1) - P lvl (2 * j + 1))|
        ≤ |X lvl| * E lvl (2 * j + 1) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left ih1 (abs_nonneg _)
    have m2 : |(Xhat lvl - X lvl) * Q lvl (2 * j + 1)|
        ≤ eta lvl * |Q lvl (2 * j + 1)| := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right hpe (abs_nonneg _)
    linarith
have hfin := inv L.toNat (by omega) 0 (by omega) (by positivity) (by simp)
rwa [Int.toNat_of_nonneg h0] at hfin""",
    # }}}
    # {{{ scaling by powers of two and orthogonal changes of basis
    "power_of_two_keeps_digits": """rw [Int.toNat_add ‹0 ≤ e› ‹0 ≤ k›]
push_cast
rw [pow_add]
field_simp""",
    "power_of_two_moves_range": """have low_bound := ‹(2 : Int) ^ (low + k).toNat ≤ |x|›
have high_bound := ‹|x| < (2 : Int) ^ (high + k).toNat›
rw [Int.toNat_add ‹0 ≤ low› ‹0 ≤ k›] at low_bound
rw [Int.toNat_add ‹0 ≤ high› ‹0 ≤ k›] at high_bound
push_cast at low_bound high_bound ⊢
have size : (0 : ℝ) < 2 ^ k.toNat := by positivity
rw [abs_div, abs_of_pos size, le_div_iff₀ size, div_lt_iff₀ size, ← pow_add, ← pow_add]
exact ⟨low_bound, high_bound⟩""",
    "orthogonal_preserves_norm": """congr 1
have expand : ∀ k : ℤ, (∑ i ∈ Finset.Ico (0 : ℤ) n, Q k i * x i) ^ 2 =
    ∑ i ∈ Finset.Ico (0 : ℤ) n, ∑ j ∈ Finset.Ico (0 : ℤ) n, (Q k i * Q k j) * (x i * x j) := by
  intro k
  rw [sq, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring
simp_rw [expand]
rw [Finset.sum_comm]
refine Finset.sum_congr rfl fun i hi => ?_
rw [Finset.sum_comm]
simp_rw [← Finset.sum_mul]
rw [Finset.sum_eq_single i]
· rw [Finset.mem_Ico] at hi
  rw [unit_columns i hi.1 hi.2, one_mul, sq]
· intro j hj hne
  rw [Finset.mem_Ico] at hi hj
  rw [orthogonal_columns i hi.1 hi.2 j hj.1 hj.2 hne.symm, zero_mul]
· intro hni
  exact absurd hi hni""",
    "orthogonal_preserves_condition": """have assoc : ∀ k : ℤ,
    (∑ j ∈ Finset.Ico (0 : ℤ) n, (∑ i ∈ Finset.Ico (0 : ℤ) m, Q k i * A i j) * x j) =
    ∑ i ∈ Finset.Ico (0 : ℤ) m, Q k i * (∑ j ∈ Finset.Ico (0 : ℤ) n, A i j * x j) := by
  intro k
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring
have norm_eq : Real.sqrt (∑ k ∈ Finset.Ico (0 : ℤ) m,
      (∑ j ∈ Finset.Ico (0 : ℤ) n, (∑ i ∈ Finset.Ico (0 : ℤ) m, Q k i * A i j) * x j) ^ 2) =
    Real.sqrt (∑ i ∈ Finset.Ico (0 : ℤ) m,
      (∑ j ∈ Finset.Ico (0 : ℤ) n, A i j * x j) ^ 2) := by
  congr 1
  simp_rw [assoc]
  let y : ℤ → ℝ := fun i => ∑ j ∈ Finset.Ico (0 : ℤ) n, A i j * x j
  change (∑ k ∈ Finset.Ico (0 : ℤ) m, (∑ i ∈ Finset.Ico (0 : ℤ) m, Q k i * y i) ^ 2) =
    ∑ i ∈ Finset.Ico (0 : ℤ) m, y i ^ 2
  have expand : ∀ k : ℤ, (∑ i ∈ Finset.Ico (0 : ℤ) m, Q k i * y i) ^ 2 =
      ∑ i ∈ Finset.Ico (0 : ℤ) m, ∑ j ∈ Finset.Ico (0 : ℤ) m, (Q k i * Q k j) * (y i * y j) := by
    intro k
    rw [sq, Finset.sum_mul_sum]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  simp_rw [expand]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul]
  rw [Finset.sum_eq_single i]
  · rw [Finset.mem_Ico] at hi
    rw [unit_columns i hi.1 hi.2, one_mul, sq]
  · intro j hj hne
    rw [Finset.mem_Ico] at hi hj
    rw [orthogonal_columns i hi.1 hi.2 j hj.1 hj.2 hne.symm, zero_mul]
  · intro hni
    exact absurd hi hni
rw [norm_eq]
exact ⟨lower, upper⟩""",
    "radix2_diagonal_norm_bound": """have h2min : (0 : ℝ) ≤ (2 : ℝ) ^ e_min.toNat := by positivity
have h2max : (0 : ℝ) ≤ (2 : ℝ) ^ e_max.toNat := by positivity
push_cast
constructor
· rw [← Real.sqrt_sq h2min, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  have he : e_min.toNat ≤ e i := by have := (exponents i hi.1 hi.2).1; omega
  have hpow : (2 : ℝ) ^ e_min.toNat ≤ (2 : ℝ) ^ e i :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  have hsq : ((2 : ℝ) ^ e_min.toNat) ^ 2 ≤ ((2 : ℝ) ^ e i) ^ 2 :=
    pow_le_pow_left₀ h2min hpow 2
  have hmul := mul_le_mul_of_nonneg_right hsq (sq_nonneg (x i))
  rw [mul_pow]
  exact hmul
· rw [← Real.sqrt_sq h2max, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  have he : e i ≤ e_max.toNat := by have := (exponents i hi.1 hi.2).2; omega
  have hpow : (2 : ℝ) ^ e i ≤ (2 : ℝ) ^ e_max.toNat :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  have hsq : ((2 : ℝ) ^ e i) ^ 2 ≤ ((2 : ℝ) ^ e_max.toNat) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hpow 2
  have hmul := mul_le_mul_of_nonneg_right hsq (sq_nonneg (x i))
  rw [mul_pow]
  exact hmul""",
    "radix2_similarity_condition_bound": """push_cast at lower upper ⊢
have h2min_pos : (0 : ℝ) < (2 : ℝ) ^ e_min.toNat := by positivity
have h2span_pos : (0 : ℝ) < (2 : ℝ) ^ span.toNat := by positivity
have h2max_pos : (0 : ℝ) < (2 : ℝ) ^ (e_min.toNat + span.toNat) := by positivity
have h2max_eq : (2 : ℝ) ^ (e_min.toNat + span.toNat) =
    (2 : ℝ) ^ e_min.toNat * (2 : ℝ) ^ span.toNat := pow_add 2 e_min.toNat span.toNat
let y : ℤ → ℝ := fun i => ∑ j ∈ Finset.Ico (0 : ℤ) n, A i j * (x j / (2 : ℝ) ^ e j)
have factor_out : ∀ i : ℤ,
    (∑ j ∈ Finset.Ico (0 : ℤ) n, ((2 : ℝ) ^ e i * A i j / (2 : ℝ) ^ e j) * x j) =
    (2 : ℝ) ^ e i * y i := by
  intro i
  simp only [y, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring
simp_rw [factor_out]
have outer_low : (2 : ℝ) ^ e_min.toNat * Real.sqrt (∑ i ∈ Finset.Ico (0 : ℤ) n, y i ^ 2) ≤
    Real.sqrt (∑ i ∈ Finset.Ico (0 : ℤ) n, ((2 : ℝ) ^ e i * y i) ^ 2) := by
  rw [← Real.sqrt_sq h2min_pos.le, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  have he : e_min.toNat ≤ e i := by have := (exponents i hi.1 hi.2).1; omega
  have hpow : (2 : ℝ) ^ e_min.toNat ≤ (2 : ℝ) ^ e i :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ h2min_pos.le hpow 2) (sq_nonneg (y i))
have outer_high : Real.sqrt (∑ i ∈ Finset.Ico (0 : ℤ) n, ((2 : ℝ) ^ e i * y i) ^ 2) ≤
    (2 : ℝ) ^ (e_min.toNat + span.toNat) * Real.sqrt (∑ i ∈ Finset.Ico (0 : ℤ) n, y i ^ 2) := by
  rw [← Real.sqrt_sq h2max_pos.le, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun i hi => ?_
  rw [Finset.mem_Ico] at hi
  have he : e i ≤ e_min.toNat + span.toNat := by have := (exponents i hi.1 hi.2).2; omega
  have hpow : (2 : ℝ) ^ e i ≤ (2 : ℝ) ^ (e_min.toNat + span.toNat) :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by positivity) hpow 2) (sq_nonneg (y i))
have inner_low : Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, x j ^ 2) ≤
    (2 : ℝ) ^ (e_min.toNat + span.toNat) *
      Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2) := by
  rw [← Real.sqrt_sq h2max_pos.le, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun j hj => ?_
  rw [Finset.mem_Ico] at hj
  have he : e j ≤ e_min.toNat + span.toNat := by have := (exponents j hj.1 hj.2).2; omega
  have hpow : (2 : ℝ) ^ e j ≤ (2 : ℝ) ^ (e_min.toNat + span.toNat) :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  have h2ej_pos : (0 : ℝ) < (2 : ℝ) ^ e j := by positivity
  have hratio : (1 : ℝ) ≤ (2 : ℝ) ^ (e_min.toNat + span.toNat) / (2 : ℝ) ^ e j :=
    (one_le_div h2ej_pos).mpr hpow
  have hsq : (1 : ℝ) ≤ ((2 : ℝ) ^ (e_min.toNat + span.toNat) / (2 : ℝ) ^ e j) ^ 2 := by
    nlinarith
  have hmul := mul_le_mul_of_nonneg_right hsq (sq_nonneg (x j))
  have hrewrite : ((2 : ℝ) ^ (e_min.toNat + span.toNat)) ^ 2 * (x j / (2 : ℝ) ^ e j) ^ 2 =
      ((2 : ℝ) ^ (e_min.toNat + span.toNat) / (2 : ℝ) ^ e j) ^ 2 * x j ^ 2 := by
    field_simp
  linarith
have inner_high : (2 : ℝ) ^ e_min.toNat *
      Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2) ≤
    Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, x j ^ 2) := by
  rw [← Real.sqrt_sq h2min_pos.le, ← Real.sqrt_mul (sq_nonneg _), Finset.mul_sum]
  apply Real.sqrt_le_sqrt
  refine Finset.sum_le_sum fun j hj => ?_
  rw [Finset.mem_Ico] at hj
  have he : e_min.toNat ≤ e j := by have := (exponents j hj.1 hj.2).1; omega
  have hpow : (2 : ℝ) ^ e_min.toNat ≤ (2 : ℝ) ^ e j :=
    pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) he
  have h2ej_pos : (0 : ℝ) < (2 : ℝ) ^ e j := by positivity
  have hratio : (2 : ℝ) ^ e_min.toNat / (2 : ℝ) ^ e j ≤ 1 :=
    (div_le_one h2ej_pos).mpr hpow
  have hratio_nn : 0 ≤ (2 : ℝ) ^ e_min.toNat / (2 : ℝ) ^ e j := by positivity
  have hsq : ((2 : ℝ) ^ e_min.toNat / (2 : ℝ) ^ e j) ^ 2 ≤ 1 := by
    nlinarith
  have hmul := mul_le_mul_of_nonneg_right hsq (sq_nonneg (x j))
  have hrewrite : ((2 : ℝ) ^ e_min.toNat) ^ 2 * (x j / (2 : ℝ) ^ e j) ^ 2 =
      ((2 : ℝ) ^ e_min.toNat / (2 : ℝ) ^ e j) ^ 2 * x j ^ 2 := by
    field_simp
  linarith
constructor
· have h1 := mul_le_mul_of_nonneg_left lower h2min_pos.le
  have h2 := le_trans h1 outer_low
  have h3 : (sigma_min / (2 : ℝ) ^ span.toNat) * Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, x j ^ 2) ≤
      (2 : ℝ) ^ e_min.toNat * (sigma_min *
        Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) := by
    have hmul := mul_le_mul_of_nonneg_left inner_low
      (div_nonneg nonneg_min h2span_pos.le)
    have hsimp : (sigma_min / (2 : ℝ) ^ span.toNat) *
        ((2 : ℝ) ^ (e_min.toNat + span.toNat) *
          Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) =
        (2 : ℝ) ^ e_min.toNat * (sigma_min *
          Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) := by
      rw [h2max_eq]
      field_simp
    linarith
  exact le_trans h3 h2
· have h1 := mul_le_mul_of_nonneg_left upper h2max_pos.le
  have h2 := le_trans outer_high h1
  have h3 : (2 : ℝ) ^ (e_min.toNat + span.toNat) *
        (sigma_max * Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) ≤
      (sigma_max * (2 : ℝ) ^ span.toNat) * Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, x j ^ 2) := by
    have hmul := mul_le_mul_of_nonneg_left inner_high
      (mul_nonneg nonneg_max h2span_pos.le)
    have hsimp : (sigma_max * (2 : ℝ) ^ span.toNat) *
        ((2 : ℝ) ^ e_min.toNat *
          Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) =
        (2 : ℝ) ^ (e_min.toNat + span.toNat) *
          (sigma_max * Real.sqrt (∑ j ∈ Finset.Ico (0 : ℤ) n, (x j / (2 : ℝ) ^ e j) ^ 2)) := by
      rw [h2max_eq]
      ring
    linarith
  exact le_trans h2 h3""",
    # }}}
    # {{{ places in a buffer
    "rows_in_bounds": (
        "have key : ∀ k : ℕ, b + 1 + k ≤ rows → starts (b + 1) ≤ starts (b + 1 + k) := by\n"
        "  intro k\n"
        "  induction k with\n"
        "  | zero => simp\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have step := ‹∀ k : Int, 0 ≤ k → k < rows → starts k ≤ starts (k + 1)›\n"
        "      (b + 1 + k) (by omega) (by push_cast at within; omega)\n"
        "    push_cast at within ⊢\n"
        "    rw [← add_assoc]\n"
        "    exact (earlier (by omega)).trans step\n"
        "have whole := key (rows - (b + 1)).toNat (by omega)\n"
        "rwa [Int.toNat_of_nonneg (by omega), add_sub_cancel] at whole"
    ),
    "rows_covered_once": (
        "have in_order := ‹∀ b : Int, 0 ≤ b → b < rows → starts b ≤ starts (b + 1)›\n"
        "have found : ∀ n : ℕ, (n : ℤ) ≤ rows → place < starts n →\n"
        "    ∃ b : ℤ, 0 ≤ b ∧ b < n ∧ starts b ≤ place ∧ place < starts (b + 1) := by\n"
        "  intro n\n"
        "  induction n with\n"
        "  | zero =>\n"
        "    intro _ below\n"
        "    have zero := ‹starts 0 = 0›\n"
        "    simp only [Nat.cast_zero] at below\n"
        "    omega\n"
        "  | succ n earlier =>\n"
        "    intro within below\n"
        "    push_cast at within below ⊢\n"
        "    by_cases h : place < starts n\n"
        "    · obtain ⟨b, first, last, holds⟩ := earlier (by omega) h\n"
        "      exact ⟨b, first, by omega, holds⟩\n"
        "    · exact ⟨n, by omega, by omega, by omega, below⟩\n"
        "have monotone : ∀ b : ℤ, 0 ≤ b → ∀ k : ℕ, b + k ≤ rows → starts b ≤ starts (b + k) := by\n"
        "  intro b first k\n"
        "  induction k with\n"
        "  | zero => simp\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    push_cast at within ⊢\n"
        "    have step := in_order (b + k) (by omega) (by omega)\n"
        "    rw [← add_assoc]\n"
        "    exact (earlier (by omega)).trans step\n"
        "have apart : ∀ b c : ℤ, 0 ≤ b → b < c → c ≤ rows → starts (b + 1) ≤ starts c := by\n"
        "  intro b c first before within\n"
        "  have h := monotone (b + 1) (by omega) (c - (b + 1)).toNat (by omega)\n"
        "  rwa [Int.toNat_of_nonneg (by omega), add_sub_cancel] at h\n"
        "obtain ⟨b, first, last, holds⟩ := found rows.toNat (by omega)\n"
        "  (by rw [Int.toNat_of_nonneg ‹0 ≤ rows›]; assumption)\n"
        "rw [Int.toNat_of_nonneg ‹0 ≤ rows›] at last\n"
        "have only : (Finset.Ico (0 : ℤ) rows).filter\n"
        "    (fun c => starts c ≤ place ∧ place < starts (c + 1)) = {b} := by\n"
        "  ext c\n"
        "  simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_singleton]\n"
        "  constructor\n"
        "  · intro h\n"
        "    rcases lt_trichotomy b c with before | same | after\n"
        "    · have := apart b c first before (by omega)\n"
        "      omega\n"
        "    · exact same.symm\n"
        "    · have := apart c b h.1.1 after (by omega)\n"
        "      omega\n"
        "  · rintro rfl\n"
        "    exact ⟨⟨first, last⟩, holds⟩\n"
        "rw [only, Finset.sum_singleton]"
    ),
    "lower_triangle_in_bounds": (
        "have half : ∀ k : ℤ, 2 * (k * (k + 1) / 2) = k * (k + 1) := fun k =>\n"
        "  Int.mul_ediv_cancel' (Int.even_mul_succ_self k).two_dvd\n"
        "have here := half i\n"
        "have whole := half size\n"
        "have more : (i + 1) * (i + 2) ≤ size * (size + 1) := by\n"
        "  apply mul_le_mul <;> omega\n"
        "have next : (i + 1) * (i + 2) = i * (i + 1) + 2 * (i + 1) := by ring\n"
        "omega"
    ),
    "lower_triangle_covered_once": (
        "have half : ∀ k : ℤ, 2 * (k * (k + 1) / 2) = k * (k + 1) := fun k =>\n"
        "  Int.mul_ediv_cancel' (Int.even_mul_succ_self k).two_dvd\n"
        "have row : ∀ k : ℤ, (k + 1) * (k + 1 + 1) / 2 = k * (k + 1) / 2 + (k + 1) := by\n"
        "  intro k\n"
        "  have here := half k\n"
        "  have there := half (k + 1)\n"
        "  have next : (k + 1) * (k + 1 + 1) = k * (k + 1) + 2 * (k + 1) := by ring\n"
        "  omega\n"
        "have apart : ∀ a b : ℤ, 0 ≤ a → a < b →\n"
        "    a * (a + 1) / 2 + (a + 1) ≤ b * (b + 1) / 2 := by\n"
        "  intro a b first before\n"
        "  have here := half a\n"
        "  have there := half b\n"
        "  have more : (a + 1) * (a + 2) ≤ b * (b + 1) := by\n"
        "    apply mul_le_mul <;> omega\n"
        "  have next : (a + 1) * (a + 2) = a * (a + 1) + 2 * (a + 1) := by ring\n"
        "  omega\n"
        "have found : ∀ n : ℕ, place < (n : ℤ) * (n + 1) / 2 →\n"
        "    ∃ i j : ℤ, 0 ≤ i ∧ i < n ∧ 0 ≤ j ∧ j ≤ i ∧ i * (i + 1) / 2 + j = place := by\n"
        "  intro n\n"
        "  induction n with\n"
        "  | zero =>\n"
        "    intro below\n"
        "    simp at below\n"
        "    omega\n"
        "  | succ n earlier =>\n"
        "    intro below\n"
        "    push_cast at below ⊢\n"
        "    by_cases h : place < (n : ℤ) * (n + 1) / 2\n"
        "    · obtain ⟨i, j, first, last, cell⟩ := earlier h\n"
        "      exact ⟨i, j, first, by omega, cell⟩\n"
        "    · rw [row] at below\n"
        "      exact ⟨n, place - (n : ℤ) * (n + 1) / 2,\n"
        "        by omega, by omega, by omega, by omega, by omega⟩\n"
        "obtain ⟨i, j, first, last, low, high, here⟩ := found size.toNat\n"
        "  (by rw [Int.toNat_of_nonneg ‹0 ≤ size›]; assumption)\n"
        "rw [Int.toNat_of_nonneg ‹0 ≤ size›] at last\n"
        "rw [Finset.sum_eq_single i]\n"
        "· have only : (Finset.Ico (0 : ℤ) (i + 1)).filter\n"
        "      (fun k => i * (i + 1) / 2 + k = place) = {j} := by\n"
        "    ext k\n"
        "    simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_singleton]\n"
        "    omega\n"
        "  rw [only, Finset.sum_singleton]\n"
        "· intro k held other\n"
        "  rw [Finset.mem_Ico] at held\n"
        "  apply Finset.sum_eq_zero\n"
        "  intro l inner\n"
        "  rw [Finset.mem_filter, Finset.mem_Ico] at inner\n"
        "  exfalso\n"
        "  rcases lt_or_gt_of_ne other with before | after\n"
        "  · have := apart k i held.1 before\n"
        "    omega\n"
        "  · have := apart i k first after\n"
        "    omega\n"
        "· intro outside\n"
        "  rw [Finset.mem_Ico] at outside\n"
        "  omega"
    ),
    "upper_triangle_in_bounds": (
        "have half : ∀ k : ℤ, 2 * (k * (2 * size - k + 1) / 2) = k * (2 * size - k + 1) := by\n"
        "  intro k\n"
        "  refine Int.mul_ediv_cancel' ?_\n"
        "  have even := (Int.even_mul_succ_self (k - 1)).two_dvd\n"
        "  have split : k * (2 * size - k + 1)\n"
        "      = 2 * (k * size) - (k - 1) * (k - 1 + 1) := by ring\n"
        "  rw [split]\n"
        "  exact dvd_sub (dvd_mul_right _ _) even\n"
        "have whole : 2 * (size * (size + 1) / 2) = size * (size + 1) :=\n"
        "  Int.mul_ediv_cancel' (Int.even_mul_succ_self size).two_dvd\n"
        "have here := half i\n"
        "have rest : 0 ≤ (size - i - 1) * (size - i) := by\n"
        "  apply mul_nonneg <;> omega\n"
        "have next : (size - i - 1) * (size - i)\n"
        "    = size * (size + 1) - i * (2 * size - i + 1) - 2 * (size - i) := by ring\n"
        "omega"
    ),
    "upper_triangle_covered_once": (
        "have half : ∀ k : ℤ, 2 * (k * (2 * size - k + 1) / 2) = k * (2 * size - k + 1) := by\n"
        "  intro k\n"
        "  refine Int.mul_ediv_cancel' ?_\n"
        "  have even := (Int.even_mul_succ_self (k - 1)).two_dvd\n"
        "  have split : k * (2 * size - k + 1)\n"
        "      = 2 * (k * size) - (k - 1) * (k - 1 + 1) := by ring\n"
        "  rw [split]\n"
        "  exact dvd_sub (dvd_mul_right _ _) even\n"
        "have apart : ∀ a b : ℤ, 0 ≤ a → a < b → b ≤ size →\n"
        "    a * (2 * size - a + 1) / 2 + (size - a) ≤ b * (2 * size - b + 1) / 2 := by\n"
        "  intro a b first before within\n"
        "  have here := half a\n"
        "  have there := half b\n"
        "  have rest : 0 ≤ (b - a - 1) * (2 * size - a - b) := by\n"
        "    apply mul_nonneg <;> omega\n"
        "  have next : (b - a - 1) * (2 * size - a - b)\n"
        "      = b * (2 * size - b + 1) - a * (2 * size - a + 1) - 2 * (size - a) := by ring\n"
        "  omega\n"
        "have found : ∀ n : ℕ, (n : ℤ) ≤ size → place < (n : ℤ) * (2 * size - n + 1) / 2 →\n"
        "    ∃ i j : ℤ, 0 ≤ i ∧ i < n ∧ i ≤ j ∧ j < size\n"
        "      ∧ i * (2 * size - i + 1) / 2 + j - i = place := by\n"
        "  intro n\n"
        "  induction n with\n"
        "  | zero =>\n"
        "    intro _ below\n"
        "    simp at below\n"
        "    omega\n"
        "  | succ n earlier =>\n"
        "    intro within below\n"
        "    push_cast at within below ⊢\n"
        "    by_cases h : place < (n : ℤ) * (2 * size - n + 1) / 2\n"
        "    · obtain ⟨i, j, first, last, cell⟩ := earlier (by omega) h\n"
        "      exact ⟨i, j, first, by omega, cell⟩\n"
        "    · have here := half n\n"
        "      have there := half (n + 1)\n"
        "      have next : ((n : ℤ) + 1) * (2 * size - (n + 1) + 1)\n"
        "          = n * (2 * size - n + 1) + 2 * (size - n) := by ring\n"
        "      exact ⟨n, place - (n : ℤ) * (2 * size - n + 1) / 2 + n,\n"
        "        by omega, by omega, by omega, by omega, by omega⟩\n"
        "have total : size * (2 * size - size + 1) / 2 = size * (size + 1) / 2 := by\n"
        "  congr 1\n"
        "  ring\n"
        "obtain ⟨i, j, first, last, low, high, here⟩ := found size.toNat (by omega)\n"
        "  (by rw [Int.toNat_of_nonneg ‹0 ≤ size›, total]; assumption)\n"
        "rw [Int.toNat_of_nonneg ‹0 ≤ size›] at last\n"
        "rw [Finset.sum_eq_single i]\n"
        "· have only : (Finset.Ico (0 : ℤ) size).filter\n"
        "      (fun k => i ≤ k ∧ i * (2 * size - i + 1) / 2 + k - i = place) = {j} := by\n"
        "    ext k\n"
        "    simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_singleton]\n"
        "    omega\n"
        "  rw [only, Finset.sum_singleton]\n"
        "· intro k held other\n"
        "  rw [Finset.mem_Ico] at held\n"
        "  apply Finset.sum_eq_zero\n"
        "  intro l inner\n"
        "  rw [Finset.mem_filter, Finset.mem_Ico] at inner\n"
        "  exfalso\n"
        "  rcases lt_or_gt_of_ne other with before | after\n"
        "  · have := apart k i held.1 before (by omega)\n"
        "    omega\n"
        "  · have := apart i k first after (by omega)\n"
        "    omega\n"
        "· intro outside\n"
        "  rw [Finset.mem_Ico] at outside\n"
        "  omega"
    ),
    # }}}
}
