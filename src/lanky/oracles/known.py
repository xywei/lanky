"""Pre-proved Lean tactic proofs for :mod:`lanky.known` and registered lemma libraries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lanky.audit import screen
from lanky.definitions import named
from lanky.plugins import registry

__all__ = [
    "MODULE",
    "PROOFS",
    "TableLemmaLibrary",
    "entry_name",
    "is_library_fact",
    "proof_of",
    "register_lemma_library",
]

#: The module whose facts this table proves.
MODULE = "lanky.known"

#: The Lean proof of each fact of :mod:`lanky.known`, by its Python name.
PROOFS: dict[str, str] = {
    # {{{ logarithms, exponentials and roots
    "log_of_a_power": ("obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le ‹0 ≤ n›\nsimp [Real.log_pow]"),
    "log_of_a_product": "exact Real.log_mul (ne_of_gt ‹x > 0›) (ne_of_gt ‹y > 0›)",
    "exp_of_a_sum": "exact Real.exp_add x y",
    "square_root_squared": "exact Real.sq_sqrt ‹x ≥ 0›",
    # }}}
    # {{{ absolute values and moduli
    "abs_of_positive": "exact abs_of_pos ‹x > 0›",
    "abs_of_negative": "rw [abs_of_neg ‹x < 0›]\nring",
    "modulus_squared": "rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]\nnorm_cast",
    "modulus_of_a_product": "exact norm_mul z w",
    "triangle_inequality": "exact abs_add_le x y",
    "complex_triangle_inequality": "exact norm_add_le z w",
    # }}}
    # {{{ products
    "collect": "exact (add_mul a b x).symm",
    # }}}
    # {{{ finite sums
    "one_more_term": (
        "have last : Finset.Ico (0 : ℤ) (n + 1) = insert n (Finset.Ico (0 : ℤ) n) := by\n"
        "  ext k\n"
        "  simp only [Finset.mem_Ico, Finset.mem_insert]\n"
        "  omega\n"
        "rw [last, Finset.sum_insert (by simp)]\n"
        "ring"
    ),
    "one_more_block": (
        "rw [← Finset.Ico_union_Ico_eq_Ico ‹0 ≤ n› (by omega : n ≤ n + B),\n"
        "  Finset.sum_union (Finset.Ico_disjoint_Ico_consecutive _ _ _)]\n"
        "congr 1\n"
        "symm\n"
        "refine Finset.sum_nbij' (fun i => n + i) (fun k => k - n) ?_ ?_ ?_ ?_ ?_\n"
        "all_goals intro k held\n"
        "all_goals simp only [Finset.mem_Ico, Finset.mem_coe] at held ⊢\n"
        "all_goals first | omega | rfl | simp"
    ),
    "blocked_sum": (
        "have pos : 0 < width := ‹width > 0›\n"
        "have nz := ne_of_gt pos\n"
        "rw [Int.fdiv_eq_ediv_of_nonneg _ pos.le, Finset.sum_sigma']\n"
        "refine Finset.sum_nbij' (fun k => ⟨k / width, k % width⟩)\n"
        "  (fun p => p.1 * width + p.2) ?_ ?_ ?_ ?_ ?_\n"
        "· intro k hk\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at hk ⊢\n"
        "  refine ⟨⟨Int.ediv_nonneg hk.1 pos.le, ?_⟩,\n"
        "    ⟨Int.emod_nonneg k nz, Int.emod_lt_of_pos k pos⟩, ?_⟩\n"
        "  · apply Int.add_one_le_iff.mp\n"
        "    rw [Int.le_ediv_iff_mul_le pos, add_mul, one_mul]\n"
        "    have := Int.ediv_mul_le k nz\n"
        "    omega\n"
        "  · rw [Int.ediv_add_emod']\n"
        "    exact hk.2\n"
        "· rintro ⟨b, j⟩ h\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at h ⊢\n"
        "  exact ⟨add_nonneg (mul_nonneg h.1.1 pos.le) h.2.1.1, h.2.2⟩\n"
        "· intro k _\n"
        "  exact Int.ediv_add_emod' k width\n"
        "· rintro ⟨b, j⟩ h\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at h\n"
        "  simp only [add_comm (b * width), Int.add_mul_ediv_right _ _ nz,\n"
        "    Int.ediv_eq_zero_of_lt h.2.1.1 h.2.1.2, zero_add, Int.add_mul_emod_self_right,\n"
        "    Int.emod_eq_of_lt h.2.1.1 h.2.1.2]\n"
        "· intro k _\n"
        "  exact congrArg f (Int.ediv_add_emod' k width).symm"
    ),
    "blocks_and_a_remainder": (
        "have pos : 0 < width := ‹width > 0›\n"
        "have nz := ne_of_gt pos\n"
        "rw [Int.fdiv_eq_ediv_of_nonneg _ pos.le, Int.fmod_eq_emod_of_nonneg _ pos.le]\n"
        "have whole := Int.ediv_add_emod' n width\n"
        "have full : 0 ≤ n / width := Int.ediv_nonneg ‹0 ≤ n› pos.le\n"
        "have left : 0 ≤ n % width := Int.emod_nonneg n nz\n"
        "have before : 0 ≤ n / width * width := mul_nonneg full pos.le\n"
        "rw [← Finset.Ico_union_Ico_eq_Ico before (by omega : n / width * width ≤ n),\n"
        "  Finset.sum_union (Finset.Ico_disjoint_Ico_consecutive _ _ _), Finset.sum_sigma']\n"
        "congr 1\n"
        "· refine Finset.sum_nbij' (fun k => ⟨k / width, k % width⟩)\n"
        "    (fun p => p.1 * width + p.2) ?_ ?_ ?_ ?_ ?_\n"
        "  · intro k hk\n"
        "    simp only [Finset.mem_sigma, Finset.mem_Ico] at hk ⊢\n"
        "    exact ⟨⟨Int.ediv_nonneg hk.1 pos.le, Int.ediv_lt_of_lt_mul pos hk.2⟩,\n"
        "      Int.emod_nonneg k nz, Int.emod_lt_of_pos k pos⟩\n"
        "  · rintro ⟨b, j⟩ h\n"
        "    simp only [Finset.mem_sigma, Finset.mem_Ico] at h ⊢\n"
        "    have last : (b + 1) * width ≤ n / width * width :=\n"
        "      mul_le_mul_of_nonneg_right (by omega) pos.le\n"
        "    rw [add_mul, one_mul] at last\n"
        "    exact ⟨add_nonneg (mul_nonneg h.1.1 pos.le) h.2.1, by omega⟩\n"
        "  · intro k _\n"
        "    exact Int.ediv_add_emod' k width\n"
        "  · rintro ⟨b, j⟩ h\n"
        "    simp only [Finset.mem_sigma, Finset.mem_Ico] at h\n"
        "    simp only [add_comm (b * width), Int.add_mul_ediv_right _ _ nz,\n"
        "      Int.ediv_eq_zero_of_lt h.2.1 h.2.2, zero_add, Int.add_mul_emod_self_right,\n"
        "      Int.emod_eq_of_lt h.2.1 h.2.2]\n"
        "  · intro k _\n"
        "    exact congrArg f (Int.ediv_add_emod' k width).symm\n"
        "· symm\n"
        "  refine Finset.sum_nbij' (fun j => n / width * width + j)\n"
        "    (fun k => k - n / width * width) ?_ ?_ ?_ ?_ ?_\n"
        "  all_goals intro k held\n"
        "  all_goals simp only [Finset.mem_Ico] at held ⊢\n"
        "  all_goals omega"
    ),
    "shifted_sum": (
        "symm\n"
        "refine Finset.sum_nbij' (fun k => k + m) (fun k => k - m) ?_ ?_ ?_ ?_ ?_\n"
        "all_goals intro k held\n"
        "all_goals simp only [Finset.mem_Ico, Finset.mem_filter] at held ⊢\n"
        "all_goals omega"
    ),
    "geometric_sum": (
        "obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le ‹0 ≤ n›\n"
        "induction n with\n"
        "| zero => simp\n"
        "| succ m step =>\n"
        "  have last : Finset.Ico (0 : ℤ) ((m + 1 : ℕ) : ℤ)\n"
        "      = insert (m : ℤ) (Finset.Ico (0 : ℤ) (m : ℤ)) := by\n"
        "    ext k\n"
        "    simp only [Finset.mem_Ico, Finset.mem_insert]\n"
        "    omega\n"
        "  rw [last, Finset.sum_insert (by simp), mul_add, step (by omega)]\n"
        "  simp only [Int.toNat_natCast]\n"
        "  ring"
    ),
    "sum_of_a_constant": (
        "obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le ‹0 ≤ n›\nsimp [Finset.sum_const, Int.card_Ico]"
    ),
    "distribute": "rw [Finset.mul_sum]",
    "sum_of_sums": "exact Finset.sum_add_distrib",
    "triangle_inequality_for_sums": "exact Finset.abs_sum_le_sum_abs _ _",
    "sum_exchange": "exact Finset.sum_comm",
    "two_passes": "simp only [Finset.mul_sum, mul_assoc]",
    "triangle_exchange": (
        "refine Finset.sum_comm' fun a b => ?_\nsimp only [Finset.mem_Ico]\nomega"
    ),
    "running_sum": (
        "have key : ∀ n : ℕ, (n : ℤ) ≤ T →\n"
        "    acc n = a + ∑ t ∈ Finset.Ico (0 : ℤ) n, g t := by\n"
        "  intro n\n"
        "  induction n with\n"
        "  | zero =>\n"
        "    intro _\n"
        "    simpa using ‹acc 0 = a›\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have adds := ‹∀ t : Int, 0 ≤ t → t < T → acc (t + 1) = acc t + g t›\n"
        "      k (by omega) (by omega)\n"
        "    have last : Finset.Ico (0 : ℤ) ((k + 1 : ℕ) : ℤ)\n"
        "        = insert (k : ℤ) (Finset.Ico (0 : ℤ) (k : ℤ)) := by\n"
        "      ext x\n"
        "      simp only [Finset.mem_Ico, Finset.mem_insert]\n"
        "      omega\n"
        "    rw [last, Finset.sum_insert (by simp)]\n"
        "    push_cast\n"
        "    rw [adds, earlier (by omega)]\n"
        "    ring\n"
        "have := key T.toNat (by omega)\n"
        "rwa [Int.toNat_of_nonneg ‹0 ≤ T›] at this"
    ),
    "rescaled_running_sum": (
        "have key : ∀ n : ℕ, (n : ℤ) ≤ T → kept n = w n * acc n := by\n"
        "  intro n\n"
        "  induction n with\n"
        "  | zero =>\n"
        "    intro _\n"
        "    simpa using ‹kept 0 = w 0 * acc 0›\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have adds := ‹∀ t : Int, 0 ≤ t → t < T → acc (t + 1) = acc t + g t›\n"
        "      k (by omega) (by omega)\n"
        "    have rescales := ‹∀ t : Int, 0 ≤ t → t < T → r t * w t = w (t + 1)›\n"
        "      k (by omega) (by omega)\n"
        "    have keeps := ‹∀ t : Int, 0 ≤ t → t < T →\n"
        "      kept (t + 1) = r t * kept t + w (t + 1) * g t› k (by omega) (by omega)\n"
        "    push_cast\n"
        "    rw [keeps, earlier (by omega), adds, ← rescales]\n"
        "    ring\n"
        "have := key T.toNat (by omega)\n"
        "rwa [Int.toNat_of_nonneg ‹0 ≤ T›] at this"
    ),
    "running_sum_between": (
        "have key : ∀ k : ℕ, first + k ≤ last + 1 →\n"
        "    acc (first + k) = a + ∑ t ∈ Finset.Ico (0 : ℤ) (last + 1) with\n"
        "      (first ≤ t ∧ t < first + k), g t := by\n"
        "  intro k\n"
        "  induction k with\n"
        "  | zero =>\n"
        "    intro _\n"
        "    have empty : (Finset.Ico (0 : ℤ) (last + 1)).filter\n"
        "        (fun t => first ≤ t ∧ t < first + ((0 : ℕ) : ℤ)) = ∅ := by\n"
        "      ext t\n"
        "      simp only [Finset.mem_filter, Finset.mem_Ico, Finset.notMem_empty, iff_false]\n"
        "      omega\n"
        "    rw [empty, Finset.sum_empty]\n"
        "    simpa using ‹acc first = a›\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have step : acc (first + k + 1) = acc (first + k) + g (first + k) := by\n"
        "      apply_assumption <;> omega\n"
        "    have more : (Finset.Ico (0 : ℤ) (last + 1)).filter\n"
        "        (fun t => first ≤ t ∧ t < first + ((k + 1 : ℕ) : ℤ))\n"
        "        = insert (first + k) ((Finset.Ico (0 : ℤ) (last + 1)).filter\n"
        "          (fun t => first ≤ t ∧ t < first + k)) := by\n"
        "      ext t\n"
        "      simp only [Finset.mem_filter, Finset.mem_Ico, Finset.mem_insert]\n"
        "      omega\n"
        "    rw [more, Finset.sum_insert (by simp)]\n"
        "    push_cast\n"
        "    rw [← add_assoc, step, earlier (by omega)]\n"
        "    ring\n"
        "have whole := key (last + 1 - first).toNat (by omega)\n"
        "rw [Int.toNat_of_nonneg (by omega)] at whole\n"
        "have ends : first + (last + 1 - first) = last + 1 := by ring\n"
        "rw [ends] at whole\n"
        "rw [whole]\n"
        "congr 1\n"
        "apply Finset.sum_congr _ (fun _ _ => rfl)\n"
        "ext t\n"
        "simp only [Finset.mem_filter, Finset.mem_Ico]\n"
        "omega"
    ),
    "rescaled_running_sum_between": (
        "have key : ∀ k : ℕ, first + k ≤ last + 1 →\n"
        "    kept (first + k) = w (first + k) * acc (first + k) := by\n"
        "  intro k\n"
        "  induction k with\n"
        "  | zero =>\n"
        "    intro _\n"
        "    simpa using ‹kept first = w first * acc first›\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have adds : acc (first + k + 1) = acc (first + k) + g (first + k) := by\n"
        "      apply_assumption <;> omega\n"
        "    have rescales : r (first + k) * w (first + k) = w (first + k + 1) := by\n"
        "      apply_assumption <;> omega\n"
        "    have keeps : kept (first + k + 1)\n"
        "        = r (first + k) * kept (first + k) + w (first + k + 1) * g (first + k) := by\n"
        "      apply_assumption <;> omega\n"
        "    push_cast\n"
        "    rw [← add_assoc, keeps, earlier (by omega), adds, ← rescales]\n"
        "    ring\n"
        "have whole := key (last + 1 - first).toNat (by omega)\n"
        "rw [Int.toNat_of_nonneg (by omega)] at whole\n"
        "have ends : first + (last + 1 - first) = last + 1 := by ring\n"
        "rwa [ends] at whole"
    ),
    "fiber_exchange": (
        "refine Finset.sum_fiberwise_of_maps_to (fun i held => ?_) _\n"
        "rw [Finset.mem_Ico] at held ⊢\n"
        "exact ⟨by omega, by simp_all⟩"
    ),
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


class TableLemmaLibrary:
    """A pre-proved Lean lemma library backed by a ``name -> tactic script`` mapping.

    Matches claims whose fact id starts with ``claim:<module>.<owner>@`` and
    whose owner name is present in ``proofs``. Satisfies
    :class:`lanky.plugins.LemmaLibrary`.
    """

    def __init__(
        self,
        module: str,
        proofs: Mapping[str, str],
        *,
        name: str | None = None,
    ) -> None:
        self.module = module
        self.proofs = proofs
        self.name = name if name is not None else module

    def entry_name(self, fact: Any) -> str | None:
        """The Python name of the fact in :attr:`module` that ``fact`` claims, or ``None``."""
        if getattr(fact, "kind", None) != "claim":
            return None
        owner = getattr(fact, "owner", None)
        identifier = getattr(fact, "id", None)
        if not isinstance(owner, str) or not isinstance(identifier, str):
            return None
        if not identifier.startswith(f"claim:{self.module}.{owner}@"):
            return None
        return owner if owner in self.proofs else None

    def proof_of(self, fact: Any, /) -> str | None:
        """Return the unscreened Lean tactic script for ``fact``, or ``None``."""
        owner = self.entry_name(fact)
        if owner is None:
            return None
        return self.proofs[owner]


#: The built-in lemma library for :mod:`lanky.known`.
_BUILTIN_LIBRARY = TableLemmaLibrary(MODULE, PROOFS, name=MODULE)
registry.register_lemma_library(_BUILTIN_LIBRARY)


class _DefinitionLibrary:
    """The proofs that each body of :mod:`lanky.functions` is the function Mathlib has."""

    name = module = "lanky.functions"

    def proof_of(self, fact: Any, /) -> str | None:
        """The proof of :meth:`lanky.definitions.Definition.agreement`, or ``None``."""
        identifier, owner = getattr(fact, "id", None), getattr(fact, "owner", None)
        if identifier != f"claim:{self.module}.{owner}@0":
            return None
        found = named(owner)
        return None if found is None else found.lean_proof


registry.register_lemma_library(_DefinitionLibrary())


def register_lemma_library(
    module: str,
    proofs: Mapping[str, str],
    *,
    name: str | None = None,
    replace: bool = False,
) -> TableLemmaLibrary:
    """Register a table-backed :class:`~lanky.plugins.LemmaLibrary` on the global registry."""
    library = TableLemmaLibrary(module, proofs, name=name)
    registry.register_lemma_library(library, replace=replace)
    return library


def entry_name(fact: Any) -> str | None:
    """The Python name of a :mod:`lanky.known` fact, or ``None``."""
    return _BUILTIN_LIBRARY.entry_name(fact)


def is_library_fact(fact: Any) -> bool:
    """Whether ``fact`` belongs to any registered :class:`~lanky.plugins.LemmaLibrary`."""
    registry.load_entry_points()
    identifier = getattr(fact, "id", None)
    if not isinstance(identifier, str):
        return False
    for library in registry.lemma_libraries:
        module = getattr(library, "module", None)
        if isinstance(module, str) and identifier.startswith(f"claim:{module}."):
            return True
    return False


def proof_of(fact: Any) -> str | None:
    """The screened Lean proof of ``fact`` from any registered lemma library, or ``None``.

    Checks every :class:`~lanky.plugins.LemmaLibrary` registered in
    :data:`lanky.plugins.registry` (including the built-in :mod:`lanky.known`
    table). Every non-``None`` script is screened by :func:`lanky.audit.screen`
    before it is returned.

    Raises:
        ValueError: If a registered library's proof does not pass the screen;
            the Lean oracle declines the fact with the reason.
    """
    registry.load_entry_points()
    owner = getattr(fact, "owner", None) or getattr(fact, "id", "<unknown>")
    for library in registry.lemma_libraries:
        proof = library.proof_of(fact)
        if proof is None:
            continue
        refused = screen(proof, library=True)
        if refused is not None:
            lib_name = getattr(library, "name", "lemma library")
            raise ValueError(f"{lib_name}'s Lean proof of {owner} is refused: {refused}")
        return proof
    return None
