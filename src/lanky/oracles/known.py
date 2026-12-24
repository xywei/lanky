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

#: The two lemmas behind both facts on where a downward recurrence starts. The value
#: at 0 is a mix of two neighbours, by the solution v that rises from 0 and 1; and the
#: cross product of two solutions shrinks by b at each step.
_DOWNWARD = """have dual : ∀ y : ℤ → ℝ,
    (∀ n : ℤ, 0 ≤ n → n < N → y n = a (n + 1) * y (n + 1) - b (n + 1) * y (n + 2)) →
    ∀ k : ℕ, (k : ℤ) ≤ N → y 0 = v (k + 1) * y k - b k * v k * y (k + 1) := by
  intro y steps k
  induction k with
  | zero =>
    intro _
    simp [zero, one]
  | succ k earlier =>
    intro within
    push_cast at within ⊢
    rw [earlier (by omega), steps k (by omega) (by omega),
      show (k : ℤ) + 1 + 1 = k + 2 by ring, up k (by omega) (by omega)]
    ring
have cross : ∀ j : ℕ, (j : ℤ) ≤ N →
    f (N - j + 1) * t (N - j) - f (N - j) * t (N - j + 1) = tail (N - j + 1) := by
  intro j
  induction j with
  | zero =>
    intro _
    simp [‹t N = 1›, ‹t (N + 1) = 0›, last_tail]
  | succ j earlier =>
    intro within
    push_cast at within ⊢
    have before := earlier (by omega)
    have f_step := wanted (N - (j + 1)) (by omega) (by omega)
    have t_step := computed (N - (j + 1)) (by omega) (by omega)
    have tail_step := down (N - (j + 1)) (by omega) (by omega)
    rw [show N - ((j : ℤ) + 1) + 1 = N - j by ring,
      show N - ((j : ℤ) + 1) + 2 = N - j + 1 by ring] at f_step t_step tail_step
    rw [show N - ((j : ℤ) + 1) + 1 = N - j by ring, tail_step, ← before, f_step, t_step]
    ring
have identity : ∀ n : ℤ, 0 ≤ n → n < N + 2 → t 0 * f n - f 0 * t n = v n * tail n := by
  intro n first held
  obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le first
  rcases Nat.eq_zero_or_pos k with none | some
  · subst none
    simp [zero, mul_comm]
  · obtain ⟨i, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
    push_cast at held ⊢
    have here := cross (N - i).toNat (by omega)
    rw [Int.toNat_of_nonneg (by omega), show N - (N - (i : ℤ)) = i by ring] at here
    rw [dual t computed i (by omega), dual f wanted i (by omega), ← here]
    ring
"""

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
    # {{{ recurrences that run downward
    "downward_recurrence_tail": (
        """have wanted :=
  ‹∀ n : Int, 0 ≤ n → n < N → f n = a (n + 1) * f (n + 1) - b (n + 1) * f (n + 2)›
have computed :=
  ‹∀ n : Int, 0 ≤ n → n < N → t n = a (n + 1) * t (n + 1) - b (n + 1) * t (n + 2)›
have up := ‹∀ n : Int, 0 ≤ n → n < N → v (n + 2) = a (n + 1) * v (n + 1) - b n * v n›
have down := ‹∀ n : Int, 0 ≤ n → n < N → tail (n + 1) = b (n + 1) * tail (n + 2)›
have zero := ‹v 0 = 0›
have one := ‹v 1 = 1›
have last_tail := ‹tail (N + 1) = f (N + 1)›
"""
        + _DOWNWARD
        + """exact identity"""
    ),
    "downward_recurrence_start": (
        """have wanted :=
  ‹∀ n : Int, 0 ≤ n → n < N → f n = a (n + 1) * f (n + 1) - b (n + 1) * f (n + 2)›
have computed :=
  ‹∀ n : Int, 0 ≤ n → n < N → t n = a (n + 1) * t (n + 1) - b (n + 1) * t (n + 2)›
have within_steps :=
  ‹∀ n : Int, 0 ≤ n → n < N → |a (n + 1)| ≤ A (n + 1) ∧ |b (n + 1)| ≤ B (n + 1)›
let g : ℕ → ℝ × ℝ :=
  fun n => Nat.rec (0, 1) (fun k p => (p.2, a (k + 1) * p.2 - b k * p.1)) n
let v : ℤ → ℝ := fun n => (g n.toNat).1
let r : ℕ → ℝ := fun n => Nat.rec (f (N + 1)) (fun k p => b (N - k) * p) n
let tail : ℤ → ℝ := fun n => r (N + 1 - n).toNat
have zero : v 0 = 0 := rfl
have one : v 1 = 1 := rfl
have up : ∀ n : ℤ, 0 ≤ n → n < N → v (n + 2) = a (n + 1) * v (n + 1) - b n * v n := by
  intro n first _
  obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le first
  rfl
have last_tail : tail (N + 1) = f (N + 1) := by
  change r (N + 1 - (N + 1)).toNat = _
  simp [r]
have down : ∀ n : ℤ, 0 ≤ n → n < N → tail (n + 1) = b (n + 1) * tail (n + 2) := by
  intro n first held
  change r (N + 1 - (n + 1)).toNat = _ * r (N + 1 - (n + 2)).toNat
  have next : (N + 1 - (n + 1)).toNat = (N + 1 - (n + 2)).toNat + 1 := by omega
  rw [next]
  change b (N - ((N + 1 - (n + 2)).toNat : ℤ)) * _ = _
  rw [Int.toNat_of_nonneg (by omega), show N - (N + 1 - (n + 2)) = n + 1 by ring]
"""
        + _DOWNWARD
        + """have rises :=
  ‹∀ n : Int, 0 ≤ n → n < N → V (n + 2) ≥ A (n + 1) * V (n + 1) + B n * V n›
have shrinks := ‹∀ n : Int, 0 ≤ n → n < N → T (n + 1) ≥ B (n + 1) * T (n + 2)›
have v_small : ∀ k : ℕ, (k : ℤ) ≤ N → |v k| ≤ V k ∧ |v (k + 1)| ≤ V (k + 1) := by
  intro k
  induction k with
  | zero =>
    intro _
    simpa [zero, one, ‹V 0 = 0›] using ‹V 1 ≥ 1›
  | succ k earlier =>
    intro within
    push_cast at within ⊢
    obtain ⟨low, high⟩ := earlier (by omega)
    refine ⟨high, ?_⟩
    rw [show (k : ℤ) + 1 + 1 = k + 2 by ring, up k (by omega) (by omega)]
    have a_small := (within_steps k (by omega) (by omega)).1
    have first : |a (k + 1) * v (k + 1)| ≤ A (k + 1) * V (k + 1) := by
      rw [abs_mul]
      exact mul_le_mul a_small high (abs_nonneg _) ((abs_nonneg _).trans a_small)
    have second : |b k * v k| ≤ B k * V k := by
      rcases Nat.eq_zero_or_pos k with none | some
      · subst none
        simp [zero, ‹V 0 = 0›]
      · obtain ⟨i, rfl⟩ : ∃ i, k = i + 1 := ⟨k - 1, by omega⟩
        push_cast at within low ⊢
        have b_small := (within_steps i (by omega) (by omega)).2
        rw [abs_mul]
        exact mul_le_mul b_small low (abs_nonneg _) ((abs_nonneg _).trans b_small)
    exact (abs_sub _ _).trans ((add_le_add first second).trans (rises k (by omega) (by omega)))
have tail_small : ∀ j : ℕ, (j : ℤ) ≤ N → |tail (N - j + 1)| ≤ T (N - j + 1) := by
  intro j
  induction j with
  | zero =>
    intro _
    simpa [last_tail] using ‹T (N + 1) ≥ |f (N + 1)|›
  | succ j earlier =>
    intro within
    push_cast at within ⊢
    have before := earlier (by omega)
    have tail_step := down (N - (j + 1)) (by omega) (by omega)
    have T_step := shrinks (N - (j + 1)) (by omega) (by omega)
    have b_small := (within_steps (N - (j + 1)) (by omega) (by omega)).2
    rw [show N - ((j : ℤ) + 1) + 2 = N - j + 1 by ring] at tail_step T_step
    rw [tail_step, abs_mul]
    exact (mul_le_mul b_small before (abs_nonneg _)
      ((abs_nonneg _).trans b_small)).trans T_step
intro n first held
have t_nonzero := ‹t 0 ≠ 0›
have size : 0 < |t 0| := abs_pos.mpr t_nonzero
have small := ‹∀ n : Int, 0 ≤ n → n < last + 1 → V n * T n ≤ tol * |t 0|› n first held
have product : |v n * tail n| ≤ V n * T n := by
  obtain ⟨k, rfl⟩ := Int.eq_ofNat_of_zero_le first
  rcases Nat.eq_zero_or_pos k with none | some
  · subst none
    simp [zero, ‹V 0 = 0›]
  · have v_here := (v_small k (by omega)).1
    have tail_here := tail_small (N + 1 - k).toNat (by omega)
    rw [Int.toNat_of_nonneg (by omega), show N - (N + 1 - (k : ℤ)) + 1 = k by ring] at tail_here
    rw [abs_mul]
    exact mul_le_mul v_here tail_here (abs_nonneg _) ((abs_nonneg _).trans v_here)
have split : f n - t n * f 0 / t 0 = (t 0 * f n - f 0 * t n) / t 0 := by
  field_simp
rw [split, identity n first (by omega), abs_div, div_le_iff₀ size]
exact product.trans small"""
    ),
    "rescaled_recurrence": """have computed :=
  ‹∀ n : Int, 0 ≤ n → n < N → t n = a (n + 1) * t (n + 1) - b (n + 1) * t (n + 2)›
have rescales :=
  ‹∀ n : Int, 0 ≤ n → n < N → c (n + 1) * w (n + 1) = a (n + 1) * w n ∧
    d (n + 1) * w (n + 2) = b (n + 1) * w n›
have keeps :=
  ‹∀ n : Int, 0 ≤ n → n < N → kept n = c (n + 1) * kept (n + 1) - d (n + 1) * kept (n + 2)›
have both : ∀ j : ℕ, (j : ℤ) ≤ N →
    kept (N - j) = w (N - j) * t (N - j) ∧ kept (N - j + 1) = w (N - j + 1) * t (N - j + 1) := by
  intro j
  induction j with
  | zero =>
    intro _
    simpa using ⟨‹kept N = w N * t N›, ‹kept (N + 1) = w (N + 1) * t (N + 1)›⟩
  | succ j earlier =>
    intro within
    push_cast at within ⊢
    obtain ⟨here, above⟩ := earlier (by omega)
    have t_step := computed (N - (j + 1)) (by omega) (by omega)
    have kept_step := keeps (N - (j + 1)) (by omega) (by omega)
    obtain ⟨c_step, d_step⟩ := rescales (N - (j + 1)) (by omega) (by omega)
    rw [show N - ((j : ℤ) + 1) + 1 = N - j by ring] at t_step kept_step c_step d_step ⊢
    rw [show N - ((j : ℤ) + 1) + 2 = N - j + 1 by ring] at t_step kept_step d_step
    refine ⟨?_, here⟩
    rw [kept_step, here, above, t_step]
    linear_combination t (N - j) * c_step - t (N - j + 1) * d_step
intro n first held
rcases eq_or_lt_of_le (show n ≤ N + 1 by omega) with top | below
· rw [top]
  exact ‹kept (N + 1) = w (N + 1) * t (N + 1)›
· have here := (both (N - n).toNat (by omega)).1
  rwa [Int.toNat_of_nonneg (by omega), show N - (N - n) = n by ring] at here""",
    # }}}
    # {{{ scaling by powers of two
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
