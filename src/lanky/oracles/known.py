"""Pre-proved Lean tactic proofs for :mod:`lanky.known` and registered lemma libraries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from lanky.audit import screen
from lanky.definitions import named
from lanky.plugins import registry

if TYPE_CHECKING:
    from lanky.ledger import Fact
    from lanky.proof_ir.types import Certificate, Obligation

__all__ = [
    "MODULE",
    "PROOFS",
    "KnownOracle",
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
    "rest_of_a_series": """have shrinks :=
  ‹∀ k : Int, 0 ≤ k → k < terms → k ≥ kept → |term (k + 1)| ≤ q * |term k|›
have room : 0 < 1 - q := by linarith [‹q < 1›]
have sizes : ∀ m : ℕ, kept + m ≤ terms →
    (1 - q) * ∑ k ∈ Finset.Ico kept (kept + m), |term k| + |term (kept + m)| ≤ |term kept| := by
  intro m
  induction m with
  | zero => simp
  | succ m earlier =>
    intro within
    push_cast at within ⊢
    have last : Finset.Ico kept (kept + (m + 1))
        = insert (kept + m : ℤ) (Finset.Ico kept (kept + m)) := by
      ext k
      simp only [Finset.mem_Ico, Finset.mem_insert]
      omega
    rw [last, Finset.sum_insert (by simp), ← add_assoc]
    linarith [earlier (by omega), shrinks (kept + m) (by omega) (by omega) (by omega)]
have all_of_them := sizes (terms - kept).toNat (by omega)
rw [Int.toNat_of_nonneg (by omega), add_sub_cancel] at all_of_them
rw [← Finset.Ico_union_Ico_eq_Ico ‹0 ≤ kept› ‹kept ≤ terms›,
  Finset.sum_union (Finset.Ico_disjoint_Ico_consecutive _ _ _), add_sub_cancel_left]
have split := mul_le_mul_of_nonneg_left
  (Finset.abs_sum_le_sum_abs term (Finset.Ico kept terms)) room.le
linarith [abs_nonneg (term terms)]""",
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
    "downward_recurrence_rounding": """have exact_step := ‹∀ n : Int, 0 ≤ n → n < N →
  y n = g n + a (n + 1) * y (n + 1) - b (n + 1) * y (n + 2)›
have rounded := ‹∀ n : Int, 0 ≤ n → n < N →
  |c n - (g n + a (n + 1) * c (n + 1) - b (n + 1) * c (n + 2))| ≤ eps * size n›
have up := ‹∀ n : Int, 0 ≤ n → n < N → v (n + 2) = a (n + 1) * v (n + 1) - b n * v n›
have so_far : ∀ k : ℕ, (k : ℤ) ≤ N →
    |c 0 - y 0 - (v (k + 1) * (c k - y k) - b k * v k * (c (k + 1) - y (k + 1)))|
      ≤ eps * ∑ n ∈ Finset.Ico (0 : ℤ) k, |v (n + 1)| * size n := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [‹v 0 = 0›, ‹v 1 = 1›]
  | succ k earlier =>
    intro within
    push_cast at within ⊢
    have last : Finset.Ico (0 : ℤ) (k + 1) = insert (k : ℤ) (Finset.Ico (0 : ℤ) k) := by
      ext n
      simp only [Finset.mem_Ico, Finset.mem_insert]
      omega
    rw [last, Finset.sum_insert (by simp), show (k : ℤ) + 1 + 1 = k + 2 by ring,
      up k (by omega) (by omega)]
    have made : |v (k + 1) * (c k - (g k + a (k + 1) * c (k + 1) - b (k + 1) * c (k + 2)))|
        ≤ |v (k + 1)| * (eps * size k) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (rounded k (by omega) (by omega)) (abs_nonneg _)
    have both := (abs_add_le _ _).trans (add_le_add (earlier (by omega)) made)
    rw [exact_step k (by omega) (by omega)] at both
    calc _ = _ := by congr 1; ring
      _ ≤ _ := both
      _ = _ := by ring
have whole := so_far N.toNat (by omega)
rw [Int.toNat_of_nonneg ‹0 ≤ N›] at whole
simpa [‹c N = y N›, ‹c (N + 1) = y (N + 1)›] using whole""",
    "downward_recurrence_divisor": """have computed :=
  ‹∀ n : Int, 0 ≤ n → n < N → t n = a (n + 1) * t (n + 1) - b (n + 1) * t (n + 2)›
have steps :=
  ‹∀ n : Int, 0 ≤ n → n < N → |a (n + 1)| ≥ A (n + 1) ∧ |b (n + 1)| ≤ B (n + 1)›
have lowest :=
  ‹∀ n : Int, 0 ≤ n → n < N → low n ≤ A (n + 1) * low (n + 1) - B (n + 1) * low (n + 2)›
have positive := ‹∀ n : Int, 0 ≤ n → n < N → low n > 0›
have both : ∀ j : ℕ, (j : ℤ) ≤ N → 0 < low (N - j) ∧ low (N - j) ≤ |t (N - j)| ∧
    |t (N - j + 1)| * low (N - j) ≤ |t (N - j)| * low (N - j + 1) := by
  intro j
  induction j with
  | zero =>
    intro _
    simp [‹t N = 1›, ‹t (N + 1) = 0›, ‹low N = 1›, ‹low (N + 1) = 0›]
  | succ j earlier =>
    intro within
    push_cast at within ⊢
    obtain ⟨some, here, ratio⟩ := earlier (by omega)
    have t_step := computed (N - (j + 1)) (by omega) (by omega)
    obtain ⟨a_large, b_small⟩ := steps (N - (j + 1)) (by omega) (by omega)
    have low_step := lowest (N - (j + 1)) (by omega) (by omega)
    have next := positive (N - (j + 1)) (by omega) (by omega)
    rw [show N - ((j : ℤ) + 1) + 1 = N - j by ring] at t_step a_large b_small low_step ⊢
    rw [show N - ((j : ℤ) + 1) + 2 = N - j + 1 by ring] at t_step low_step
    have size : A (N - j) * |t (N - j)| - B (N - j) * |t (N - j + 1)| ≤ |t (N - (j + 1))| := by
      rw [t_step]
      refine le_trans ?_ (abs_sub_abs_le_abs_sub _ _)
      rw [abs_mul, abs_mul]
      exact sub_le_sub (mul_le_mul_of_nonneg_right a_large (abs_nonneg _))
        (mul_le_mul_of_nonneg_right b_small (abs_nonneg _))
    have grows : |t (N - j)| * low (N - (j + 1)) ≤ |t (N - (j + 1))| * low (N - j) := by
      have first := mul_le_mul_of_nonneg_right size some.le
      have second := mul_le_mul_of_nonneg_left ratio ((abs_nonneg _).trans b_small)
      have third := mul_le_mul_of_nonneg_left low_step (abs_nonneg (t (N - j)))
      linarith
    refine ⟨next, le_of_mul_le_mul_right ?_ some, grows⟩
    linarith [mul_le_mul_of_nonneg_right here next.le]
intro n first held
have here := (both (N - n).toNat (by omega)).2.1
rwa [Int.toNat_of_nonneg (by omega), show N - (N - n) = n by ring] at here""",
    "downward_recurrence_rounding_all": """intro m hm0 hmN
obtain ⟨⟨v_zero, v_one⟩, v_up⟩ := rises m hm0 hmN
have so_far : ∀ k : ℕ, m + (k : ℤ) ≤ N →
    |c m - y m - (v m (m + k + 1) * (c (m + k) - y (m + k))
      - b (m + k) * v m (m + k) * (c (m + k + 1) - y (m + k + 1)))|
      ≤ eps * ∑ n ∈ Finset.Ico m (m + k), |v m (n + 1)| * size n := by
  intro k
  induction k with
  | zero =>
    intro _
    simp [v_zero, v_one]
  | succ k earlier =>
    intro within
    push_cast at within ⊢
    have last : Finset.Ico m (m + (k + 1)) = insert (m + k : ℤ) (Finset.Ico m (m + k)) := by
      ext n
      simp only [Finset.mem_Ico, Finset.mem_insert]
      omega
    rw [last, Finset.sum_insert (by simp)]
    have step_v := v_up (m + k) (by omega) (by omega) (by omega)
    have step_r := rounded (m + k) (by omega) (by omega)
    have step_e := exact (m + k) (by omega) (by omega)
    have made : |v m (m + k + 1) * (c (m + k) - (g (m + k) + a (m + k + 1) * c (m + k + 1)
        - b (m + k + 1) * c (m + k + 2)))| ≤ |v m (m + k + 1)| * (eps * size (m + k)) := by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left step_r (abs_nonneg _)
    have both := (abs_add_le _ _).trans (add_le_add (earlier (by omega)) made)
    rw [step_e] at both
    have heq1 : m + ((k : ℤ) + 1) + 1 = m + k + 2 := by ring
    have heq2 : m + ((k : ℤ) + 1) = m + k + 1 := by ring
    rw [heq1, heq2, step_v]
    calc _ = _ := by congr 1; ring
      _ ≤ _ := both
      _ = _ := by ring
have whole := so_far (N - m).toNat (by omega)
rw [Int.toNat_of_nonneg (by omega), show m + (N - m) = N by ring] at whole
have filt : (Finset.Ico (0 : ℤ) N).filter (fun n => n ≥ m) = Finset.Ico m N := by
  ext n
  simp only [Finset.mem_filter, Finset.mem_Ico]
  omega
rw [filt]
simpa [starts_1, starts_2] using whole""",
    "quotient_perturbation_bound": """have b_pos : 0 < |b| := lt_of_lt_of_le positive away
have b_ne : b ≠ 0 := abs_pos.mp b_pos
have gap_pos : 0 < b_min - db := sub_pos.mpr den_safe
have bhat_low : b_min - db ≤ |b_hat| := by
  have h := abs_sub_abs_le_abs_sub b b_hat
  rw [abs_sub_comm] at h
  linarith
have bhat_pos : 0 < |b_hat| := lt_of_lt_of_le gap_pos bhat_low
have bhat_ne : b_hat ≠ 0 := abs_pos.mp bhat_pos
have id_eq : a_hat / b_hat - a / b = ((a_hat - a) - (a / b) * (b_hat - b)) / b_hat := by
  field_simp
  ring
rw [id_eq, abs_div]
have num_le : |(a_hat - a) - (a / b) * (b_hat - b)| ≤ da + |a / b| * db := by
  calc |(a_hat - a) - (a / b) * (b_hat - b)|
      ≤ |a_hat - a| + |(a / b) * (b_hat - b)| := abs_sub _ _
    _ = |a_hat - a| + |a / b| * |b_hat - b| := by rw [abs_mul]
    _ ≤ da + |a / b| * db :=
      add_le_add num_err (mul_le_mul_of_nonneg_left den_err (abs_nonneg _))
have num_nn : 0 ≤ da + |a / b| * db :=
  add_nonneg ((abs_nonneg _).trans num_err)
    (mul_nonneg (abs_nonneg _) ((abs_nonneg _).trans den_err))
exact div_le_div₀ num_nn num_le gap_pos bhat_low""",
    # }}}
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


class KnownOracle:
    """Peer oracle matching obligations against registered lemma libraries and release receipts."""

    name = "known"

    def trust_class(self) -> str:
        """Release-receipt-backed library proofs carry kernel evidence."""
        return "kernel"

    def availability(self) -> tuple[bool, str]:
        """Always available (uses registered lemma libraries and shipped release receipts)."""
        return True, "registered lemma libraries"

    def prove_obligation(
        self,
        obligation: Obligation,
        /,
        *,
        fact: Fact | None = None,
        lean_oracle: Any = None,
    ) -> Certificate:
        """Resolve ``obligation`` against registered :class:`~lanky.plugins.LemmaLibrary` entries.

        Emits ``evidence_tier="lean-proved"`` only when backed by a matching shipped
        release receipt or verified by ``lean_oracle``. When a screened tactic exists
        in a library without a verified receipt or live Lean check, returns
        ``status="unproved"`` with the :class:`~lanky.proof_ir.LemmaRef` attached.
        """
        from lanky.ir.pretty import render
        from lanky.ledger import Fact as LedgerFact
        from lanky.ledger import Status
        from lanky.proof_ir.lower import obligation_to_term
        from lanky.proof_ir.types import Certificate, Discharge, LemmaRef

        candidate = fact
        if candidate is None:
            term = obligation_to_term(obligation)
            owner = ""
            if obligation.origin is not None:
                owner = str(
                    obligation.origin.detail.get("owner")
                    or obligation.origin.detail.get("name")
                    or ""
                )
            if not owner and obligation.id.startswith("claim:"):
                head = obligation.id.removeprefix("claim:").split("@", 1)[0]
                owner = head.rsplit(".", 1)[-1]
            candidate = LedgerFact(
                id=obligation.id,
                kind="claim",
                statement=render(term),
                term=term,
                owner=owner,
            )

        registry.load_entry_points()
        matched_lib: Any = None
        script: str | None = None
        for library in registry.lemma_libraries:
            found = library.proof_of(candidate)
            if found is None:
                continue
            refused = screen(found, library=True)
            if refused is not None:
                return Certificate(
                    obligation_id=obligation.id,
                    status="declined",
                    evidence_tier=None,
                    proof=None,
                    backend=self.name,
                    metadata={
                        "obligation_digest": obligation.digest(),
                        "reason": f"library proof refused by audit screen: {refused}",
                    },
                )
            matched_lib = library
            script = found
            break

        if script is None:
            return Certificate(
                obligation_id=obligation.id,
                status="declined",
                evidence_tier=None,
                proof=None,
                backend=self.name,
                metadata={
                    "obligation_digest": obligation.digest(),
                    "reason": "no matching lemma in registered libraries",
                },
            )

        lib_name = str(getattr(matched_lib, "name", "known"))
        module = str(getattr(matched_lib, "module", MODULE))
        citation = candidate.owner or obligation.id
        lemma_node = Discharge(
            justification=LemmaRef(
                citation=citation,
                bindings={},
                module=module,
                fact_id=candidate.id,
            ),
            goal=obligation.goal,
            origin=obligation.origin,
        )

        base_unproved = Certificate(
            obligation_id=obligation.id,
            status="unproved",
            evidence_tier=None,
            proof=lemma_node,
            backend=self.name,
            metadata={"obligation_digest": obligation.digest(), "library": lib_name},
        )

        if lean_oracle is not None:
            proved = lean_oracle.establish(candidate)
            if proved is not None and proved.status in (Status.PROVED, Status.CERTIFIED):
                from lanky.backends.lean.witness import mint_witness_from_verified_oracle
                from lanky.proof_ir.lattice import upgrade_to_lean_proved

                witness = mint_witness_from_verified_oracle(
                    str(proved.provenance.get("lean_source") or f"-- {citation}: {script}"),
                    lean_version=proved.provenance.get("lean_version"),
                    axioms=tuple(proved.provenance.get("axioms") or ()),
                    obligation_digest=obligation.digest(),
                    theorem_name=citation,
                )
                return upgrade_to_lean_proved(
                    base_unproved,
                    witness,
                    proof=lemma_node,
                    backend=self.name,
                    extra_metadata={
                        "obligation_digest": obligation.digest(),
                        "library": lib_name,
                        "verified_by": getattr(lean_oracle, "name", "lean"),
                        "tactic": script,
                    },
                )

        from lanky.backends.lean.witness import mint_release_receipt_witness
        from lanky.oracles.release import refusal as release_refusal
        from lanky.proof_ir.lattice import upgrade_to_lean_proved

        why = release_refusal(candidate)
        if why is None:
            receipt_witness = mint_release_receipt_witness(
                candidate, obligation_digest=obligation.digest()
            )
            if receipt_witness is not None:
                return upgrade_to_lean_proved(
                    base_unproved,
                    receipt_witness,
                    proof=lemma_node,
                    backend=self.name,
                    extra_metadata={
                        "obligation_digest": obligation.digest(),
                        "library": lib_name,
                        "proved_at_release": True,
                        "tactic": script,
                    },
                )

        return Certificate(
            obligation_id=obligation.id,
            status="unproved",
            evidence_tier=None,
            proof=lemma_node,
            backend=self.name,
            metadata={
                "obligation_digest": obligation.digest(),
                "library": lib_name,
                "screened_tactic": script,
                "reason": why,
            },
        )
