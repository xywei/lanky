"""The Lean proofs of :mod:`lanky.known`, one per fact, written once.

The design idea. :mod:`lanky.known` states each library fact in Python and
cites the Mathlib lemma it is, and nothing in it is Lean: a user who reads it
reads Python. The proofs live here, in a table keyed by each fact's Python
name, and the Lean oracle reads the table for a fact of that module where it
would otherwise build its ladder (:func:`proof_of`). A user never writes or
sees this text; ``--show-lean`` shows it.

Each proof is the tactic block after ``:= by`` in the theorem lanky prints
for the fact, so it is written against the integer reading of
:mod:`lanky.lean`: a ``Nat`` is an ``Int`` with ``0 ≤ n`` among the
hypotheses, a family over ``Nat`` is a function from ``Int``, and a sum over
``Fin[n]`` is over ``Finset.Ico (0 : ℤ) n``. A proof names no hypothesis:
the names the printer gives them are its own to change, so a proof reaches
one by its statement (``‹0 ≤ n›``) or through a tactic that looks
(``assumption``, ``omega``, ``simp_all``). Nor does it rely on the order of
the parameters beyond what the statement fixes.

Every proof is screened before it is sent (:func:`lanky.audit.screen`,
as a library proof), so the table cannot end a file early, set an option
other than a step's heartbeats, declare anything, or leave a hole. And CI
proves every entry with Mathlib under the current printer
(``tests/test_known.py``), so a change to the printer that a proof does not
survive fails CI, rather than turning the library into ``tested`` without a
word.
"""

from __future__ import annotations

from typing import Any

from lanky.audit import screen

__all__ = ["MODULE", "PROOFS", "entry_name", "proof_of"]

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
    "merged_state": (
        "have parts : ∀ f : ℤ → ℝ, (∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < «end», f j)\n"
        "    = (∑ j ∈ Finset.Ico (0 : ℤ) n with start ≤ j ∧ j < middle, f j)\n"
        "      + ∑ j ∈ Finset.Ico (0 : ℤ) n with middle ≤ j ∧ j < «end», f j := by\n"
        "  intro f\n"
        "  rw [← Finset.sum_union]\n"
        "  · apply Finset.sum_congr _ (fun _ _ => rfl)\n"
        "    ext j\n"
        "    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_Ico]\n"
        "    omega\n"
        "  · rw [Finset.disjoint_filter]\n"
        "    intro j _ a b\n"
        "    omega\n"
        "have moved : ∀ (p q : ℝ) (f : ℤ → ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p) * f j)\n"
        "      = ∑ j ∈ A, Real.exp (s j - q) * f j := by\n"
        "  intro p q f A\n"
        "  rw [Finset.mul_sum]\n"
        "  refine Finset.sum_congr rfl (fun j _ => ?_)\n"
        "  rw [← mul_assoc, ← Real.exp_add]\n"
        "  congr 2\n"
        "  ring\n"
        "have moved_one : ∀ (p q : ℝ) (A : Finset ℤ),\n"
        "    Real.exp (p - q) * (∑ j ∈ A, Real.exp (s j - p)) = ∑ j ∈ A, Real.exp (s j - q) := by\n"
        "  intro p q A\n"
        "  have := moved p q (fun _ => 1) A\n"
        "  simpa only [mul_one] using this\n"
        "constructor\n"
        "· rw [‹l1 = _›, ‹l2 = _›, moved_one, moved_one, parts]\n"
        "· rw [‹O1 = _›, ‹O2 = _›, moved, moved, parts]"
    ),
    "merge_is_associative": (
        "have e : ∀ a b c : ℝ, Real.exp (b - c) * Real.exp (a - b) = Real.exp (a - c) := by\n"
        "  intro a b c\n"
        "  rw [← Real.exp_add]\n"
        "  congr 1\n"
        "  ring\n"
        "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;>\n"
        "  simp only [mul_add, ← mul_assoc, e] <;> ring"
    ),
    "merge_is_commutative": (
        "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;> ring"
    ),
    "merge_with_nothing": (
        "refine ⟨⟨rfl, ?_⟩, ?_⟩ <;> simp"
    ),
    "merged_parts": (
        "rw [Finset.mul_sum]\n"
        "refine Finset.sum_congr rfl (fun k held => ?_)\n"
        "rw [Finset.mem_Ico] at held\n"
        "have scaled : kept k = Real.exp ((-1) * peak k) * total k := by\n"
        "  apply_assumption <;> omega\n"
        "rw [scaled, ← mul_assoc, ← Real.exp_add]\n"
        "congr 2\n"
        "ring"
    ),
    "fiber_exchange": (
        "refine Finset.sum_fiberwise_of_maps_to (fun i held => ?_) _\n"
        "rw [Finset.mem_Ico] at held ⊢\n"
        "exact ⟨by omega, by simp_all⟩"
    ),
    "expand_reduction": (
        "intro i hi0 him\n"
        "have key : ∀ k : ℕ, (k : ℤ) ≤ n →\n"
        "    acc i k = ∑ j ∈ Finset.Ico (0 : ℤ) k, f i j := by\n"
        "  intro k\n"
        "  induction k with\n"
        "  | zero =>\n"
        "    intro _\n"
        "    have start : acc i 0 = 0 := by apply_assumption <;> omega\n"
        "    simpa using start\n"
        "  | succ k earlier =>\n"
        "    intro within\n"
        "    have step : acc i (k + 1) = acc i k + f i k := by\n"
        "      apply_assumption <;> omega\n"
        "    have last : Finset.Ico (0 : ℤ) ((k + 1 : ℕ) : ℤ)\n"
        "        = insert (k : ℤ) (Finset.Ico (0 : ℤ) (k : ℤ)) := by\n"
        "      ext x\n"
        "      simp only [Finset.mem_Ico, Finset.mem_insert]\n"
        "      omega\n"
        "    rw [last, Finset.sum_insert (by simp)]\n"
        "    push_cast\n"
        "    rw [step, earlier (by omega)]\n"
        "    ring\n"
        "have := key n.toNat (by omega)\n"
        "rwa [Int.toNat_of_nonneg ‹0 ≤ n›] at this"
    ),
    "strided_partition_sum": (
        "have pos : 0 < W := ‹W > 0›\n"
        "have nz := ne_of_gt pos\n"
        "have hdiv : Int.fdiv (B + W - 1) W = (B + W - 1) / W :=\n"
        "  Int.fdiv_eq_ediv_of_nonneg _ pos.le\n"
        "simp_rw [hdiv]\n"
        "rw [Finset.sum_sigma']\n"
        "refine Finset.sum_nbij' (fun j => ⟨j % W, j / W⟩)\n"
        "  (fun p => p.1 + p.2 * W) ?_ ?_ ?_ ?_ ?_\n"
        "· intro j hj\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at hj ⊢\n"
        "  refine ⟨⟨Int.emod_nonneg j nz, Int.emod_lt_of_pos j pos⟩,\n"
        "    ⟨Int.ediv_nonneg hj.1 pos.le, ?_⟩, ?_⟩\n"
        "  · apply Int.add_one_le_iff.mp\n"
        "    rw [Int.le_ediv_iff_mul_le pos, add_mul, one_mul]\n"
        "    have := Int.ediv_mul_le j nz\n"
        "    omega\n"
        "  · rw [add_comm, Int.ediv_mul_add_emod]\n"
        "    exact hj.2\n"
        "· rintro ⟨tid, k⟩ h\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at h ⊢\n"
        "  exact ⟨add_nonneg h.1.1 (mul_nonneg h.2.1.1 pos.le), h.2.2⟩\n"
        "· intro j _\n"
        "  dsimp only\n"
        "  rw [add_comm]\n"
        "  exact Int.ediv_mul_add_emod j W\n"
        "· rintro ⟨tid, k⟩ h\n"
        "  simp only [Finset.mem_sigma, Finset.mem_Ico, Finset.mem_filter] at h\n"
        "  simp only [Int.add_mul_emod_self_right, Int.emod_eq_of_lt h.1.1 h.1.2,\n"
        "    Int.add_mul_ediv_right _ _ nz, Int.ediv_eq_zero_of_lt h.1.1 h.1.2, zero_add]\n"
        "· intro j _\n"
        "  exact congrArg f (by rw [add_comm]; exact (Int.ediv_mul_add_emod j W).symm)"
    ),
    # }}}
}


def entry_name(fact: Any) -> str | None:
    """The Python name of the :mod:`lanky.known` fact ``fact`` is the claim of; ``None`` otherwise.

    A claim's fact id is ``claim:<module>.<name>@<line>``, with the module
    its file's path gives it (:func:`lanky.check.module_name`), so a claim
    of a user's own named like an entry, ``log_of_a_power`` in ``mine.py``,
    is not one, and gets the ladder.
    """
    if getattr(fact, "kind", None) != "claim":
        return None
    owner = getattr(fact, "owner", None)
    identifier = getattr(fact, "id", None)
    if not isinstance(owner, str) or not isinstance(identifier, str):
        return None
    if not identifier.startswith(f"claim:{MODULE}.{owner}@"):
        return None
    return owner if owner in PROOFS else None


def proof_of(fact: Any) -> str | None:
    """The table's Lean proof of ``fact``, if it is a fact of :mod:`lanky.known`.

    Raises:
        ValueError: If the table's proof does not pass the screen, which a
            change to the table, never a user, can cause; the oracle declines
            the fact with the reason.
    """
    name = entry_name(fact)
    if name is None:
        return None
    proof = PROOFS[name]
    refused = screen(proof, library=True)
    if refused is not None:
        raise ValueError(f"lanky.known's Lean proof of {name} is refused: {refused}")
    return proof
