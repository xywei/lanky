"""Every real mixed partial of log|z| satisfies Laplace's equation away from zero.

Choose log(z) or log(-z) in a neighborhood of the point. Both have real part
log|z|, and at least one is holomorphic there. In the complex multilinear
derivative each imaginary direction contributes a factor of i, so two more
contribute -1. This proves the PDE at every pair of natural orders.
"""

from __future__ import annotations

from lanky import log


def log_norm(t):
    return log(abs(t))


HARMONIC_PROOF = """obtain ⟨a, rfl⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ a by omega)
obtain ⟨b, rfl⟩ := Int.eq_ofNat_of_zero_le (show 0 ≤ b by omega)
let dirs (p q : ℕ) : Fin (p+q) → ℂ :=
  Fin.append (fun _ : Fin p => (1:ℂ)) (fun _ : Fin q => Complex.I)
let mixed (f : ℂ → ℝ) (s : ℂ) (p q : ℕ) : ℝ :=
  iteratedFDeriv ℝ (p+q) f s (dirs p q)
simp only [Int.toNat_natCast] at *
change mixed (fun t : ℂ => Real.log ‖t‖) z (a+2) b +
    mixed (fun t : ℂ => Real.log ‖t‖) z a (b+2) = 0
obtain ⟨g, hg, heq⟩ : ∃ g : ℂ → ℂ, AnalyticAt ℂ g z ∧
    (fun t : ℂ => Real.log ‖t‖) = Complex.reCLM ∘ g := by
  rcases Complex.mem_slitPlane_or_neg_mem_slitPlane nz with hp | hn
  · exact ⟨Complex.log, analyticAt_clog hp, funext (fun t => (Complex.log_re t).symm)⟩
  · refine ⟨fun t => Complex.log (-t), (analyticAt_clog hn).comp (by fun_prop), ?_⟩
    ext t
    simp [Complex.log_re]
have formula (p q : ℕ) :
    mixed (fun t : ℂ => Real.log ‖t‖) z p q =
      (Complex.I^q * iteratedFDeriv ℂ (p+q) g z (fun _ => 1)).re := by
  have smooth : ContDiffAt ℂ (↑(p+q)) g z := hg.contDiffAt
  dsimp only [mixed]
  have tower : IsScalarTower ℝ ℂ ℂ := inferInstance
  have smoothR := @ContDiffAt.restrict_scalars ℝ _ ℂ _ _ ℂ _ _ g z _ ℂ _ _ _ tower _ tower smooth
  have restricted := @ContDiffAt.restrictScalars_iteratedFDeriv ℝ ℂ _ _ _ ℂ _ _ _ tower
    ℂ _ _ _ tower z g (p+q) smooth
  rw [heq, Complex.reCLM.iteratedFDeriv_comp_left smoothR le_rfl, ← restricted]
  change (iteratedFDeriv ℂ (p+q) g z (dirs p q)).re = _
  have prod : (∏ j, dirs p q j) = Complex.I^q := by
    rw [Fin.prod_univ_add]
    simp [dirs]
  have linear := (iteratedFDeriv ℂ (p+q) g z).map_smul_univ (dirs p q) (fun _ => (1:ℂ))
  simpa [prod, smul_eq_mul] using congrArg Complex.re linear
rw [formula, formula, show a+2+b = a+(b+2) by omega]
simp [pow_add, Complex.I_sq]"""
