import Main
import New.Reduction.Zeros.PrimeNumberTheorem

/-!
The two cited statements of `primes_and_zeros.py`, proved from the declarations they cite, and
the step between them. A reader of the Python file does not need this one.

To run it, clone https://github.com/leanprover-community/riemann-hypothesis at commit
cd181234705059a5719c24808d66945e79a23cab, run `lake exe cache get` there, and then
`lake env lean` on this file. It takes about two minutes. That uses the files the project has
published in compiled form; `lake build` in place of the cache compiles the whole proof.

The definitions below are the Python ones, copied by hand, line for line. That the copy is
faithful is read by eye. Everything after it is checked by Lean.

`level d` is the limit that the Python function of that name reads at `x = 10 ^ 9`.
-/

open Filter Finset Topology

namespace PrimesAndZeros

/-- `log_prime`: log p for a power of a prime p, and otherwise 0. -/
noncomputable def logPrime (n : ℕ) : ℝ := if IsPrimePow n then Real.log n.minFac else 0

/-- `weight`. -/
noncomputable def weight (n d : ℕ) : ℝ :=
  if n % 18480 ≠ 1 ∨ n = 1 then 0
  else if n ^ ((d - 1) / 2) % d = 1 then 0
  else if n ^ ((d - 1) / 2) % d = 0 then logPrime n else 2 * logPrime n

/-- `filtered_sum`. -/
noncomputable def filteredSum (x : ℝ) (d : ℕ) : ℝ :=
  ∑ n ∈ Icc 1 ⌊x⌋₊ with n % 18480 = 1, weight n d * (1 / n - 1 / x)

/-- `level`: the number at which `filtered_sum(x) - log(x)/3840` settles. -/
noncomputable def level (d : ℕ) : ℝ :=
  limUnder atTop fun x : ℝ ↦ filteredSum x d - Real.log x / 3840

/-- `excess`. -/
noncomputable def excess (x : ℝ) (d : ℕ) : ℝ := filteredSum x d - Real.log x / 3840 - level d

lemma totient_step : Nat.totient 18480 = 3840 := by decide +kernel

lemma weight_eq (n d : ℕ) [hd : Fact d.Prime] (hd2 : d % 2 = 1) :
    weight n d = New.lambdaKResidueClass d 18480 n := by
  have hcast : (n : ZMod 18480) = 1 ↔ n % 18480 = 1 := by
    rw [← Nat.cast_one, ZMod.natCast_eq_natCast_iff]; rfl
  unfold New.lambdaKResidueClass
  rw [New.chiK_eq_legendreSym]
  by_cases h1 : n % 18480 = 1
  swap
  · have : ArithmeticFunction.vonMangoldt.residueClass (1 : ZMod 18480) n = 0 := by
      simp [ArithmeticFunction.vonMangoldt.residueClass, Set.indicator, hcast, h1]
    simp [weight, h1, this]
  have hr : ArithmeticFunction.vonMangoldt.residueClass (1 : ZMod 18480) n = logPrime n := by
    simp [ArithmeticFunction.vonMangoldt.residueClass, Set.indicator, hcast, h1, logPrime,
      ArithmeticFunction.vonMangoldt_apply]
  rw [hr]
  by_cases hn : n = 1
  · subst hn; simp [weight, logPrime]
  have heuler : ((legendreSym d n : ℤ) : ZMod d) = (n : ZMod d) ^ ((d - 1) / 2) := by
    have := legendreSym.eq_pow d n
    rw [show d / 2 = (d - 1) / 2 by omega] at this
    simpa using this
  have hd3 : 2 < d := by have := hd.out.two_le; omega
  have hmod (a : ℕ) (ha : a < d) :
      n ^ ((d - 1) / 2) % d = a ↔ ((legendreSym d n : ℤ) : ZMod d) = (a : ZMod d) := by
    rw [heuler, ← Nat.cast_pow, ZMod.natCast_eq_natCast_iff, Nat.ModEq, Nat.mod_eq_of_lt ha]
  have hne : (-1 : ZMod d) ≠ 1 := by
    have : Fact (2 < d) := ⟨hd3⟩
    exact ZMod.neg_one_ne_one
  have hw : weight n d = if n ^ ((d - 1) / 2) % d = 1 then 0
      else if n ^ ((d - 1) / 2) % d = 0 then logPrime n else 2 * logPrime n := by
    simp [weight, h1, hn]
  rw [hw]
  simp only [hmod 1 (by omega), hmod 0 (by omega)]
  by_cases h0 : (((n : ℤ) : ZMod d)) = 0
  · rw [(legendreSym.eq_zero_iff d n).2 h0]; simp
  · obtain h | h := legendreSym.eq_one_or_neg_one d h0
    · rw [h]; simp
    · rw [h]; simp [hne]; ring

lemma filteredSum_eq (x : ℝ) (d : ℕ) [Fact d.Prime] (hd2 : d % 2 = 1) :
    filteredSum x d - Real.log x / 3840 =
      New.primeRemainder d 18480 x + (New.logDerivMean d 18480 1).re := by
  have hsum : filteredSum x d = New.lambdaKSum d 18480 0 x - New.lambdaKSum d 18480 1 x := by
    unfold filteredSum New.lambdaKSum
    rw [sum_filter, pow_zero, pow_one, div_one, sum_div, ← sum_sub_distrib]
    refine sum_congr rfl fun n hn ↦ ?_
    have hn0 : (n : ℝ) ≠ 0 := by have := (mem_Icc.1 hn).1; positivity
    rw [← weight_eq n d hd2]
    split_ifs with h
    · field_simp
    · simp [weight, h]
  rw [New.primeRemainder, hsum, totient_step]
  push_cast
  ring

/-- For the primes the proof allows, `excess` is the remainder that the cited declarations speak
of. In particular `level d` exists: it is the constant of those declarations. -/
lemma excess_eq (x : ℝ) (d : ℕ) [hd : Fact d.Prime] (hmod : d % 18480 = 9239) :
    excess x d = New.primeRemainder d 18480 x := by
  have hd2 : d % 2 = 1 := by omega
  have hcop : Nat.Coprime 18480 d := by
    refine Nat.Coprime.symm ((Nat.Prime.coprime_iff_not_dvd hd.out).2 fun h ↦ ?_)
    have hle := Nat.le_of_dvd (by norm_num) h
    have : d = 9239 := by omega
    subst this; revert h; decide
  have hlim : Tendsto (New.primeRemainder d 18480) atTop (𝓝 0) := by
    have h := New.eventually_abs_primeRemainder_exp_le_inv_pow (d := d) (q := 18480)
      (by omega) hcop 1
    have h' : Tendsto (fun v : ℝ ↦ New.primeRemainder d 18480 (Real.exp v)) atTop (𝓝 0) := by
      refine squeeze_zero_norm' (by simpa using h) ?_
      simpa using tendsto_inv_atTop_zero (𝕜 := ℝ)
    refine (h'.comp Real.tendsto_log_atTop).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with x hx
    simp [Real.exp_log hx]
  have hlevel : level d = (New.logDerivMean d 18480 1).re := by
    refine Tendsto.limUnder_eq ?_
    simp only [filteredSum_eq _ d hd2]
    simpa using hlim.add_const (New.logDerivMean d 18480 1).re
  rw [excess, filteredSum_eq x d hd2, hlevel]
  ring

/-- The statement of `primes_never_run_far_ahead`: the box of part 4. -/
def Box : Prop :=
  ∀ d : ℕ, d % 18480 = 9239 → d.minFac = d → ∀ eps : ℝ, eps > 0 →
    ∃ start : ℝ, ∀ x : ℝ, x ≥ start → excess x d ≤ 491552 * x ^ (-1 / 2 + eps)

/-- The statement of `riemann_hypothesis`, as Lanky prints it, with Mathlib's `riemannZeta` in
place of `zeta`. -/
def Line : Prop :=
  ∀ s : ℂ, riemannZeta s = 0 → Complex.re s > 0 → Complex.re s < 1 → Complex.re s = (1 / 2 : ℝ)

/-- `primes_never_run_far_ahead`, from `New.eventually_primeRemainder_le_mul_rpow`. -/
theorem primes_never_run_far_ahead : Box := by
  intro d hmod hfac eps heps
  have hd : Fact d.Prime := ⟨by rw [← hfac]; exact Nat.minFac_prime (by omega)⟩
  obtain ⟨start, h⟩ := eventually_atTop.1
    (New.eventually_primeRemainder_le_mul_rpow (q₀ := 18480) dvd_rfl (d := d)
      (by simpa [Nat.ModEq] using hmod) heps)
  refine ⟨start, fun x hx ↦ ?_⟩
  have := h x hx
  rw [totient_step] at this
  norm_num at this ⊢
  rwa [excess_eq x d hmod]

/-- Parts 5 and 6: the box alone gives the line, from the criterion
`New.LFunction_ne_zero_of_primeRemainder_le` and the functional equation of zeta. The deep part
of the proof is not used here. -/
theorem box_gives_line (box : Box) : Line := by
  -- part 5: no zero to the right
  have right (s : ℂ) (hs : riemannZeta s = 0) (h1 : s.re < 1) : s.re ≤ 1 / 2 := by
    by_contra! h
    obtain ⟨β, hβ, hβs⟩ := exists_between h
    have hne : s ≠ 1 := by rintro rfl; norm_num at h1
    refine New.LFunction_ne_zero_of_primeRemainder_le (q₀ := 18480) (by norm_num) (d₀ := 9239)
      (by norm_num) (by norm_num) hβ (fun d hd ↦ ?_) 1 hne hβs ?_
    · have : Fact (d : ℕ).Prime := ⟨d.2⟩
      have hmod : (d : ℕ) % 18480 = 9239 := by simpa [Nat.ModEq] using hd
      obtain ⟨start, h⟩ := box d hmod d.2.minFac_eq (β - 1 / 2) (by linarith)
      refine ⟨491552, eventually_atTop.2 ⟨start, fun x hx ↦ ?_⟩⟩
      have := h x hx
      rwa [excess_eq x d hmod, show -1 / 2 + (β - 1 / 2) = β - 1 by ring] at this
    · have := DirichletCharacter.LFunctionTrivChar_eq_mul_riemannZeta (N := 18480) hne
      rw [hs, mul_zero] at this
      exact this
  -- part 6: the mirror image
  intro s hs h0 h1
  have hmirror : riemannZeta (1 - s) = 0 := by
    rw [riemannZeta_one_sub, hs, mul_zero]
    · rintro n rfl
      have : (0 : ℝ) ≤ n := n.cast_nonneg
      simp at h0
      linarith
    · rintro rfl; norm_num at h1
  have h2 := right s hs h1
  have h3 := right (1 - s) hmirror (by simpa using h0)
  simp only [Complex.sub_re, Complex.one_re] at h3
  linarith

/-- `riemann_hypothesis`, from `riemannZeta_eq_zero_re`. -/
theorem riemann_hypothesis : Line := by
  intro s hs h0 h1
  refine riemannZeta_eq_zero_re s hs ?_ ?_
  · rintro ⟨n, rfl⟩
    norm_num at h0
    have : (0 : ℝ) ≤ n := n.cast_nonneg
    linarith
  · rintro rfl
    norm_num at h1

end PrimesAndZeros

#print axioms PrimesAndZeros.primes_never_run_far_ahead
#print axioms PrimesAndZeros.box_gives_line
#print axioms PrimesAndZeros.riemann_hypothesis
