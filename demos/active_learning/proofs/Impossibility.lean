import demos.active_learning.proofs.Estimator
import demos.active_learning.proofs.FwdDiff
import demos.active_learning.proofs.Mixture

/-!
# Proof: with the hyperparameters only sampled, no estimator is unbiased (claim 9)

For the witness, hyperparameter-aware EPIG with posterior `twoPoint s` is
`h(s) = E₁[ψ(1 - s + s r)]`, with `ψ(x) = x log x` and `r` the likelihood ratio of the
two hypotheses (`hpEpigTrue_witness`). An estimator's expectation is a polynomial in
`s` of degree at most `M` (`Estimator.lean`), whose `k`-th difference is `0` for
`k > M`. That of `h` is positive for even `k` (`sum_hpEpigTrue_pos`, from
`FwdDiff.lean`), so the two differ at one of the `k + 1` points in `(0, 1)`.
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory Real Finset
open scoped ENNReal

noncomputable section

namespace Impossibility

/-! ## The witness and its densities -/

/-- The witness: `y`, `y*` standard normal; correlation `1/2` under `θ = 0`, none under `θ = 1`. -/
def witness : Predictive 2 1 where
  m := fun _ => 0
  v := fun _ => 1
  ms := fun _ _ => 0
  vs := fun _ _ => 1
  c := fun θ _ => if θ = 0 then 1 / 2 else 0

theorem witness_valid : witness.Valid := by
  intro θ n
  refine ⟨by simp [witness], by simp [witness], ?_⟩
  fin_cases θ <;> norm_num [witness]

/-- The density of `(y, y*)` under hypothesis `θ`. -/
def dens (θ : Fin 2) (x : ℝ × ℝ) : ℝ :=
  jointPDF witness θ 0 x.1 x.2

theorem dens_one (x : ℝ × ℝ) : dens 1 x = pdf 0 1 x.1 * pdf 0 1 x.2 := by
  simp [dens, jointPDF, witness]

theorem dens_pos (θ : Fin 2) (x : ℝ × ℝ) : 0 < dens θ x :=
  jointPDF_pos witness_valid θ 0 _ _

theorem continuous_dens (θ : Fin 2) : Continuous (dens θ) := by
  unfold dens jointPDF pdf gaussianPDFReal
  fun_prop

/-- The two hypotheses' densities differ at `(0, 0)`. -/
theorem dens_ne : dens 0 (0, 0) ≠ dens 1 (0, 0) := by
  have h0 : dens 0 (0, 0) = pdf 0 1 0 * pdf 0 (3 / 4) 0 := by
    norm_num [dens, jointPDF, witness]
  rw [h0, dens_one]
  intro h
  have h' := mul_left_cancel₀ (pdf_pos one_pos 0 0).ne' h
  have hl := congrArg Real.log h'
  rw [log_pdf_eq (by norm_num), log_pdf_eq one_pos, Real.log_one] at hl
  norm_num at hl

/-- The likelihood ratio of the first hypothesis to the second. -/
def ratio (x : ℝ × ℝ) : ℝ :=
  dens 0 x / dens 1 x

theorem ratio_pos (x : ℝ × ℝ) : 0 < ratio x :=
  div_pos (dens_pos 0 x) (dens_pos 1 x)

theorem measurable_ratio : Measurable ratio :=
  (measurable_jointPDF witness 0 0).div (measurable_jointPDF witness 1 0)

/-- The law of `(y, y*)` under the second hypothesis, with independent labels. -/
abbrev law₁ : Measure (ℝ × ℝ) :=
  law witness 1 0

/-- The first hypothesis's law has the density `ratio` with respect to the second's. -/
theorem law_zero_eq :
    law witness 0 0 = law₁.withDensity fun x => ENNReal.ofReal (ratio x) := by
  rw [law₁, law_eq_withDensity witness_valid,
    law_eq_withDensity witness_valid,
    ← withDensity_mul _ (measurable_jointPDF witness 1 0).ennreal_ofReal
      measurable_ratio.ennreal_ofReal]
  congr 1
  funext x
  change ENNReal.ofReal (dens 0 x) = ENNReal.ofReal (dens 1 x) * ENNReal.ofReal (ratio x)
  rw [← ENNReal.ofReal_mul (dens_pos 1 x).le]
  congr 1
  exact (mul_div_cancel₀ _ (dens_pos 1 x).ne').symm

/-- The two densities differ on an open, non-empty set, which has positive probability. -/
theorem law₁_ne_pos : 0 < law₁ {x | dens 0 x ≠ dens 1 x} := by
  have hvol := (isOpen_ne_fun (continuous_dens 0) (continuous_dens 1)).measure_pos volume
    ⟨(0, 0), dens_ne⟩
  have hac : (volume : Measure (ℝ × ℝ)) ≪ law₁ := by
    rw [law₁, law_eq_withDensity witness_valid]
    exact withDensity_absolutelyContinuous'
      (measurable_jointPDF witness 1 0).ennreal_ofReal.aemeasurable
      (ae_of_all _ fun x => (ENNReal.ofReal_pos.mpr (dens_pos 1 x)).ne')
  exact pos_iff_ne_zero.mpr fun h => hvol.ne' (hac h)

/-! ## Hyperparameter-aware EPIG of the witness -/

theorem posterior_twoPoint {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) : Posterior (twoPoint s) :=
  ⟨twoPoint_nonneg ⟨hs.1.le, hs.2.le⟩, by simp [Fin.sum_univ_two, twoPoint]⟩

/-- With posterior `twoPoint s`, the pointwise mutual information is `log (1 - s + s · ratio)`. -/
theorem mixturePMI_witness {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) (x : ℝ × ℝ) :
    mixturePMI (twoPoint s) witness 0 x = log (1 - s + s * ratio x) := by
  have h1 : 0 < pdf 0 1 x.1 := pdf_pos one_pos _ _
  have h2 : 0 < pdf 0 1 x.2 := pdf_pos one_pos _ _
  have hd0 := dens_pos 0 x
  have hd1 := dens_pos 1 x
  have hmix : 0 < s * dens 0 x + (1 - s) * dens 1 x := by
    have := mul_pos hs.1 hd0
    have := mul_pos (sub_pos.mpr hs.2) hd1
    linarith
  have ht0 : twoPoint s 0 = s := by simp [twoPoint]
  have ht1 : twoPoint s 1 = 1 - s := by simp [twoPoint]
  simp only [mixturePMI, Fin.sum_univ_two, ht0, ht1]
  change log (s * dens 0 x + (1 - s) * dens 1 x) - log (s * pdf 0 1 x.1 + (1 - s) * pdf 0 1 x.1)
    - log (s * pdf 0 1 x.2 + (1 - s) * pdf 0 1 x.2) = _
  rw [show s * pdf 0 1 x.1 + (1 - s) * pdf 0 1 x.1 = pdf 0 1 x.1 by ring,
    show s * pdf 0 1 x.2 + (1 - s) * pdf 0 1 x.2 = pdf 0 1 x.2 by ring, sub_sub,
    ← Real.log_mul h1.ne' h2.ne', ← dens_one, ← Real.log_div hmix.ne' hd1.ne', ratio]
  congr 1
  field_simp
  ring

/-- `ψ(1 - s + s · ratio)`, with `ψ(x) = x log x`. -/
def integrand (s : ℝ) (x : ℝ × ℝ) : ℝ :=
  psi (1 - s + s * ratio x)

/-- `integrand s = s · ratio · mixturePMI + (1 - s) · mixturePMI`, both terms integrable. -/
theorem integrand_eq {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) :
    Integrable (fun x => ratio x * mixturePMI (twoPoint s) witness 0 x) law₁ ∧
      Integrable (fun x => mixturePMI (twoPoint s) witness 0 x) law₁ ∧
      ∀ x, integrand s x = s * (ratio x * mixturePMI (twoPoint s) witness 0 x) +
        (1 - s) * mixturePMI (twoPoint s) witness 0 x := by
  have hw := posterior_twoPoint hs
  have hL0 := integrable_mixturePMI_law hw witness_valid 0 0
  rw [law_zero_eq, integrable_withDensity_iff_integrable_smul' measurable_ratio.ennreal_ofReal
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)] at hL0
  simp_rw [ENNReal.toReal_ofReal (ratio_pos _).le, smul_eq_mul] at hL0
  refine ⟨hL0, integrable_mixturePMI_law hw witness_valid 1 0, fun x => ?_⟩
  rw [integrand, psi, mixturePMI_witness hs]
  ring

theorem integrable_integrand {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) :
    Integrable (integrand s) law₁ := by
  obtain ⟨hRL, hL, heq⟩ := integrand_eq hs
  refine ((hRL.const_mul s).add (hL.const_mul (1 - s))).congr (ae_of_all _ fun x => ?_)
  exact (heq x).symm

/-- Hyperparameter-aware EPIG of the witness is `E₁[ψ(1 - s + s · ratio)]`. -/
theorem hpEpigTrue_witness {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) :
    hpEpigTrue (twoPoint s) witness = ∫ x, integrand s x ∂law₁ := by
  obtain ⟨hRL, hL, heq⟩ := integrand_eq hs
  have ht0 : twoPoint s 0 = s := by simp [twoPoint]
  have ht1 : twoPoint s 1 = 1 - s := by simp [twoPoint]
  rw [hpEpigTrue, Fin.sum_univ_one, Nat.cast_one, div_one,
    (mutualInfo_mixture_toReal _ _ (posterior_twoPoint hs) witness_valid 0).2,
    Fin.sum_univ_two, ht0, ht1, law_zero_eq,
    integral_withDensity_eq_integral_toReal_smul measurable_ratio.ennreal_ofReal
      (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  simp_rw [ENNReal.toReal_ofReal (ratio_pos _).le, smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add (hRL.const_mul s)
    (hL.const_mul (1 - s))]
  exact integral_congr_ae (ae_of_all _ fun x => (heq x).symm)

/-! ## Its differences are positive -/

/-- For even `k ≥ 2`, the `k`-th difference of hyperparameter-aware EPIG in `s` is positive. -/
theorem sum_hpEpigTrue_pos {k : ℕ} (hk : Even k) (h2 : 2 ≤ k) {δ : ℝ} (hδ : 0 < δ)
    (hkδ : ((k : ℝ) + 1) * δ < 1) :
    0 < ∑ j ∈ range (k + 1),
      (-1 : ℝ) ^ (k - j) * k.choose j * hpEpigTrue (twoPoint ((j + 1) * δ)) witness := by
  have hs : ∀ j ∈ range (k + 1), ((j : ℝ) + 1) * δ ∈ Set.Ioo (0 : ℝ) 1 := by
    intro j hj
    have hjk : (j : ℝ) ≤ k := by exact_mod_cast Nat.lt_succ_iff.mp (mem_range.mp hj)
    refine ⟨by positivity, lt_of_le_of_lt ?_ hkδ⟩
    gcongr
  -- The sum is `E₁[G]`, with `G` the `k`-th difference of the integrand.
  let G : ℝ × ℝ → ℝ := fun x =>
    ∑ j ∈ range (k + 1), (-1 : ℝ) ^ (k - j) * k.choose j * integrand ((j + 1) * δ) x
  have hGint : Integrable G law₁ :=
    integrable_finsetSum _ fun j hj => (integrable_integrand (hs j hj)).const_mul _
  have hsum : ∑ j ∈ range (k + 1),
      (-1 : ℝ) ^ (k - j) * k.choose j * hpEpigTrue (twoPoint ((j + 1) * δ)) witness =
        ∫ x, G x ∂law₁ := by
    rw [integral_finsetSum _ fun j hj => (integrable_integrand (hs j hj)).const_mul _]
    refine sum_congr rfl fun j hj => ?_
    rw [hpEpigTrue_witness (hs j hj), integral_const_mul]
  -- `G x` is the `k`-th difference of `ψ` at `1 + δ (r - 1)`, with step `δ (r - 1)`.
  have hGform : ∀ x, G x = ∑ j ∈ range (k + 1), (-1 : ℝ) ^ (k - j) * k.choose j *
      psi ((1 + δ * (ratio x - 1)) + j * (δ * (ratio x - 1))) := by
    intro x
    refine sum_congr rfl fun j _ => ?_
    rw [integrand]
    congr 2
    ring
  have hGpos : ∀ x, ratio x ≠ 1 → 0 < G x := by
    intro x hx
    have hr := ratio_pos x
    have h1 : δ < 1 := by
      have : (0 : ℝ) ≤ k * δ := by positivity
      linarith
    rw [hGform]
    refine sum_psi_pos hk h2 ?_ ?_ (mul_ne_zero hδ.ne' (sub_ne_zero.mpr hx))
    · have := mul_pos hδ hr
      linarith
    · have := mul_pos (mul_pos (by positivity : (0 : ℝ) < k + 1) hδ) hr
      have e : 1 + δ * (ratio x - 1) + k * (δ * (ratio x - 1)) =
          1 - (k + 1) * δ + (k + 1) * δ * ratio x := by ring
      rw [e]
      linarith
  have hGzero : ∀ x, ratio x = 1 → G x = 0 := by
    intro x hx
    rw [hGform, hx]
    simp [psi_one]
  have hGnn : 0 ≤ G := fun x => by
    by_cases hx : ratio x = 1
    · exact (hGzero x hx).ge
    · exact (hGpos x hx).le
  rw [hsum, integral_pos_iff_support_of_nonneg hGnn hGint]
  -- `G` is positive where the densities differ, a set of positive probability.
  refine lt_of_lt_of_le law₁_ne_pos (measure_mono fun x hx => ?_)
  rw [Function.mem_support]
  refine (hGpos x fun h => hx ?_).ne'
  exact (div_eq_one_iff_eq (dens_pos 1 x).ne').mp h

end Impossibility

open Impossibility in
/-- **Claim 9.** An estimator that sees only `M` draws of the hypothesis is biased for some `s`. -/
theorem no_unbiased_estimator : ∃ (N : ℕ) (p : Predictive 2 N), p.Valid ∧
    ∀ (M : ℕ) (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω), IsProbabilityMeasure μ →
      ∀ T : (Fin M → Fin 2) → Ω → ℝ, ∃ s ∈ Set.Ioo (0 : ℝ) 1,
        ∫ x, T x.1 x.2 ∂((hypDraws s M).prod μ) ≠ hpEpigTrue (twoPoint s) p := by
  refine ⟨1, witness, witness_valid, fun M Ω _ μ hμ T => ?_⟩
  obtain ⟨P, hPdeg, hP⟩ := exists_poly_estimator M μ T
  by_contra! hall
  -- The `k`-th difference at the points `(j + 1) δ`, `j = 0, …, k`.
  set k := 2 * (M + 1) with hk
  set δ : ℝ := 1 / (k + 2) with hδ
  have hδpos : 0 < δ := by positivity
  have hkδ : ((k : ℝ) + 1) * δ < 1 := by
    rw [hδ, mul_one_div, div_lt_one (by positivity)]
    linarith
  have hs : ∀ j ∈ range (k + 1), ((j : ℝ) + 1) * δ ∈ Set.Ioo (0 : ℝ) 1 := by
    intro j hj
    have hjk : (j : ℝ) ≤ k := by exact_mod_cast Nat.lt_succ_iff.mp (mem_range.mp hj)
    refine ⟨by positivity, lt_of_le_of_lt ?_ hkδ⟩
    gcongr
  -- For the estimator it is `0`; for hyperparameter-aware EPIG it is positive.
  have h0 : ∑ j ∈ range (k + 1),
      (-1 : ℝ) ^ (k - j) * k.choose j * hpEpigTrue (twoPoint ((j + 1) * δ)) witness = 0 := by
    rw [← sum_eval_eq_zero P (k := k) (by omega) δ]
    refine sum_congr rfl fun j hj => ?_
    rw [← hall _ (hs j hj), hP _ (hs j hj)]
  have hpos := sum_hpEpigTrue_pos (k := k) ⟨M + 1, by omega⟩ (by omega) hδpos hkδ
  linarith

end

end ActiveLearning
