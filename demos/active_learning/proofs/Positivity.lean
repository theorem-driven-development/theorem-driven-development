import demos.active_learning.proofs.Decomposition

/-!
# Proof: θ-averaged EPIG can be `0` where hyperparameter-aware EPIG is positive (claim 8)

The mixture's `I(y; y*_n)` is positive when `y` and `y*_n` are correlated under the
mixture (`mutualInfo_mixture_pos`). In the witness, `y` and `y*` are independent under
each of two hypotheses, with means `-1` under one and `1` under the other: `y` says
which hypothesis holds, and that predicts `y*`.
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory InformationTheory

noncomputable section

variable {K N : ℕ}

/-- A pair with `E[y y*] ≠ E[y] E[y*]` has nonzero mutual information. -/
theorem mutualInfo_ne_zero_of_moments {M : Measure (ℝ × ℝ)} [IsFiniteMeasure M]
    (h : ∫ x, x.1 * x.2 ∂M ≠ (∫ x, x.1 ∂M) * ∫ x, x.2 ∂M) : mutualInfo M ≠ 0 := by
  intro h0
  have hM : M = (M.map Prod.fst).prod (M.map Prod.snd) := klDiv_eq_zero_iff.1 h0
  apply h
  calc ∫ x, x.1 * x.2 ∂M
      = ∫ x, x.1 * x.2 ∂((M.map Prod.fst).prod (M.map Prod.snd)) :=
        congrArg (fun μ : Measure (ℝ × ℝ) => ∫ x, x.1 * x.2 ∂μ) hM
    _ = (∫ x, x ∂(M.map Prod.fst)) * ∫ y, y ∂(M.map Prod.snd) :=
        integral_prod_mul (fun x : ℝ => x) (fun y : ℝ => y)
    _ = (∫ x, x.1 ∂M) * ∫ x, x.2 ∂M := by
        rw [integral_map (f := fun x : ℝ => x) measurable_fst.aemeasurable
            aestronglyMeasurable_id,
          integral_map (f := fun y : ℝ => y) measurable_snd.aemeasurable
            aestronglyMeasurable_id]

/-- The mixture's `I(y; y*_n)` is positive when `E[y y*_n] ≠ E[y] E[y*_n]` under the mixture. -/
theorem mutualInfo_mixture_pos {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N)
    (h : ∑ θ, w θ * (p.c θ n + p.m θ * p.ms θ n) ≠
      (∑ θ, w θ * p.m θ) * ∑ θ, w θ * p.ms θ n) :
    0 < (mutualInfo (mixture w p n)).toReal := by
  have := isProbabilityMeasure_mixture hw p n
  refine ENNReal.toReal_pos (mutualInfo_ne_zero_of_moments ?_)
    (mutualInfo_mixture_toReal w p hw hp n).1
  have h12 : ∀ θ, Integrable (fun x : ℝ × ℝ => x.1 * x.2) (law p θ n) := fun θ =>
    (memLp_fst_law hp θ n).integrable_mul (memLp_snd_law hp θ n)
  have h1 : ∀ θ, Integrable (fun x : ℝ × ℝ => x.1) (law p θ n) := fun θ =>
    (memLp_fst_law hp θ n).integrable one_le_two
  have h2 : ∀ θ, Integrable (fun x : ℝ × ℝ => x.2) (law p θ n) := fun θ =>
    (memLp_snd_law hp θ n).integrable one_le_two
  rw [integral_mixture hw p n h12, integral_mixture hw p n h1, integral_mixture hw p n h2]
  simpa only [integral_mul_law hp, integral_fst_law hp, integral_snd_law hp] using h

/-- The witness's posterior: weight `½` on each of two hypotheses. -/
def halves : Fin 2 → ℝ := fun _ => 1 / 2

/-- The witness: `y` and `y*` independent with variance `1`, both with mean `-1` or `1` by `θ`. -/
def shifted : Predictive 2 1 where
  m := ![-1, 1]
  v := fun _ => 1
  ms := fun θ _ => ![-1, 1] θ
  vs := fun _ _ => 1
  c := fun _ _ => 0

/-- **Claim 8.** θ-averaged EPIG can be `0` where hyperparameter-aware EPIG is positive. -/
theorem thetaAveraged_zero_hpEpigTrue_pos : ∃ (K N : ℕ) (w : Fin K → ℝ) (p : Predictive K N),
    Posterior w ∧ p.Valid ∧ thetaAveraged w p = 0 ∧ 0 < hpEpigTrue w p := by
  have hw : Posterior halves :=
    ⟨fun _ => by norm_num [halves], by norm_num [halves, Fin.sum_univ_two]⟩
  have hp : shifted.Valid := fun _ _ => by norm_num [shifted]
  refine ⟨2, 1, halves, shifted, hw, hp, ?_, ?_⟩
  · simp only [thetaAveraged, epig_eq _ hp]
    simp [shifted]
  · simp only [hpEpigTrue, Fin.sum_univ_one, Nat.cast_one, div_one]
    exact mutualInfo_mixture_pos hw hp 0 (by norm_num [halves, shifted, Fin.sum_univ_two])

end

end ActiveLearning
