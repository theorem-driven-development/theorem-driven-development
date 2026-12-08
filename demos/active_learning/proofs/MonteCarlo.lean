import demos.active_learning.proofs.Mixture
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.StrongLaw

/-!
# Proof: Monte Carlo converges to normal noise, and its score is unbiased (claim 7)

An expectation under the empirical noise is the mean over the draws
(`integral_empirical`), so it converges by the strong law of large numbers
(`convergesToNormal_empirical`). The score with the empirical noise is the mean of
`sample` over the draws (`score_empirical`): independent copies with a finite second
moment and expectation `score normal`, hence unbiased with variance `Var[sample] / M`.
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory Filter Real
open scoped ENNReal Topology

noncomputable section

variable {K N : ℕ}

/-! ## The draws, and the strong law -/

/-- An expectation under the empirical noise is the mean over the draws. -/
theorem integral_empirical (M : ℕ) (z : ℕ → ℝ × ℝ) (f : ℝ × ℝ → ℝ) :
    ∫ x, f x ∂(empirical M z) = (∑ k ∈ Finset.range M, f (z k)) / M := by
  rw [empirical, integral_smul_measure,
    integral_finsetSum_measure fun k _ => integrable_dirac (by simp)]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul]
  rw [inv_mul_eq_div]

instance : IsProbabilityMeasure draws := by
  unfold draws
  infer_instance

/-- Each draw has the law of normal noise. -/
theorem measurePreserving_draw (k : ℕ) :
    MeasurePreserving (fun z : ℕ → ℝ × ℝ => z k) draws normal :=
  measurePreserving_eval_infinitePi (fun _ : ℕ => normal) k

/-- The expectation of a function of one draw. -/
theorem integral_draw (k : ℕ) {f : ℝ × ℝ → ℝ} (hf : AEStronglyMeasurable f normal) :
    ∫ z, f (z k) ∂draws = ∫ x, f x ∂normal := by
  have h := integral_map (μ := draws) (f := f) (measurable_pi_apply k).aemeasurable
    (by rw [(measurePreserving_draw k).map_eq]; exact hf)
  rw [(measurePreserving_draw k).map_eq] at h
  exact h.symm

/-- Functions of different draws are independent. -/
theorem indepFun_draws {f : ℝ × ℝ → ℝ} (hf : Measurable f) {i j : ℕ} (hij : i ≠ j) :
    (fun z : ℕ → ℝ × ℝ => f (z i)) ⟂ᵢ[draws] fun z => f (z j) :=
  (iIndepFun_infinitePi (P := fun _ : ℕ => normal) (X := fun _ => f) fun _ => hf).indepFun hij

/-- **Claim 7.** The empirical noise of independent draws converges to normal noise. -/
theorem convergesToNormal_empirical : ConvergesToNormal draws empirical := by
  rintro f hf ⟨A, B, hAB⟩
  have hfi : Integrable f normal :=
    (standardised_normal.integrable_bound A B).mono' hf.aestronglyMeasurable
      (ae_of_all _ fun z => (Real.norm_eq_abs _).trans_le (hAB z))
  let X : ℕ → (ℕ → ℝ × ℝ) → ℝ := fun k z => f (z k)
  have hX : ∀ k, draws.map (X k) = normal.map f := fun k => by
    rw [show X k = f ∘ fun z => z k from rfl,
      ← Measure.map_map hf.measurable (measurable_pi_apply k), (measurePreserving_draw k).map_eq]
  have hint : Integrable (X 0) draws := (measurePreserving_draw 0).integrable_comp_of_integrable hfi
  have hident : ∀ i, IdentDistrib (X i) (X 0) draws draws := fun i =>
    ⟨(hf.measurable.comp (measurable_pi_apply i)).aemeasurable,
      (hf.measurable.comp (measurable_pi_apply 0)).aemeasurable, by rw [hX, hX]⟩
  have hmean : ∫ z, X 0 z ∂draws = ∫ x, f x ∂normal := integral_draw 0 hf.aestronglyMeasurable
  filter_upwards [strong_law_ae_real X hint (fun i j hij => indepFun_draws hf.measurable hij)
    hident] with z hz
  simp only [integral_empirical]
  rw [← hmean]
  exact hz

/-! ## The score with the empirical noise -/

/-- One draw's estimate: the score with all the noise at `x`. -/
def sample (w : Fin K → ℝ) (p : Predictive K N) (x : ℝ × ℝ) : ℝ :=
  (∑ n, ∑ θ, w θ * mixturePMI w p n (point p θ n x)) / N

/-- The score with the empirical noise is the mean of the draws' estimates. -/
theorem score_empirical (w : Fin K → ℝ) (p : Predictive K N) (M : ℕ) (z : ℕ → ℝ × ℝ) :
    score (empirical M z) w p = (∑ k ∈ Finset.range M, sample w p (z k)) / M := by
  simp only [score, sample, integral_empirical, mul_div_assoc', ← Finset.sum_div,
    Finset.mul_sum]
  rw [div_right_comm]
  congr 2
  exact (Finset.sum_congr rfl fun n _ => Finset.sum_comm).trans Finset.sum_comm

/-- `z²` has a finite second moment under `N(0, 1)`: its fourth moment is finite. -/
theorem memLp_sq_gaussianReal : MemLp (fun x : ℝ => x ^ 2) 2 (gaussianReal 0 1) := by
  have h4 : Integrable (fun x : ℝ => ‖id x‖ ^ 4) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal' ((4 : ℕ) : ℝ≥0∞) (by simp)).integrable_norm_pow'
  rw [memLp_two_iff_integrable_sq (by fun_prop)]
  refine h4.congr (ae_of_all _ fun x => ?_)
  simp only [id, Real.norm_eq_abs]
  rw [← pow_mul, Even.pow_abs (by decide)]

/-- At `point θ z`, `mixturePMI` has a finite second moment under normal noise. -/
theorem memLp_mixturePMI {w : Fin K → ℝ} {p : Predictive K N} (hw : Posterior w)
    (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    MemLp (fun z => mixturePMI w p n (point p θ n z)) 2 normal := by
  obtain ⟨A, B, hAB⟩ := (quad_mixturePMI hw hp n).comp_point p θ n
  have hq : MemLp (fun z : ℝ × ℝ => A + B * (z.1 ^ 2 + z.2 ^ 2)) 2 normal :=
    (memLp_const A).add (((memLp_sq_gaussianReal.comp_fst _).add
      (memLp_sq_gaussianReal.comp_snd _)).const_mul B)
  exact hq.mono' ((continuous_mixturePMI hw hp n).comp
    (continuous_point p θ n)).aestronglyMeasurable
    (ae_of_all _ fun z => (Real.norm_eq_abs _).trans_le (hAB z))

theorem memLp_sample {w : Fin K → ℝ} {p : Predictive K N} (hw : Posterior w) (hp : p.Valid) :
    MemLp (sample w p) 2 normal := by
  have h : sample w p = fun x =>
      (N : ℝ)⁻¹ * ∑ n, ∑ θ, w θ * mixturePMI w p n (point p θ n x) :=
    funext fun x => by rw [sample, div_eq_inv_mul]
  rw [h]
  exact (memLp_finsetSum _ fun n _ => memLp_finsetSum _ fun θ _ =>
    (memLp_mixturePMI hw hp θ n).const_mul (w θ)).const_mul _

/-- The expectation of one draw's estimate is the score with normal noise. -/
theorem integral_sample {w : Fin K → ℝ} {p : Predictive K N} (hw : Posterior w)
    (hp : p.Valid) : ∫ x, sample w p x ∂normal = score normal w p := by
  have hi : ∀ n θ, Integrable (fun z => w θ * mixturePMI w p n (point p θ n z)) normal :=
    fun n θ => (integrable_mixturePMI standardised_normal hw hp θ n).const_mul _
  simp only [sample, score]
  rw [integral_div, integral_finsetSum _ fun n _ => integrable_finsetSum _ fun θ _ => hi n θ]
  congr 1
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [integral_finsetSum _ fun θ _ => hi n θ]
  exact Finset.sum_congr rfl fun θ _ => integral_const_mul _ _

/-- **Claim 7.** The score with `M > 0` draws is unbiased, with variance `Var[sample] / M`. -/
theorem monteCarlo_unbiased (w : Fin K → ℝ) (p : Predictive K N) (hw : Posterior w)
    (hp : p.Valid) :
    (∀ M, 0 < M → MemLp (fun z => score (empirical M z) w p) 2 draws ∧
      ∫ z, score (empirical M z) w p ∂draws = hpEpigTrue w p) ∧
    ∃ C, ∀ M, 0 < M → variance (fun z => score (empirical M z) w p) draws ≤ C / M := by
  have hS := memLp_sample hw hp
  -- The estimate of draw `k`, as a function of all the draws.
  let X : ℕ → (ℕ → ℝ × ℝ) → ℝ := fun k z => sample w p (z k)
  have hX : ∀ k, MemLp (X k) 2 draws := fun k =>
    hS.comp_measurePreserving (measurePreserving_draw k)
  have hscore : ∀ M : ℕ, (fun z => score (empirical M z) w p) =
      fun z => (M : ℝ)⁻¹ * (∑ k ∈ Finset.range M, X k) z := fun M => funext fun z => by
    rw [score_empirical, Finset.sum_apply, div_eq_inv_mul]
  have hsum : ∀ M : ℕ, MemLp (∑ k ∈ Finset.range M, X k) 2 draws := fun M =>
    memLp_finsetSum' _ fun k _ => hX k
  refine ⟨fun M hM => ⟨by rw [hscore]; exact (hsum M).const_mul _, ?_⟩,
    variance (sample w p) normal, fun M hM => le_of_eq ?_⟩
  · have hM' : (M : ℝ) ≠ 0 := by positivity
    have hk : ∀ k, ∫ z, X k z ∂draws = score normal w p := fun k =>
      (integral_draw k hS.aestronglyMeasurable).trans (integral_sample hw hp)
    rw [hscore, integral_const_mul]
    simp only [Finset.sum_apply]
    rw [integral_finsetSum _ fun k _ => (hX k).integrable one_le_two]
    simp only [hk, Finset.sum_const, Finset.card_range, nsmul_eq_mul,
      (score_normal w p hw hp).2]
    field_simp
  · have hM' : (M : ℝ) ≠ 0 := by positivity
    have hk : ∀ k, variance (X k) draws = variance (sample w p) normal := fun k =>
      (measurePreserving_draw k).variance_fun_comp hS.aestronglyMeasurable.aemeasurable
    have hm : Measurable (sample w p) := by
      unfold sample
      exact (Finset.measurable_sum _ fun n _ => Finset.measurable_sum _ fun θ _ =>
        ((measurable_mixturePMI w p n).comp (measurable_point p θ n)).const_mul _).div_const _
    rw [hscore, variance_const_mul,
      IndepFun.variance_sum (fun k _ => hX k) fun i _ j _ hij => indepFun_draws hm hij]
    simp only [hk, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    field_simp

end

end ActiveLearning
