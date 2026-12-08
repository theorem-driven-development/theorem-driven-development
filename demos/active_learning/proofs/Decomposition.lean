import demos.active_learning.proofs.Mixture
import Mathlib.Tactic

/-!
# Proof: with standardised noise, the score is θ-averaged EPIG plus the extra term (claim 2)

By Bayes' rule, `mixturePMI = gaussPMI θ + hypPMI θ` for `θ` of positive weight
(`mixturePMI_eq`). At `point θ z`, `gaussPMI` is a quadratic in `z` whose two squares
have opposite coefficients, so its expectation under every standardised noise is
`−½ log (1 − c² / (v vs)) = I_θ(y; y*_n)` (`integral_gaussPMI`, `mutualInfo_law`).
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory Real

noncomputable section

variable {K N : ℕ}

/-! ## One hypothesis's own pointwise mutual information -/

/-- A Gaussian pair's PMI is a quadratic in the noise, with opposite coefficients on the squares. -/
theorem log_ratio_at_nodes {m v ms vs c y ys zi zj : ℝ} (hv : 0 < v) (hvs : 0 < vs)
    (hc : c ^ 2 < v * vs) (hy : y = m + √v * zi)
    (hys : ys = ms + c / v * (y - m) + √(vs - c ^ 2 / v) * zj) :
    log (pdf m v y * pdf (ms + c / v * (y - m)) (vs - c ^ 2 / v) ys) - log (pdf m v y)
        - log (pdf ms vs ys) =
      c ^ 2 / (2 * v * vs) * zi ^ 2 + c * √v * √(vs - c ^ 2 / v) / (v * vs) * zi * zj
        + -(c ^ 2 / (2 * v * vs)) * zj ^ 2 + -(1 / 2) * log (1 - c ^ 2 / (v * vs)) := by
  have hvc : 0 < vs - c ^ 2 / v := by
    rw [sub_pos, div_lt_iff₀ hv]
    linarith
  have hρ : 0 < 1 - c ^ 2 / (v * vs) := by
    rw [sub_pos, div_lt_one (mul_pos hv hvs)]
    exact hc
  have hlog : log (vs - c ^ 2 / v) = log vs + log (1 - c ^ 2 / (v * vs)) := by
    rw [← Real.log_mul hvs.ne' hρ.ne']
    congr 1
    field_simp
  have h1 : ys - (ms + c / v * (y - m)) = √(vs - c ^ 2 / v) * zj := by rw [hys]; ring
  have h2 : ys - ms = c / v * (√v * zi) + √(vs - c ^ 2 / v) * zj := by rw [hys, hy]; ring
  rw [Real.log_mul (pdf_pos hv _ _).ne' (pdf_pos hvc _ _).ne', log_pdf_eq hv, log_pdf_eq hvc,
    log_pdf_eq hvs, h1, h2]
  have hs : √v ^ 2 = v := sq_sqrt hv.le
  have ht : √(vs - c ^ 2 / v) ^ 2 = vs - c ^ 2 / v := sq_sqrt hvc.le
  generalize hvc_eq : vs - c ^ 2 / v = vc at hvc hlog ht ⊢
  linear_combination (norm := skip) (zj ^ 2 / (2 * vs) - zj ^ 2 / (2 * vc)) * ht
    + (c ^ 2 / v ^ 2 * zi ^ 2 / (2 * vs)) * hs - (zj ^ 2 / (2 * vs)) * hvc_eq
    + (-(1 / 2)) * hlog
  field_simp
  ring

/-- The pointwise mutual information of `θ`'s own Gaussian at `x = (y, y*_n)`. -/
def gaussPMI (p : Predictive K N) (θ : Fin K) (n : Fin N) (x : ℝ × ℝ) : ℝ :=
  log (jointPDF p θ n x.1 x.2) - log (pdf (p.m θ) (p.v θ) x.1)
    - log (pdf (p.ms θ n) (p.vs θ n) x.2)

/-- `gaussPMI` at `point θ z` is a quadratic in `z`. -/
theorem gaussPMI_point {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N)
    (z : ℝ × ℝ) :
    gaussPMI p θ n (point p θ n z) =
      p.c θ n ^ 2 / (2 * p.v θ * p.vs θ n) * z.1 ^ 2
        + p.c θ n * √(p.v θ) * √(p.vs θ n - p.c θ n ^ 2 / p.v θ) / (p.v θ * p.vs θ n)
          * z.1 * z.2
        + -(p.c θ n ^ 2 / (2 * p.v θ * p.vs θ n)) * z.2 ^ 2
        + -(1 / 2) * log (1 - p.c θ n ^ 2 / (p.v θ * p.vs θ n)) := by
  obtain ⟨hv, hvs, hc⟩ := hp θ n
  simp only [gaussPMI, jointPDF, point]
  exact log_ratio_at_nodes hv hvs hc rfl rfl

variable {ρ : Measure (ℝ × ℝ)}

theorem integrable_gaussPMI (hρ : Standardised ρ) {p : Predictive K N} (hp : p.Valid)
    (θ : Fin K) (n : Fin N) : Integrable (fun z => gaussPMI p θ n (point p θ n z)) ρ :=
  (hρ.integrable_quadratic _ _ _ _).congr (ae_of_all _ fun z => (gaussPMI_point hp θ n z).symm)

/-- With standardised noise, `E[gaussPMI (point θ z)] = −½ log (1 − c² / (v vs))`. -/
theorem integral_gaussPMI (hρ : Standardised ρ) {p : Predictive K N} (hp : p.Valid)
    (θ : Fin K) (n : Fin N) :
    ∫ z, gaussPMI p θ n (point p θ n z) ∂ρ =
      -(1 / 2) * log (1 - p.c θ n ^ 2 / (p.v θ * p.vs θ n)) := by
  simp_rw [gaussPMI_point hp θ n]
  rw [hρ.integral_quadratic]
  ring

/-! ## All the weight on one hypothesis -/

/-- All the weight on `θ` is a posterior. -/
theorem posterior_pi_single (θ : Fin K) : Posterior (Pi.single θ (1 : ℝ)) :=
  ⟨fun l => by by_cases h : l = θ <;> simp [h], by simp⟩

/-- With all the weight on `θ`, the mixture is `θ`'s Gaussian. -/
theorem mixture_single (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    mixture (Pi.single θ 1) p n = law p θ n := by
  rw [mixture_eq, Fintype.sum_eq_single θ fun l hl => by simp [Pi.single_eq_of_ne hl]]
  simp

/-- With all the weight on `θ`, the mixture's pointwise mutual information is `gaussPMI`. -/
theorem mixturePMI_single (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    mixturePMI (Pi.single θ 1) p n = gaussPMI p θ n := by
  funext x
  simp [mixturePMI, gaussPMI, Pi.single_apply]

/-- `I_θ(y; y*_n) = −½ log (1 − c² / (v vs))`: claim 1 with all the weight on `θ`. -/
theorem mutualInfo_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    (mutualInfo (law p θ n)).toReal =
      -(1 / 2) * log (1 - p.c θ n ^ 2 / (p.v θ * p.vs θ n)) := by
  rw [← mixture_single, (mutualInfo_mixture_toReal _ p (posterior_pi_single θ) hp n).2,
    Fintype.sum_eq_single θ fun l hl => by simp [Pi.single_eq_of_ne hl], Pi.single_eq_same,
    one_mul, integral_law p θ n (measurable_mixturePMI _ p n), mixturePMI_single,
    integral_gaussPMI standardised_normal hp]

/-- EPIG under `θ` in closed form. -/
theorem epig_eq (p : Predictive K N) (hp : p.Valid) (θ : Fin K) :
    epig p θ = (∑ n, -(1 / 2) * log (1 - p.c θ n ^ 2 / (p.v θ * p.vs θ n))) / N := by
  rw [epig]
  congr 1
  exact Finset.sum_congr rfl fun n _ => mutualInfo_law hp θ n

/-! ## Bayes' rule, and the theorem -/

/-- Bayes' rule in logarithms: `log p(θ | x) = log p(θ) + log p(x | θ) − log p(x)`. -/
theorem log_posterior {w f : Fin K → ℝ} {θ : Fin K} (hw : ∀ l, 0 ≤ w l) (hf : ∀ l, 0 ≤ f l)
    (hwθ : 0 < w θ) (hfθ : 0 < f θ) :
    log (posterior w f θ) = log (w θ) + log (f θ) - log (∑ l, w l * f l) := by
  have hS : 0 < ∑ l, w l * f l :=
    Finset.sum_pos' (fun l _ => mul_nonneg (hw l) (hf l))
      ⟨θ, Finset.mem_univ θ, mul_pos hwθ hfθ⟩
  rw [posterior, Real.log_div (mul_pos hwθ hfθ).ne' hS.ne', Real.log_mul hwθ.ne' hfθ.ne']

/-- For `θ` of positive weight, `mixturePMI = gaussPMI θ + hypPMI θ`. -/
theorem mixturePMI_eq {w : Fin K → ℝ} {p : Predictive K N} {θ : Fin K} (hw : ∀ l, 0 ≤ w l)
    (hwθ : 0 < w θ) (hp : p.Valid) (n : Fin N) (x : ℝ × ℝ) :
    mixturePMI w p n x = gaussPMI p θ n x + hypPMI w p n θ x := by
  obtain ⟨hv, hvs, -⟩ := hp θ n
  rw [hypPMI, log_posterior (f := fun l => pdf (p.m l) (p.v l) x.1) hw
      (fun l => pdf_nonneg _ _ _) hwθ (pdf_pos hv _ _),
    log_posterior (f := fun l => pdf (p.ms l n) (p.vs l n) x.2) hw
      (fun l => pdf_nonneg _ _ _) hwθ (pdf_pos hvs _ _),
    log_posterior (f := fun l => jointPDF p l n x.1 x.2) hw
      (fun l => (jointPDF_pos hp _ _ _ _).le) hwθ (jointPDF_pos hp _ _ _ _),
    mixturePMI, gaussPMI]
  ring

/-- With all the weight on `θ`, `hypPMI` is `0`. -/
theorem hypPMI_single {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N)
    (x : ℝ × ℝ) : hypPMI (Pi.single θ 1) p n θ x = 0 := by
  obtain ⟨hv, hvs, -⟩ := hp θ n
  have h1 : ∀ {f : Fin K → ℝ}, f θ ≠ 0 → posterior (Pi.single θ 1) f θ = 1 := fun hf => by
    simp [posterior, Pi.single_apply, hf]
  rw [hypPMI, h1 (f := fun l => pdf (p.m l) (p.v l) x.1) (pdf_pos hv _ _).ne',
    h1 (f := fun l => pdf (p.ms l n) (p.vs l n) x.2) (pdf_pos hvs _ _).ne',
    h1 (f := fun l => jointPDF p l n x.1 x.2) (jointPDF_pos hp _ _ _ _).ne']
  simp

/-- `w θ · E[mixturePMI] = w θ · (I_θ(y; y*_n) + E[hypPMI])` at `point θ z`, `z ∼ ρ`. -/
theorem weighted_integral (hρ : Standardised ρ) {w : Fin K → ℝ} (hw : Posterior w)
    {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    w θ * ∫ z, mixturePMI w p n (point p θ n z) ∂ρ =
      w θ * (mutualInfo (law p θ n)).toReal + w θ * ∫ z, hypPMI w p n θ (point p θ n z) ∂ρ := by
  rcases (hw.1 θ).eq_or_lt with h | h
  · rw [← h]
    ring
  · have he : ∫ z, hypPMI w p n θ (point p θ n z) ∂ρ =
        ∫ z, mixturePMI w p n (point p θ n z) ∂ρ - ∫ z, gaussPMI p θ n (point p θ n z) ∂ρ := by
      rw [← integral_sub (integrable_mixturePMI hρ hw hp θ n) (integrable_gaussPMI hρ hp θ n)]
      exact integral_congr_ae (ae_of_all _ fun z => by
        simp only [mixturePMI_eq hw.1 h hp n]
        ring)
    rw [he, integral_gaussPMI hρ hp, mutualInfo_law hp]
    ring

/-- **Claim 2.** The score with standardised noise is θ-averaged EPIG plus the extra term. -/
theorem score_standardised (w : Fin K → ℝ) (p : Predictive K N) (hw : Posterior w)
    (hp : p.Valid) (ρ : Measure (ℝ × ℝ)) (hρ : Standardised ρ) :
    (∀ θ n, Integrable (fun z => mixturePMI w p n (point p θ n z)) ρ) ∧
    score ρ w p = thetaAveraged w p + extraTerm ρ w p ∧
    ∀ θ, w = Pi.single θ 1 → score ρ w p = epig p θ := by
  have hsplit : ∀ {w : Fin K → ℝ}, Posterior w →
      score ρ w p = thetaAveraged w p + extraTerm ρ w p := fun {w} hw => by
    simp only [score, extraTerm, thetaAveraged, epig, weighted_integral hρ hw hp,
      Finset.sum_add_distrib, add_div]
    congr 1
    simp only [mul_div_assoc', Finset.mul_sum, ← Finset.sum_div]
    rw [Finset.sum_comm]
  refine ⟨fun θ n => integrable_mixturePMI hρ hw hp θ n, hsplit hw, ?_⟩
  rintro θ rfl
  rw [hsplit (posterior_pi_single θ)]
  simp [thetaAveraged, extraTerm, Pi.single_apply, hypPMI_single hp]

end

end ActiveLearning
