import demos.active_learning.Spec
import Mathlib.Tactic

/-!
# Proof: one hypothesis's Gaussian, and standardised noise

`law θ` has the density `jointPDF θ` (`law_eq_withDensity`), so its labels are `N(m, v)`
and `N(ms, vs)` with covariance `c` (`law_moments`, the model claim). Normal noise is
standardised (`standardised_normal`, claim 5).
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory Real
open scoped ENNReal NNReal

noncomputable section

variable {K N : ℕ}

/-! ## Standardised noise -/

namespace Standardised

variable {ρ : Measure (ℝ × ℝ)}

theorem integrable_sq_fst (h : Standardised ρ) : Integrable (fun z : ℝ × ℝ => z.1 ^ 2) ρ :=
  integrable_of_integral_eq_one h.2.2.2.1

theorem integrable_sq_snd (h : Standardised ρ) : Integrable (fun z : ℝ × ℝ => z.2 ^ 2) ρ :=
  integrable_of_integral_eq_one h.2.2.2.2.1

theorem integrable_mul (h : Standardised ρ) : Integrable (fun z : ℝ × ℝ => z.1 * z.2) ρ := by
  have hb : Integrable (fun z : ℝ × ℝ => z.1 ^ 2 + z.2 ^ 2) ρ :=
    h.integrable_sq_fst.add h.integrable_sq_snd
  refine hb.mono' (measurable_fst.mul measurable_snd).aestronglyMeasurable
    (ae_of_all _ fun z => ?_)
  rw [Real.norm_eq_abs, abs_le]
  constructor <;> nlinarith [sq_nonneg (z.1 + z.2), sq_nonneg (z.1 - z.2), sq_nonneg z.1,
    sq_nonneg z.2]

/-- `A + B (z₁² + z₂²)` is integrable under standardised noise. -/
theorem integrable_bound (h : Standardised ρ) (A B : ℝ) :
    Integrable (fun z : ℝ × ℝ => A + B * (z.1 ^ 2 + z.2 ^ 2)) ρ :=
  have := h.1
  (integrable_const A).add ((h.integrable_sq_fst.add h.integrable_sq_snd).const_mul B)

/-- A quadratic in `(z₁, z₂)` is integrable under standardised noise. -/
theorem integrable_quadratic (h : Standardised ρ) (a b d e : ℝ) :
    Integrable (fun z : ℝ × ℝ => a * z.1 ^ 2 + b * z.1 * z.2 + d * z.2 ^ 2 + e) ρ := by
  have := h.1
  have i2 : Integrable (fun z : ℝ × ℝ => b * z.1 * z.2) ρ := by
    simpa only [mul_assoc] using h.integrable_mul.const_mul b
  exact (((h.integrable_sq_fst.const_mul a).add i2).add (h.integrable_sq_snd.const_mul d)).add
    (integrable_const e)

/-- Under standardised noise, `E[a z₁² + b z₁ z₂ + d z₂² + e] = a + d + e`. -/
theorem integral_quadratic (h : Standardised ρ) (a b d e : ℝ) :
    ∫ z : ℝ × ℝ, (a * z.1 ^ 2 + b * z.1 * z.2 + d * z.2 ^ 2 + e) ∂ρ = a + d + e := by
  have := h.1
  have i1 : Integrable (fun z : ℝ × ℝ => a * z.1 ^ 2) ρ := h.integrable_sq_fst.const_mul a
  have i2 : Integrable (fun z : ℝ × ℝ => b * z.1 * z.2) ρ := by
    simpa only [mul_assoc] using h.integrable_mul.const_mul b
  have i3 : Integrable (fun z : ℝ × ℝ => d * z.2 ^ 2) ρ := h.integrable_sq_snd.const_mul d
  have i12 : Integrable (fun z : ℝ × ℝ => a * z.1 ^ 2 + b * z.1 * z.2) ρ := i1.add i2
  have i123 : Integrable (fun z : ℝ × ℝ => a * z.1 ^ 2 + b * z.1 * z.2 + d * z.2 ^ 2) ρ :=
    i12.add i3
  rw [integral_add i123 (integrable_const e), integral_add i12 i3, integral_add i1 i2,
    integral_const_mul, integral_const_mul, h.2.2.2.1, h.2.2.2.2.1]
  simp only [mul_assoc, integral_const_mul, h.2.2.2.2.2, integral_const]
  simp

/-- `E[A + B (z₁² + z₂²)] = A + 2B`. -/
theorem integral_bound (h : Standardised ρ) (A B : ℝ) :
    ∫ z : ℝ × ℝ, A + B * (z.1 ^ 2 + z.2 ^ 2) ∂ρ = A + 2 * B :=
  (integral_congr_ae (ae_of_all _ fun z => by ring)).trans
    ((h.integral_quadratic B 0 B A).trans (by ring))

end Standardised

/-- The second moment of `N(0, 1)` is `1`. -/
theorem integral_sq_gaussianReal : ∫ x, x ^ 2 ∂gaussianReal 0 1 = 1 := by
  have h := variance_fun_id_gaussianReal (μ := 0) (v := 1)
  rw [variance_eq_integral measurable_id'.aemeasurable] at h
  simpa using h

/-- **Claim 5.** Normal noise is standardised. -/
theorem standardised_normal : Standardised normal := by
  have h1 : ∫ x, x ∂gaussianReal 0 1 = 0 := integral_id_gaussianReal
  refine ⟨inferInstance, ?_, ?_, ?_, ?_, ?_⟩
  · rw [integral_fun_fst (fun x : ℝ => x)]
    simp [h1]
  · rw [integral_fun_snd (fun x : ℝ => x)]
    simp [h1]
  · rw [integral_fun_fst (fun x : ℝ => x ^ 2)]
    simp [integral_sq_gaussianReal]
  · rw [integral_fun_snd (fun x : ℝ => x ^ 2)]
    simp [integral_sq_gaussianReal]
  · rw [integral_prod_mul (fun x : ℝ => x) (fun x : ℝ => x)]
    simp [h1]

/-! ## Gaussian densities -/

theorem measurable_pdf (μ var : ℝ) : Measurable (pdf μ var) :=
  measurable_gaussianPDFReal _ _

theorem pdf_nonneg (μ var x : ℝ) : 0 ≤ pdf μ var x :=
  gaussianPDFReal_nonneg _ _ _

theorem pdf_pos {var : ℝ} (hvar : 0 < var) (μ x : ℝ) : 0 < pdf μ var x :=
  gaussianPDFReal_pos _ _ _ (Real.toNNReal_pos.mpr hvar).ne'

/-- A Gaussian density is at most its value at the mean. -/
theorem pdf_le (μ var x : ℝ) : pdf μ var x ≤ (√(2 * π * var.toNNReal))⁻¹ := by
  rw [pdf, gaussianPDFReal]
  refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.mpr ?_)
  rw [neg_div]
  exact neg_nonpos.mpr (by positivity)

/-- The log-density of `N(μ, var)`, for `var > 0`. -/
theorem log_pdf_eq {var : ℝ} (hvar : 0 < var) (μ x : ℝ) :
    log (pdf μ var x) =
      -(1 / 2) * log (2 * π) - (1 / 2) * log var - (x - μ) ^ 2 / (2 * var) := by
  rw [pdf, gaussianPDFReal, Real.coe_toNNReal _ hvar.le,
    Real.log_mul (inv_ne_zero (by positivity)) (Real.exp_pos _).ne', Real.log_inv,
    Real.log_exp, Real.log_sqrt (by positivity), Real.log_mul (by positivity) hvar.ne']
  ring

/-- A Gaussian density whose mean and argument are continuous is continuous. -/
theorem continuous_pdf (var : ℝ) {μ t : ℝ × ℝ → ℝ} (hμ : Continuous μ) (ht : Continuous t) :
    Continuous fun x => pdf (μ x) var (t x) := by
  unfold pdf gaussianPDFReal
  fun_prop

/-- The conditional variance `vs - c² / v` is positive. -/
theorem condVar_pos {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    0 < p.vs θ n - p.c θ n ^ 2 / p.v θ := by
  obtain ⟨hv, -, hc⟩ := hp θ n
  rw [sub_pos, div_lt_iff₀ hv]
  linarith

theorem continuous_jointPDF (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    Continuous fun x : ℝ × ℝ => jointPDF p θ n x.1 x.2 :=
  (continuous_pdf _ continuous_const continuous_fst).mul
    (continuous_pdf _ (by fun_prop) continuous_snd)

theorem jointPDF_pos {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) (y ys : ℝ) :
    0 < jointPDF p θ n y ys :=
  mul_pos (pdf_pos (hp θ n).1 _ _) (pdf_pos (condVar_pos hp θ n) _ _)

theorem jointPDF_le (p : Predictive K N) (θ : Fin K) (n : Fin N) (y ys : ℝ) :
    jointPDF p θ n y ys ≤ (√(2 * π * (p.v θ).toNNReal))⁻¹ *
      (√(2 * π * (p.vs θ n - p.c θ n ^ 2 / p.v θ).toNNReal))⁻¹ :=
  mul_le_mul (pdf_le _ _ _) (pdf_le _ _ _) (pdf_nonneg _ _ _) (by positivity)

/-! ## The law of `(y, y*_n)` under one hypothesis -/

/-- `s²`, as a nonnegative number: the variance of `s z` for standard normal `z`. -/
def sqNN (s : ℝ) : ℝ≥0 :=
  NNReal.mk (s ^ 2) (sq_nonneg s)

theorem sqNN_ne_zero {s : ℝ} (hs : s ≠ 0) : sqNN s ≠ 0 := by
  intro h
  have h2 : (sqNN s : ℝ) = 0 := by rw [h]; rfl
  exact hs (pow_eq_zero_iff two_ne_zero |>.mp h2)

theorem sqNN_sqrt {v : ℝ} (hv : 0 ≤ v) : sqNN √v = v.toNNReal := by
  apply NNReal.eq
  change √v ^ 2 = _
  rw [Real.sq_sqrt hv, Real.coe_toNNReal _ hv]

/-- A standard normal number, scaled and shifted, is normal. -/
theorem map_affine_gaussian (a s : ℝ) :
    (gaussianReal 0 1).map (fun z => a + s * z) = gaussianReal a (sqNN s) := by
  have h1 : (gaussianReal 0 1).map (fun z => s * z) = gaussianReal 0 (sqNN s) := by
    rw [gaussianReal_map_const_mul]
    simp [sqNN]
  have h2 : (fun z : ℝ => a + s * z) = (fun x => a + x) ∘ fun z => s * z := rfl
  rw [h2, ← Measure.map_map (measurable_const_add a) (measurable_const_mul s), h1,
    gaussianReal_map_const_add]
  simp

/-- `(a + s z₁, b + β s z₁ + r z₂)` has the density `N(y; a, s²) N(y*; b + β (y - a), r²)`. -/
theorem map_pair_eq_withDensity (a b β s r : ℝ) (hs : s ≠ 0) (hr : r ≠ 0) :
    normal.map (fun z : ℝ × ℝ => (a + s * z.1, b + β * (a + s * z.1 - a) + r * z.2))
      = (volume : Measure (ℝ × ℝ)).withDensity fun x =>
          gaussianPDF a (sqNN s) x.1 * gaussianPDF (b + β * (x.1 - a)) (sqNN r) x.2 := by
  have hv0 : sqNN s ≠ 0 := sqNN_ne_zero hs
  have hw0 : sqNN r ≠ 0 := sqNN_ne_zero hr
  set T : ℝ × ℝ → ℝ × ℝ :=
    fun z => (a + s * z.1, b + β * (a + s * z.1 - a) + r * z.2) with hTdef
  have hT : Measurable T := by fun_prop
  have hJ₂ : Measurable fun x : ℝ × ℝ => gaussianPDF (b + β * (x.1 - a)) (sqNN r) x.2 :=
    measurable_uncurry_gaussianPDF.comp
      (f := fun x : ℝ × ℝ => (b + β * (x.1 - a), sqNN r, x.2)) (by fun_prop)
  have hJ₁ : Measurable fun x : ℝ × ℝ => gaussianPDF a (sqNN s) x.1 :=
    (measurable_gaussianPDF a (sqNN s)).comp measurable_fst
  set J : ℝ × ℝ → ℝ≥0∞ := fun x =>
    gaussianPDF a (sqNN s) x.1 * gaussianPDF (b + β * (x.1 - a)) (sqNN r) x.2 with hJdef
  have hJm : Measurable J := hJ₁.mul hJ₂
  refine Measure.ext_of_lintegral _ fun f hf => ?_
  -- What is left after integrating out `y*`.
  set I : ℝ → ℝ≥0∞ :=
    fun y => ∫⁻ u, gaussianPDF (b + β * (y - a)) (sqNN r) u * f (y, u) with hI
  have hIm : Measurable I := (hJ₂.mul hf).lintegral_prod_right'
  -- The left-hand side: integrate over `z₂`, then over `z₁`.
  have hinner : ∀ z₁ : ℝ,
      ∫⁻ z₂, f (a + s * z₁, b + β * (a + s * z₁ - a) + r * z₂) ∂(gaussianReal 0 1)
        = I (a + s * z₁) := by
    intro z₁
    have hfy : Measurable fun u => f (a + s * z₁, u) := hf.comp measurable_prodMk_left
    have hmap := lintegral_map (μ := gaussianReal 0 1) hfy
      (measurable_const_add (b + β * (a + s * z₁ - a)) |>.comp (measurable_const_mul r))
    simp only [Function.comp_def] at hmap
    rw [← hmap, map_affine_gaussian, gaussianReal_of_var_ne_zero _ hw0,
      lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF _ _) hfy]
    simp [hI]
  have houter : ∫⁻ z₁, I (a + s * z₁) ∂(gaussianReal 0 1)
      = ∫⁻ y, gaussianPDF a (sqNN s) y * I y := by
    have hmap := lintegral_map (μ := gaussianReal 0 1) hIm
      (measurable_const_add a |>.comp (measurable_const_mul s))
    simp only [Function.comp_def] at hmap
    rw [← hmap, map_affine_gaussian, gaussianReal_of_var_ne_zero _ hv0,
      lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF _ _) hIm]
    rfl
  have hL : ∫⁻ x, f x ∂(normal.map T) = ∫⁻ y, gaussianPDF a (sqNN s) y * I y := by
    rw [lintegral_map hf hT,
      lintegral_prod (fun z : ℝ × ℝ => f (T z)) (hf.comp hT).aemeasurable]
    simp only [hTdef, hinner, houter]
  have hR : ∫⁻ x, f x ∂((volume : Measure (ℝ × ℝ)).withDensity J)
      = ∫⁻ y, gaussianPDF a (sqNN s) y * I y := by
    rw [lintegral_withDensity_eq_lintegral_mul _ hJm hf, Measure.volume_eq_prod]
    simp only [Pi.mul_apply]
    rw [lintegral_prod (fun x : ℝ × ℝ => J x * f x) (hJm.mul hf).aemeasurable]
    refine lintegral_congr fun y => ?_
    simp only [hJdef, hI, mul_assoc]
    have hfy : Measurable fun u => f (y, u) := hf.comp measurable_prodMk_left
    have hmeas : Measurable fun u => gaussianPDF (b + β * (y - a)) (sqNN r) u * f (y, u) :=
      (measurable_gaussianPDF _ _).mul hfy
    exact lintegral_const_mul _ hmeas
  rw [hL, hR]

theorem continuous_point (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    Continuous (point p θ n) := by
  unfold point
  fun_prop

theorem measurable_point (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    Measurable (point p θ n) :=
  (continuous_point p θ n).measurable

instance (p : Predictive K N) (θ : Fin K) (n : Fin N) : IsProbabilityMeasure (law p θ n) := by
  unfold law
  infer_instance

/-- An expectation under `law θ` is one under normal noise, through `point θ`. -/
theorem integral_law (p : Predictive K N) (θ : Fin K) (n : Fin N) {f : ℝ × ℝ → ℝ}
    (hf : Measurable f) : ∫ x, f x ∂(law p θ n) = ∫ z, f (point p θ n z) ∂normal :=
  integral_map (measurable_point p θ n).aemeasurable hf.aestronglyMeasurable

/-- Under each `θ`, `(y, y*_n)` has the density `jointPDF`. -/
theorem law_eq_withDensity {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    law p θ n = volume.withDensity fun x => ENNReal.ofReal (jointPDF p θ n x.1 x.2) := by
  have hv := (hp θ n).1
  have hvc := condVar_pos hp θ n
  refine (map_pair_eq_withDensity (p.m θ) (p.ms θ n) (p.c θ n / p.v θ) _ _
    (Real.sqrt_pos.mpr hv).ne' (Real.sqrt_pos.mpr hvc).ne').trans ?_
  congr 1
  funext x
  rw [sqNN_sqrt hv.le, sqNN_sqrt hvc.le, jointPDF, pdf, pdf,
    ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _)]
  rfl

/-- Under each `θ`, the label `y` is `N(m, v)`. -/
theorem law_map_fst {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    (law p θ n).map Prod.fst = gaussianReal (p.m θ) (p.v θ).toNNReal := by
  unfold law
  rw [Measure.map_map measurable_fst (measurable_point p θ n)]
  have h : (Prod.fst ∘ point p θ n) = (fun z₁ => p.m θ + √(p.v θ) * z₁) ∘ Prod.fst := rfl
  rw [h, ← Measure.map_map (by fun_prop) measurable_fst, Measure.map_fst_prod, measure_univ,
    one_smul, map_affine_gaussian, sqNN_sqrt (hp θ n).1.le]

/-- Under each `θ`, the label `y*_n` is `N(ms, vs)`. -/
theorem law_map_snd {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    (law p θ n).map Prod.snd = gaussianReal (p.ms θ n) (p.vs θ n).toNNReal := by
  have hv := (hp θ n).1
  have hvs := (hp θ n).2.1
  have hvc := condVar_pos hp θ n
  unfold law
  rw [Measure.map_map measurable_snd (measurable_point p θ n)]
  have h : (Prod.snd ∘ point p θ n)
      = (fun q : ℝ × ℝ => q.1 + q.2) ∘ Prod.map
          (fun z₁ => p.ms θ n + p.c θ n / p.v θ * √(p.v θ) * z₁)
          (fun z₂ => 0 + √(p.vs θ n - p.c θ n ^ 2 / p.v θ) * z₂) := by
    funext z
    simp only [Function.comp_apply, Prod.map_fst, Prod.map_snd, point]
    ring
  rw [h, ← Measure.map_map (by fun_prop) (by fun_prop),
    ← Measure.map_prod_map _ _ (by fun_prop) (by fun_prop), map_affine_gaussian,
    map_affine_gaussian]
  have hconv : ((gaussianReal (p.ms θ n) (sqNN (p.c θ n / p.v θ * √(p.v θ)))).prod
        (gaussianReal 0 (sqNN √(p.vs θ n - p.c θ n ^ 2 / p.v θ)))).map
          (fun q : ℝ × ℝ => q.1 + q.2)
      = gaussianReal (p.ms θ n) (sqNN (p.c θ n / p.v θ * √(p.v θ)))
        ∗ gaussianReal 0 (sqNN √(p.vs θ n - p.c θ n ^ 2 / p.v θ)) := rfl
  rw [hconv, gaussianReal_conv_gaussianReal, add_zero]
  congr 1
  apply NNReal.eq
  rw [NNReal.coe_add]
  change (p.c θ n / p.v θ * √(p.v θ)) ^ 2 + √(p.vs θ n - p.c θ n ^ 2 / p.v θ) ^ 2 = _
  rw [Real.sq_sqrt hvc.le, Real.coe_toNNReal _ hvs.le, mul_pow, Real.sq_sqrt hv.le]
  field_simp
  ring

/-- Under each `θ`, the label `y` has the density `pdf m v`. -/
theorem law_map_fst_eq_withDensity {p : Predictive K N} (hp : p.Valid) (θ : Fin K)
    (n : Fin N) :
    (law p θ n).map Prod.fst =
      volume.withDensity fun y => ENNReal.ofReal (pdf (p.m θ) (p.v θ) y) := by
  rw [law_map_fst hp]
  exact gaussianReal_of_var_ne_zero _ (Real.toNNReal_pos.mpr (hp θ n).1).ne'

/-- Under each `θ`, the label `y*_n` has the density `pdf ms vs`. -/
theorem law_map_snd_eq_withDensity {p : Predictive K N} (hp : p.Valid) (θ : Fin K)
    (n : Fin N) :
    (law p θ n).map Prod.snd =
      volume.withDensity fun ys => ENNReal.ofReal (pdf (p.ms θ n) (p.vs θ n) ys) := by
  rw [law_map_snd hp]
  exact gaussianReal_of_var_ne_zero _ (Real.toNNReal_pos.mpr (hp θ n).2.1).ne'

theorem integral_fst_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    ∫ x, x.1 ∂(law p θ n) = p.m θ := by
  have h := integral_map (μ := law p θ n) measurable_fst.aemeasurable
    (aestronglyMeasurable_id (α := ℝ))
  rw [law_map_fst hp] at h
  simpa [integral_id_gaussianReal] using h.symm

theorem integral_snd_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    ∫ x, x.2 ∂(law p θ n) = p.ms θ n := by
  have h := integral_map (μ := law p θ n) measurable_snd.aemeasurable
    (aestronglyMeasurable_id (α := ℝ))
  rw [law_map_snd hp] at h
  simpa [integral_id_gaussianReal] using h.symm

/-- The covariance of `y` and `y*_n` under `θ`'s Gaussian is `c`. -/
theorem covariance_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    covariance Prod.fst Prod.snd (law p θ n) = p.c θ n := by
  have hv := (hp θ n).1
  have hsv : √(p.v θ) * √(p.v θ) = p.v θ := mul_self_sqrt hv.le
  have hcv : p.c θ n / p.v θ * p.v θ = p.c θ n := div_mul_cancel₀ _ hv.ne'
  have hpt : ∀ z : ℝ × ℝ,
      ((point p θ n z).1 - p.m θ) * ((point p θ n z).2 - p.ms θ n) =
        p.c θ n * z.1 ^ 2 + √(p.v θ) * √(p.vs θ n - p.c θ n ^ 2 / p.v θ) * z.1 * z.2 +
          0 * z.2 ^ 2 + 0 := fun z => by
    simp only [point]
    linear_combination (z.1 ^ 2 * (p.c θ n / p.v θ)) * hsv + z.1 ^ 2 * hcv
  rw [covariance, integral_fst_law hp, integral_snd_law hp, integral_law p θ n (by fun_prop)]
  simp only [hpt]
  rw [standardised_normal.integral_quadratic]
  ring

theorem memLp_fst_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    MemLp Prod.fst 2 (law p θ n) := by
  have h : MemLp id 2 ((law p θ n).map Prod.fst) := by
    rw [law_map_fst hp]
    exact memLp_id_gaussianReal 2
  exact h.comp_of_map measurable_fst.aemeasurable

theorem memLp_snd_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    MemLp Prod.snd 2 (law p θ n) := by
  have h : MemLp id 2 ((law p θ n).map Prod.snd) := by
    rw [law_map_snd hp]
    exact memLp_id_gaussianReal 2
  exact h.comp_of_map measurable_snd.aemeasurable

/-- `E[y y*_n] = c + m ms` under `θ`'s Gaussian. -/
theorem integral_mul_law {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    ∫ x, x.1 * x.2 ∂(law p θ n) = p.c θ n + p.m θ * p.ms θ n := by
  have h := covariance_eq_sub (memLp_fst_law hp θ n) (memLp_snd_law hp θ n)
  rw [covariance_law hp] at h
  simp only [Pi.mul_apply, integral_fst_law hp, integral_snd_law hp] at h
  linarith

/-- **The model.** Under each `θ`, `y ∼ N(m, v)` and `y*_n ∼ N(ms, vs)`, with covariance `c`. -/
theorem law_moments (p : Predictive K N) (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    (law p θ n).map Prod.fst = gaussianReal (p.m θ) (p.v θ).toNNReal ∧
    (law p θ n).map Prod.snd = gaussianReal (p.ms θ n) (p.vs θ n).toNNReal ∧
    covariance Prod.fst Prod.snd (law p θ n) = p.c θ n :=
  ⟨law_map_fst hp θ n, law_map_snd hp θ n, covariance_law hp θ n⟩

end

end ActiveLearning
