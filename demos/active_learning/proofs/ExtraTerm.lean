import demos.active_learning.proofs.Decomposition

/-!
# Proof: with normal noise, the extra term is `I(y; θ) − I(y; θ | y*)` (claim 3)

`(y, θ)` and `(y, (θ, y*_n))` have densities against the products of their marginals,
with logarithms `labelPMI` and `labelTargetPMI`, so `I(y; θ)` and `I(y; (θ, y*_n))` are
finite and are their expectations (`infoHyp_eq`, `infoHypTarget_eq`). By Bayes' rule,
`hypPMI = labelPMI − labelTargetPMI + mixturePMI` (`hypPMI_eq`).
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory InformationTheory Real
open scoped ENNReal NNReal

noncomputable section

variable {K N : ℕ}

/-! ## The mutual information of a mixture of images -/

/-- A density on the image of a measure is the image of a density on the measure. -/
theorem map_withDensity_eq {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (μ : Measure X) {ι : X → Y} (hι : Measurable ι) {R : Y → ℝ≥0∞} (hR : Measurable R) :
    (μ.map ι).withDensity R = (μ.withDensity fun x => R (ι x)).map ι := by
  ext A hA
  rw [withDensity_apply _ hA, Measure.map_apply hι hA, withDensity_apply _ (hι hA),
    setLIntegral_map hA hR hι]

/-- A density on a mixture of images. -/
theorem sum_map_withDensity {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    (c : Fin K → ℝ≥0∞) (μ : Fin K → Measure X) {ι : Fin K → X → Y}
    (hι : ∀ θ, Measurable (ι θ)) {R : Y → ℝ≥0∞} (hR : Measurable R) :
    (∑ θ, c θ • (μ θ).map (ι θ)).withDensity R =
      ∑ θ, c θ • ((μ θ).withDensity fun x => R (ι θ x)).map (ι θ) := by
  rw [← Measure.sum_fintype fun θ => c θ • (μ θ).map (ι θ), withDensity_sum,
    Measure.sum_fintype]
  refine Finset.sum_congr rfl fun θ _ => ?_
  rw [withDensity_smul_measure, map_withDensity_eq _ (hι θ) hR]

/-- A product with a mixture is the mixture of the products. -/
theorem prod_sum_smul {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y] (μ : Measure X)
    [SFinite μ] (c : Fin K → ℝ≥0∞) (ν : Fin K → Measure Y) [∀ θ, SFinite (ν θ)] :
    μ.prod (∑ θ, c θ • ν θ) = ∑ θ, c θ • μ.prod (ν θ) := by
  rw [← Measure.sum_fintype fun θ => c θ • ν θ, Measure.prod_sum_right, Measure.sum_fintype]
  simp_rw [Measure.prod_smul_right]

/-- `mutualInfo_of_eq_withDensity` for a mixture of images `Σ_θ w θ · (A θ).map (ι θ)`. -/
theorem mutualInfo_sum_map {X α β : Type*} [MeasurableSpace X] [MeasurableSpace α]
    [MeasurableSpace β] {w : Fin K → ℝ} (hw : Posterior w) (A B : Fin K → Measure X)
    [∀ θ, IsProbabilityMeasure (A θ)] {ι : Fin K → X → α × β} (hι : ∀ θ, Measurable (ι θ))
    {R : α × β → ℝ≥0∞} (hR : Measurable R)
    (hQ : ((∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)).map Prod.fst).prod
        ((∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)).map Prod.snd) =
      ∑ θ, ENNReal.ofReal (w θ) • (B θ).map (ι θ))
    (hA : ∀ θ, A θ = (B θ).withDensity fun x => R (ι θ x))
    (hint : ∀ θ, Integrable (fun x => log (R (ι θ x)).toReal) (A θ)) :
    mutualInfo (∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)) ≠ ∞ ∧
      (mutualInfo (∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ))).toReal =
        ∑ θ, w θ * ∫ x, log (R (ι θ x)).toReal ∂(A θ) := by
  have hm : Measurable fun x => log (R x).toReal := hR.ennreal_toReal.log
  have : IsProbabilityMeasure (∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)) :=
    isProbabilityMeasure_sum_smul hw _
  have hint' : ∀ θ, Integrable (fun y => log (R y).toReal) ((A θ).map (ι θ)) := fun θ =>
    (integrable_map_measure hm.aestronglyMeasurable (hι θ).aemeasurable).mpr (hint θ)
  have hP : ∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ) =
      (((∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)).map Prod.fst).prod
        ((∑ θ, ENNReal.ofReal (w θ) • (A θ).map (ι θ)).map Prod.snd)).withDensity R := by
    rw [hQ, sum_map_withDensity _ _ hι hR]
    exact Finset.sum_congr rfl fun θ _ => by rw [← hA θ]
  obtain ⟨h1, h2⟩ := mutualInfo_of_eq_withDensity hR hP (integrable_sum_smul w hint')
  refine ⟨h1, h2.trans ((integral_sum_smul hw.1 hint').trans
    (Finset.sum_congr rfl fun θ _ => ?_))⟩
  rw [integral_map (hι θ).aemeasurable hm.aestronglyMeasurable]

/-! ## `I(y; θ)` and `I(y; (θ, y*_n))` -/

/-- `log p(y | θ) − log p(y)`: the pointwise mutual information of `y` and `θ`. -/
def labelPMI (w : Fin K → ℝ) (p : Predictive K N) (θ : Fin K) (x : ℝ × ℝ) : ℝ :=
  log (pdf (p.m θ) (p.v θ) x.1) - log (∑ l, w l * pdf (p.m l) (p.v l) x.1)

/-- `log p(y, y*_n | θ) − log p(y) − log p(y*_n | θ)`: that of `y` and `(θ, y*_n)`. -/
def labelTargetPMI (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) (θ : Fin K)
    (x : ℝ × ℝ) : ℝ :=
  log (jointPDF p θ n x.1 x.2) - log (∑ l, w l * pdf (p.m l) (p.v l) x.1)
    - log (pdf (p.ms θ n) (p.vs θ n) x.2)

theorem measurable_mixY (w : Fin K → ℝ) (p : Predictive K N) :
    Measurable fun y => ∑ l, w l * pdf (p.m l) (p.v l) y :=
  Finset.measurable_sum _ fun _ _ => (measurable_pdf _ _).const_mul _

theorem mixY_pos {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N} (hp : p.Valid)
    (n : Fin N) (y : ℝ) : 0 < ∑ l, w l * pdf (p.m l) (p.v l) y :=
  mix_pos hw fun l => pdf_pos (hp l n).1 _ _

theorem measurable_labelPMI (w : Fin K → ℝ) (p : Predictive K N) (θ : Fin K) :
    Measurable (labelPMI w p θ) :=
  ((measurable_pdf _ _).comp measurable_fst).log.sub
    ((measurable_mixY w p).comp measurable_fst).log

theorem measurable_labelTargetPMI (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N)
    (θ : Fin K) : Measurable (labelTargetPMI w p n θ) :=
  ((measurable_jointPDF p θ n).log.sub ((measurable_mixY w p).comp measurable_fst).log).sub
    ((measurable_pdf _ _).comp measurable_snd).log

theorem quad_labelPMI {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N} (hp : p.Valid)
    (θ : Fin K) (n : Fin N) : QuadBounded (labelPMI w p θ) :=
  (quad_log_pdf (hp θ n).1 (fun _ => p.m θ) (fun x => x.1) 1 0 (-p.m θ) fun x => by ring).sub
    (quad_log_mixY hw hp n)

theorem quad_labelTargetPMI {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (θ : Fin K) (n : Fin N) : QuadBounded (labelTargetPMI w p n θ) :=
  ((quad_log_jointPDF hp θ n).sub (quad_log_mixY hw hp n)).sub
    (quad_log_pdf (hp θ n).2.1 (fun _ => p.ms θ n) (fun x => x.2) 0 1 (-p.ms θ n)
      fun x => by ring)

/-- Under the joint law, the label `y` has the mixture's law of `y`. -/
theorem jointLaw_map_label (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) :
    (jointLaw w p n).map (fun t => t.2.1) = (mixture w p n).map Prod.fst := by
  rw [mixture, Measure.map_map measurable_fst measurable_snd]
  rfl

theorem isProbabilityMeasure_mixY {w : Fin K → ℝ} (hw : Posterior w) (p : Predictive K N)
    (n : Fin N) : IsProbabilityMeasure ((mixture w p n).map Prod.fst) :=
  have := isProbabilityMeasure_mixture hw p n
  inferInstance

/-- `I(y; θ)` is finite, and is `Σ_θ w θ · E_θ[labelPMI]`. -/
theorem infoHyp_eq {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N} (hp : p.Valid)
    (n : Fin N) :
    infoHyp w p n ≠ ∞ ∧
      (infoHyp w p n).toReal = ∑ θ, w θ * ∫ x, labelPMI w p θ x ∂law p θ n := by
  set L := fun θ => (law p θ n).map Prod.fst with hL
  set M := (mixture w p n).map Prod.fst with hM
  have := isProbabilityMeasure_mixY hw p n
  have : ∀ θ, IsProbabilityMeasure (L θ) := fun θ => by rw [hL]; infer_instance
  have hκ : ∀ θ : Fin K, Measurable fun y : ℝ => (y, θ) := fun θ => measurable_prodMk_right
  -- The density of `(y, θ)` with respect to the product of its marginals.
  set R : ℝ × Fin K → ℝ≥0∞ := fun x =>
    ENNReal.ofReal (pdf (p.m x.2) (p.v x.2) x.1 / ∑ l, w l * pdf (p.m l) (p.v l) x.1) with hR
  have hRθ : ∀ θ, Measurable fun y => R (y, θ) := fun θ =>
    ((measurable_pdf (p.m θ) (p.v θ)).div (measurable_mixY w p)).ennreal_ofReal
  have hRm : Measurable R := measurable_from_prod_countable_left hRθ
  -- The law of `(y, θ)`, as a mixture of images.
  have hP : (jointLaw w p n).map (fun t => (t.2.1, t.1)) =
      ∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun y => (y, θ) := by
    rw [jointLaw_map w p n (by fun_prop)]
    refine Finset.sum_congr rfl fun θ _ => ?_
    rw [hL, Measure.map_map (hκ θ) measurable_fst]
    rfl
  -- The product of its marginals.
  have hQ : ((∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun y => (y, θ)).map Prod.fst).prod
        ((∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun y => (y, θ)).map Prod.snd) =
      ∑ θ, ENNReal.ofReal (w θ) • M.map fun y => (y, θ) := by
    have h1 : (∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun y => (y, θ)).map Prod.fst = M := by
      rw [← hP, Measure.map_map measurable_fst (by fun_prop)]
      exact jointLaw_map_label w p n
    have h2 : (∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun y => (y, θ)).map Prod.snd =
        ∑ θ, ENNReal.ofReal (w θ) • Measure.dirac θ := by
      rw [map_sum_smul _ _ measurable_snd]
      refine Finset.sum_congr rfl fun θ _ => ?_
      rw [Measure.map_map measurable_snd (hκ θ)]
      change _ • (L θ).map (fun _ => θ) = _
      rw [Measure.map_const, measure_univ, one_smul]
    rw [h1, h2, prod_sum_smul]
    simp_rw [Measure.prod_dirac]
  -- Each component's density with respect to the product.
  have hA : ∀ θ, L θ = M.withDensity fun y => R (y, θ) := by
    intro θ
    change (law p θ n).map Prod.fst = _
    rw [law_map_fst_eq_withDensity hp, hM, mixture_map_fst hw hp n,
      ← withDensity_mul _ (measurable_mixY w p).ennreal_ofReal (hRθ θ)]
    congr 1
    funext y
    have hpos := mixY_pos hw hp n y
    rw [Pi.mul_apply, hR, ← ENNReal.ofReal_mul hpos.le, mul_div_cancel₀ _ hpos.ne']
  -- Its logarithm is `labelPMI`, which is integrable.
  have hlog : ∀ θ (x : ℝ × ℝ), log (R (x.1, θ)).toReal = labelPMI w p θ x := by
    intro θ x
    have hpos := mixY_pos hw hp n x.1
    have hf := pdf_pos (hp θ n).1 (p.m θ) x.1
    rw [hR, ENNReal.toReal_ofReal (div_pos hf hpos).le, Real.log_div hf.ne' hpos.ne', labelPMI]
  have hlm : ∀ θ, Measurable fun y => log (R (y, θ)).toReal := fun θ =>
    (hRθ θ).ennreal_toReal.log
  have hint : ∀ θ, Integrable (fun y => log (R (y, θ)).toReal) (L θ) := by
    intro θ
    change Integrable _ ((law p θ n).map Prod.fst)
    rw [integrable_map_measure (hlm θ).aestronglyMeasurable measurable_fst.aemeasurable]
    exact ((quad_labelPMI hw hp θ n).integrable_law p θ n (measurable_labelPMI w p θ)).congr
      (ae_of_all _ fun x => (hlog θ x).symm)
  obtain ⟨h1, h2⟩ := mutualInfo_sum_map hw L (fun _ => M) hκ hRm hQ hA hint
  rw [infoHyp, hP]
  refine ⟨h1, h2.trans (Finset.sum_congr rfl fun θ _ => ?_)⟩
  change _ * ∫ y, log (R (y, θ)).toReal ∂(law p θ n).map Prod.fst = _
  rw [integral_map measurable_fst.aemeasurable (hlm θ).aestronglyMeasurable]
  simp only [hlog]

/-- A function of `(y, (θ, y*))` is measurable if it is for each `θ`. -/
theorem measurable_of_forall_hyp {F : ℝ × (Fin K × ℝ) → ℝ≥0∞}
    (h : ∀ θ, Measurable fun x : ℝ × ℝ => F (x.1, (θ, x.2))) : Measurable F := by
  have hG : Measurable fun t : Fin K × (ℝ × ℝ) => F (t.2.1, (t.1, t.2.2)) :=
    measurable_from_prod_countable_right h
  exact hG.comp (by fun_prop : Measurable fun x : ℝ × (Fin K × ℝ) => (x.2.1, (x.1, x.2.2)))

/-- `I(y; (θ, y*_n))` is finite, and is `Σ_θ w θ · E_θ[labelTargetPMI]`. -/
theorem infoHypTarget_eq {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) :
    infoHypTarget w p n ≠ ∞ ∧
      (infoHypTarget w p n).toReal = ∑ θ, w θ * ∫ x, labelTargetPMI w p n θ x ∂law p θ n := by
  set L := fun θ => law p θ n with hL
  set M := (mixture w p n).map Prod.fst with hM
  have := isProbabilityMeasure_mixY hw p n
  have hι : ∀ θ : Fin K, Measurable fun x : ℝ × ℝ => (x.1, (θ, x.2)) := fun θ => by fun_prop
  -- The density of `(y, (θ, y*_n))` with respect to the product of its marginals.
  set R : ℝ × (Fin K × ℝ) → ℝ≥0∞ := fun x => ENNReal.ofReal (jointPDF p x.2.1 n x.1 x.2.2 /
    ((∑ l, w l * pdf (p.m l) (p.v l) x.1) * pdf (p.ms x.2.1 n) (p.vs x.2.1 n) x.2.2)) with hR
  have hRθ : ∀ θ, Measurable fun x : ℝ × ℝ => R (x.1, (θ, x.2)) := fun θ =>
    ((measurable_jointPDF p θ n).div (((measurable_mixY w p).comp measurable_fst).mul
      ((measurable_pdf (p.ms θ n) (p.vs θ n)).comp measurable_snd))).ennreal_ofReal
  have hRm : Measurable R := measurable_of_forall_hyp hRθ
  -- The law of `(y, (θ, y*_n))`, as a mixture of images.
  have hP : (jointLaw w p n).map (fun t => (t.2.1, (t.1, t.2.2))) =
      ∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun x => (x.1, (θ, x.2)) :=
    jointLaw_map w p n (by fun_prop)
  -- The product of its marginals.
  have hQ : ((∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun x => (x.1, (θ, x.2))).map
        Prod.fst).prod
        ((∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun x => (x.1, (θ, x.2))).map Prod.snd) =
      ∑ θ, ENNReal.ofReal (w θ) •
        (M.prod ((L θ).map Prod.snd)).map fun x => (x.1, (θ, x.2)) := by
    have h1 : (∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun x => (x.1, (θ, x.2))).map
        Prod.fst = M := by
      rw [← hP, Measure.map_map measurable_fst (by fun_prop)]
      exact jointLaw_map_label w p n
    have h2 : (∑ θ, ENNReal.ofReal (w θ) • (L θ).map fun x => (x.1, (θ, x.2))).map
        Prod.snd = ∑ θ, ENNReal.ofReal (w θ) • ((L θ).map Prod.snd).map (Prod.mk θ) := by
      rw [map_sum_smul _ _ measurable_snd]
      refine Finset.sum_congr rfl fun θ _ => ?_
      rw [Measure.map_map measurable_snd (hι θ),
        Measure.map_map measurable_prodMk_left measurable_snd]
      rfl
    rw [h1, h2, prod_sum_smul]
    refine Finset.sum_congr rfl fun θ _ => ?_
    have hid : M = M.map id := Measure.map_id.symm
    conv_lhs => rw [hid]
    rw [Measure.map_prod_map _ _ measurable_id measurable_prodMk_left]
    rfl
  -- Each component's density with respect to the product.
  have hA : ∀ θ, L θ = (M.prod ((L θ).map Prod.snd)).withDensity
      fun x => R (x.1, (θ, x.2)) := by
    intro θ
    have hfm : Measurable fun y => ENNReal.ofReal (∑ l, w l * pdf (p.m l) (p.v l) y) :=
      (measurable_mixY w p).ennreal_ofReal
    have hgm : Measurable fun ys => ENNReal.ofReal (pdf (p.ms θ n) (p.vs θ n) ys) :=
      (measurable_pdf _ _).ennreal_ofReal
    have hprod : Measurable fun z : ℝ × ℝ => ENNReal.ofReal (∑ l, w l * pdf (p.m l) (p.v l) z.1)
        * ENNReal.ofReal (pdf (p.ms θ n) (p.vs θ n) z.2) :=
      (hfm.comp measurable_fst).mul (hgm.comp measurable_snd)
    change law p θ n = (M.prod ((law p θ n).map Prod.snd)).withDensity _
    rw [hM, mixture_map_fst hw hp n, law_map_snd_eq_withDensity hp,
      prod_withDensity hfm hgm, ← Measure.volume_eq_prod, ← withDensity_mul _ hprod (hRθ θ),
      law_eq_withDensity hp]
    congr 1
    funext x
    have ha := mixY_pos hw hp n x.1
    have hb := pdf_pos (hp θ n).2.1 (p.ms θ n) x.2
    rw [Pi.mul_apply, hR, ← ENNReal.ofReal_mul ha.le, ← ENNReal.ofReal_mul (mul_pos ha hb).le,
      mul_div_cancel₀ _ (mul_pos ha hb).ne']
  -- Its logarithm is `labelTargetPMI`, which is integrable.
  have hlog : ∀ θ (x : ℝ × ℝ), log (R (x.1, (θ, x.2))).toReal = labelTargetPMI w p n θ x := by
    intro θ x
    have ha := mixY_pos hw hp n x.1
    have hb := pdf_pos (hp θ n).2.1 (p.ms θ n) x.2
    have hJ := jointPDF_pos hp θ n x.1 x.2
    rw [hR, ENNReal.toReal_ofReal (div_pos hJ (mul_pos ha hb)).le,
      Real.log_div hJ.ne' (mul_pos ha hb).ne', Real.log_mul ha.ne' hb.ne', labelTargetPMI]
    ring
  have hint : ∀ θ, Integrable (fun x : ℝ × ℝ => log (R (x.1, (θ, x.2))).toReal) (L θ) :=
    fun θ => ((quad_labelTargetPMI hw hp θ n).integrable_law p θ n
      (measurable_labelTargetPMI w p n θ)).congr (ae_of_all _ fun x => (hlog θ x).symm)
  obtain ⟨h1, h2⟩ := mutualInfo_sum_map hw L (fun θ => M.prod ((L θ).map Prod.snd)) hι hRm
    hQ hA hint
  rw [infoHypTarget, hP]
  refine ⟨h1, h2.trans (Finset.sum_congr rfl fun θ _ => ?_)⟩
  simp only [hlog, hL]

/-! ## The theorem -/

/-- Bayes' rule: for `θ` of positive weight, `hypPMI = labelPMI − labelTargetPMI + mixturePMI`. -/
theorem hypPMI_eq {w : Fin K → ℝ} {p : Predictive K N} {θ : Fin K} (hw : ∀ l, 0 ≤ w l)
    (hwθ : 0 < w θ) (hp : p.Valid) (n : Fin N) (x : ℝ × ℝ) :
    hypPMI w p n θ x = labelPMI w p θ x - labelTargetPMI w p n θ x + mixturePMI w p n x := by
  rw [mixturePMI_eq hw hwθ hp n x, gaussPMI, labelPMI, labelTargetPMI]
  ring

/-- `hypPMI_eq` in expectation under `law θ`, weighted by `w θ`. -/
theorem weighted_hypPMI {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    w θ * ∫ z, hypPMI w p n θ (point p θ n z) ∂normal =
      w θ * ∫ x, labelPMI w p θ x ∂law p θ n -
        (w θ * ∫ x, labelTargetPMI w p n θ x ∂law p θ n -
          w θ * ∫ x, mixturePMI w p n x ∂law p θ n) := by
  rcases (hw.1 θ).eq_or_lt with h | h
  · rw [← h]
    ring
  · have i1 := (quad_labelPMI hw hp θ n).integrable_point standardised_normal p θ n
      (measurable_labelPMI w p θ)
    have i2 := (quad_labelTargetPMI hw hp θ n).integrable_point standardised_normal p θ n
      (measurable_labelTargetPMI w p n θ)
    have i3 := integrable_mixturePMI standardised_normal hw hp θ n
    rw [integral_law p θ n (measurable_labelPMI w p θ),
      integral_law p θ n (measurable_labelTargetPMI w p n θ),
      integral_law p θ n (measurable_mixturePMI w p n)]
    have i12 : Integrable (fun z => labelPMI w p θ (point p θ n z) -
        labelTargetPMI w p n θ (point p θ n z)) normal := i1.sub i2
    simp_rw [hypPMI_eq hw.1 h hp n]
    rw [integral_add i12 i3, integral_sub i1 i2]
    ring

/-- **Claim 3.** With normal noise, the extra term is `I(y; θ) − I(y; θ | y*_n)`. -/
theorem extraTerm_normal (w : Fin K → ℝ) (p : Predictive K N) (hw : Posterior w)
    (hp : p.Valid) :
    (∀ n, infoHyp w p n ≠ ∞ ∧ infoHypTarget w p n ≠ ∞) ∧
    extraTerm normal w p = (∑ n, ((infoHyp w p n).toReal -
      ((infoHypTarget w p n).toReal - (mutualInfo (mixture w p n)).toReal))) / N := by
  refine ⟨fun n => ⟨(infoHyp_eq hw hp n).1, (infoHypTarget_eq hw hp n).1⟩, ?_⟩
  rw [extraTerm]
  congr 1
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [(infoHyp_eq hw hp n).2, (infoHypTarget_eq hw hp n).2,
    (mutualInfo_mixture_toReal w p hw hp n).2, ← Finset.sum_sub_distrib,
    ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun θ _ => weighted_hypPMI hw hp θ n

end

end ActiveLearning
