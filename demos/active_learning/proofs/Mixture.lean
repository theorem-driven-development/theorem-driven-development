import demos.active_learning.proofs.Law

/-!
# Proof: with normal noise, the score is hyperparameter-aware EPIG (claim 1)

The mixture and its marginals have densities, so the mixture has a density with respect
to the product of its marginals, whose logarithm is `mixturePMI`
(`mixture_eq_withDensity_prod`). That logarithm grows at most quadratically
(`quad_mixturePMI`), so it is integrable, and the Kullback–Leibler divergence is finite
and is its integral (`mutualInfo_of_eq_withDensity`).
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory InformationTheory Real
open scoped ENNReal NNReal

noncomputable section

variable {K N : ℕ}

/-! ## The mixture and its marginals -/

/-- Some hypothesis has positive weight. -/
theorem exists_pos_weight {w : Fin K → ℝ} (hw : Posterior w) : ∃ θ, 0 < w θ := by
  by_contra! h
  have h0 : ∑ θ, w θ = 0 := Finset.sum_eq_zero fun θ _ => le_antisymm (h θ) (hw.1 θ)
  rw [hw.2] at h0
  exact one_ne_zero h0

/-- A mixture of positive numbers is positive. -/
theorem mix_pos {w f : Fin K → ℝ} (hw : Posterior w) (hf : ∀ l, 0 < f l) :
    0 < ∑ l, w l * f l := by
  obtain ⟨θ, hθ⟩ := exists_pos_weight hw
  exact Finset.sum_pos' (fun l _ => mul_nonneg (hw.1 l) (hf l).le)
    ⟨θ, Finset.mem_univ θ, mul_pos hθ (hf θ)⟩

/-- A mixture of measures with densities has the mixture of the densities. -/
theorem sum_smul_withDensity {X : Type*} [MeasurableSpace X] (μ : Measure X) {w : Fin K → ℝ}
    (hw : ∀ θ, 0 ≤ w θ) {f : Fin K → X → ℝ} (hf : ∀ θ, Measurable (f θ))
    (hf0 : ∀ θ x, 0 ≤ f θ x) :
    ∑ θ, ENNReal.ofReal (w θ) • μ.withDensity (fun x => ENNReal.ofReal (f θ x)) =
      μ.withDensity fun x => ENNReal.ofReal (∑ θ, w θ * f θ x) := by
  ext A hA
  have hsum : ∀ x, ENNReal.ofReal (∑ θ, w θ * f θ x) =
      ∑ θ, ENNReal.ofReal (w θ) * ENNReal.ofReal (f θ x) := fun x => by
    rw [ENNReal.ofReal_sum_of_nonneg fun θ _ => mul_nonneg (hw θ) (hf0 θ x)]
    exact Finset.sum_congr rfl fun θ _ => ENNReal.ofReal_mul (hw θ)
  rw [Measure.finsetSum_apply, withDensity_apply _ hA]
  simp_rw [Measure.smul_apply, withDensity_apply _ hA, smul_eq_mul, hsum]
  rw [lintegral_finsetSum _ fun θ _ => (hf θ).ennreal_ofReal.const_mul _]
  exact Finset.sum_congr rfl fun θ _ => (lintegral_const_mul _ (hf θ).ennreal_ofReal).symm

/-- The image of a mixture is the mixture of the images. -/
theorem map_sum_smul {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y] (c : Fin K → ℝ≥0∞)
    (μ : Fin K → Measure X) {g : X → Y} (hg : Measurable g) :
    (∑ θ, c θ • μ θ).map g = ∑ θ, c θ • (μ θ).map g := by
  ext A hA
  rw [Measure.map_apply hg hA, Measure.finsetSum_apply, Measure.finsetSum_apply]
  simp_rw [Measure.smul_apply, Measure.map_apply hg hA]

/-- A mixture of probability measures, with the weights of a posterior, is one. -/
theorem isProbabilityMeasure_sum_smul {X : Type*} [MeasurableSpace X] {w : Fin K → ℝ}
    (hw : Posterior w) (μ : Fin K → Measure X) [∀ θ, IsProbabilityMeasure (μ θ)] :
    IsProbabilityMeasure (∑ θ, ENNReal.ofReal (w θ) • μ θ) := by
  constructor
  rw [Measure.finsetSum_apply]
  simp_rw [Measure.smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg fun θ _ => hw.1 θ, hw.2, ENNReal.ofReal_one]

/-- The joint law's image under `e`: the mixture of the images of `law θ` under `e (θ, ·)`. -/
theorem jointLaw_map {Y : Type*} [MeasurableSpace Y] (w : Fin K → ℝ) (p : Predictive K N)
    (n : Fin N) {e : Fin K × (ℝ × ℝ) → Y} (he : Measurable e) :
    (jointLaw w p n).map e =
      ∑ θ, ENNReal.ofReal (w θ) • (law p θ n).map fun x => e (θ, x) := by
  rw [jointLaw, map_sum_smul _ _ he]
  refine Finset.sum_congr rfl fun θ _ => ?_
  rw [Measure.dirac_prod, Measure.map_map he measurable_prodMk_left]
  rfl

/-- The labels' distribution is the mixture `Σ_θ w θ · law θ`. -/
theorem mixture_eq (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) :
    mixture w p n = ∑ θ, ENNReal.ofReal (w θ) • law p θ n := by
  rw [mixture, jointLaw_map w p n measurable_snd]
  simp only [Measure.map_id']

theorem isProbabilityMeasure_mixture {w : Fin K → ℝ} (hw : Posterior w) (p : Predictive K N)
    (n : Fin N) : IsProbabilityMeasure (mixture w p n) := by
  rw [mixture_eq]
  exact isProbabilityMeasure_sum_smul hw _

theorem measurable_jointPDF (p : Predictive K N) (θ : Fin K) (n : Fin N) :
    Measurable fun x : ℝ × ℝ => jointPDF p θ n x.1 x.2 :=
  (continuous_jointPDF p θ n).measurable

/-- The mixture has the density `Σ_l w l · jointPDF l`. -/
theorem mixture_eq_withDensity {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) :
    mixture w p n =
      volume.withDensity fun x => ENNReal.ofReal (∑ l, w l * jointPDF p l n x.1 x.2) := by
  rw [mixture_eq, ← sum_smul_withDensity (X := ℝ × ℝ) volume hw.1
    (f := fun θ x => jointPDF p θ n x.1 x.2) (fun θ => measurable_jointPDF p θ n)
    fun θ x => (jointPDF_pos hp θ n _ _).le]
  exact Finset.sum_congr rfl fun θ _ => by rw [law_eq_withDensity hp]

/-- The mixture's label `y` has the density `Σ_l w l · pdf (m l) (v l)`. -/
theorem mixture_map_fst {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) :
    (mixture w p n).map Prod.fst =
      volume.withDensity fun y => ENNReal.ofReal (∑ l, w l * pdf (p.m l) (p.v l) y) := by
  rw [mixture_eq, map_sum_smul _ _ measurable_fst]
  simp_rw [law_map_fst_eq_withDensity hp]
  exact sum_smul_withDensity volume hw.1 (f := fun θ y => pdf (p.m θ) (p.v θ) y)
    (fun θ => measurable_pdf _ _) fun θ y => pdf_nonneg _ _ _

/-- The mixture's label `y*_n` has the density `Σ_l w l · pdf (ms l n) (vs l n)`. -/
theorem mixture_map_snd {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) :
    (mixture w p n).map Prod.snd =
      volume.withDensity fun ys => ENNReal.ofReal (∑ l, w l * pdf (p.ms l n) (p.vs l n) ys) := by
  rw [mixture_eq, map_sum_smul _ _ measurable_snd]
  simp_rw [law_map_snd_eq_withDensity hp]
  exact sum_smul_withDensity volume hw.1 (f := fun θ ys => pdf (p.ms θ n) (p.vs θ n) ys)
    (fun θ => measurable_pdf _ _) fun θ ys => pdf_nonneg _ _ _

/-! ## Functions that grow at most quadratically -/

/-- `g` grows at most quadratically: `|g x| ≤ A + B (x₁² + x₂²)` for some `A` and `B`. -/
def QuadBounded (g : ℝ × ℝ → ℝ) : Prop :=
  ∃ A B : ℝ, ∀ x, |g x| ≤ A + B * (x.1 ^ 2 + x.2 ^ 2)

namespace QuadBounded

variable {f g u : ℝ × ℝ → ℝ}

theorem const (c : ℝ) : QuadBounded fun _ => c :=
  ⟨|c|, 0, fun x => by simp⟩

theorem congr (hf : QuadBounded f) (h : ∀ x, g x = f x) : QuadBounded g := by
  obtain ⟨A, B, hb⟩ := hf
  exact ⟨A, B, fun x => by rw [h x]; exact hb x⟩

theorem add (hf : QuadBounded f) (hg : QuadBounded g) : QuadBounded fun x => f x + g x := by
  obtain ⟨A, B, h⟩ := hf
  obtain ⟨A', B', h'⟩ := hg
  refine ⟨A + A', B + B', fun x => abs_le.mpr ⟨?_, ?_⟩⟩ <;>
    linarith [h x, h' x, le_abs_self (f x), neg_abs_le (f x), le_abs_self (g x),
      neg_abs_le (g x)]

theorem sub (hf : QuadBounded f) (hg : QuadBounded g) : QuadBounded fun x => f x - g x := by
  obtain ⟨A, B, h⟩ := hf
  obtain ⟨A', B', h'⟩ := hg
  refine ⟨A + A', B + B', fun x => abs_le.mpr ⟨?_, ?_⟩⟩ <;>
    linarith [h x, h' x, le_abs_self (f x), neg_abs_le (f x), le_abs_self (g x),
      neg_abs_le (g x)]

theorem const_mul (c : ℝ) (hf : QuadBounded f) : QuadBounded fun x => c * f x := by
  obtain ⟨A, B, h⟩ := hf
  refine ⟨|c| * A, |c| * B, fun x => ?_⟩
  rw [abs_mul]
  have := mul_le_mul_of_nonneg_left (h x) (abs_nonneg c)
  linarith

/-- A function between two that grow at most quadratically grows at most quadratically. -/
theorem of_le (hf : QuadBounded f) (hg : QuadBounded g) (h : ∀ x, f x ≤ u x ∧ u x ≤ g x) :
    QuadBounded u := by
  obtain ⟨A, B, hA⟩ := hf
  obtain ⟨A', B', hA'⟩ := hg
  refine ⟨A + A', B + B', fun x => abs_le.mpr ⟨?_, ?_⟩⟩ <;>
    linarith [hA x, hA' x, (h x).1, (h x).2, le_abs_self (g x), neg_abs_le (f x),
      abs_nonneg (f x), abs_nonneg (g x)]

/-- The square of an affine function grows quadratically. -/
theorem affine_sq (a b c : ℝ) : QuadBounded fun x => (a * x.1 + b * x.2 + c) ^ 2 := by
  refine ⟨3 * c ^ 2, 3 * a ^ 2 + 3 * b ^ 2, fun x => ?_⟩
  rw [abs_of_nonneg (sq_nonneg _)]
  nlinarith [sq_nonneg (a * x.1 - b * x.2), sq_nonneg (a * x.1 - c), sq_nonneg (b * x.2 - c),
    mul_nonneg (sq_nonneg a) (sq_nonneg x.2), mul_nonneg (sq_nonneg b) (sq_nonneg x.1)]

/-- Quadratic growth survives composition with an affine map. -/
theorem comp_affine (hg : QuadBounded g) (a₁ b₁ c₁ a₂ b₂ c₂ : ℝ) :
    QuadBounded fun z => g (a₁ * z.1 + b₁ * z.2 + c₁, a₂ * z.1 + b₂ * z.2 + c₂) := by
  obtain ⟨A, B, h⟩ := hg
  obtain ⟨A₁, B₁, h₁⟩ := affine_sq a₁ b₁ c₁
  obtain ⟨A₂, B₂, h₂⟩ := affine_sq a₂ b₂ c₂
  refine ⟨A + |B| * (A₁ + A₂), |B| * (B₁ + B₂), fun z => ?_⟩
  set u := a₁ * z.1 + b₁ * z.2 + c₁
  set v := a₂ * z.1 + b₂ * z.2 + c₂
  have hz : |g (u, v)| ≤ A + B * (u ^ 2 + v ^ 2) := h (u, v)
  have e₁ : u ^ 2 ≤ A₁ + B₁ * (z.1 ^ 2 + z.2 ^ 2) := (le_abs_self _).trans (h₁ z)
  have e₂ : v ^ 2 ≤ A₂ + B₂ * (z.1 ^ 2 + z.2 ^ 2) := (le_abs_self _).trans (h₂ z)
  have h₃ : B * (u ^ 2 + v ^ 2) ≤ |B| * (u ^ 2 + v ^ 2) :=
    mul_le_mul_of_nonneg_right (le_abs_self B) (by positivity)
  have h₄ : |B| * (u ^ 2 + v ^ 2) ≤
      |B| * (A₁ + B₁ * (z.1 ^ 2 + z.2 ^ 2) + (A₂ + B₂ * (z.1 ^ 2 + z.2 ^ 2))) :=
    mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg B)
  linarith

end QuadBounded

/-- `point` is affine in `(z₁, z₂)`. -/
theorem point_affine (p : Predictive K N) (θ : Fin K) (n : Fin N) (z : ℝ × ℝ) :
    point p θ n z = (√(p.v θ) * z.1 + 0 * z.2 + p.m θ,
      p.c θ n / p.v θ * √(p.v θ) * z.1 + √(p.vs θ n - p.c θ n ^ 2 / p.v θ) * z.2 + p.ms θ n) :=
  Prod.ext (by simp only [point]; ring) (by simp only [point]; ring)

/-- Quadratic growth in `(y, y*)` gives quadratic growth in `z` at `point θ z`. -/
theorem QuadBounded.comp_point {g : ℝ × ℝ → ℝ} (hg : QuadBounded g) (p : Predictive K N)
    (θ : Fin K) (n : Fin N) : QuadBounded fun z => g (point p θ n z) :=
  (hg.comp_affine (√(p.v θ)) 0 (p.m θ) (p.c θ n / p.v θ * √(p.v θ))
    (√(p.vs θ n - p.c θ n ^ 2 / p.v θ)) (p.ms θ n)).congr fun z => by rw [point_affine]

/-- At `point θ z`, measurable `g` of quadratic growth is integrable under standardised noise. -/
theorem QuadBounded.integrable_point {ρ : Measure (ℝ × ℝ)} (hρ : Standardised ρ)
    (p : Predictive K N) (θ : Fin K) (n : Fin N) {g : ℝ × ℝ → ℝ} (hg : QuadBounded g)
    (hm : Measurable g) : Integrable (fun z => g (point p θ n z)) ρ := by
  obtain ⟨A, B, h⟩ := hg.comp_point p θ n
  exact (hρ.integrable_bound A B).mono' (hm.comp (measurable_point p θ n)).aestronglyMeasurable
    (ae_of_all _ fun z => (Real.norm_eq_abs _).trans_le (h z))

/-- Measurable `g` of quadratic growth is integrable under each hypothesis's law. -/
theorem QuadBounded.integrable_law (p : Predictive K N) (θ : Fin K) (n : Fin N)
    {g : ℝ × ℝ → ℝ} (hg : QuadBounded g) (hm : Measurable g) : Integrable g (law p θ n) := by
  rw [law, integrable_map_measure hm.aestronglyMeasurable (measurable_point p θ n).aemeasurable]
  exact hg.integrable_point standardised_normal p θ n hm

/-! ## The pointwise mutual information grows at most quadratically -/

/-- A Gaussian log-density whose argument minus its mean is affine grows quadratically. -/
theorem quad_log_pdf {var : ℝ} (hvar : 0 < var) (μ t : ℝ × ℝ → ℝ) (a b c : ℝ)
    (h : ∀ x, t x - μ x = a * x.1 + b * x.2 + c) :
    QuadBounded fun x => log (pdf (μ x) var (t x)) :=
  ((QuadBounded.const (-(1 / 2) * log (2 * π) - (1 / 2) * log var)).add
    ((QuadBounded.affine_sq a b c).const_mul (-(1 / (2 * var))))).congr fun x => by
      rw [log_pdf_eq hvar, h x]
      ring

/-- The log of each hypothesis's joint density grows quadratically. -/
theorem quad_log_jointPDF {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    QuadBounded fun x => log (jointPDF p θ n x.1 x.2) := by
  have hv := (hp θ n).1
  have hvc := condVar_pos hp θ n
  refine ((quad_log_pdf hv (fun _ => p.m θ) (fun x => x.1) 1 0 (-p.m θ) fun x => by ring).add
    (quad_log_pdf hvc (fun x => p.ms θ n + p.c θ n / p.v θ * (x.1 - p.m θ)) (fun x => x.2)
      (-(p.c θ n / p.v θ)) 1 (p.c θ n / p.v θ * p.m θ - p.ms θ n) fun x => by ring)).congr
    fun x => ?_
  rw [jointPDF, Real.log_mul (pdf_pos hv _ _).ne' (pdf_pos hvc _ _).ne']

/-- `log (Σ_l w l f l)` lies between `log (w θ₀) + log (f θ₀)` and `log (Σ_l w l C l)`. -/
theorem log_mix_bounds {w f C : Fin K → ℝ} (hw : ∀ l, 0 ≤ w l) {θ₀ : Fin K} (hθ₀ : 0 < w θ₀)
    (hf : ∀ l, 0 < f l) (hC : ∀ l, f l ≤ C l) :
    log (w θ₀) + log (f θ₀) ≤ log (∑ l, w l * f l) ∧
      log (∑ l, w l * f l) ≤ log (∑ l, w l * C l) := by
  have hle : w θ₀ * f θ₀ ≤ ∑ l, w l * f l :=
    Finset.single_le_sum (f := fun l => w l * f l) (fun l _ => mul_nonneg (hw l) (hf l).le)
      (Finset.mem_univ θ₀)
  have hpos : 0 < w θ₀ * f θ₀ := mul_pos hθ₀ (hf θ₀)
  refine ⟨?_, Real.log_le_log (hpos.trans_le hle)
    (Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left (hC l) (hw l))⟩
  rw [← Real.log_mul hθ₀.ne' (hf θ₀).ne']
  exact Real.log_le_log hpos hle

/-- The log of a mixture of bounded positive densities with quadratic logs grows quadratically. -/
theorem quad_log_mix {w : Fin K → ℝ} (hw : Posterior w) {f : Fin K → ℝ × ℝ → ℝ}
    (hpos : ∀ l x, 0 < f l x) (hbdd : ∀ l, ∃ C, ∀ x, f l x ≤ C)
    (hq : ∀ l, QuadBounded fun x => log (f l x)) :
    QuadBounded fun x => log (∑ l, w l * f l x) := by
  obtain ⟨θ₀, hθ₀⟩ := exists_pos_weight hw
  choose C hC using hbdd
  exact QuadBounded.of_le ((QuadBounded.const (log (w θ₀))).add (hq θ₀))
    (QuadBounded.const (log (∑ l, w l * C l)))
    fun x => log_mix_bounds hw.1 hθ₀ (fun l => hpos l x) fun l => hC l x

/-- The log of the mixture's density of `y` grows quadratically. -/
theorem quad_log_mixY {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N} (hp : p.Valid)
    (n : Fin N) : QuadBounded fun x => log (∑ l, w l * pdf (p.m l) (p.v l) x.1) :=
  quad_log_mix hw (f := fun l x => pdf (p.m l) (p.v l) x.1)
    (fun l x => pdf_pos (hp l n).1 _ _) (fun l => ⟨_, fun x => pdf_le _ _ _⟩)
    fun l => quad_log_pdf (hp l n).1 _ _ 1 0 (-p.m l) fun x => by ring

/-- The mixture's pointwise mutual information grows at most quadratically. -/
theorem quad_mixturePMI {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N} (hp : p.Valid)
    (n : Fin N) : QuadBounded (mixturePMI w p n) :=
  ((quad_log_mix hw (f := fun l x => jointPDF p l n x.1 x.2)
      (fun l x => jointPDF_pos hp l n _ _) (fun l => ⟨_, fun x => jointPDF_le p l n _ _⟩)
      fun l => quad_log_jointPDF hp l n).sub (quad_log_mixY hw hp n)).sub
    (quad_log_mix hw (f := fun l x => pdf (p.ms l n) (p.vs l n) x.2)
      (fun l x => pdf_pos (hp l n).2.1 _ _) (fun l => ⟨_, fun x => pdf_le _ _ _⟩)
      fun l => quad_log_pdf (hp l n).2.1 _ _ 0 1 (-p.ms l n) fun x => by ring)

theorem measurable_mixturePMI (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) :
    Measurable (mixturePMI w p n) := by
  unfold mixturePMI
  have h0 : Measurable fun x : ℝ × ℝ => ∑ l, w l * jointPDF p l n x.1 x.2 :=
    Finset.measurable_sum _ fun l _ => (measurable_jointPDF p l n).const_mul _
  have h1 : Measurable fun x : ℝ × ℝ => ∑ l, w l * pdf (p.m l) (p.v l) x.1 :=
    Finset.measurable_sum _ fun l _ => ((measurable_pdf _ _).comp measurable_fst).const_mul _
  have h2 : Measurable fun x : ℝ × ℝ => ∑ l, w l * pdf (p.ms l n) (p.vs l n) x.2 :=
    Finset.measurable_sum _ fun l _ => ((measurable_pdf _ _).comp measurable_snd).const_mul _
  exact (h0.log.sub h1.log).sub h2.log

/-- The mixture's pointwise mutual information is continuous. -/
theorem continuous_mixturePMI {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) : Continuous (mixturePMI w p n) := by
  have h0 : Continuous fun x : ℝ × ℝ => ∑ l, w l * jointPDF p l n x.1 x.2 :=
    continuous_finsetSum _ fun l _ => continuous_const.mul (continuous_jointPDF p l n)
  have h1 : Continuous fun x : ℝ × ℝ => ∑ l, w l * pdf (p.m l) (p.v l) x.1 :=
    continuous_finsetSum _ fun l _ =>
      continuous_const.mul (continuous_pdf _ continuous_const continuous_fst)
  have h2 : Continuous fun x : ℝ × ℝ => ∑ l, w l * pdf (p.ms l n) (p.vs l n) x.2 :=
    continuous_finsetSum _ fun l _ =>
      continuous_const.mul (continuous_pdf _ continuous_const continuous_snd)
  exact ((h0.log fun x => (mix_pos hw fun l => jointPDF_pos hp l n _ _).ne').sub
    (h1.log fun x => (mix_pos hw fun l => pdf_pos (hp l n).1 _ _).ne')).sub
    (h2.log fun x => (mix_pos hw fun l => pdf_pos (hp l n).2.1 _ _).ne')

/-- At `point θ z`, `mixturePMI` is integrable under any standardised noise. -/
theorem integrable_mixturePMI {ρ : Measure (ℝ × ℝ)} (hρ : Standardised ρ) {w : Fin K → ℝ}
    (hw : Posterior w) {p : Predictive K N} (hp : p.Valid) (θ : Fin K) (n : Fin N) :
    Integrable (fun z => mixturePMI w p n (point p θ n z)) ρ :=
  (quad_mixturePMI hw hp n).integrable_point hρ p θ n (measurable_mixturePMI w p n)

/-- `mixturePMI` is integrable under each hypothesis's law. -/
theorem integrable_mixturePMI_law {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (θ : Fin K) (n : Fin N) : Integrable (mixturePMI w p n) (law p θ n) :=
  (quad_mixturePMI hw hp n).integrable_law p θ n (measurable_mixturePMI w p n)

/-! ## Mutual information from a density, and the theorem -/

/-- A function integrable under each component is integrable under the mixture. -/
theorem integrable_sum_smul {X : Type*} [MeasurableSpace X] (w : Fin K → ℝ)
    {μ : Fin K → Measure X} {h : X → ℝ} (hint : ∀ θ, Integrable h (μ θ)) :
    Integrable h (∑ θ, ENNReal.ofReal (w θ) • μ θ) :=
  integrable_finsetSum_measure.mpr fun θ _ => (hint θ).smul_measure ENNReal.ofReal_ne_top

/-- The integral under a mixture is the mixture of the integrals. -/
theorem integral_sum_smul {X : Type*} [MeasurableSpace X] {w : Fin K → ℝ} (hw : ∀ θ, 0 ≤ w θ)
    {μ : Fin K → Measure X} {h : X → ℝ} (hint : ∀ θ, Integrable h (μ θ)) :
    ∫ x, h x ∂(∑ θ, ENNReal.ofReal (w θ) • μ θ) = ∑ θ, w θ * ∫ x, h x ∂μ θ := by
  rw [integral_finsetSum_measure fun θ _ => (hint θ).smul_measure ENNReal.ofReal_ne_top]
  refine Finset.sum_congr rfl fun θ _ => ?_
  rw [integral_smul_measure, ENNReal.toReal_ofReal (hw θ), smul_eq_mul]

/-- An expectation under the mixture is the weighted sum of those under each `θ`. -/
theorem integral_mixture {w : Fin K → ℝ} (hw : Posterior w) (p : Predictive K N) (n : Fin N)
    {f : ℝ × ℝ → ℝ} (hf : ∀ θ, Integrable f (law p θ n)) :
    ∫ x, f x ∂mixture w p n = ∑ θ, w θ * ∫ x, f x ∂law p θ n := by
  rw [mixture_eq]
  exact integral_sum_smul hw.1 hf

/-- Density `R` against the product of the marginals, `log R` integrable: `I = E[log R] < ∞`. -/
theorem mutualInfo_of_eq_withDensity {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    {P : Measure (α × β)} [IsProbabilityMeasure P] {R : α × β → ℝ≥0∞} (hR : Measurable R)
    (hP : P = ((P.map Prod.fst).prod (P.map Prod.snd)).withDensity R)
    (hint : Integrable (fun x => log (R x).toReal) P) :
    mutualInfo P ≠ ∞ ∧ (mutualInfo P).toReal = ∫ x, log (R x).toReal ∂P := by
  set Q := (P.map Prod.fst).prod (P.map Prod.snd) with hQdef
  have hac : P ≪ Q := by
    have h := withDensity_absolutelyContinuous Q R
    rwa [← hP] at h
  have hllr : llr P Q =ᵐ[P] fun x => log (R x).toReal := by
    have h := Measure.rnDeriv_withDensity Q hR
    rw [← hP] at h
    filter_upwards [hac.ae_eq h] with x hx
    rw [llr, hx]
  have hint' : Integrable (llr P Q) P := hint.congr hllr.symm
  refine ⟨klDiv_ne_top hac hint', ?_⟩
  rw [mutualInfo, ← hQdef, toReal_klDiv hac hint', integral_congr_ae hllr, probReal_univ,
    probReal_univ, add_sub_cancel_right]

/-- The mixture has a density against the product of its marginals, with logarithm `mixturePMI`. -/
theorem mixture_eq_withDensity_prod {w : Fin K → ℝ} (hw : Posterior w) {p : Predictive K N}
    (hp : p.Valid) (n : Fin N) :
    ∃ R : ℝ × ℝ → ℝ≥0∞, Measurable R ∧
      mixture w p n = (((mixture w p n).map Prod.fst).prod
        ((mixture w p n).map Prod.snd)).withDensity R ∧
      ∀ x, log (R x).toReal = mixturePMI w p n x := by
  have h0pos : ∀ x : ℝ × ℝ, 0 < ∑ l, w l * jointPDF p l n x.1 x.2 := fun x =>
    mix_pos hw fun l => jointPDF_pos hp l n _ _
  have h1pos : ∀ y, 0 < ∑ l, w l * pdf (p.m l) (p.v l) y := fun y =>
    mix_pos hw fun l => pdf_pos (hp l n).1 _ _
  have h2pos : ∀ ys, 0 < ∑ l, w l * pdf (p.ms l n) (p.vs l n) ys := fun ys =>
    mix_pos hw fun l => pdf_pos (hp l n).2.1 _ _
  have h0m : Measurable fun x : ℝ × ℝ => ∑ l, w l * jointPDF p l n x.1 x.2 :=
    Finset.measurable_sum _ fun l _ => (measurable_jointPDF p l n).const_mul _
  have h1m : Measurable fun y => ∑ l, w l * pdf (p.m l) (p.v l) y :=
    Finset.measurable_sum _ fun l _ => (measurable_pdf _ _).const_mul _
  have h2m : Measurable fun ys => ∑ l, w l * pdf (p.ms l n) (p.vs l n) ys :=
    Finset.measurable_sum _ fun l _ => (measurable_pdf _ _).const_mul _
  -- The product of the marginals has the product of their densities, `D`.
  set D : ℝ × ℝ → ℝ≥0∞ := fun x => ENNReal.ofReal
    ((∑ l, w l * pdf (p.m l) (p.v l) x.1) * ∑ l, w l * pdf (p.ms l n) (p.vs l n) x.2) with hD
  have hDm : Measurable D :=
    ((h1m.comp measurable_fst).mul (h2m.comp measurable_snd)).ennreal_ofReal
  have hQ : ((mixture w p n).map Prod.fst).prod ((mixture w p n).map Prod.snd) =
      volume.withDensity D := by
    rw [mixture_map_fst hw hp n, mixture_map_snd hw hp n, Measure.volume_eq_prod,
      prod_withDensity h1m.ennreal_ofReal h2m.ennreal_ofReal]
    congr 1
    funext x
    exact (ENNReal.ofReal_mul (h1pos x.1).le).symm
  -- So the mixture has the ratio of the densities, `R`.
  set R : ℝ × ℝ → ℝ≥0∞ := fun x => ENNReal.ofReal ((∑ l, w l * jointPDF p l n x.1 x.2) /
    ((∑ l, w l * pdf (p.m l) (p.v l) x.1) * ∑ l, w l * pdf (p.ms l n) (p.vs l n) x.2))
    with hR
  have hRm : Measurable R :=
    (h0m.div ((h1m.comp measurable_fst).mul (h2m.comp measurable_snd))).ennreal_ofReal
  refine ⟨R, hRm, ?_, fun x => ?_⟩
  · rw [hQ, ← withDensity_mul _ hDm hRm, mixture_eq_withDensity hw hp n]
    congr 1
    funext x
    rw [Pi.mul_apply, hD, hR, ← ENNReal.ofReal_mul (mul_pos (h1pos x.1) (h2pos x.2)).le,
      mul_div_cancel₀ _ (mul_pos (h1pos x.1) (h2pos x.2)).ne']
  · have hpos := mul_pos (h1pos x.1) (h2pos x.2)
    rw [hR, ENNReal.toReal_ofReal (div_pos (h0pos x) hpos).le,
      Real.log_div (h0pos x).ne' hpos.ne', Real.log_mul (h1pos x.1).ne' (h2pos x.2).ne',
      mixturePMI]
    ring

/-- The mixture's `I(y; y*_n)` is finite: it is `Σ_θ w θ · E_θ[mixturePMI]`. -/
theorem mutualInfo_mixture_toReal (w : Fin K → ℝ) (p : Predictive K N)
    (hw : Posterior w) (hp : p.Valid) (n : Fin N) :
    mutualInfo (mixture w p n) ≠ ∞ ∧
      (mutualInfo (mixture w p n)).toReal =
        ∑ θ, w θ * ∫ x, mixturePMI w p n x ∂law p θ n := by
  obtain ⟨R, hRm, hPQ, hlog⟩ := mixture_eq_withDensity_prod hw hp n
  have : IsProbabilityMeasure (mixture w p n) := isProbabilityMeasure_mixture hw p n
  have hθ := fun θ => integrable_mixturePMI_law hw hp θ n
  have hint : Integrable (fun x => log (R x).toReal) (mixture w p n) := by
    simp_rw [hlog]
    rw [mixture_eq]
    exact integrable_sum_smul w hθ
  obtain ⟨h1, h2⟩ := mutualInfo_of_eq_withDensity hRm hPQ hint
  refine ⟨h1, h2.trans ?_⟩
  simp_rw [hlog]
  exact integral_mixture hw p n hθ

/-- **Claim 1.** With normal noise, the score is hyperparameter-aware EPIG, which is finite. -/
theorem score_normal (w : Fin K → ℝ) (p : Predictive K N) (hw : Posterior w) (hp : p.Valid) :
    (∀ n, mutualInfo (mixture w p n) ≠ ∞) ∧ score normal w p = hpEpigTrue w p := by
  refine ⟨fun n => (mutualInfo_mixture_toReal w p hw hp n).1, ?_⟩
  rw [hpEpigTrue, score]
  congr 1
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [(mutualInfo_mixture_toReal w p hw hp n).2]
  exact Finset.sum_congr rfl fun θ _ => by
    rw [integral_law p θ n (measurable_mixturePMI w p n)]

end

end ActiveLearning
