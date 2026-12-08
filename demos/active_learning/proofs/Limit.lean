import demos.active_learning.proofs.Law
import Mathlib.MeasureTheory.Measure.FiniteMeasureProd

/-!
# Proof: for standardised noise, weak convergence is enough

`ConvergesToNormal` asks for every continuous `f` that grows at most quadratically, not
only bounded ones. For standardised noise the two agree
(`tendsto_integral_of_standardised`): clamp `f` to `[-k, k]`, and bound what that
changes by the excess over `k` of `A + B (z₁² + z₂²)`, whose expectation is `A + 2B`.
-/

namespace ActiveLearning

open MeasureTheory Filter
open scoped Topology

/-- Clamping `a` to `[-k, k]` changes it by at most the excess over `k` of any `b ≥ |a|`. -/
theorem abs_sub_clamp_le {a b k : ℝ} (hab : |a| ≤ b) :
    |a - max (-k) (min a k)| ≤ b - min b k := by
  obtain ⟨h1, h2⟩ := abs_le.mp hab
  rw [abs_le]
  constructor <;> simp only [min_def, max_def] <;> split_ifs <;> linarith

/-- Under weak convergence, `∫ g` converges if `|g| ≤ h` and `∫ h` converges. -/
theorem tendsto_integral_of_abs_le {X : Type*} [TopologicalSpace X] [MeasurableSpace X]
    [OpensMeasurableSpace X] {ν : ℕ → ProbabilityMeasure X} {ν₀ : ProbabilityMeasure X}
    (hν : Tendsto ν atTop (𝓝 ν₀)) {g h : X → ℝ} (hg : Continuous g) (hh : Continuous h)
    (hgh : ∀ x, |g x| ≤ h x) (hi : ∀ n, Integrable h (ν n)) (hi₀ : Integrable h ν₀)
    (hlim : Tendsto (fun n => ∫ x, h x ∂(ν n : Measure X)) atTop
      (𝓝 (∫ x, h x ∂(ν₀ : Measure X)))) :
    Tendsto (fun n => ∫ x, g x ∂(ν n : Measure X)) atTop
      (𝓝 (∫ x, g x ∂(ν₀ : Measure X))) := by
  have hh0 : ∀ x, 0 ≤ h x := fun x => (abs_nonneg _).trans (hgh x)
  -- `g` clamped to `[-k, k]`, and `h` capped at `k`, are bounded by `k`.
  have hclamp : ∀ (k : ℕ) x, ‖max (-(k : ℝ)) (min (g x) k)‖ ≤ k := fun k x => by
    have : (0 : ℝ) ≤ k := k.cast_nonneg
    rw [Real.norm_eq_abs, abs_le]
    exact ⟨le_max_left _ _, max_le (by linarith) (min_le_right _ _)⟩
  have hmin : ∀ (k : ℕ) x, ‖min (h x) k‖ ≤ k := fun k x => by
    have : (0 : ℝ) ≤ k := k.cast_nonneg
    rw [Real.norm_eq_abs, abs_le]
    exact ⟨le_min (by linarith [hh0 x]) (by linarith), min_le_right _ _⟩
  -- Weak convergence, for bounded continuous functions.
  have hbcf : ∀ f : X → ℝ, Continuous f → ∀ k : ℕ, (∀ x, ‖f x‖ ≤ k) →
      Tendsto (fun n => ∫ x, f x ∂(ν n : Measure X)) atTop
        (𝓝 (∫ x, f x ∂(ν₀ : Measure X))) :=
    fun f hf k hfk => ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.mp hν
      (BoundedContinuousFunction.ofNormedAddCommGroup f hf k hfk)
  -- Clamping changes `∫ g` by at most the integral of the excess of `h` over `k`.
  have key : ∀ (μ : Measure X) [IsFiniteMeasure μ], Integrable h μ → ∀ k : ℕ,
      |∫ x, g x ∂μ - ∫ x, max (-(k : ℝ)) (min (g x) k) ∂μ| ≤
        ∫ x, h x ∂μ - ∫ x, min (h x) k ∂μ := by
    intro μ _ hhμ k
    have hgμ : Integrable g μ :=
      hhμ.mono' hg.aestronglyMeasurable (ae_of_all _ fun x => by
        rw [Real.norm_eq_abs]
        exact hgh x)
    have hcμ : Integrable (fun x => max (-(k : ℝ)) (min (g x) k)) μ :=
      (integrable_const (k : ℝ)).mono'
        (continuous_const.max (hg.min continuous_const)).aestronglyMeasurable
        (ae_of_all _ (hclamp k))
    have hmμ : Integrable (fun x => min (h x) k) μ :=
      (integrable_const (k : ℝ)).mono' (hh.min continuous_const).aestronglyMeasurable
        (ae_of_all _ (hmin k))
    rw [← integral_sub hgμ hcμ, ← integral_sub hhμ hmμ]
    exact abs_integral_le_integral_abs.trans
      (integral_mono (hgμ.sub hcμ).abs (hhμ.sub hmμ) fun x => abs_sub_clamp_le (hgh x))
  -- Under the limit, the integral of `h` capped at `k` tends to that of `h`.
  have htrunc : Tendsto (fun k : ℕ => ∫ x, min (h x) k ∂(ν₀ : Measure X)) atTop
      (𝓝 (∫ x, h x ∂(ν₀ : Measure X))) := by
    refine tendsto_integral_of_dominated_convergence h
      (fun k => (hh.min continuous_const).aestronglyMeasurable) hi₀
      (fun k => ae_of_all _ fun x => ?_) (ae_of_all _ fun x => ?_)
    · rw [Real.norm_eq_abs, abs_of_nonneg (le_min (hh0 x) k.cast_nonneg)]
      exact min_le_left _ _
    · refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_ge_atTop ⌈h x⌉₊] with k hk
      exact (min_eq_left (Nat.ceil_le.mp hk)).symm
  -- An `ε / 4` argument.
  rw [Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨k, hk⟩ := (htrunc.eventually (lt_mem_nhds (show
    ∫ x, h x ∂(ν₀ : Measure X) - ε / 4 < ∫ x, h x ∂(ν₀ : Measure X) by linarith))).exists
  have hb : Tendsto (fun n => ∫ x, max (-(k : ℝ)) (min (g x) k) ∂(ν n : Measure X)) atTop
      (𝓝 (∫ x, max (-(k : ℝ)) (min (g x) k) ∂(ν₀ : Measure X))) :=
    hbcf _ (continuous_const.max (hg.min continuous_const)) k (hclamp k)
  have hm : Tendsto (fun n => ∫ x, min (h x) k ∂(ν n : Measure X)) atTop
      (𝓝 (∫ x, min (h x) k ∂(ν₀ : Measure X))) :=
    hbcf _ (hh.min continuous_const) k (hmin k)
  have h1 := Metric.tendsto_nhds.mp hb (ε / 4) (by positivity)
  have h2 := (hlim.sub hm).eventually (gt_mem_nhds (show
    ∫ x, h x ∂(ν₀ : Measure X) - ∫ x, min (h x) k ∂(ν₀ : Measure X) < ε / 4 by linarith))
  filter_upwards [h1, h2] with n hn1 hn2
  have e1 := abs_le.mp (key (ν n) (hi n) k)
  have e2 := abs_le.mp (key ν₀ hi₀ k)
  rw [Real.dist_eq] at hn1 ⊢
  have e3 := abs_lt.mp hn1
  rw [abs_lt]
  constructor <;> linarith [e1.1, e1.2, e2.1, e2.2, e3.1, e3.2]

/-- For standardised noise, weak convergence gives convergence for quadratic growth. -/
theorem tendsto_integral_of_standardised {ρ : ℕ → ProbabilityMeasure (ℝ × ℝ)}
    {ρ₀ : ProbabilityMeasure (ℝ × ℝ)} (hρ : Tendsto ρ atTop (𝓝 ρ₀))
    (hs : ∀ r, Standardised (ρ r : Measure (ℝ × ℝ)))
    (hs₀ : Standardised (ρ₀ : Measure (ℝ × ℝ))) {g : ℝ × ℝ → ℝ} (hg : Continuous g)
    {A B : ℝ} (hbound : ∀ z : ℝ × ℝ, |g z| ≤ A + B * (z.1 ^ 2 + z.2 ^ 2)) :
    Tendsto (fun r => ∫ z, g z ∂(ρ r : Measure (ℝ × ℝ))) atTop
      (𝓝 (∫ z, g z ∂(ρ₀ : Measure (ℝ × ℝ)))) := by
  have hgh : ∀ z : ℝ × ℝ, |g z| ≤ A + max B 0 * (z.1 ^ 2 + z.2 ^ 2) := fun z =>
    (hbound z).trans (by gcongr; exact le_max_left _ _)
  refine tendsto_integral_of_abs_le hρ hg (by fun_prop) hgh
    (fun r => (hs r).integrable_bound A _) (hs₀.integrable_bound A _) ?_
  simp only [(hs _).integral_bound, hs₀.integral_bound]
  exact tendsto_const_nhds

end ActiveLearning
