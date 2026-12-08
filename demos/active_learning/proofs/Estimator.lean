import demos.active_learning.Spec
import Mathlib.Algebra.Group.ForwardDiff
import Mathlib.Algebra.Polynomial.Degree.Lemmas
import Mathlib.Tactic

/-!
# Proof: an estimator's expectation is a polynomial in `s`

For `Impossibility.lean` (claim 9). Each outcome of `M` draws from `twoPoint s` has
probability `s^a (1 - s)^(M - a)`, so `E[T]` is a polynomial in `s` of degree at most
`M` (`exists_poly_estimator`); if some `E_μ[T x]` is not finite, Lean's integral is
`0`, also a polynomial. Such a polynomial has `k`-th difference `0` for `k > M`
(`sum_eval_eq_zero`).
-/

namespace ActiveLearning

open MeasureTheory Polynomial Finset
open scoped ENNReal fwdDiff

noncomputable section

namespace Impossibility

/-- `ν.prod μ`, for `ν` on a finite set: the sum over `x` of `ν {x}` times `μ` placed at `x`. -/
theorem prod_eq_sum_map {α Ω : Type*} [Fintype α] [MeasurableSpace α]
    [MeasurableSingletonClass α] [MeasurableSpace Ω] (ν : Measure α) (μ : Measure Ω)
    [SFinite μ] :
    ν.prod μ = ∑ x, ν {x} • μ.map (Prod.mk x) := by
  conv_lhs => rw [← Measure.sum_smul_dirac ν]
  rw [Measure.prod_sum_left, Measure.sum_fintype]
  refine sum_congr rfl fun x _ => ?_
  rw [Measure.prod_smul_left, Measure.dirac_prod]

theorem twoPoint_nonneg {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (θ : Fin 2) :
    0 ≤ twoPoint s θ := by
  fin_cases θ <;> simp [twoPoint, hs.1, hs.2]

theorem twoPoint_pos {s : ℝ} (hs : s ∈ Set.Ioo (0 : ℝ) 1) (θ : Fin 2) :
    0 < twoPoint s θ := by
  fin_cases θ <;> simp [twoPoint, hs.1, hs.2]

/-- The probability that `M` draws from `twoPoint s` are `x`: `Π_i twoPoint s (x i)`. -/
theorem hypDraws_singleton {s : ℝ} (hs : s ∈ Set.Icc (0 : ℝ) 1) (M : ℕ)
    (x : Fin M → Fin 2) :
    hypDraws s M {x} = ENNReal.ofReal (∏ i, twoPoint s (x i)) := by
  have hfin : IsFiniteMeasure
      (∑ θ : Fin 2, ENNReal.ofReal (twoPoint s θ) • Measure.dirac θ) :=
    ⟨by simp⟩
  rw [hypDraws, ← Set.univ_pi_singleton, Measure.pi_pi,
    ENNReal.ofReal_prod_of_nonneg fun i _ => twoPoint_nonneg hs _]
  refine prod_congr rfl fun i _ => ?_
  rw [Measure.finsetSum_apply, sum_eq_single (x i)]
  · simp
  · intro θ _ hθ
    simp [hθ]
  · simp

/-- For `s ∈ (0, 1)`, `E[T]` is `P(s)` for a polynomial `P` of degree at most `M`. -/
theorem exists_poly_estimator (M : ℕ) {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (T : (Fin M → Fin 2) → Ω → ℝ) :
    ∃ P : ℝ[X], P.natDegree ≤ M ∧ ∀ s ∈ Set.Ioo (0 : ℝ) 1,
      ∫ x, T x.1 x.2 ∂((hypDraws s M).prod μ) = P.eval s := by
  classical
  -- One draw's probability, as a polynomial in `s`.
  let Q : Fin 2 → ℝ[X] := fun θ => if θ = 0 then X else 1 - X
  have hQ : ∀ θ s, (Q θ).eval s = twoPoint s θ := by
    intro θ s
    fin_cases θ <;> simp [Q, twoPoint]
  have hQdeg : ∀ θ, (Q θ).natDegree ≤ 1 := by
    intro θ
    fin_cases θ
    · simp [Q]
    · exact (natDegree_sub_le _ _).trans (by simp)
  -- `Σ_x t x · P(x)`, as a polynomial in `s`.
  let poly : ((Fin M → Fin 2) → ℝ) → ℝ[X] := fun t => ∑ x, C (t x) * ∏ i, Q (x i)
  have hdeg : ∀ t, (poly t).natDegree ≤ M := by
    intro t
    refine natDegree_sum_le_of_forall_le _ _ fun x _ => ?_
    refine (natDegree_C_mul_le _ _).trans ((natDegree_prod_le _ _).trans ?_)
    calc ∑ i, (Q (x i)).natDegree ≤ ∑ _i : Fin M, 1 := sum_le_sum fun i _ => hQdeg _
      _ = M := by simp
  have heval : ∀ t s, (poly t).eval s = ∑ x, t x * ∏ i, twoPoint s (x i) := by
    intro t s
    simp [poly, eval_finsetSum, eval_prod, hQ]
  have hcoef : ∀ s ∈ Set.Ioo (0 : ℝ) 1, ∀ x : Fin M → Fin 2, 0 < ∏ i, twoPoint s (x i) :=
    fun s hs x => prod_pos fun i _ => twoPoint_pos hs _
  have hdecomp : ∀ s ∈ Set.Ioo (0 : ℝ) 1, (hypDraws s M).prod μ =
      ∑ x, ENNReal.ofReal (∏ i, twoPoint s (x i)) • μ.map (Prod.mk x) := by
    intro s hs
    rw [prod_eq_sum_map]
    simp_rw [hypDraws_singleton ⟨hs.1.le, hs.2.le⟩]
  by_cases hint : ∀ x, Integrable (T x) μ
  · -- Every `T x` is integrable: the expectation is `Σ_x P(x) E_μ[T x]`.
    refine ⟨poly fun x => ∫ ω, T x ω ∂μ, hdeg _, fun s hs => ?_⟩
    rw [heval, hdecomp s hs, integral_finsetSum_measure]
    · refine sum_congr rfl fun x _ => ?_
      rw [integral_smul_measure, (measurableEmbedding_prodMk_left x).integral_map,
        ENNReal.toReal_ofReal (hcoef s hs x).le, smul_eq_mul, mul_comm]
    · intro x _
      exact ((measurableEmbedding_prodMk_left x).integrable_map_iff
        (g := fun z : (Fin M → Fin 2) × Ω => T z.1 z.2)).mpr (hint x) |>.smul_measure
        ENNReal.ofReal_ne_top
  · -- Some `T x₀` is not: then neither is `T` for any `s` in `(0, 1)`.
    simp only [not_forall] at hint
    obtain ⟨x₀, hx₀⟩ := hint
    refine ⟨0, by simp, fun s hs => ?_⟩
    rw [eval_zero]
    refine integral_undef fun h => hx₀ ?_
    rw [hdecomp s hs, integrable_finsetSum_measure] at h
    have h' := h x₀ (mem_univ _)
    rw [integrable_smul_measure (ENNReal.ofReal_pos.mpr (hcoef s hs x₀)).ne'
      ENNReal.ofReal_ne_top, (measurableEmbedding_prodMk_left x₀).integrable_map_iff] at h'
    exact h'

/-- The `k`-th difference of a polynomial of degree less than `k` is `0`. -/
theorem sum_eval_eq_zero (P : ℝ[X]) {k : ℕ} (hk : P.natDegree < k) (δ : ℝ) :
    ∑ j ∈ range (k + 1), (-1 : ℝ) ^ (k - j) * k.choose j * P.eval ((j + 1) * δ) = 0 := by
  set Q := P.comp (C δ * X + C δ)
  have hQ : Q.natDegree < k :=
    calc Q.natDegree ≤ P.natDegree * (C δ * X + C δ).natDegree := natDegree_comp_le
      _ ≤ P.natDegree * 1 := Nat.mul_le_mul_left _ natDegree_linear_le
      _ < k := by simpa using hk
  have h := congrFun (fwdDiff_iter_eq_zero_of_degree_lt hQ) 0
  rw [fwdDiff_iter_eq_sum_shift, Pi.zero_apply] at h
  rw [← h]
  refine sum_congr rfl fun j _ => ?_
  have harg : eval ((0 : ℝ) + j • (1 : ℝ)) Q = eval ((j + 1) * δ) P := by
    simp only [Q, eval_comp, eval_add, eval_mul, eval_C, eval_X, zero_add, nsmul_eq_mul,
      mul_one]
    congr 1
    ring
  rw [harg, zsmul_eq_mul]
  push_cast
  ring

end Impossibility

end

end ActiveLearning
