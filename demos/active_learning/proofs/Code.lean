import demos.active_learning.proofs.Mixture
import Mathlib.Tactic

/-!
# Proof: the code is the score with its rule's noise, which is standardised (claim 6)

An integral against the rule's noise is the rule's double sum (`integral_noise`). The
code's loops are Mathlib's sums (`sum_eq`). `logMix` is `log Σ_k w k · exp (lp k)`
whatever its shift (`logMix_eq`), so the code's three `logMix` terms are `mixturePMI`
(`code_pmi_eq`). The hypotheses of weight `0` that the code skips add `0`.
-/

namespace ActiveLearning

open MeasureTheory Real

variable {K N R : ℕ}

/-! ## The rule's noise -/

theorem sum_W_pos (q : Quadrature R) (hq : q.Valid) : 0 < ∑ j, q.W j := by
  obtain ⟨hW, i, -, -⟩ := hq
  exact Finset.sum_pos (fun j _ => hW j) ⟨i, Finset.mem_univ i⟩

theorem weight_pos (q : Quadrature R) (hq : q.Valid) (i : Fin R) : 0 < q.weight i :=
  div_pos (hq.1 i) (sum_W_pos q hq)

theorem sum_weight (q : Quadrature R) (hq : q.Valid) : ∑ i, q.weight i = 1 := by
  simp only [Quadrature.weight, ← Finset.sum_div]
  exact div_self (sum_W_pos q hq).ne'

/-- The nodes' variance under the scaled weights is positive, since two nodes differ. -/
theorem variance_pos (q : Quadrature R) (hq : q.Valid) :
    0 < ∑ j, q.weight j * (q.z j - ∑ k, q.weight k * q.z k) ^ 2 := by
  set μ := ∑ k, q.weight k * q.z k
  obtain ⟨i, j, hij⟩ := hq.2
  have hk : ∃ k, q.z k ≠ μ := by
    by_contra! h
    exact hij ((h i).trans (h j).symm)
  obtain ⟨k, hk⟩ := hk
  refine Finset.sum_pos' (fun l _ => mul_nonneg (weight_pos q hq l).le (sq_nonneg _))
    ⟨k, Finset.mem_univ k, mul_pos (weight_pos q hq k) ?_⟩
  exact lt_of_le_of_ne (sq_nonneg _) (pow_ne_zero 2 (sub_ne_zero.mpr hk)).symm

/-- The scaled nodes have mean `0` under the scaled weights. -/
theorem sum_weight_mul_node (q : Quadrature R) (hq : q.Valid) :
    ∑ i, q.weight i * q.node i = 0 := by
  set μ := ∑ k, q.weight k * q.z k with hμ
  set V := ∑ j, q.weight j * (q.z j - μ) ^ 2
  have h : ∀ i, q.weight i * q.node i = (q.weight i * q.z i - μ * q.weight i) / √V := by
    intro i
    simp only [Quadrature.node]
    ring
  simp only [h, ← Finset.sum_div, Finset.sum_sub_distrib, ← Finset.mul_sum, sum_weight q hq,
    ← hμ, mul_one, sub_self, zero_div]

/-- The scaled nodes have variance `1` under the scaled weights. -/
theorem sum_weight_mul_node_sq (q : Quadrature R) (hq : q.Valid) :
    ∑ i, q.weight i * q.node i ^ 2 = 1 := by
  set μ := ∑ k, q.weight k * q.z k
  set V := ∑ j, q.weight j * (q.z j - μ) ^ 2 with hV
  have hV0 : 0 < V := variance_pos q hq
  have h : ∀ i, q.weight i * q.node i ^ 2 = q.weight i * (q.z i - μ) ^ 2 / V := by
    intro i
    simp only [Quadrature.node]
    rw [div_pow, sq_sqrt hV0.le]
    ring
  simp only [h, ← Finset.sum_div, ← hV]
  exact div_self hV0.ne'

/-- Every function is integrable against a scaled point mass. -/
theorem integrable_smul_dirac {X : Type*} [MeasurableSpace X] [MeasurableSingletonClass X]
    (c : ℝ) (x : X) (f : X → ℝ) : Integrable f (ENNReal.ofReal c • Measure.dirac x) :=
  (integrable_dirac (by simp)).smul_measure ENNReal.ofReal_ne_top

/-- The integral against a scaled point mass of nonnegative weight. -/
theorem integral_smul_dirac {X : Type*} [MeasurableSpace X] [MeasurableSingletonClass X]
    {c : ℝ} (hc : 0 ≤ c) (x : X) (f : X → ℝ) :
    ∫ y, f y ∂(ENNReal.ofReal c • Measure.dirac x) = c * f x := by
  rw [integral_smul_measure, integral_dirac, ENNReal.toReal_ofReal hc, smul_eq_mul]

/-- An integral against the rule's noise is the rule's double sum. -/
theorem integral_noise (q : Quadrature R) (hq : q.Valid) (f : ℝ × ℝ → ℝ) :
    ∫ z, f z ∂q.noise = ∑ i, ∑ j, q.weight i * q.weight j * f (q.node i, q.node j) := by
  have hj : ∀ i, ∀ j ∈ (Finset.univ : Finset (Fin R)), Integrable f
      (ENNReal.ofReal (q.weight i * q.weight j) • Measure.dirac (q.node i, q.node j)) :=
    fun i j _ => integrable_smul_dirac _ _ f
  rw [Quadrature.noise, integral_finsetSum_measure fun i _ =>
    integrable_finsetSum_measure.2 (hj i)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [integral_finsetSum_measure (hj i)]
  exact Finset.sum_congr rfl fun j _ =>
    integral_smul_dirac (mul_nonneg (weight_pos q hq i).le (weight_pos q hq j).le) _ f

/-- A valid rule's noise is standardised. -/
theorem standardised_noise (q : Quadrature R) (hq : q.Valid) : Standardised q.noise := by
  have h1 := sum_weight q hq
  have hm := sum_weight_mul_node q hq
  have hv := sum_weight_mul_node_sq q hq
  refine ⟨⟨?_⟩, ?_, ?_, ?_, ?_, ?_⟩
  · simp only [Quadrature.noise, Measure.finsetSum_apply, Measure.smul_apply, measure_univ,
      smul_eq_mul, mul_one]
    simp_rw [← ENNReal.ofReal_sum_of_nonneg fun j _ =>
      mul_nonneg (weight_pos q hq _).le (weight_pos q hq j).le, ← Finset.mul_sum, h1, mul_one]
    rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => (weight_pos q hq i).le, h1,
      ENNReal.ofReal_one]
  all_goals rw [integral_noise q hq]
  · calc ∑ i, ∑ j, q.weight i * q.weight j * q.node i
        = (∑ i, q.weight i * q.node i) * ∑ j, q.weight j := by
          rw [Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ = 0 := by rw [hm, zero_mul]
  · calc ∑ i, ∑ j, q.weight i * q.weight j * q.node j
        = (∑ i, q.weight i) * ∑ j, q.weight j * q.node j := by
          rw [Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ = 0 := by rw [hm, mul_zero]
  · calc ∑ i, ∑ j, q.weight i * q.weight j * q.node i ^ 2
        = (∑ i, q.weight i * q.node i ^ 2) * ∑ j, q.weight j := by
          rw [Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ = 1 := by rw [hv, h1, mul_one]
  · calc ∑ i, ∑ j, q.weight i * q.weight j * q.node j ^ 2
        = (∑ i, q.weight i) * ∑ j, q.weight j * q.node j ^ 2 := by
          rw [Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ = 1 := by rw [hv, h1, mul_one]
  · calc ∑ i, ∑ j, q.weight i * q.weight j * (q.node i * q.node j)
        = (∑ i, q.weight i * q.node i) * ∑ j, q.weight j * q.node j := by
          rw [Finset.sum_mul_sum]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      _ = 0 := by rw [hm, zero_mul]

/-! ## The code's loops, vectors and functions over `ℝ` -/

/-- Reading entry `i` of `Vector.ofFn f` gives `f i`. -/
theorem getElem_ofFn_fin {α : Type} {n : ℕ} (f : Fin n → α) (i : Fin n) :
    (Vector.ofFn f)[i] = f i := by
  simp

/-- A left fold that adds `g 0, g 1, …` to `a` is `a + Σ_i g i`. -/
theorem foldl_add_eq_sum {n : ℕ} (g : Fin n → ℝ) (a : ℝ) :
    Fin.foldl n (fun s i => s + g i) a = a + ∑ i, g i := by
  induction n generalizing a with
  | zero => simp
  | succ n ih => rw [Fin.foldl_succ, ih, Fin.sum_univ_succ]; ring

/-- The code's `sum` is Mathlib's `∑`. -/
theorem sum_eq {n : ℕ} (f : Fin n → ℝ) : sum n f = ∑ i, f i := by
  rw [sum, foldl_add_eq_sum, zero_add]

theorem functions_sqrt (x : ℝ) : Functions.sqrt x = √x := rfl

theorem functions_log (x : ℝ) : Functions.log x = Real.log x := rfl

/-- The standardised rule's weights are the Spec's `Quadrature.weight`. -/
theorem standardise_weights (q : Quadrature R) (i : Fin R) :
    (Rule.standardise (⟨Vector.ofFn q.z, Vector.ofFn q.W⟩ : Rule ℝ R)).weights[i] =
      q.weight i := by
  simp only [Rule.standardise, getElem_ofFn_fin, sum_eq, Quadrature.weight]

/-- The standardised rule's nodes are the Spec's `Quadrature.node`. -/
theorem standardise_nodes (q : Quadrature R) (i : Fin R) :
    (Rule.standardise (⟨Vector.ofFn q.z, Vector.ofFn q.W⟩ : Rule ℝ R)).nodes[i] =
      q.node i := by
  simp only [Rule.standardise, getElem_ofFn_fin, sum_eq, Quadrature.node, Quadrature.weight,
    functions_sqrt, pow_two]

/-! ## `logMix` and `logGauss` -/

/-- `logMix` is `log Σ_k w k · exp (lp k)`, whatever its shift `M`. -/
theorem logMix_eq (start : Fin K) (w lp : Fin K → ℝ) (h : ∑ k, w k * Real.exp (lp k) ≠ 0) :
    logMix start w lp = Real.log (∑ k, w k * Real.exp (lp k)) := by
  have key : ∀ M : ℝ, M + Real.log (sum K fun k => w k * Real.exp (lp k - M)) =
      Real.log (∑ k, w k * Real.exp (lp k)) := by
    intro M
    have : ∑ k, w k * Real.exp (lp k - M) = Real.exp (-M) * ∑ k, w k * Real.exp (lp k) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [sub_eq_add_neg, Real.exp_add]; ring
    rw [sum_eq, this, Real.log_mul (Real.exp_pos _).ne' h, Real.log_exp]; ring
  exact key _

/-- `exp` of the code's `logGauss` is `√(2π)` times the density of `N(μ, var)`. -/
theorem exp_logGauss {x μ var : ℝ} (hv : 0 < var) :
    Real.exp (logGauss x μ var (Real.log var)) = √(2 * π) * pdf μ var x := by
  have hsq : √var = Real.exp (Real.log var * (1 / 2)) := by
    rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos hv]
  have h2π : 0 < √(2 * π) := Real.sqrt_pos.2 (by positivity)
  have hsv : 0 < √var := Real.sqrt_pos.2 hv
  rw [pdf, ProbabilityTheory.gaussianPDFReal, Real.coe_toNNReal _ hv.le,
    Real.sqrt_mul (by positivity) var]
  have : logGauss x μ var (Real.log var) =
      -(x - μ) ^ 2 / (2 * var) - Real.log var * (1 / 2) := by
    show -((x - μ) * (x - μ) / var + Real.log var) / 2 = _
    field_simp
    ring
  rw [this, Real.exp_sub, ← hsq]
  field_simp

/-- If each `exp (lp l)` is `c · f l`, `logMix` is `log c + log Σ_l w l · f l`. -/
theorem logMix_eq_log_mixture (start : Fin K) {w lp f : Fin K → ℝ} {c : ℝ} (hc : 0 < c)
    (hlp : ∀ l, Real.exp (lp l) = c * f l) (hf : 0 < ∑ l, w l * f l) :
    logMix start w lp = Real.log c + Real.log (∑ l, w l * f l) := by
  have hsum : ∑ l, w l * Real.exp (lp l) = c * ∑ l, w l * f l := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [hlp]; ring
  rw [logMix_eq start w lp (by rw [hsum]; positivity), hsum, Real.log_mul hc.ne' hf.ne']

/-- The code's three `logMix` terms at `(y, y*)` are `mixturePMI`. -/
theorem code_pmi_eq {w : Fin K → ℝ} {p : Predictive K N} (hw : Posterior w) (hp : p.Valid)
    (θ : Fin K) (n : Fin N) (y ys : ℝ) :
    logMix θ w (fun l => logGauss y (p.m l) (p.v l) (Real.log (p.v l)) +
        logGauss ys (p.ms l n + p.c l n / p.v l * (y - p.m l)) (p.vs l n - p.c l n ^ 2 / p.v l)
          (Real.log (p.vs l n - p.c l n ^ 2 / p.v l)))
      - logMix θ w (fun l => logGauss y (p.m l) (p.v l) (Real.log (p.v l)))
      - logMix θ w (fun l => logGauss ys (p.ms l n) (p.vs l n) (Real.log (p.vs l n)))
      = mixturePMI w p n (y, ys) := by
  have hc : 0 < √(2 * π) := Real.sqrt_pos.2 (by positivity)
  have hv : ∀ l, 0 < p.v l := fun l => (hp l n).1
  have hvs : ∀ l, 0 < p.vs l n := fun l => (hp l n).2.1
  have hvc : ∀ l, 0 < p.vs l n - p.c l n ^ 2 / p.v l := fun l => condVar_pos hp l n
  rw [logMix_eq_log_mixture θ (mul_pos hc hc) (f := fun l => jointPDF p l n y ys)
      (fun l => by rw [Real.exp_add, exp_logGauss (hv l), exp_logGauss (hvc l), jointPDF]; ring)
      (mix_pos hw fun l => jointPDF_pos hp l n _ _),
    logMix_eq_log_mixture θ hc (fun l => exp_logGauss (hv l))
      (mix_pos hw fun l => pdf_pos (hv l) _ _),
    logMix_eq_log_mixture θ hc (fun l => exp_logGauss (hvs l))
      (mix_pos hw fun l => pdf_pos (hvs l) _ _),
    Real.log_mul hc.ne' hc.ne', mixturePMI]
  ring

/-! ## The theorem -/

/-- **Claim 6.** A valid rule's noise is standardised, and the code is the score with it. -/
theorem code_score (q : Quadrature R) (w : Fin K → ℝ) (p : Predictive K N)
    (hq : q.Valid) (hw : Posterior w) (hp : p.Valid) :
    Standardised q.noise ∧ hpEpigReal q w p = score q.noise w p := by
  refine ⟨standardised_noise q hq, ?_⟩
  have hvc : ∀ l n, p.c l n * (p.c l n / p.v l) = p.c l n ^ 2 / p.v l := fun l n => by ring
  unfold hpEpigReal hpEpig
  simp only [score, integral_noise q hq, getElem_ofFn_fin, sum_eq, standardise_weights,
    standardise_nodes, functions_sqrt, functions_log, hw.2, div_one, hvc]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun θ _ => ?_
  rcases (hw.1 θ).lt_or_eq with hθ | hθ
  · -- `θ` has positive weight: the code's terms are the Spec's, summed in another order.
    rw [ite_eq_left hθ, ← Finset.mul_sum]
    congr 1
    simp only [point, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun n _ => Finset.sum_congr rfl fun i _ =>
      Finset.sum_congr rfl fun j _ => ?_
    rw [code_pmi_eq hw hp θ]
    ring
  · -- `θ` has weight `0`: the code skips it, and the Spec's term is `0`.
    simp [← hθ]

end ActiveLearning
