import demos.active_learning.proofs.Code
import demos.active_learning.proofs.Limit
import Mathlib.Probability.CentralLimitTheorem
import Mathlib.Probability.Distributions.Uniform
import Mathlib.Probability.Independence.InfinitePi
import Mathlib.Probability.ProbabilityMassFunction.Integrals

/-!
# Proof: the noise of some valid rules converges to normal noise (claim 6)

Rule `n` has one node for each outcome of `n` fair coins, at `(√n)⁻¹ Σ_k ±1`, with
equal weights (`coinRule`). Its nodes already have mean `0` and variance `1`, so the
code's scaling leaves them alone (`node_coinRule`). One node is then a scaled sum of
`n` random signs (`rule_sum`), which converges weakly to `N(0, 1)` by the central limit
theorem (`tendsto_coinDist`), and weak convergence is enough (`Limit.lean`).
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory Filter
open scoped Topology ENNReal BoundedContinuousFunction

noncomputable section

/-! ## 1. Coins, and the rule's nodes -/

/-- A coin as a sign: `1` for `true` (heads) and `-1` for `false` (tails). -/
def sign (b : Bool) : ℝ := if b then 1 else -1

theorem sign_sq (b : Bool) : sign b ^ 2 = 1 := by
  cases b <;> norm_num [sign]

theorem sign_not (b : Bool) : sign (!b) = -sign b := by
  cases b <;> norm_num [sign]

section Flip

variable {ι : Type*} [DecidableEq ι]

/-- Flip coin `k` and leave the others. -/
def flip (k : ι) : Equiv.Perm (ι → Bool) :=
  Function.Involutive.toPerm (fun s => Function.update s k (!s k)) fun s => by simp

theorem flip_apply (k : ι) (s : ι → Bool) : flip k s = Function.update s k (!s k) :=
  rfl

variable [Fintype ι]

/-- Each coin is heads in half of the outcomes: flipping it negates its sign. -/
theorem sum_sign (k : ι) : ∑ s : ι → Bool, sign (s k) = 0 := by
  have h := Equiv.sum_comp (flip k) fun s => sign (s k)
  simp only [flip_apply, Function.update_self, sign_not, Finset.sum_neg_distrib] at h
  linarith

/-- Two different coins are uncorrelated: flipping the first negates the product. -/
theorem sum_sign_mul {k l : ι} (hkl : k ≠ l) :
    ∑ s : ι → Bool, sign (s k) * sign (s l) = 0 := by
  have h := Equiv.sum_comp (flip k) fun s => sign (s k) * sign (s l)
  simp only [flip_apply, Function.update_self, Function.update_of_ne hkl.symm, sign_not,
    neg_mul, Finset.sum_neg_distrib] at h
  linarith

/-- The sum of the squared totals of the signs. -/
theorem sum_sq_sum_sign :
    ∑ s : ι → Bool, (∑ k, sign (s k)) ^ 2 = Fintype.card ι * Fintype.card (ι → Bool) := by
  calc ∑ s : ι → Bool, (∑ k, sign (s k)) ^ 2
      = ∑ s : ι → Bool, ∑ k, ∑ l, sign (s k) * sign (s l) := by
        simp only [sq, Finset.sum_mul_sum]
    _ = ∑ k, ∑ l, ∑ s : ι → Bool, sign (s k) * sign (s l) := by
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun k _ => Finset.sum_comm
    _ = ∑ k : ι, ∑ s : ι → Bool, sign (s k) * sign (s k) :=
        Finset.sum_congr rfl fun k _ =>
          Finset.sum_eq_single k (fun l _ hl => sum_sign_mul (Ne.symm hl)) (by simp)
    _ = Fintype.card ι * Fintype.card (ι → Bool) := by
        simp [← sq, sign_sq]

end Flip

/-- The outcomes of `n` coins, indexed by `k < n`. -/
abbrev Coins (n : ℕ) : Type := Finset.range n → Bool

/-- The scaled sum `(√n)⁻¹ Σ_k sign (s k)` of the signs of `n` coins. -/
def total (n : ℕ) (s : Coins n) : ℝ :=
  (√(n : ℝ))⁻¹ * ∑ k, sign (s k)

/-- One node for each outcome `s` of `n` coins, at `total n s`, with equal weights. -/
def coinRule (n : ℕ) : Quadrature (Fintype.card (Coins n)) where
  z i := total n ((Fintype.equivFin (Coins n)).symm i)
  W _ := 1

theorem z_coinRule (n : ℕ) (i : Fin (Fintype.card (Coins n))) :
    (coinRule n).z i = total n ((Fintype.equivFin (Coins n)).symm i) :=
  rfl

/-- A sum over the rule's nodes is a sum over the outcomes. -/
theorem sum_fin {n : ℕ} (g : Coins n → ℝ) :
    ∑ i, g ((Fintype.equivFin (Coins n)).symm i) = ∑ s, g s :=
  Equiv.sum_comp _ g

theorem card_coins (n : ℕ) : Fintype.card (Coins n) = 2 ^ n := by
  simp

/-- The nodes have mean `0`. -/
theorem sum_total (n : ℕ) : ∑ s : Coins n, total n s = 0 := by
  simp only [total, ← Finset.mul_sum]
  rw [Finset.sum_comm]
  simp [sum_sign]

/-- The nodes have second moment `1`. -/
theorem sum_total_sq {n : ℕ} (hn : 0 < n) :
    ∑ s : Coins n, total n s ^ 2 = Fintype.card (Coins n) := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  simp only [total, mul_pow, ← Finset.mul_sum, sum_sq_sum_sign, inv_pow,
    Real.sq_sqrt (Nat.cast_nonneg n), Fintype.card_coe, Finset.card_range]
  field_simp

/-- The rule's weights are all `1 / 2ⁿ`. -/
theorem weight_coinRule (n : ℕ) (i : Fin (Fintype.card (Coins n))) :
    (coinRule n).weight i = (Fintype.card (Coins n) : ℝ)⁻¹ := by
  simp [Quadrature.weight, coinRule]

/-- The code's scaling leaves the nodes as they are. -/
theorem node_coinRule {n : ℕ} (hn : 0 < n) (i : Fin (Fintype.card (Coins n))) :
    (coinRule n).node i = (coinRule n).z i := by
  have hc : (Fintype.card (Coins n) : ℝ) ≠ 0 := by positivity
  have hmean : ∑ j, (coinRule n).weight j * (coinRule n).z j = 0 := by
    simp only [weight_coinRule, ← Finset.mul_sum, z_coinRule]
    rw [sum_fin (total n), sum_total, mul_zero]
  have hvar : ∑ j, (coinRule n).weight j * ((coinRule n).z j - 0) ^ 2 = 1 := by
    simp only [weight_coinRule, ← Finset.mul_sum, z_coinRule, sub_zero]
    rw [sum_fin (fun s => total n s ^ 2), sum_total_sq hn, inv_mul_cancel₀ hc]
  simp only [Quadrature.node]
  rw [hmean, hvar, Real.sqrt_one, sub_zero, div_one]

/-- The rule is valid: the nodes of all heads and all tails differ. -/
theorem valid_coinRule {n : ℕ} (hn : 0 < n) : (coinRule n).Valid := by
  refine ⟨fun _ => one_pos, Fintype.equivFin _ fun _ => true,
    Fintype.equivFin _ fun _ => false, ?_⟩
  have hs : 0 < (√(n : ℝ))⁻¹ * n := by positivity
  simp only [coinRule, Equiv.symm_apply_apply, total, sign]
  simp only [ite_true, Bool.false_eq_true, ite_false, Finset.sum_neg_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_coe, Finset.card_range, nsmul_eq_mul, mul_one, mul_neg]
  intro h
  linarith

/-! ## 2. A rule's noise is two independent draws of one scaled node -/

section Dist

variable {R : ℕ}

/-- The distribution of one scaled node: `node i` with probability `weight i`. -/
def dist (q : Quadrature R) : Measure ℝ :=
  ∑ i, ENNReal.ofReal (q.weight i) • Measure.dirac (q.node i)

theorem integral_dist (q : Quadrature R) (hq : q.Valid) (f : ℝ → ℝ) :
    ∫ z, f z ∂dist q = ∑ i, q.weight i * f (q.node i) := by
  rw [dist, integral_finsetSum_measure fun i _ => integrable_smul_dirac _ _ f]
  exact Finset.sum_congr rfl fun i _ => integral_smul_dirac (weight_pos q hq i).le _ f

theorem isProbabilityMeasure_dist (q : Quadrature R) (hq : q.Valid) :
    IsProbabilityMeasure (dist q) := by
  constructor
  simp only [dist, Measure.finsetSum_apply, Measure.smul_apply, measure_univ, smul_eq_mul,
    mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg fun i _ => (weight_pos q hq i).le, sum_weight q hq,
    ENNReal.ofReal_one]

theorem noise_eq_prod (q : Quadrature R) (hq : q.Valid) :
    q.noise = (dist q).prod (dist q) := by
  simp only [dist, Quadrature.noise]
  rw [← Measure.sum_fintype fun i => ENNReal.ofReal (q.weight i) • Measure.dirac (q.node i),
    Measure.prod_sum, Measure.sum_fintype, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [Measure.prod_smul_left, Measure.prod_smul_right, Measure.dirac_prod_dirac, smul_smul,
    ENNReal.ofReal_mul (weight_pos q hq i).le]

end Dist

/-! ## 3. A coin rule's sums are expectations over fair coins -/

/-- A fair coin. -/
abbrev coin : Measure Bool := (PMF.uniformOfFintype Bool).toMeasure

/-- An infinite sequence of independent fair coins. -/
abbrev coins : Measure (ℕ → Bool) := Measure.infinitePi fun _ => coin

theorem coin_singleton (b : Bool) : coin.real {b} = 2⁻¹ := by
  rw [measureReal_def, PMF.toMeasure_apply_singleton _ _ (MeasurableSet.singleton b)]
  simp

/-- Every outcome of `n` independent fair coins has probability `1 / 2ⁿ`. -/
theorem pi_coin_singleton {n : ℕ} (s : Coins n) :
    (Measure.pi fun _ : Finset.range n => coin).real {s} =
      (Fintype.card (Coins n) : ℝ)⁻¹ := by
  rw [measureReal_def, Measure.pi_singleton, ENNReal.toReal_prod]
  simp only [← measureReal_def, coin_singleton, Finset.prod_const, Finset.card_univ,
    card_coins, Fintype.card_coe, Finset.card_range]
  simp

/-- The rule's `E[f(z)]` is `E[f]` at the scaled sum of the first `n` of infinitely many coins. -/
theorem rule_sum {n : ℕ} (hn : 0 < n) (f : ℝ → ℝ) :
    ∑ i, (coinRule n).weight i * f ((coinRule n).node i) =
      ∫ ω, f ((√(n : ℝ))⁻¹ * ∑ k ∈ Finset.range n, sign (ω k)) ∂coins := by
  have h1 : ∀ ω : ℕ → Bool, f (total n ((Finset.range n).restrict ω)) =
      f ((√(n : ℝ))⁻¹ * ∑ k ∈ Finset.range n, sign (ω k)) := fun ω => by
    simp only [total, Finset.restrict]
    rw [Finset.sum_coe_sort (Finset.range n) fun k => sign (ω k)]
  calc ∑ i, (coinRule n).weight i * f ((coinRule n).node i)
      = ∑ s, (Fintype.card (Coins n) : ℝ)⁻¹ * f (total n s) := by
        simp only [weight_coinRule, node_coinRule hn, z_coinRule]
        exact sum_fin fun s => (Fintype.card (Coins n) : ℝ)⁻¹ * f (total n s)
    _ = ∫ s, f (total n s) ∂Measure.pi fun _ : Finset.range n => coin := by
        rw [integral_fintype Integrable.of_finite]
        simp only [pi_coin_singleton, smul_eq_mul]
    _ = ∫ ω, f (total n ((Finset.range n).restrict ω)) ∂coins :=
        (integral_restrict_infinitePi (fun _ => coin) (f := fun s : Coins n => f (total n s))
          Measurable.of_discrete.aestronglyMeasurable).symm
    _ = ∫ ω, f ((√(n : ℝ))⁻¹ * ∑ k ∈ Finset.range n, sign (ω k)) ∂coins := by
        simp only [h1]

/-! ## 4. The central limit theorem -/

/-- The law of each coin's sign does not depend on the coin. -/
theorem map_sign (k : ℕ) : coins.map (fun ω => sign (ω k)) = coin.map sign :=
  calc coins.map (fun ω => sign (ω k))
      = (coins.map fun ω => ω k).map sign :=
        (Measure.map_map (μ := coins) (g := sign) (f := fun ω : ℕ → Bool => ω k)
          Measurable.of_discrete (measurable_pi_apply k)).symm
    _ = coin.map sign := by rw [coins, Measure.infinitePi_map_eval]

theorem measurable_sign_apply (k : ℕ) : Measurable fun ω : ℕ → Bool => sign (ω k) :=
  (Measurable.of_discrete (f := sign)).comp (measurable_pi_apply k)

/-- The sign of a fair coin has mean `0`. -/
theorem integral_sign : ∫ ω, sign (ω 0) ∂coins = 0 := by
  rw [← integral_map (measurable_pi_apply 0).aemeasurable
    Measurable.of_discrete.aestronglyMeasurable, Measure.infinitePi_map_eval,
    PMF.integral_eq_sum]
  simp [sign]

/-- The sign of a fair coin has second moment `1`. -/
theorem integral_sign_sq : ∫ ω, ((fun ω : ℕ → Bool => sign (ω 0)) ^ 2) ω ∂coins = 1 := by
  simp [Pi.pow_apply, sign_sq]

/-- The central limit theorem for fair coins. -/
theorem clt : TendstoInDistribution
    (fun (n : ℕ) ω => (√(n : ℝ))⁻¹ * ∑ k ∈ Finset.range n, sign (ω k)) atTop id
    (fun _ => coins) (gaussianReal 0 1) :=
  tendstoInDistribution_inv_sqrt_mul_sum (X := fun k (ω : ℕ → Bool) => sign (ω k)) HasLaw.id
    integral_sign integral_sign_sq
    (iIndepFun_infinitePi (P := fun _ => coin) (X := fun _ => sign)
      fun _ => Measurable.of_discrete)
    fun k => ⟨(measurable_sign_apply k).aemeasurable, (measurable_sign_apply 0).aemeasurable,
      (map_sign k).trans (map_sign 0).symm⟩

/-- `N(0, 1)`, as a probability measure. -/
def stdNormal : ProbabilityMeasure ℝ :=
  ⟨gaussianReal 0 1, inferInstance⟩

/-- One scaled node of the coin rule with `r + 1` coins, as a probability measure. -/
def coinDist (r : ℕ) : ProbabilityMeasure ℝ :=
  ⟨dist (coinRule (r + 1)), isProbabilityMeasure_dist _ (valid_coinRule (Nat.succ_pos r))⟩

theorem coe_coinDist (r : ℕ) : (coinDist r : Measure ℝ) = dist (coinRule (r + 1)) :=
  rfl

/-- One scaled node of the coin rules converges weakly to `N(0, 1)`. -/
theorem tendsto_coinDist : Tendsto coinDist atTop (𝓝 stdNormal) := by
  refine ProbabilityMeasure.tendsto_iff_forall_integral_tendsto.mpr fun F => ?_
  have h := (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
    clt.forall_aemeasurable clt.aemeasurable_limit).1 clt F
  refine Tendsto.congr (fun r => ((integral_dist _ (valid_coinRule (Nat.succ_pos r)) F).trans
    (rule_sum (Nat.succ_pos r) F)).symm) ?_
  exact h.comp (tendsto_add_atTop_nat 1)

/-- The coin rules' noise converges to normal noise. -/
theorem converges :
    ConvergesToNormal (Measure.dirac ()) fun r _ => (coinRule (r + 1)).noise := by
  rintro f hf ⟨A, B, hAB⟩
  refine ae_of_all _ fun _ => ?_
  have hpair : Tendsto (fun r => (coinDist r, coinDist r)) atTop (𝓝 (stdNormal, stdNormal)) :=
    tendsto_coinDist.prodMk_nhds tendsto_coinDist
  have hcomp : Tendsto ((fun p : ProbabilityMeasure ℝ × ProbabilityMeasure ℝ => p.1.prod p.2) ∘
      fun r => (coinDist r, coinDist r)) atTop (𝓝 (stdNormal.prod stdNormal)) :=
    Tendsto.comp (ProbabilityMeasure.continuous_prod.tendsto (stdNormal, stdNormal)) hpair
  have hconv : Tendsto (fun r => (coinDist r).prod (coinDist r)) atTop
      (𝓝 (stdNormal.prod stdNormal)) := hcomp
  have hnoise : ∀ r, ((coinDist r).prod (coinDist r) : Measure (ℝ × ℝ)) =
      (coinRule (r + 1)).noise := fun r => by
    rw [ProbabilityMeasure.toMeasure_prod, coe_coinDist,
      noise_eq_prod _ (valid_coinRule (Nat.succ_pos r))]
  have hnormal : (stdNormal.prod stdNormal : Measure (ℝ × ℝ)) = normal :=
    ProbabilityMeasure.toMeasure_prod _ _
  have h := tendsto_integral_of_standardised hconv
    (fun r => by rw [hnoise]; exact standardised_noise _ (valid_coinRule (Nat.succ_pos r)))
    (by rw [hnormal]; exact standardised_normal) hf hAB
  simpa only [hnoise, hnormal] using h

/-- **Claim 6.** The noise of some sequence of valid rules converges to normal noise. -/
theorem exists_rules : ∃ (size : ℕ → ℕ) (q : ∀ r, Quadrature (size r)),
    (∀ r, (q r).Valid) ∧ ConvergesToNormal (Measure.dirac ()) fun r _ => (q r).noise :=
  ⟨fun r => Fintype.card (Coins (r + 1)), fun r => coinRule (r + 1),
    fun r => valid_coinRule (Nat.succ_pos r), converges⟩

end

end ActiveLearning
