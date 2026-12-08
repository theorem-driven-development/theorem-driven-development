import Mathlib.MeasureTheory.Integral.Pi
import Mathlib.Probability.ProbabilityMassFunction.Integrals
import demos.forward_gradient.Spec

/-!
# Unbiasedness of the guided forward gradient

The method measures the projection onto its guide exactly. The remaining
gradient is estimated with a vector of independent fair signs. Products of
different signs have mean zero, and each sign has square one, so the expected
step agrees with gradient descent in every coordinate.
-/

namespace ForwardGradient

open MeasureTheory

/-- `fairCoin` is a probability measure. (It is a plain definition, which instance
search cannot see through.) -/
instance : IsProbabilityMeasure fairCoin := by
  unfold fairCoin; infer_instance

/-- `fairCoins k` is a probability measure. -/
instance (k : ℕ) : IsProbabilityMeasure (fairCoins k) := by
  unfold fairCoins; infer_instance

/-- Every function of finitely many coins has an expectation. -/
theorem integrable_coins {k : ℕ} (g : Vec Bool k → ℝ) : Integrable g (fairCoins k) :=
  Integrable.of_finite

theorem signOf_mul_self (b : Bool) : (signOf b : ℝ) * signOf b = 1 := by
  cases b <;> simp [signOf]

/-- A fair coin, read as `±1`, has mean `0`. -/
theorem integral_signOf : ∫ b, (signOf b : ℝ) ∂fairCoin = 0 := by
  unfold fairCoin
  rw [PMF.integral_eq_sum]
  simp [signOf, PMF.uniformOfFintype_apply]

/-- `E[vⱼ vᵢ] = 1` if `j = i`, and `0` otherwise, for `k` fair coins read as `±1`. -/
theorem integral_signOf_mul (k : ℕ) (i j : Fin k) :
    ∫ fl, (signOf (fl j) : ℝ) * signOf (fl i) ∂fairCoins k = if j = i then 1 else 0 := by
  split_ifs with hji
  · subst hji
    simp [signOf_mul_self]
  · -- For `j ≠ i`, the product is a product over all coins, of `signOf` for coins `j`
    -- and `i` and of `1` for the others. Its mean is the product of the means, which
    -- is `0` because coin `j`'s is.
    have hprod : (fun fl : Vec Bool k => (signOf (fl j) : ℝ) * signOf (fl i)) =
        fun fl => ∏ c, (fun c (b : Bool) => if c = j ∨ c = i then (signOf b : ℝ) else 1) c (fl c) := by
      funext fl
      rw [Finset.prod_eq_mul j i hji]
      · simp
      · intro c _ hc; simp [hc.1, hc.2]
      · simp
      · simp
    rw [hprod, fairCoins]
    refine (integral_fintype_prod_eq_prod (𝕜 := ℝ) (μ := fun _ : Fin k => fairCoin)
      (fun c (b : Bool) => if c = j ∨ c = i then (signOf b : ℝ) else 1)).trans ?_
    apply Finset.prod_eq_zero (Finset.mem_univ j)
    simp [integral_signOf]

/-- Adding up `g` with `Fin.foldl`, from `a`, is `a + ∑ᵢ g i`. -/
theorem foldl_add_eq_sum {n : ℕ} (g : Fin n → ℝ) (a : ℝ) :
    Fin.foldl n (fun s i => s + g i) a = a + ∑ i, g i := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    rw [Fin.foldl_succ, ih, Fin.sum_univ_succ]
    ring

/-- `dot` of `Methods.lean` is the dot product `∑ᵢ xᵢ yᵢ`. -/
theorem dot_eq_sum {d : ℕ} (x y : Vector ℝ d) : dot x y = ∑ i : Fin d, x[i] * y[i] := by
  unfold dot
  rw [foldl_add_eq_sum (fun i : Fin d => x[i] * y[i]) 0, zero_add]

/-- A linear map `L` takes `v` to `∑ⱼ vⱼ L(eⱼ)`. -/
theorem clm_apply_eq_sum {d : ℕ} (L : (Fin d → ℝ) →L[ℝ] ℝ) (v : Fin d → ℝ) :
    L v = ∑ j, v j * L (Pi.single j 1) := by
  conv_lhs => rw [← Finset.univ_sum_single v]
  rw [map_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show (Pi.single j (v j) : Fin d → ℝ) = v j • Pi.single j 1 by
    rw [← Pi.single_smul]; simp]
  rw [map_smul, smul_eq_mul]

/-- The entries of `Vector.ofFn g` are those of `g`. -/
theorem vector_get_ofFn {d : ℕ} {α : Type} (g : Fin d → α) : (Vector.ofFn g).get = g := by
  funext j; simp [Vector.get]; rfl

/-- The next parameters, written out: only `vⱼ vᵢ` depends on the coins. -/
theorem next_eq {d : ℕ} (h : Hyper ℝ) (s : State ℝ d) (f : Vec ℝ d → ℝ) (x m : Vec ℝ d)
    (flips : Vec Bool (coins d)) (i : Fin d) :
    next h s f x m flips i =
      x i - h.α * (ratio (fderiv ℝ f x m) (∑ j, m j * m j) * m i) -
        h.α * ∑ j, (partialDeriv f x j - ratio (fderiv ℝ f x m) (∑ j, m j * m j) * m j) *
          ((signOf (flips j) : ℝ) * signOf (flips i)) := by
  simp only [next, step, tangents, randomTangent, dot_eq_sum]
  simp [vector_get_ofFn]
  set β := ratio ((fderiv ℝ f x) m) (∑ j, m j * m j)
  rw [clm_apply_eq_sum (fderiv ℝ f x) (fun j => signOf (flips j))]
  rw [sub_sub, ← mul_add]
  congr 2
  congr 1
  simp only [partialDeriv, sub_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun j _ => by ring
  · exact Finset.sum_congr rfl fun j _ => by ring

theorem proof : Spec := by
  refine ⟨⟨⟨1⟩, trivial⟩, by decide, ?_, ?_⟩
  · intro _ h _ d s x m flips
    exact Vector.mem_of_getElem (i := 0) (h := by decide) rfl
  intro h _ d s f x _ m i
  refine ⟨integrable_coins _, ?_⟩
  simp_rw [next_eq]
  -- The mean of `xᵢ − α β mᵢ − α ∑ⱼ (Dⱼ − β mⱼ) vⱼ vᵢ`, term by term.
  rw [integral_sub (integrable_coins _) (integrable_coins _),
    integral_sub (integrable_coins _) (integrable_coins _), integral_const, integral_const,
    integral_const_mul, integral_finsetSum _ (fun j _ => integrable_coins _)]
  simp_rw [integral_const_mul, integral_signOf_mul]
  simp
  ring

end ForwardGradient
