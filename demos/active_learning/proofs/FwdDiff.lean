import Mathlib.Algebra.Group.ForwardDiff
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Tactic

/-!
# Proof: even-order differences of `x log x` are positive

For `Impossibility.lean` (claim 9). For even `k ≥ 2` and positive points `a + j b`,

  `Σ_{j=0}^{k} (-1)^(k-j) C(k, j) ψ(a + j b) > 0`, where `ψ(x) = x log x`

(`sum_psi_pos`): the `k`-th derivative of `ψ`, `(k-2)! / x^(k-1)`, is positive. By
induction with the mean value theorem, a positive `m`-th derivative gives a positive
`m`-th difference (`fwdDiff_iter_pos`).
-/

namespace ActiveLearning

namespace Impossibility

open Real Finset
open scoped fwdDiff Nat

noncomputable section

/-- The `m`-th difference of `g` has derivative the `m`-th difference of `g'`, on `(0, ∞)`. -/
theorem hasDerivAt_fwdDiff_iter {g g' : ℝ → ℝ} (hg : ∀ y, 0 < y → HasDerivAt g (g' y) y)
    {b : ℝ} (hb : 0 ≤ b) (m : ℕ) :
    ∀ y, 0 < y → HasDerivAt (Δ_[b]^[m] g) (Δ_[b]^[m] g' y) y := by
  induction m with
  | zero => simpa using hg
  | succ m ih =>
    intro y hy
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply']
    exact ((ih (y + b) (by linarith)).comp_add_const y b).sub (ih y hy)

/-- If the `m`-th derivative of `f 0` is positive on `(0, ∞)`, so is its `m`-th difference. -/
theorem fwdDiff_iter_pos (m : ℕ) : ∀ (f : ℕ → ℝ → ℝ),
    (∀ j y, 0 < y → HasDerivAt (f j) (f (j + 1) y) y) → (∀ y, 0 < y → 0 < f m y) →
    ∀ {b : ℝ}, 0 < b → ∀ {x : ℝ}, 0 < x → 0 < Δ_[b]^[m] (f 0) x := by
  induction m with
  | zero =>
    intro f _ hm b _ x hx
    simpa using hm x hx
  | succ m ih =>
    intro f hf hm b hb x hx
    have hpos : ∀ y, 0 < y → 0 < Δ_[b]^[m] (f 1) y :=
      fun y hy => ih (fun j => f (j + 1)) (fun j y hy => hf (j + 1) y hy) hm hb hy
    have hder := hasDerivAt_fwdDiff_iter (fun y hy => hf 0 y hy) hb.le m
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (Δ_[b]^[m] (f 0))
      (Δ_[b]^[m] (f 1)) (show x < x + b by linarith)
      (fun y hy => (hder y (by linarith [hy.1])).continuousAt.continuousWithinAt)
      (fun y hy => hder y (by linarith [hy.1]))
    have h := hpos c (by linarith [hc.1])
    rw [hslope, add_sub_cancel_left] at h
    rw [Function.iterate_succ_apply']
    exact (div_pos_iff_of_pos_right hb).mp h

/-- `x log x` and its derivatives: `log x + 1`, then `(-1)^j j! / x^(j+1)`. -/
def psiDeriv : ℕ → ℝ → ℝ
  | 0 => fun x => x * log x
  | 1 => fun x => log x + 1
  | j + 2 => fun x => (-1) ^ j * j ! / x ^ (j + 1)

theorem hasDerivAt_psiDeriv (j : ℕ) {y : ℝ} (hy : 0 < y) :
    HasDerivAt (psiDeriv j) (psiDeriv (j + 1) y) y := by
  match j with
  | 0 => exact hasDerivAt_mul_log hy.ne'
  | 1 =>
    have h := (hasDerivAt_log hy.ne').add_const 1
    convert h using 1
    · funext x
      simp [psiDeriv]
    · change (-1 : ℝ) ^ 0 * (Nat.factorial 0 : ℝ) / y ^ (0 + 1) = y⁻¹
      simp
  | j + 2 =>
    have h := ((hasDerivAt_pow (j + 1) y).inv (pow_ne_zero _ hy.ne')).const_mul
      ((-1) ^ j * (j ! : ℝ))
    convert h using 1
    · funext x
      simp [psiDeriv, div_eq_mul_inv]
    · have hy' := hy.ne'
      simp only [psiDeriv, Nat.factorial_succ]
      push_cast
      field_simp
      ring

/-- For even `m ≥ 2`, the `m`-th derivative of `x log x` is positive on `(0, ∞)`. -/
theorem psiDeriv_pos {m : ℕ} (hm : Even m) (h2 : 2 ≤ m) {y : ℝ} (hy : 0 < y) :
    0 < psiDeriv m y := by
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le' h2
  have hj : Even j := by simpa [Nat.even_add] using hm
  simp only [psiDeriv, hj.neg_one_pow, one_mul]
  positivity

/-- `ψ(x) = x log x`. -/
def psi (x : ℝ) : ℝ :=
  x * log x

theorem psi_one : psi 1 = 0 := by
  simp [psi]

/-- Even-order differences of `x log x` at positive points `a + j b`, `b ≠ 0`, are positive. -/
theorem sum_psi_pos {k : ℕ} (hk : Even k) (h2 : 2 ≤ k) {a b : ℝ} (ha : 0 < a)
    (hak : 0 < a + k * b) (hb : b ≠ 0) :
    0 < ∑ j ∈ range (k + 1), (-1 : ℝ) ^ (k - j) * k.choose j * psi (a + j * b) := by
  -- A positive step: the `k`-th forward difference of `ψ`.
  have key : ∀ {a b : ℝ}, 0 < a → 0 < b →
      0 < ∑ j ∈ range (k + 1), (-1 : ℝ) ^ (k - j) * k.choose j * psi (a + j * b) := by
    intro a b ha hb
    have h := fwdDiff_iter_pos k psiDeriv (fun j y hy => hasDerivAt_psiDeriv j hy)
      (fun y hy => psiDeriv_pos hk h2 hy) hb ha
    rw [fwdDiff_iter_eq_sum_shift] at h
    convert h using 1
    refine sum_congr rfl fun j _ => ?_
    simp [zsmul_eq_mul, nsmul_eq_mul, psi, psiDeriv]
  rcases hb.lt_or_gt with hb | hb
  · -- A negative step: read the points backwards from `a + k b`, with step `-b`.
    have h := key hak (neg_pos.mpr hb)
    rw [← sum_range_reflect] at h
    convert h using 1
    refine sum_congr rfl fun j hj => ?_
    have hjk : j ≤ k := Nat.lt_succ_iff.mp (mem_range.mp hj)
    have hsub : k + 1 - 1 - j = k - j := by omega
    have hpar : (k - (k - j)) % 2 = (k - j) % 2 := by
      obtain ⟨r, hr⟩ := hk
      omega
    rw [hsub, Nat.choose_symm hjk, Nat.cast_sub hjk, neg_one_pow_eq_pow_mod_two,
      neg_one_pow_eq_pow_mod_two (n := k - (k - j)), hpar]
    congr 2
    ring
  · exact key ha hb

end

end Impossibility

end ActiveLearning
