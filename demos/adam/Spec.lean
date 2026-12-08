import Mathlib.Analysis.Convex.Function
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Order.Interval.Finset.Nat
import demos.adam.algorithm.Methods

/-!
# Property: the optimiser converges

At each time `t = 1, 2, …` the optimiser is at parameters `x_t`. It is then
shown a convex loss `f_t`, through a gradient `g_t(x_t)`, and takes one `step` to
`x_{t+1}`.

The *regret* after `T` steps is how much more loss the optimiser incurred than
the best fixed parameters in hindsight, `x* = argmin_{u ∈ F} ∑_{t=1}^T f_t(u)`,
would have:

  `R(T) = ∑_{t=1}^T (f_t(x_t) − f_t(x*))`.

The optimiser *converges* when `R(T) / T → 0`. `Spec` below states that the
regret is at most `C √T` for some constant `C`.

This file is fixed, human-checked, and should not be changed by agents!
-/

namespace Adam

noncomputable instance : Bridge.Elementary ℝ where
  sqrt := Real.sqrt
  pow b n := b ^ n

open Finset

noncomputable section

variable {d : ℕ}

/-- The box `F = [-D, D]^d`. -/
def box (D : ℝ) : Set (Fin d → ℝ) :=
  {x | ∀ i, x i ∈ Set.Icc (-D) D}

/-- Run definition. `x₁`is initial parameters. -/
def run (D : ℝ) (h : Hyper ℝ) (g : ℕ → (Fin d → ℝ) → Fin d → ℝ)
    (x₁ : Fin d → ℝ) : ℕ → State ℝ d × Vector ℝ d
  | 0 => (init d, Vector.ofFn x₁)
  | k + 1 =>
    let (s, x) := run D h g x₁ k
    step D h s x (Vector.ofFn (g (k + 1) x.get))

/-- Get `x_t`. -/
def iterate (D : ℝ) (h : Hyper ℝ) (g : ℕ → (Fin d → ℝ) → Fin d → ℝ)
    (x₁ : Fin d → ℝ) (t : ℕ) : Fin d → ℝ :=
  (run D h g x₁ (t - 1)).2.get

/-- The regret, computed as
`∑_{t=1}^T f_t(x_t) − min_{u ∈ F} ∑_{t=1}^T f_t(u)`,
so that `x*` need not be named.
`⨅` is the infimum, taken over the points of the box only.
-/
def regret (D : ℝ) (h : Hyper ℝ) (f : ℕ → (Fin d → ℝ) → ℝ)
    (g : ℕ → (Fin d → ℝ) → Fin d → ℝ) (x₁ : Fin d → ℝ) (T : ℕ) : ℝ :=
  (∑ t ∈ Icc 1 T, f t (iterate D h g x₁ t)) -
    ⨅ u : box (d := d) D, ∑ t ∈ Icc 1 T, f t u

end

/-- **Property Statement** (Kingma & Ba, 2015, Theorem 4.1).
Some hyperparameters are `Valid` (`Methods.lean`). For each of them, every
dimension `d`, a box of half-width `D > 0` and a bound `G` on the gradients,
there is a constant `C` such that, for every sequence of convex losses on the
box whose (sub)gradients `g` are bounded by `G` in every coordinate, and every
starting point `x₁` in the box, the regret after `T` steps is at most `C √T`.
-/

def Spec : Prop :=
  -- Some hyperparameters are `Valid`
  (∃ h : Hyper ℝ, Valid h) ∧
  -- and for each of them, and every dimension, box and gradient bound,
  ∀ h : Hyper ℝ, Valid h → ∀ (d : ℕ) (D G : ℝ), 0 < D → 0 ≤ G →
    -- there is a constant `C` such that:
    ∃ C : ℝ,
      -- For every sequence of losses `f` and gradients `g`
      ∀ (f : ℕ → (Fin d → ℝ) → ℝ)
        (g : ℕ → (Fin d → ℝ) → Fin d → ℝ),
      -- if every loss `f t` is convex on the box,
      (∀ t, ConvexOn ℝ (box D) (f t)) →
      -- and every `g t x` is a subgradient of `f t` at `x`,
      (∀ t, ∀ x ∈ box D, ∀ y ∈ box D,
        f t x + ∑ i, g t x i * (y i - x i) ≤ f t y) →
      -- and every coordinate of every gradient is at most `G`,
      (∀ t, ∀ x ∈ box D, ∀ i, |g t x i| ≤ G) →
      -- then from every start `x₁` in the box, after every number of steps
      -- `T`, the regret is at most `C √T`.
      ∀ x₁ ∈ box D, ∀ T : ℕ,
        regret D h f g x₁ T ≤ C * Real.sqrt T

end Adam
