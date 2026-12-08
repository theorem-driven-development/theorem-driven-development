import Mathlib.Analysis.Calculus.FDeriv.Basic
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Distributions.Uniform
import demos.forward_gradient.algorithm.Methods

/-!
# Property: the method is unbiased

The method takes a step from parameters `x` using only derivatives of the
objective `f` along directions of its choice, and its only randomness is a number
of fair coin flips. It is *unbiased* when, on average over the coins, that step
is the step of gradient descent with the exact gradient:

  `E[x_{t+1}] = x_t − α ∇f(x_t)`.

Notation:

* `∫ ω, g ω ∂μ`     the expectation `E[g(ω)]` when `ω` is drawn from `μ`;
* `Integrable g μ`  that expectation exists (it is finite);
* `fderiv ℝ f x`    the derivative of `f` at `x`: a linear map that takes a
                    direction `v` to the derivative of `f` at `x` along `v`;
* `Pi.single i 1`   the `i`-th unit vector `(0, …, 0, 1, 0, …, 0)`.

This file is fixed, human-checked, and should not be changed by agents!
-/

namespace ForwardGradient

open MeasureTheory

noncomputable section

/-- A vector with `d` entries of type `α`: give it an index `i`, get entry `i`. -/
abbrev Vec (α : Type) (d : ℕ) := Fin d → α

variable {d : ℕ}

/-- The partial derivative `∂f/∂xᵢ` at the point `x`: the derivative of `f`
at `x` along the `i`-th unit vector. -/
def partialDeriv (f : Vec ℝ d → ℝ) (x : Vec ℝ d) (i : Fin d) : ℝ :=
  fderiv ℝ f x (Pi.single i 1)

/-- A fair coin: heads and tails are equally likely. -/
def fairCoin : Measure Bool :=
  (PMF.uniformOfFintype Bool).toMeasure

/-- `k` independent fair coins. -/
def fairCoins (k : ℕ) : Measure (Vec Bool k) :=
  Measure.pi fun _ => fairCoin

/-- The parameters after one `step` from `x`, with guide `m`, for the objective
`f`: the code of `Methods.lean` read over `ℝ`, given the exact derivatives of `f`
along the `tangents`. -/
def next (h : Hyper ℝ) (s : State ℝ d) (f : Vec ℝ d → ℝ) (x m : Vec ℝ d)
    (flips : Vec Bool (coins d)) : Vec ℝ d :=
  let tangent := tangents h s (.ofFn x) (.ofFn m) (.ofFn flips)
  let ds := Vector.ofFn fun k => fderiv ℝ f x tangent[k].get
  (step h s (.ofFn x) (.ofFn m) (.ofFn flips) ds).2.get

end

/-- **Property Statement.**
At each step, the method may query the directional derivative along the supplied
guide `m` and along at most one other direction.
Some hyperparameters are `Valid` (`Methods.lean`). For each of them, every
dimension `d`, every objective `f` that is differentiable at `x`, every guide `m`
and every state of the method, the next parameters are, in expectation over
`coins d` fair coins, the step of gradient descent with the exact gradient.
-/

def Spec : Prop :=
  -- Some hyperparameters are `Valid`,
  (∃ h : Hyper ℝ, Valid h) ∧
  -- With two queries, one of the tangents must be the supplied guide.
  directions ≤ 2 ∧
  (directions = 2 → ∀ (h : Hyper ℝ), Valid h → ∀ (d : ℕ) (s : State ℝ d)
    (x m : Vector ℝ d) (flips : Vector Bool (coins d)), m ∈ tangents h s x m flips) ∧
  -- and for each of them, every dimension, state, objective and point,
  ∀ h : Hyper ℝ, Valid h → ∀ (d : ℕ) (s : State ℝ d) (f : Vec ℝ d → ℝ) (x : Vec ℝ d),
    -- if the objective has a gradient at this point,
    DifferentiableAt ℝ f x →
    -- then whatever the guide (chosen before the coins are flipped), for every entry `i`:
    ∀ (m : Vec ℝ d) (i : Fin d),
      -- The expectation of the next parameter exists,
      Integrable (fun flips => next h s f x m flips i) (fairCoins (coins d)) ∧
      -- and it is that of a step of gradient descent with the exact gradient.
      ∫ flips, next h s f x m flips i ∂fairCoins (coins d) =
        x i - h.α * partialDeriv f x i

end ForwardGradient
