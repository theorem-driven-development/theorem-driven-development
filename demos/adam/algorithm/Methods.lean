import Bridge

/-!
# The optimiser

Adam (Kingma & Ba, 2015, Algorithm 1), with the step-size and momentum
schedules of their §4, and each step projected onto a box.

The code is generic in its number type `𝕜`: `Export.lean` runs it with `Float`,
and `Spec.lean` makes its claim about it with `ℝ`.
-/

namespace Adam

open Bridge
open Elementary (sqrt pow)

/-- The hyperparameters. -/
structure Hyper (𝕜 : Type) where
  /-- The step size: step `t` uses `α / √t`. -/
  α : 𝕜
  /-- The momentum decay: step `t` uses `β₁ · λ^(t-1)`. -/
  β₁ : 𝕜
  /-- The decay of the average of squared gradients. -/
  β₂ : 𝕜
  /-- Added to the denominator. -/
  ε : 𝕜
  /-- The `λ` above. (`λ` is a Lean keyword, hence the name.) -/
  decay : 𝕜

/-- What the optimiser remembers between steps. -/
structure State (𝕜 : Type) (d : Nat) where
  /-- The running average of the gradients. -/
  m : Vector 𝕜 d
  /-- The running average of the squared gradients. -/
  v : Vector 𝕜 d
  /-- The number of steps taken so far. -/
  t : Nat

/- `𝕜` is any type of numbers with these operations. `Float` and `ℝ` have them
all. -/
variable {𝕜 : Type} [Add 𝕜] [Sub 𝕜] [Mul 𝕜] [Div 𝕜] [Neg 𝕜] [LT 𝕜] [LE 𝕜]
  [Max 𝕜] [Min 𝕜] [OfNat 𝕜 0] [OfNat 𝕜 1] [NatCast 𝕜] [Elementary 𝕜]

/-- Read the hyperparameters from the front of the numbers Python sends, and
return the rest. -/
def Hyper.ofList : List 𝕜 → Option (Hyper 𝕜 × List 𝕜)
  | α :: β₁ :: β₂ :: ε :: decay :: rest => some (⟨α, β₁, β₂, ε, decay⟩, rest)
  | _ => none

/-- The hyperparameters the optimiser is claimed to work for: those of
Kingma & Ba (2015), Theorem 4.1. -/
abbrev Valid (h : Hyper 𝕜) : Prop :=
  0 < h.α ∧ 0 ≤ h.β₁ ∧ h.β₁ < 1 ∧ 0 < h.β₂ ∧ h.β₂ < 1 ∧
    pow h.β₁ 2 / sqrt h.β₂ < 1 ∧ 0 < h.decay ∧ h.decay < 1 ∧ 0 < h.ε

/-- Initialise optimiser state. -/
def init (d : Nat) : State 𝕜 d :=
  ⟨Vector.replicate d 0, Vector.replicate d 0, 0⟩

/-- `y` moved into `[-D, D]`. -/
def clamp (D y : 𝕜) : 𝕜 :=
  max (-D) (min D y)

/-- One step in the box `[-D, D]^d`, from parameters `x` and the gradient `g`
at `x`: the next state, and the next parameters. -/
def step {d : Nat} (D : 𝕜) (h : Hyper 𝕜) (s : State 𝕜 d) (x g : Vector 𝕜 d) :
    State 𝕜 d × Vector 𝕜 d :=
  let t := s.t + 1
  -- The momentum decay shrinks geometrically.
  let b₁ := h.β₁ * pow h.decay (t - 1)
  -- The running averages.
  let m := Vector.ofFn fun i => b₁ * s.m[i] + (1 - b₁) * g[i]
  let v := Vector.ofFn fun i => h.β₂ * s.v[i] + (1 - h.β₂) * (g[i] * g[i])
  -- `m` and `v` start at 0, so early averages are too small; dividing by these
  -- corrects that.
  let c₁ := 1 - pow h.β₁ t
  let c₂ := 1 - pow h.β₂ t
  -- The step size shrinks over time.
  let αₜ := h.α / sqrt (t : 𝕜)
  -- Step against the momentum, divided by the root mean square gradient, and
  -- clamp back into the box.
  let x' := Vector.ofFn fun i =>
    clamp D (x[i] - αₜ * (m[i] / c₁) / (sqrt (v[i] / c₂) + h.ε))
  (⟨m, v, t⟩, x')

end Adam
