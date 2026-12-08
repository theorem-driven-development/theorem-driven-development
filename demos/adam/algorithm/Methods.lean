import Bridge

/-!
# The optimiser

Projected AMSGrad with a running maximum of the bias-corrected second
moment, and Adam's step-size and momentum schedules.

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
  /-- The geometric weight for older squared gradients. -/
  β₂ : 𝕜
  /-- Added to the denominator. -/
  ε : 𝕜
  /-- The `λ` above. (`λ` is a Lean keyword, hence the name.) -/
  decay : 𝕜

/-- What the optimiser remembers between steps. -/
structure State (𝕜 : Type) (d : Nat) where
  /-- The running average of the gradients. -/
  m : Vector 𝕜 d
  /-- The bias-corrected average of the squared gradients. -/
  v : Vector 𝕜 d
  /-- The running maximum of the bias-corrected averages. -/
  vMax : Vector 𝕜 d
  /-- The reciprocal of the total weight of the second-moment average. -/
  fresh : 𝕜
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

/-- Positive step and stabiliser, momentum in [0, 1), momentum decay in [0, 1], and nonnegative second-moment weights. -/
abbrev Valid (h : Hyper 𝕜) : Prop :=
  0 < h.α ∧ 0 ≤ h.β₁ ∧ h.β₁ < 1 ∧ 0 ≤ h.β₂ ∧
    0 ≤ h.decay ∧ h.decay ≤ 1 ∧ 0 < h.ε

/-- Initialise optimiser state. -/
def init (d : Nat) : State 𝕜 d :=
  ⟨Vector.replicate d 0, Vector.replicate d 0, Vector.replicate d 0, 1, 0⟩

/-- `y` moved into `[-D, D]`. -/
def clamp (D y : 𝕜) : 𝕜 :=
  max (-D) (min D y)

/-- One step in the box `[-D, D]^d`, from parameters `x` and the gradient `g`
at `x`: the next state, and the next parameters. -/
def step {d : Nat} (D : 𝕜) (h : Hyper 𝕜) (s : State 𝕜 d) (x g : Vector 𝕜 d) :
    State 𝕜 d × Vector 𝕜 d :=
  let t := s.t + 1
  -- The momentum coefficient follows a geometric schedule.
  let b₁ := h.β₁ * pow h.decay (t - 1)
  let m := Vector.ofFn fun i => b₁ * s.m.get i + (1 - b₁) * g.get i
  -- The total weight satisfies wₜ = 1 + β₂ · wₜ₋₁. Update its reciprocal directly.
  let fresh := if s.t = 0 then 1 else s.fresh / (s.fresh + h.β₂)
  let v := Vector.ofFn fun i => (1 - fresh) * s.v.get i + fresh * (g.get i * g.get i)
  let vMax := Vector.ofFn fun i => max (s.vMax.get i) (v.get i)
  let c₁ := 1 - pow h.β₁ t
  let x' := Vector.ofFn fun i =>
    let metric := sqrt (t : 𝕜) * c₁ * (sqrt (vMax.get i) + h.ε)
    clamp D (x.get i - h.α * m.get i / metric)
  (⟨m, v, vMax, fresh, t⟩, x')

end Adam
