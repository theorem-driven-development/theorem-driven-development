import Bridge

/-!
# The gradient estimator

The guide captures the part of the gradient along its direction. The method uses
a random sign vector to estimate the remaining part without bias.

The method never samples: it says how many coins it needs, and receives their
results as an argument. `Export.lean` flips them, and `Spec.lean` makes its claim
about the same coins. It also never sees the objective: it says along which
directions it needs derivatives, and receives them as an argument.

The code is generic in its number type `𝕜`: `Export.lean` runs it with `Float`,
and `Spec.lean` makes its claim about it with `ℝ`.
-/

namespace ForwardGradient

/-- The hyperparameters. -/
structure Hyper (𝕜 : Type) where
  /-- The step size. -/
  α : 𝕜

/-- What the method remembers between steps. -/
structure State (𝕜 : Type) (d : Nat) where
  /-- The number of steps taken so far. -/
  t : Nat

/- `𝕜` is any type of numbers with these operations. `Float` and `ℝ` have them
all. -/
variable {𝕜 : Type} [Add 𝕜] [Sub 𝕜] [Mul 𝕜] [Div 𝕜] [Neg 𝕜] [LT 𝕜] [LE 𝕜]
  [BEq 𝕜] [OfNat 𝕜 0] [OfNat 𝕜 1]

/-- Read the hyperparameters from the front of the numbers Python sends, and
return the rest. -/
def Hyper.ofList : List 𝕜 → Option (Hyper 𝕜 × List 𝕜)
  | α :: rest => some (⟨α⟩, rest)
  | _ => none

/-- The estimate is unbiased for every step size. -/
abbrev Valid (_h : Hyper 𝕜) : Prop := True

/-- Initialise the method's state. -/
def init (d : Nat) : State 𝕜 d :=
  ⟨0⟩

/-- Dot product: `x · y = x₀ y₀ + x₁ y₁ + …`. -/
def dot {d : Nat} (x y : Vector 𝕜 d) : 𝕜 :=
  Fin.foldl d (fun sum i => sum + x[i] * y[i]) 0

/-- `a / b`, or `0` if `b` is `0`. -/
def ratio (a b : 𝕜) : 𝕜 :=
  if b == 0 then 0 else a / b

/-- `1` for heads and `-1` for tails. -/
def signOf (b : Bool) : 𝕜 :=
  if b then 1 else -1

/-- How many coin flips one step uses, in dimension `d`: one for each entry of the
random tangent. -/
abbrev coins (d : Nat) : Nat :=
  d

/-- How many derivatives of the objective one step uses: along the guide and along
the random tangent. -/
abbrev directions : Nat :=
  2

/-- The random tangent: `+1` or `-1` in each entry, by the coin flips. -/
def randomTangent {d : Nat} (flips : Vector Bool d) : Vector 𝕜 d :=
  Vector.ofFn fun j => signOf flips[j]

/-- The directions along which the step needs the derivative of the objective,
at parameters `x` with guide `m` and the results of the coin flips: the guide,
then the random tangent. -/
def tangents {d : Nat} (_h : Hyper 𝕜) (_s : State 𝕜 d) (_x m : Vector 𝕜 d)
    (flips : Vector Bool (coins d)) : Vector (Vector 𝕜 d) directions :=
  #v[m, randomTangent flips]

/-- One step from parameters `x`, with guide `m`, the same coin flips, and the
derivatives `ds` of the objective along the `tangents`: the next state, and the
next parameters. -/
def step {d : Nat} (h : Hyper 𝕜) (s : State 𝕜 d) (x m : Vector 𝕜 d)
    (flips : Vector Bool (coins d)) (ds : Vector 𝕜 directions) :
    State 𝕜 d × Vector 𝕜 d :=
  let v : Vector 𝕜 d := randomTangent flips
  -- How much of the gradient lies along the guide: `β = (∇f(x) · m) / (m · m)`.
  let β := ratio ds[0] (dot m m)
  -- The derivative along `v` of the rest of the gradient: `(∇f(x) − β m) · v`.
  let r := ds[1] - β * dot m v
  -- Step against the estimate `β m + r v`, whose average over the coins is `∇f(x)`.
  (⟨s.t + 1⟩, Vector.ofFn fun i => x[i] - h.α * (β * m[i] + r * v[i]))

end ForwardGradient
