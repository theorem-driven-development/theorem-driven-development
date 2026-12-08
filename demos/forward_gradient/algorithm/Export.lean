import Bridge
import demos.forward_gradient.algorithm.Methods

/-!
# Executable for the forward gradient demo

This is the file that will be compiled such that it can be called from Python.
Each step takes two rounds of messages:

1. Python sends the guide. Lean flips the coins that `coins` asks for, and
   answers with the `tangents`.
2. Python sends the derivatives of the objective along the tangents. Lean calls
   `ForwardGradient.step` of `Methods.lean`, and answers with the new parameters.

The coins are flipped after the guide has arrived. `Spec.lean` assumes the guide
does not depend on them.
-/

open ForwardGradient
open Bridge (require toVector)

/-- Flip `k` fair coins. `Spec.lean` describes the same coins as `fairCoins k`.
That the machine's random numbers really are fair and independent is assumed; it
cannot be proved. -/
def flipCoins (k : Nat) : IO (Vector Bool k) :=
  Vector.ofFnM fun _ => do return (← IO.rand 0 1) == 1

def finiteVector (what : String) (xs : Array Float) (n : Nat) : IO (Vector Float n) := do
  require (xs.all Float.isFinite) s!"{what} must be finite numbers"
  toVector what xs n

def main : IO UInt32 := Bridge.serve fun header => do
  require (header.all Float.isFinite) "the header must hold finite numbers"
  let some (h, seed :: rest) := Hyper.ofList header.toList
    | throw <| IO.userError "the header must hold the hyperparameters, then the seed and starting parameters"
  require (Valid h) "these hyperparameters are not `Valid`: no theorem covers them"
  require (0 ≤ seed && seed.floor == seed && seed < 18446744073709551616)
    "the seed must be a whole number from 0 to 2^64 - 1"
  IO.setRandSeed seed.toUInt64.toNat
  let d := rest.length
  let x₁ ← finiteVector "the starting parameters" rest.toArray d
  -- The method's state and the current parameters, kept between requests.
  let current ← IO.mkRef ((init d : State Float d), x₁)
  -- The guide and the coins of a step that is waiting for its derivatives.
  let pending ← IO.mkRef (none : Option (Vector Float d × Vector Bool (coins d)))
  return fun request => do
    let (s, x) ← current.get
    match ← pending.get with
    | none =>
      let m ← finiteVector "a guide" request d
      let flips ← flipCoins (coins d)
      pending.set (some (m, flips))
      return (tangents h s x m flips).toArray.flatMap Vector.toArray
    | some (m, flips) =>
      let ds ← finiteVector "the derivatives" request directions
      let (s', x') := step h s x m flips ds
      current.set (s', x')
      pending.set none
      return x'.toArray
