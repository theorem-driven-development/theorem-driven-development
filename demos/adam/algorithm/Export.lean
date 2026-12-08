import Bridge
import demos.adam.algorithm.Methods

/-!
# Executable for the Adam demo

This is the file that will be compiled such that it can be called from Python.
It will handle processing the header and gradient requests, calling `Adam.step`
of `Methods.lean`, and returning the new parameters.
-/

open Adam
open Bridge (require toVector)

def main : IO UInt32 := Bridge.serve fun header => do
  require (header.all Float.isFinite) "the header must hold finite numbers"
  let some (h, D :: x₁) := Hyper.ofList header.toList
    | throw <| IO.userError "the header must hold the hyperparameters, then D and the starting parameters"
  let x₁ := x₁.toArray
  let d := x₁.size
  require (Valid h) "these hyperparameters are not `Valid`: no theorem covers them"
  require (0 < D) "D must be positive"
  require (x₁.all fun x => -D ≤ x ∧ x ≤ D) "the starting parameters must be in the box [-D, D]"
  -- The optimiser state and the current parameters, kept between requests.
  let current ← IO.mkRef (init d, x₁.toVector)
  return fun g => do
    let g ← toVector "a request" g d
    require (g.toArray.all Float.isFinite) "a gradient must hold finite numbers"
    let (s, x) ← current.get
    let (s', x') := step D h s x g
    current.set (s', x')
    return x'.toArray
