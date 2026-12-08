import Bridge
import demos.joint_sampling.algorithm.Methods

/-!
# Executable for the joint sampling demo

This is the file that will be compiled such that it can be called from Python.
Python starts it with `lake exe joint_sampling` and sends the header
`[K, B, settings…]`: the number of test points, the most prefixes one call of the
model may have, and the sampler's settings, whole numbers chosen in the notebook's
method cell.

Each request is one joint sample: `[C, noise…]`, the number of classes, then the
random numbers in `[0, 1)`, `draws` (`Methods.lean`) for each test point in turn.
Lean runs `sample` of `Methods.lean`, and for each call of the model it asks Python
a question: the prefixes, each as its length followed by its labels. Python answers
with the model's prediction for every test point given each prefix: for each prefix
in order, `C` class probabilities for each of the `K` points. Lean answers the
request with the `K` labels.

Python draws the random numbers before it sends the request, so they cannot depend
on the model's answers. That they are independent and uniform is assumed
(`uniforms` in `Spec.lean`).
-/

open JointSampling
open Bridge (require count)

/-- One call's prefixes, as numbers: each one's length, then its labels. -/
def encode (prefixes : List (List Nat)) : Array Float :=
  prefixes.foldl (init := #[]) fun out ys =>
    out ++ #[ys.length.toFloat] ++ (ys.map Nat.toFloat).toArray

/-- How far from 1 the sum of a prediction may be. Python sends the model's float32
softmax as float64s, which sums to 1 up to a few roundings of size `2⁻²⁴ ≈ 6·10⁻⁸`. -/
def tolerance : Float := 1e-6

/-- A probability distribution, up to rounding: every number finite and at least 0,
and their sum within `tolerance` of 1. -/
def isDistribution (p : List Float) : Bool :=
  p.all (fun x => x.isFinite && x ≥ 0) && (p.foldl (· + ·) 0 - 1).abs ≤ tolerance

/-- Python's answer for `n` prefixes: for each, a prediction of `C` class probabilities
for each of the `K` points, each a probability distribution, as `Spec.lean` assumes
(`Model.Valid`). -/
def decode (K C n : Nat) (a : Array Float) : IO (List (List (List Float))) := do
  require (a.size == n * K * C) s!"the answer must be {n * K * C} numbers, not {a.size}"
  let out := (List.range n).map fun b => (List.range K).map fun k =>
    (List.range C).map fun c => a[(b * K + k) * C + c]!
  for p in out.flatten do
    require (isDistribution p)
      s!"each prediction must be finite numbers ≥ 0 that sum to 1 within {tolerance}, not {p}"
  return out

def main : IO UInt32 := Bridge.serveAsking fun header => do
  let some k := header[0]? | throw <| IO.userError "the header must be [K, B, settings…]"
  let some b := header[1]? | throw <| IO.userError "the header must be [K, B, settings…]"
  let K ← count "K" k 1
  let B ← count "B, the most prefixes per call," b 1
  let settings ← (header.extract 2).toList.mapM (count "a setting" · 0)
  return fun python request => do
    let some c := request[0]? | throw <| IO.userError "a request must start with C"
    let C ← count "C" c 1
    let noise := request.extract 1
    require (noise.size == K * draws)
      s!"a request must hold K × draws = {K * draws} random numbers, not {noise.size}"
    -- Comparisons with NaN are false, so this also refuses NaN.
    require (noise.all fun x => 0 ≤ x && x < 1) "each random number must be in [0, 1)"
    let noise := (List.range K).map fun k => (List.range draws).map fun r => noise[k * draws + r]!
    let ask (prefixes : List (List Nat)) : IO (List (List (List Float))) := do
      require (prefixes.length ≤ B)
        s!"a call of the model may have at most B = {B} prefixes, not {prefixes.length}"
      require (prefixes.all fun ys => ys.length < K && ys.all (· < C))
        "each prefix must have fewer than K labels, each less than C"
      decode K C prefixes.length (← python (encode prefixes))
    let labels ← sample ask settings noise
    require (labels.length == K && labels.all (· < C))
      "the sampler must give K labels, each less than C"
    return (labels.map Nat.toFloat).toArray
