import Bridge
import demos.active_learning.algorithm.Methods

/-!
# Executable for the active learning demo

Python starts it with `lake exe active_learning` and sends (see `bridge/README.md`):

1. The header `[K, N, R, nodes (R), weights (R)]`: the numbers of hypotheses and of
   targets, and a quadrature rule, which must be valid (`Quadrature.Valid`).
2. Requests, one per step: `[P, w (K), m (K·P), v (K·P), ms (K·N), vs (K·N), c (K·P·N)]`
   for `P` candidates, each array row-major (`m[θ, p]`, `ms[θ, n]`, `c[θ, p, n]`). Lean
   answers with `hpEpig` of every candidate: `P` numbers.

Lean checks, in floating point, what `Spec.lean` assumes of a request (`Posterior`,
`Predictive.Valid`), and that every score is finite: Python picks the largest, and
`NaN` would win. The candidates are scored in parallel; each score is a pure function
of its candidate, so the order cannot change a result.
-/

open ActiveLearning
open Bridge (require count requireFinite)

/-- `Float`'s functions. `Spec.lean` reads the method with the real ones. -/
instance : Functions Float where
  exp := Float.exp
  log := Float.log
  sqrt := Float.sqrt

/-- How far from `1` the posterior weights may sum; the method divides them by their sum. -/
def tolerance : Float := 1e-9

/-- The first pair that is not a bivariate Gaussian with `|ρ| < 1`, if any. -/
def invalidPair {K N : Nat} (xs : Array (Candidate Float K N)) : Option String := Id.run do
  for h : i in [:xs.size] do
    for θ in List.finRange K do
      for t in List.finRange N do
        let (v, vs, c) := (xs[i].v[θ], xs[i].vs[θ][t], xs[i].c[θ][t])
        unless 0 < v && 0 < vs && c * c < v * vs do
          return some s!"candidate {i}, hypothesis {θ}, target {t}: v = {v}, vs = {vs}, c = {c}"
  return none

def main : IO UInt32 := Bridge.serve fun header => do
  requireFinite "the header" header
  let #[k, n, r] := header.extract 0 3
    | throw <| IO.userError "the header must start with K, N and R"
  let K ← count "K" k 1
  let N ← count "N" n 1
  let R ← count "R" r 2
  require (header.size == 3 + 2 * R) s!"the header must be 3 + 2R = {3 + 2 * R} numbers"
  let nodes ← Bridge.toVector "the rule's nodes" (header.extract 3 (3 + R)) R
  let weights ← Bridge.toVector "the rule's weights" (header.extract (3 + R) (3 + 2 * R)) R
  require (weights.toArray.all (0 < ·)) s!"the rule's weights must be positive, not {weights.toArray}"
  require (nodes.toArray.any (· != nodes[0]!)) "two of the rule's nodes must differ"
  let rule : Rule Float R := { nodes, weights }
  return fun request => do
    requireFinite "a request" request
    let some p := request[0]? | throw <| IO.userError "a request must start with P"
    let P ← count "P" p 1
    let size := 1 + K + 2 * K * P + 2 * K * N + K * P * N
    require (request.size == size) s!"a request for P = {P} must be {size} numbers"
    let w ← Bridge.toVector "the posterior weights" (request.extract 1 (1 + K)) K
    require (w.toArray.all (0 ≤ ·)) s!"the posterior weights must be at least 0, not {w.toArray}"
    let total := w.toArray.foldl (· + ·) 0
    require ((total - 1).abs ≤ tolerance)
      s!"the posterior weights must sum to 1 within {tolerance}, not {total}"
    let offM := 1 + K
    let offV := offM + K * P
    let offMs := offV + K * P
    let offVs := offMs + K * N
    let offC := offVs + K * N
    let ms := Vector.ofFn fun (θ : Fin K) => Vector.ofFn fun (t : Fin N) =>
      request[offMs + θ * N + t]!
    let vs := Vector.ofFn fun (θ : Fin K) => Vector.ofFn fun (t : Fin N) =>
      request[offVs + θ * N + t]!
    let candidate (i : Fin P) : Candidate Float K N :=
      { m := Vector.ofFn fun θ => request[offM + θ * P + i]!
        v := Vector.ofFn fun θ => request[offV + θ * P + i]!
        ms, vs
        c := Vector.ofFn fun θ => Vector.ofFn fun t => request[offC + (θ * P + i) * N + t]! }
    let candidates := Array.ofFn candidate
    if let some pair := invalidPair candidates then
      throw <| IO.userError s!"each pair must be a bivariate Gaussian with v > 0, vs > 0 and c² < v · vs, not {pair}"
    let scores := (candidates.map fun x => Task.spawn fun _ => hpEpig rule w x).map Task.get
    require (scores.all Float.isFinite)
      "a score is inf or NaN: a pair is too close to |ρ| = 1 for floating point"
    return scores
