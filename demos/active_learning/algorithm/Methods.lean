import Bridge

/-!
# The acquisition function

Hyperparameter-aware EPIG of one candidate, under a Gaussian process whose
hyperparameters `θ` have posterior weights `w θ`: the mutual information `I(y; y*_n)` of
the candidate's label and a target's under the mixture `Σ_θ w θ · p(y, y*_n | θ)`,
averaged over the targets. It has no closed form, so `hpEpig` integrates
`log p(y, y*) − log p(y) − log p(y*)`, each density the mixture's, against each `θ`'s
Gaussian in turn, with a quadrature rule.

Three steps are there for floating point only. Over `ℝ` they change nothing, so the
proof cannot see them, and a diff that removes one needs care:

* the shift `M` in `logMix`, so that `exp` neither overflows nor underflows;
* ignoring hypotheses of weight `0` when choosing `M`;
* skipping hypotheses of weight `0` in `hpEpig`, where `0 · NaN` would be `NaN`.
-/

namespace ActiveLearning

/-- The functions the score uses besides arithmetic: `Float`'s, or the real ones. -/
class Functions (𝕜 : Type) where
  exp : 𝕜 → 𝕜
  log : 𝕜 → 𝕜
  sqrt : 𝕜 → 𝕜

open Functions (exp log sqrt)

/-- A quadrature rule for `E[g(z)]`, `z ∼ N(0, 1)`: `Σ_i weights i · g (nodes i)`. -/
structure Rule (𝕜 : Type) (R : Nat) where
  nodes : Vector 𝕜 R
  weights : Vector 𝕜 R

/-- One candidate's predictive: under `θ`, `(y, y*_n)` is bivariate Gaussian. -/
structure Candidate (𝕜 : Type) (K N : Nat) where
  m : Vector 𝕜 K              -- the mean of `y`
  v : Vector 𝕜 K              -- the variance of `y`
  ms : Vector (Vector 𝕜 N) K  -- the mean of `y*_n`
  vs : Vector (Vector 𝕜 N) K  -- the variance of `y*_n`
  c : Vector (Vector 𝕜 N) K   -- the covariance of `y` and `y*_n`

/- `𝕜` is any type of numbers with these operations: `Float` when it runs, `ℝ` in `Spec.lean`. -/
variable {𝕜 : Type} [Add 𝕜] [Sub 𝕜] [Mul 𝕜] [Div 𝕜] [Neg 𝕜] [LT 𝕜]
  [∀ a b : 𝕜, Decidable (a < b)] [OfNat 𝕜 0] [OfNat 𝕜 2] [NatCast 𝕜] [Functions 𝕜]

/-- `f 0 + f 1 + … + f (n - 1)`, added left to right from `0`. -/
abbrev sum (n : Nat) (f : Fin n → 𝕜) : 𝕜 :=
  Fin.foldl n (fun acc i => acc + f i) 0

/-- The rule, scaled so that its weights sum to `1` and `z` has mean `0` and variance `1`. -/
def Rule.standardise {R : Nat} (r : Rule 𝕜 R) : Rule 𝕜 R :=
  let total := sum R fun i => r.weights[i]
  let weights := Vector.ofFn fun i => r.weights[i] / total
  let mean := sum R fun i => weights[i] * r.nodes[i]
  let sd := sqrt (sum R fun i => weights[i] * ((r.nodes[i] - mean) * (r.nodes[i] - mean)))
  ⟨Vector.ofFn fun i => (r.nodes[i] - mean) / sd, weights⟩

/-- `log N(x; μ, var) + ½ log 2π`, given `lv = log var`: the constant cancels in the score. -/
abbrev logGauss (x μ var lv : 𝕜) : 𝕜 :=
  -((x - μ) * (x - μ) / var + lv) / 2

/-- `log Σ_k w k · exp (lp k)`, as `M + log Σ_k w k · exp (lp k - M)`. `M` is the largest `lp k`
of positive weight, from `lp start`: with `w start > 0`, no `exp` overflows and the sum is
not `0`. -/
abbrev logMix {K : Nat} (start : Fin K) (w lp : Fin K → 𝕜) : 𝕜 :=
  let M := Fin.foldl K (fun M k => if 0 < w k ∧ M < lp k then lp k else M) (lp start)
  M + log (sum K fun k => w k * exp (lp k - M))

/-- **Hyperparameter-aware EPIG** of one candidate: the mean over the targets of
`Σ_θ w θ · Σ_i Σ_j W i · W j · (log p(y, y*) − log p(y) − log p(y*))`, with `(y, y*)` the
rule's nodes `(z i, z j)` mapped through `θ`'s Gaussian, and each density the mixture's.
Hypotheses of weight `0` are skipped: `logMix θ` needs `θ` to have positive weight. -/
def hpEpig {K N R : Nat} (rule : Rule 𝕜 R) (w : Vector 𝕜 K) (x : Candidate 𝕜 K N) : 𝕜 :=
  let r := rule.standardise
  let total := sum K fun k => w[k]
  let weight : Fin K → 𝕜 := fun k => w[k] / total
  -- Under `θ`, `y*` given `y` is `N(ms + slope (y - m), vc)`.
  let slope : Vector (Vector 𝕜 N) K :=
    Vector.ofFn fun k => Vector.ofFn fun n => x.c[k][n] / x.v[k]
  let vc : Vector (Vector 𝕜 N) K :=
    Vector.ofFn fun k => Vector.ofFn fun n => x.vs[k][n] - x.c[k][n] * slope[k][n]
  -- The logarithms of the variances, computed once.
  let logV : Vector 𝕜 K := Vector.ofFn fun k => log x.v[k]
  let logVs : Vector (Vector 𝕜 N) K := Vector.ofFn fun k => Vector.ofFn fun n => log x.vs[k][n]
  let logVc : Vector (Vector 𝕜 N) K := Vector.ofFn fun k => Vector.ofFn fun n => log vc[k][n]
  -- The terms with nodes drawn from hypothesis `θ`.
  let fromθ (θ : Fin K) : 𝕜 := sum R fun i =>
    let y := x.m[θ] + sqrt x.v[θ] * r.nodes[i]
    -- `log p(y | l)` for every hypothesis `l`, and `log p(y)`.
    let lpY : Fin K → 𝕜 := fun l => logGauss y x.m[l] x.v[l] logV[l]
    let lpYMix := logMix θ weight lpY
    r.weights[i] * sum N fun n =>
      let sdc := sqrt vc[θ][n]
      sum R fun j =>
        let ys := x.ms[θ][n] + slope[θ][n] * (y - x.m[θ]) + sdc * r.nodes[j]
        -- `log p(y, y* | l) = log p(y | l) + log p(y* | y, l)`, and `log p(y* | l)`.
        let lpJoint : Fin K → 𝕜 := fun l =>
          lpY l + logGauss ys (x.ms[l][n] + slope[l][n] * (y - x.m[l])) vc[l][n] logVc[l][n]
        let lpYs : Fin K → 𝕜 := fun l => logGauss ys x.ms[l][n] x.vs[l][n] logVs[l][n]
        r.weights[j] * (logMix θ weight lpJoint - lpYMix - logMix θ weight lpYs)
  sum K (fun θ => if 0 < weight θ then weight θ * fromθ θ else 0) / (N : 𝕜)

end ActiveLearning
