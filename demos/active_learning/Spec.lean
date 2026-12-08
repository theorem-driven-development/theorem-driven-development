import Mathlib.InformationTheory.KullbackLeibler.Basic
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Moments.Variance
import Mathlib.Probability.ProductMeasure
import demos.active_learning.algorithm.Methods

/-!
# Property: the score estimates hyperparameter-aware EPIG

A Gaussian process has hyperparameters `θ` with posterior weights `w θ`. Under each `θ`,
a candidate's label `y` and a target's label `y*` are bivariate Gaussian.
*Hyperparameter-aware EPIG* is the mutual information `I(y; y*)` under the mixture
`Σ_θ w θ · p_θ(y, y*)`, averaged over the targets. By the chain rule,

  `I(y; y*) = Σ_θ w θ · I_θ(y; y*) + (I(y; θ) − I(y; θ | y*))`:

*θ-averaged EPIG*, plus what `y` reveals about `θ`, less what it would still reveal once
`y*` is known.

The mixture's `I(y; y*)` has no closed form, so no benchmark can compare an estimate
with it. It is `E[log p(y, y*) − log p(y) − log p(y*)]`, where `θ`'s Gaussian makes
`(y, y*)` from two independent `N(0, 1)` numbers, the `normal` noise. An estimate puts
another noise `ρ` in their place: the code (`hpEpig` in `Methods.lean`) a quadrature
rule's nodes, Monte Carlo random draws. `Spec` states its theorems once, about
`score ρ`, and then says which noises these are.

Assumed: the code's `exp`, `log` and `sqrt` are the real ones, reals stand in for
floats, and the inputs are valid (`Predictive.Valid`, `Posterior`, `Quadrature.Valid`).
Lean gives every expression a value (`log 0 = 0`, an integral that does not exist is
`0`), so `Spec` also states that what it equates is finite or integrable.

Notation:

* `Fin K`                  the indices `0, 1, …, K − 1`; `Pi.single θ 1` puts all the
                           weight on `θ`;
* `gaussianReal μ v`       the distribution `N(μ, v)`; `Measure.dirac a` is a point mass;
* `μ.map f`                the distribution of `f x` when `x ∼ μ`;
* `μ.prod ν`               independent draws from `μ` and `ν` (`Measure.pi` and
                           `Measure.infinitePi`: one for each index);
* `∫ x, f x ∂μ`            the expectation `E[f(x)]`, `x ∼ μ`; `Integrable f μ` and
                           `MemLp f 2 μ` say that `E[|f|]` and `E[f²]` are finite;
* `klDiv μ ν`              the divergence `KL(μ ‖ ν)`, in `ℝ≥0∞ = [0, ∞]`;
* `Tendsto a atTop (𝓝 L)`  `a r → L` as `r → ∞`;
* `∀ᵐ ω ∂P, Q ω`           `Q ω` holds almost surely, `ω ∼ P`.

This file is fixed, and should not be changed by agents!
-/

namespace ActiveLearning

open MeasureTheory ProbabilityTheory InformationTheory Real Filter
open scoped ENNReal Topology

/-- **Assumption.** The code's `exp`, `log` and `sqrt` are the real ones. -/
noncomputable instance : Functions ℝ where
  exp := Real.exp
  log := Real.log
  sqrt := Real.sqrt

noncomputable section

variable {K N R : ℕ}

/-! ## The model -/

/-- One candidate's predictive: under `θ`, `(y, y*_n)` is bivariate Gaussian. -/
structure Predictive (K N : ℕ) where
  m : Fin K → ℝ           -- the mean of `y`
  v : Fin K → ℝ           -- the variance of `y`
  ms : Fin K → Fin N → ℝ  -- the mean of `y*_n`
  vs : Fin K → Fin N → ℝ  -- the variance of `y*_n`
  c : Fin K → Fin N → ℝ   -- the covariance of `y` and `y*_n`

/-- **Assumption.** Positive variances, and correlations strictly between `-1` and `1`. -/
def Predictive.Valid (p : Predictive K N) : Prop :=
  ∀ θ n, 0 < p.v θ ∧ 0 < p.vs θ n ∧ p.c θ n ^ 2 < p.v θ * p.vs θ n

/-- **Assumption.** The weights are a probability vector. -/
def Posterior (w : Fin K → ℝ) : Prop :=
  (∀ θ, 0 ≤ w θ) ∧ ∑ θ, w θ = 1

/-- Normal noise: two independent `N(0, 1)` numbers `(z₁, z₂)`. -/
abbrev normal : Measure (ℝ × ℝ) :=
  (gaussianReal 0 1).prod (gaussianReal 0 1)

/-- `(y, y*_n)` under `θ`, from the noise: `y` from `z₁`, then `y*_n` given `y` from `z₂`. -/
def point (p : Predictive K N) (θ : Fin K) (n : Fin N) (z : ℝ × ℝ) : ℝ × ℝ :=
  let y := p.m θ + √(p.v θ) * z.1
  (y, p.ms θ n + p.c θ n / p.v θ * (y - p.m θ) + √(p.vs θ n - p.c θ n ^ 2 / p.v θ) * z.2)

/-- The distribution of `(y, y*_n)` under `θ`. -/
def law (p : Predictive K N) (θ : Fin K) (n : Fin N) : Measure (ℝ × ℝ) :=
  normal.map (point p θ n)

/-- The distribution of `(θ, (y, y*_n))`: `θ ∼ w`, then the labels from `law θ`. -/
def jointLaw (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) : Measure (Fin K × (ℝ × ℝ)) :=
  ∑ θ, ENNReal.ofReal (w θ) • (Measure.dirac θ).prod (law p θ n)

/-- The distribution of the labels `(y, y*_n)` alone: the mixture `Σ_θ w θ · law θ`. -/
def mixture (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) : Measure (ℝ × ℝ) :=
  (jointLaw w p n).map Prod.snd

/-! ## Mutual information -/

/-- Mutual information: the KL divergence of `joint` from the product of its marginals. -/
def mutualInfo {α β : Type*} [MeasurableSpace α] [MeasurableSpace β]
    (joint : Measure (α × β)) : ℝ≥0∞ :=
  klDiv joint ((joint.map Prod.fst).prod (joint.map Prod.snd))

/-- **Hyperparameter-aware EPIG**: the mixture's `I(y; y*_n)`, averaged over the targets. -/
def hpEpigTrue (w : Fin K → ℝ) (p : Predictive K N) : ℝ :=
  (∑ n, (mutualInfo (mixture w p n)).toReal) / N

/-- EPIG under `θ`: `I_θ(y; y*_n)` under `θ`'s Gaussian, averaged over the targets. -/
def epig (p : Predictive K N) (θ : Fin K) : ℝ :=
  (∑ n, (mutualInfo (law p θ n)).toReal) / N

/-- **θ-averaged EPIG**: EPIG under each `θ`, averaged with the weights `w`. -/
def thetaAveraged (w : Fin K → ℝ) (p : Predictive K N) : ℝ :=
  ∑ θ, w θ * epig p θ

/-- `I(y; θ)`: what the candidate's label reveals about the hypothesis. -/
def infoHyp (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) : ℝ≥0∞ :=
  mutualInfo ((jointLaw w p n).map fun t => (t.2.1, t.1))

/-- `I(y; (θ, y*_n))`: what it reveals about the hypothesis and the target's label. -/
def infoHypTarget (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) : ℝ≥0∞ :=
  mutualInfo ((jointLaw w p n).map fun t => (t.2.1, (t.1, t.2.2)))

/-! ## The score -/

/-- The density of `N(μ, var)` at `x`. -/
def pdf (μ var x : ℝ) : ℝ :=
  gaussianPDFReal μ var.toNNReal x

/-- The density of `(y, y*_n)` under `θ`: that of `y`, times that of `y*_n` given `y`. -/
def jointPDF (p : Predictive K N) (θ : Fin K) (n : Fin N) (y ys : ℝ) : ℝ :=
  pdf (p.m θ) (p.v θ) y *
    pdf (p.ms θ n + p.c θ n / p.v θ * (y - p.m θ)) (p.vs θ n - p.c θ n ^ 2 / p.v θ) ys

/-- `log p(y, y*_n) − log p(y) − log p(y*_n)` at `x = (y, y*_n)`, each density the mixture's. -/
def mixturePMI (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) (x : ℝ × ℝ) : ℝ :=
  log (∑ l, w l * jointPDF p l n x.1 x.2) - log (∑ l, w l * pdf (p.m l) (p.v l) x.1)
    - log (∑ l, w l * pdf (p.ms l n) (p.vs l n) x.2)

/-- **The score** with noise `ρ`: `E[mixturePMI (point θ z)]`, `θ ∼ w`, `z ∼ ρ`, mean over `n`. -/
def score (ρ : Measure (ℝ × ℝ)) (w : Fin K → ℝ) (p : Predictive K N) : ℝ :=
  (∑ n, ∑ θ, w θ * ∫ z, mixturePMI w p n (point p θ n z) ∂ρ) / N

/-- The posterior weight of `θ` after an observation with density `f l` under hypothesis `l`. -/
def posterior (w f : Fin K → ℝ) (θ : Fin K) : ℝ :=
  w θ * f θ / ∑ l, w l * f l

/-- `log p(θ | y) + log p(θ | y*_n) − log p(θ | y, y*_n) − log p(θ)` at `x = (y, y*_n)`. -/
def hypPMI (w : Fin K → ℝ) (p : Predictive K N) (n : Fin N) (θ : Fin K) (x : ℝ × ℝ) : ℝ :=
  log (posterior w (fun l => pdf (p.m l) (p.v l) x.1) θ)
    + log (posterior w (fun l => pdf (p.ms l n) (p.vs l n) x.2) θ)
    - log (posterior w (fun l => jointPDF p l n x.1 x.2) θ) - log (w θ)

/-- The extra term with noise `ρ`: the expectation of `hypPMI`, taken as in `score`. -/
def extraTerm (ρ : Measure (ℝ × ℝ)) (w : Fin K → ℝ) (p : Predictive K N) : ℝ :=
  (∑ n, ∑ θ, w θ * ∫ z, hypPMI w p n θ (point p θ n z) ∂ρ) / N

/-- **Hypothesis.** Standardised noise: `z₁`, `z₂` have mean `0`, variance `1`, covariance `0`. -/
def Standardised (ρ : Measure (ℝ × ℝ)) : Prop :=
  IsProbabilityMeasure ρ ∧ ∫ z, z.1 ∂ρ = 0 ∧ ∫ z, z.2 ∂ρ = 0 ∧
    ∫ z, z.1 ^ 2 ∂ρ = 1 ∧ ∫ z, z.2 ^ 2 ∂ρ = 1 ∧ ∫ z, z.1 * z.2 ∂ρ = 0

/-- **Hypothesis.** The noise `ρ r`, random through `ω ∼ P`, converges to normal noise: almost
surely, `E[f(z)]` converges for every continuous `f` that grows at most quadratically. -/
def ConvergesToNormal {Ω : Type} [MeasurableSpace Ω] (P : Measure Ω)
    (ρ : ℕ → Ω → Measure (ℝ × ℝ)) : Prop :=
  ∀ f : ℝ × ℝ → ℝ, Continuous f → (∃ A B : ℝ, ∀ z, |f z| ≤ A + B * (z.1 ^ 2 + z.2 ^ 2)) →
    ∀ᵐ ω ∂P, Tendsto (fun r => ∫ z, f z ∂(ρ r ω)) atTop (𝓝 (∫ z, f z ∂normal))

/-! ## The code's noise -/

/-- A quadrature rule (`Rule` in `Methods.lean`): nodes `z i` with weights `W i`. -/
structure Quadrature (R : ℕ) where
  z : Fin R → ℝ
  W : Fin R → ℝ

/-- **Assumption.** The weights are positive, and two of the nodes differ. -/
def Quadrature.Valid (q : Quadrature R) : Prop :=
  (∀ i, 0 < q.W i) ∧ ∃ i j, q.z i ≠ q.z j

/-- The rule's weights, scaled to sum to `1`. -/
def Quadrature.weight (q : Quadrature R) (i : Fin R) : ℝ :=
  q.W i / ∑ j, q.W j

/-- The rule's nodes, shifted and scaled to mean `0` and variance `1` under `weight`. -/
def Quadrature.node (q : Quadrature R) (i : Fin R) : ℝ :=
  let mean := ∑ j, q.weight j * q.z j
  (q.z i - mean) / √(∑ j, q.weight j * (q.z j - mean) ^ 2)

/-- The rule's noise: `(node i, node j)` with probability `weight i · weight j`. -/
def Quadrature.noise (q : Quadrature R) : Measure (ℝ × ℝ) :=
  ∑ i, ∑ j, ENNReal.ofReal (q.weight i * q.weight j) • Measure.dirac (q.node i, q.node j)

/-- The code, `hpEpig` of `Methods.lean`, read over `ℝ`. -/
def hpEpigReal (q : Quadrature R) (w : Fin K → ℝ) (p : Predictive K N) : ℝ :=
  hpEpig { nodes := Vector.ofFn q.z, weights := Vector.ofFn q.W } (Vector.ofFn w)
    { m := Vector.ofFn p.m, v := Vector.ofFn p.v,
      ms := Vector.ofFn fun θ => Vector.ofFn (p.ms θ),
      vs := Vector.ofFn fun θ => Vector.ofFn (p.vs θ),
      c := Vector.ofFn fun θ => Vector.ofFn (p.c θ) }

/-! ## Monte Carlo's noise -/

/-- Independent draws `z 0, z 1, …` of normal noise. -/
def draws : Measure (ℕ → ℝ × ℝ) :=
  Measure.infinitePi fun _ => normal

/-- The empirical noise of the first `M` draws: each with probability `1 / M`. -/
def empirical (M : ℕ) (z : ℕ → ℝ × ℝ) : Measure (ℝ × ℝ) :=
  (M : ℝ≥0∞)⁻¹ • ∑ k ∈ Finset.range M, Measure.dirac (z k)

/-- A posterior on two hypotheses, with weight `s` on the first. -/
def twoPoint (s : ℝ) : Fin 2 → ℝ :=
  ![s, 1 - s]

/-- `M` draws of the hypothesis from `twoPoint s`: all that an estimator sees of the posterior. -/
def hypDraws (s : ℝ) (M : ℕ) : Measure (Fin M → Fin 2) :=
  Measure.pi fun _ => ∑ θ, ENNReal.ofReal (twoPoint s θ) • Measure.dirac θ

end

/-- **Property Statement.**
Under each `θ`, `point` turns normal noise into the bivariate Gaussian of `Predictive`.
Then, for every posterior and every valid predictive, the score:

1. with normal noise, is hyperparameter-aware EPIG, which is finite;
2. with standardised noise, is θ-averaged EPIG plus the extra term, and EPIG under `θ`
   when `θ` is known;
3. with normal noise, has the extra term `I(y; θ) − I(y; θ | y*)`, averaged over the
   targets, where `I(y; θ | y*) = I(y; (θ, y*)) − I(y; y*)`;
4. with noise that converges to normal noise, converges to hyperparameter-aware EPIG.

The noises:

5. normal noise is standardised, so 1 to 3 are the chain rule above;
6. the code is the score with its rule's noise, which is standardised (so 2 holds for
   it), and converges to normal noise for some sequence of valid rules;
7. Monte Carlo is the score with the empirical noise of independent draws, which
   converges to normal noise (so 4 holds for it), and is unbiased with variance `≤ C / M`.

What cannot be had:

8. θ-averaged EPIG can be `0` where hyperparameter-aware EPIG is positive;
9. with the hyperparameters only sampled, `M` times, no estimator is unbiased for every
   posterior.
-/
def Spec : Prop :=
  -- The model: under each `θ`, the labels are `N(m, v)` and `N(ms, vs)`, with covariance `c`.
  (∀ (K N : ℕ) (p : Predictive K N), p.Valid → ∀ θ n,
    (law p θ n).map Prod.fst = gaussianReal (p.m θ) (p.v θ).toNNReal ∧
    (law p θ n).map Prod.snd = gaussianReal (p.ms θ n) (p.vs θ n).toNNReal ∧
    covariance Prod.fst Prod.snd (law p θ n) = p.c θ n) ∧
  -- For every posterior and every valid predictive of a candidate:
  (∀ (K N : ℕ) (w : Fin K → ℝ) (p : Predictive K N), Posterior w → p.Valid →
    -- 1. normal noise;
    ((∀ n, mutualInfo (mixture w p n) ≠ ∞) ∧ score normal w p = hpEpigTrue w p) ∧
    -- 2. standardised noise (the score's integrals exist);
    (∀ ρ, Standardised ρ →
      (∀ θ n, Integrable (fun z => mixturePMI w p n (point p θ n z)) ρ) ∧
      score ρ w p = thetaAveraged w p + extraTerm ρ w p ∧
      ∀ θ, w = Pi.single θ 1 → score ρ w p = epig p θ) ∧
    -- 3. the extra term (each mutual information is finite);
    ((∀ n, infoHyp w p n ≠ ∞ ∧ infoHypTarget w p n ≠ ∞) ∧
      extraTerm normal w p = (∑ n, ((infoHyp w p n).toReal -
        ((infoHypTarget w p n).toReal - (mutualInfo (mixture w p n)).toReal))) / N) ∧
    -- 4. noise that converges to normal noise.
    (∀ (Ω : Type) [MeasurableSpace Ω] (P : Measure Ω) (ρ : ℕ → Ω → Measure (ℝ × ℝ)),
      ConvergesToNormal P ρ →
        ∀ᵐ ω ∂P, Tendsto (fun r => score (ρ r ω) w p) atTop (𝓝 (hpEpigTrue w p)))) ∧
  -- 5. Normal noise is standardised.
  Standardised normal ∧
  -- 6. The code is the score with its rule's noise, which is standardised,
  (∀ (K N R : ℕ) (q : Quadrature R) (w : Fin K → ℝ) (p : Predictive K N),
    q.Valid → Posterior w → p.Valid →
      Standardised q.noise ∧ hpEpigReal q w p = score q.noise w p) ∧
  --    and the noise of some sequence of valid rules converges to normal noise.
  (∃ (size : ℕ → ℕ) (q : ∀ r, Quadrature (size r)),
    (∀ r, (q r).Valid) ∧ ConvergesToNormal (Measure.dirac ()) fun r _ => (q r).noise) ∧
  -- 7. The empirical noise of independent draws converges to normal noise,
  ConvergesToNormal draws empirical ∧
  --    and the score with it is unbiased, with variance at most `C / M`.
  (∀ (K N : ℕ) (w : Fin K → ℝ) (p : Predictive K N), Posterior w → p.Valid →
    (∀ M, 0 < M → MemLp (fun z => score (empirical M z) w p) 2 draws ∧
      ∫ z, score (empirical M z) w p ∂draws = hpEpigTrue w p) ∧
    ∃ C, ∀ M, 0 < M → variance (fun z => score (empirical M z) w p) draws ≤ C / M) ∧
  -- 8. θ-averaged EPIG can be `0` where hyperparameter-aware EPIG is positive.
  (∃ (K N : ℕ) (w : Fin K → ℝ) (p : Predictive K N),
    Posterior w ∧ p.Valid ∧ thetaAveraged w p = 0 ∧ 0 < hpEpigTrue w p) ∧
  -- 9. Every estimator `T` of `M` draws of the hypothesis is biased for some posterior.
  (∃ (N : ℕ) (p : Predictive 2 N), p.Valid ∧
    ∀ (M : ℕ) (Ω : Type) [MeasurableSpace Ω] (μ : Measure Ω), IsProbabilityMeasure μ →
      ∀ T : (Fin M → Fin 2) → Ω → ℝ, ∃ s ∈ Set.Ioo (0 : ℝ) 1,
        ∫ x, T x.1 x.2 ∂((hypDraws s M).prod μ) ≠ hpEpigTrue (twoPoint s) p)

end ActiveLearning
