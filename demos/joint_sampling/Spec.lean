import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
import demos.joint_sampling.algorithm.Methods

/-!
# Property: the sampler draws from the model's joint distribution

A tabular foundation model predicts the class of a test point from a labelled
context. Given the labels of the test points before point `k`, it gives the
probability `q(y_k | y_1, …, y_{k-1})` that point `k` has class `y_k`. Drawing the
labels of `K` test points one after the other, each from the model given the labels
drawn before it, gives labels `y_1, …, y_K` with probability

  `p(y_1, …, y_K) = ∏_k q(y_k | y_1, …, y_{k-1})`.

This is the model's *joint* distribution. Drawing the labels this way takes `K`
calls of the model, one after the other.

The sampler of `Methods.lean` turns random numbers, drawn in advance, into labels,
and calls the model as it goes. `Spec` below states that, for every model and all
settings, its labels have exactly the model's joint distribution, and that it never
calls the model more than `K` times.

Assumed, not proved:

* the model's predictions are probability distributions (`Model.Valid`);
* Python answers each call of the model as `answer` says;
* the random numbers are independent and uniform on `[0, 1)` (`uniforms`);
* real numbers stand in for floating-point ones, so rounding is not covered.

Notation:

* `Fin K`               the numbers `0, 1, …, K - 1`;
* `List.ofFn f`         the list `[f 0, f 1, …]`;
* `uniforms K S`        the probability that the random numbers fall in the set `S`;
* `ENNReal.ofReal x`    the real number `x ≥ 0` as a probability;
* `Id.run`, `StateM`    run the code of `Methods.lean` as a plain function, or so that
                        it counts its calls of the model.

This file is fixed, human-checked, and should not be changed by agents!
-/

namespace JointSampling

open MeasureTheory

noncomputable section

/-- A model with `C` classes: `q ys k c` is the probability that test point `k` has
class `c`, given that the first test points have the labels `ys`, in order. The
labelled context is part of the model. -/
abbrev Model (C : ℕ) := List ℕ → ℕ → Fin C → ℝ

variable {C : ℕ}

/-- **Assumption.** Every prediction of the model is a probability distribution over
the classes. -/
def Model.Valid (q : Model C) : Prop :=
  ∀ ys k, (∀ c, 0 ≤ q ys k c) ∧ ∑ c, q ys k c = 1

/-- The labels `y` of the `K` test points, as a list. -/
def labelList {K : ℕ} (y : Fin K → Fin C) : List ℕ :=
  List.ofFn fun k => (y k : ℕ)

/-- The model's **joint distribution**: the probability of the labels `y` when each
label is drawn from the model given the labels before it. -/
def joint {K : ℕ} (q : Model C) (y : Fin K → Fin C) : ℝ :=
  ∏ k : Fin K, q ((labelList y).take k) k (y k)

/-- **Assumption.** How Python answers one call of the model: for each prefix, in
order, the model's prediction for every one of the `K` test points given that prefix. -/
def answer (K : ℕ) (q : Model C) (prefixes : List (List ℕ)) : List (List (List ℝ)) :=
  prefixes.map fun ys => (List.range K).map fun k => List.ofFn (q ys k)

/-- **Assumption.** Independent random numbers, each uniform on `[0, 1)`: `draws`
of them (`Methods.lean`) for each of the `K` test points. -/
def uniforms (K : ℕ) : Measure (Fin K × Fin draws → ℝ) :=
  Measure.pi fun _ => volume.restrict (Set.Ico 0 1)

/-- The random numbers `u` as the sampler reads them: one list for each test point. -/
def noiseList {K : ℕ} (u : Fin K × Fin draws → ℝ) : List (List ℝ) :=
  List.ofFn fun k => List.ofFn fun r => u (k, r)

/-- The labels the sampler of `Methods.lean` gives, read over `ℝ`, with the settings
`settings` and the random numbers `u`, and the model `q` answering its calls. -/
def run (K : ℕ) (q : Model C) (settings : List ℕ) (u : Fin K × Fin draws → ℝ) : List ℕ :=
  Id.run (sample (fun prefixes => pure (answer K q prefixes)) settings (noiseList u))

/-- The number of calls of the model the sampler makes: the same code, run so that it
counts its calls. -/
def calls (K : ℕ) (q : Model C) (settings : List ℕ) (u : Fin K × Fin draws → ℝ) : ℕ :=
  (Id.run ((sample (m := StateM ℕ)
    (fun prefixes => do modify (· + 1); pure (answer K q prefixes))
    settings (noiseList u)).run 0)).2

end

/-- **Property Statement.**
For every number of test points `numRowsToGenerate` and of classes `numClasses`, every valid model `q` and all
settings: the probability that the sampler gives the predictions `predictions` is their probability
under the model's joint distribution, for every `predictions`; and for all random numbers, the
sampler calls the model at most `numRowsToGenerate` times.
-/
def Spec : Prop :=
  ∀ (numRowsToGenerate numClasses : ℕ) (q : Model numClasses), q.Valid → ∀ settings : List ℕ,
    -- The labels have the model's joint distribution,
    (∀ predictions : Fin numRowsToGenerate → Fin numClasses,
      let predictionsFromSampler := uniforms numRowsToGenerate
        {randoms | run numRowsToGenerate q settings randoms = labelList predictions}
      let predictionsFromTFM := ENNReal.ofReal (joint q predictions)
      predictionsFromSampler = predictionsFromTFM)
    -- and a joint sample never takes more calls than drawing the labels one by one.
    ∧ ∀ randoms, calls numRowsToGenerate q settings randoms ≤ numRowsToGenerate

end JointSampling
