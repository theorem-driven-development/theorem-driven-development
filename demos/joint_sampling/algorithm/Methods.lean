import Bridge

/-!
# The sampler

The model is a tabular foundation model (TFM). Given the labels of the first test
points (such lists of labels are the *prefixes* below), one call of the model
predicts the class probabilities of every test point. The sampler draws the labels
of the `K` test points from random numbers drawn in advance, calling the model as it
goes.

Currently implemented: sequential sampling. For each test point in turn, one call of
the model, about the labels drawn so far, and the point's label read from the
model's prediction at its random number. That is `K` calls, one after the other.

The sampler never runs the model. It is written for any monad `m`, with the model as
an argument `ask`: one call answers a list of prefixes with the model's prediction
for every test point given each of them. `Export.lean` runs the sampler with `IO`,
and `ask` sends the prefixes to Python. `Spec.lean` reads it with `Id`, and `ask` is
a model given as a mathematical function. The sampler is also generic in its number
type `𝕜`: `Float` when it runs, `ℝ` in `Spec.lean`.
-/

namespace JointSampling

/-- How many random numbers the sampler reads for each test point. Python draws them
in advance, independent and uniform on `[0, 1)`. -/
def draws : Nat := 1

/- `𝕜` is any type of numbers with these operations. `Float` and `ℝ` have them
all. -/
variable {𝕜 : Type} [Add 𝕜] [LT 𝕜] [∀ a b : 𝕜, Decidable (a < b)] [OfNat 𝕜 0]

/-- `p₀ + p₁ + … + p_c`: the end of the interval of class `c`. -/
def upTo (p : List 𝕜) (c : Nat) : 𝕜 :=
  (p.take (c + 1)).foldl (· + ·) 0

/-- The class whose interval contains `x`, when `[0, 1)` is cut into consecutive
intervals of lengths `p₀, p₁, …`: the number of classes `c`, before the last, whose
interval ends at or before `x`. -/
def inverseCDF (p : List 𝕜) (x : 𝕜) : Nat :=
  ((List.range (p.length - 1)).filter fun c => ¬ x < upTo p c).length

/-- **Sequential sampling**: the labels of the test points, from their random numbers
`noise` (`noise[k]` holds the `draws` numbers of test point `k`), asking the model
through `ask`. The `settings` come from the notebook's method cell; sequential
sampling has none. -/
def sample {m : Type → Type} [Monad m] (ask : List (List Nat) → m (List (List (List 𝕜))))
    (_settings : List Nat) (noise : List (List 𝕜)) : m (List Nat) :=
  (List.range noise.length).foldlM (init := []) fun labels k => do
    -- One call of the model, about the labels drawn so far.
    let answers ← ask [labels]
    -- The prediction for point `k` given those labels, read at its random number.
    let prediction := (answers.headD []).getD k []
    pure (labels ++ [inverseCDF prediction ((noise.getD k []).headD 0)])

end JointSampling
