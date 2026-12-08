import Bridge

/-!
# The sampler

The model is a tabular foundation model (TFM). Given the labels of the first test
points (such lists of labels are the *prefixes* below), one call of the model
predicts the class probabilities of every test point. The sampler draws the labels
of the `K` test points from random numbers drawn in advance, calling the model as it
goes.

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

abbrev Predictions (α : Type) := List (List α)
abbrev Cache (α : Type) := List (List Nat × Predictions α)

/-- Extend the labels along a draft path, using the previous model predictions and
the same uniform draw that will be used to verify each label. -/
def draft (noise prev : List (List 𝕜)) (labels : List Nat) : List Nat → List (List Nat)
  | [] => []
  | k :: ks =>
    let c := inverseCDF (prev.getD k []) ((noise.getD k []).headD 0)
    let ys := labels ++ [c]
    ys :: draft noise prev ys ks

/-- Always request the current labels, followed by up to 31 speculative extensions.
Leave at least one unlabelled point for every requested context. -/
def proposals (width : Nat) (noise prev : List (List 𝕜)) (labels : List Nat) (k : Nat) :=
  let n := min (min 31 (width - 1)) (noise.length - (k + 1))
  if prev.isEmpty then [] else draft noise prev labels (List.range' k n)

def cacheHit (labels : List Nat) : Cache 𝕜 → Option (Predictions 𝕜 × Cache 𝕜)
  | [] => none
  | (ys, table) :: rest => if ys == labels then some (table, rest) else none

/-- Use the next cached table if its context matches. On a miss, refresh the
entire batch, pairing each future table with the labels used to request it. -/
def fetch {m : Type → Type} [Monad m] (ask : List (List Nat) → m (List (Predictions 𝕜)))
    (width : Nat) (noise prev : Predictions 𝕜) (labels : List Nat) (k : Nat)
    (cache : Cache 𝕜) : m (Predictions 𝕜 × Cache 𝕜) := do
  if let some hit := cacheHit labels cache then return hit
  let more := proposals width noise prev labels k
  let tables ← ask (labels :: more)
  return (tables.headD [], more.zip tables.tail)

/-- Visit the points in order. The last table used supplies the next draft on
a cache miss. Only a table for the exact current context supplies a final label. -/
def sampleFrom {m : Type → Type} [Monad m] (ask : List (List Nat) → m (List (Predictions 𝕜)))
    (width : Nat) (noise : Predictions 𝕜) :
    List Nat → List Nat → Predictions 𝕜 → Cache 𝕜 → m (List Nat)
  | [], labels, _, _ => pure labels
  | k :: ks, labels, prev, cache => do
    let (table, rest) ← fetch ask width noise prev labels k cache
    let c := inverseCDF (table.getD k []) ((noise.getD k []).headD 0)
    sampleFrom ask width noise ks (labels ++ [c]) table rest

def sample {m : Type → Type} [Monad m] (ask : List (List Nat) → m (List (Predictions 𝕜)))
    (settings : List Nat) (noise : Predictions 𝕜) : m (List Nat) :=
  sampleFrom ask (settings.headD 12) noise (List.range noise.length) [] [] []

end JointSampling
