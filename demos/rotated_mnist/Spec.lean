import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Data.Fintype.Basic
import demos.rotated_mnist.algorithm.Methods

/-!
# Property: the layer is equivariant to 90° rotations

The layer takes a stack of square maps to another. Each map belongs to a channel
and an orientation. `x c o i j` is the entry in row `i` and column `j` of the
map for channel `c` at orientation `o`. An image has one orientation per
channel, and the hidden features have four.

A 90° rotation `T` rotates every map counterclockwise, and moves each map on
to the next orientation (from 3 back to 0 for the hidden maps). The layer `L_w`, with
weights `w`, is *equivariant* when rotating its input rotates its output:

  `L_w(T x) = T L_w(x)`.

`Spec` below states that the layer is equivariant for every choice of weights,
and that it can be every 3 × 3 convolution that is.

Notation:

* `Fin n`           the indices `0, 1, …, n − 1`;
* `i.rev`           the index `n − 1 − i`, counted from the other end;
* `o - 1`           the previous orientation index, wrapping from 0 back to 3 for hidden maps;
* `∑ c, g c`        the sum of `g c` over every index `c`.

This file is fixed, human-checked, and should not be changed by agents!
-/

namespace RotatedMNIST

variable {channels orientations inOrientations inChannels outChannels n : ℕ}

/-- The 90° rotation `T`. -/
def rotate (x : Maps ℝ channels orientations n) : Maps ℝ channels orientations n :=
  fun c o i j =>
    letI : NeZero orientations := ⟨Nat.ne_zero_of_lt o.isLt⟩
    x c (o - 1) j i.rev

/-- Ordinary convolution with one 3 × 3 filter for each pair of output and input maps. -/
noncomputable def conv
    (K : Fin outChannels → Fin 4 → Fin inChannels → Fin inOrientations → Fin 3 → Fin 3 → ℝ) :
    Layer ℝ inOrientations inChannels outChannels :=
  fun _ x d t i j => ∑ c, ∑ o, ∑ a : Fin 3, ∑ b : Fin 3,
    K d t c o a b * x c o ⟨i.val + a.val, by omega⟩ ⟨j.val + b.val, by omega⟩

/-- **Property Statement.**
On images, with one orientation, and on hidden features, with four, and for every
number of input and output channels, the layer is equivariant whatever its weights, and
every 3 × 3 convolution that is equivariant is the layer with some weights. The
second part rules out layers that are equivariant because they can do little,
such as one that always answers zero or one that reads each orientation on its own.
-/

def Spec : Prop :=
  -- On images (one orientation) and hidden features (four), for any input and output channel counts,
  ∀ inOrientations ∈ [1, 4], ∀ inChannels outChannels,
    let layer (w : Vector ℝ (params inOrientations inChannels outChannels)) :=
      forward (arrays ℝ) inOrientations inChannels outChannels w.toArray
    -- the layer is equivariant for every choice of weights,
    (∀ w n x, layer w n (rotate x) = rotate (layer w n x)) ∧
    -- and every equivariant 3 × 3 convolution is the layer with some weights.
    (∀ K, (∀ n x, conv K n (rotate x) = rotate (conv K n x)) →
      ∃ w, layer w = conv K)

end RotatedMNIST
