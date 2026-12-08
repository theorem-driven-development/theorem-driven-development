import Bridge

/-!
# The layer

A learned 3 × 3 convolutional layer, which the notebook uses twice: on the
image, with one orientation per channel, and on the hidden features, with
four. Either way it gives four orientations per output channel. PyTorch does everything
between and after the two layers.

A stack of maps is indexed by channel, orientation, row and column.
The layer learns the filters for output orientation zero. At each other
orientation it rotates the same filters and shifts their input orientations.
-/

namespace RotatedMNIST

/-- A square map for each channel and orientation. -/
abbrev Maps (𝕜 : Type) (channels orientations side : Nat) :=
  Fin channels → Fin orientations → Fin side → Fin side → 𝕜

/-- A layer from maps of side `n + 2` with `inOrientations` orientations per channel
to maps of side `n` with four orientations per channel. -/
abbrev Layer (𝕜 : Type) (inOrientations inChannels outChannels : Nat) :=
  (n : Nat) → Maps 𝕜 inChannels inOrientations (n + 2) → Maps 𝕜 outChannels 4 n

/-- One 3 × 3 filter per output channel and input map, shared across output orientations. -/
abbrev params (inOrientations inChannels outChannels : Nat) : Nat :=
  outChannels * inChannels * inOrientations * 9

/-- The operations on a flat buffer of scalars used by the layer. -/
structure Storage (𝕜 B : Type) where
  toArray : B → Array 𝕜
  empty : Nat → B
  push : B → 𝕜 → B
  size : B → Nat
  read : (x : B) → (i : Nat) → i < size x → 𝕜

/-- Ordinary arrays for the mathematical reading of the method. -/
abbrev arrays (𝕜 : Type) : Storage 𝕜 (Array 𝕜) where
  toArray := id
  empty := Array.emptyWithCapacity
  push := Array.push
  size := Array.size
  read x i h := x[i]

variable {𝕜 B : Type} (s : Storage 𝕜 B)
variable [Add 𝕜] [Mul 𝕜] [OfNat 𝕜 0] [Inhabited 𝕜]

/-- Position of row `i`, column `j` in plane `c` of a square feature map. -/
abbrev index (side c i j : Nat) : Nat := (c * side + i) * side + j

/-- Tabulate a stack of square maps, one plane at a time. -/
abbrev maps (planes side : Nat) (f : Nat → Nat → Nat → 𝕜) : B := Id.run do
  let mut xs := s.empty (planes * side * side)
  for c in [:planes] do
    for i in [:side] do
      for j in [:side] do
        xs := s.push xs (f c i j)
  return xs

/-- Sum over the indices from 0 up to, and excluding, `n`. -/
abbrev sum (n : Nat) (f : Fin n → 𝕜) : 𝕜 :=
  Fin.foldl n (fun acc i => acc + f i) 0

/-- Dot product of two row segments. Check both rows once. -/
abbrev dot (n : Nat) (x y : B) (ix iy : Nat) : 𝕜 :=
  if h : ix + n ≤ s.size x ∧ iy + n ≤ s.size y then
    sum n fun j =>
      s.read x (ix + j.val) (by omega) * s.read y (iy + j.val) (by omega)
  else panic! "dot product extends past end of buffer"

/-- Dot a 3 × 3 kernel with an image patch, row by row. -/
abbrev patch (w x : B) (kernel pixel stride : Nat) : 𝕜 :=
  dot s 3 w x kernel pixel
    + dot s 3 w x (kernel + 3) (pixel + stride)
    + dot s 3 w x (kernel + 6) (pixel + 2 * stride)

/-- Rotate an offset in a 3 × 3 filter to output orientation `t`. -/
abbrev rotateOffset (t : Nat) (a b : Fin 3) : Fin 3 × Fin 3 :=
  match t with
  | 0 => (a, b)
  | 1 => (b.rev, a)
  | 2 => (a.rev, b.rev)
  | _ => (b, a.rev)

/-- Rotate a relative input orientation by `t` quarter turns. -/
abbrev rotateOrientation {inOrientations : Nat} (t : Nat) (o : Fin inOrientations) :
    Fin inOrientations :=
  ⟨(o.val + t) % inOrientations, Nat.mod_lt _ (by have := o.isLt; omega)⟩

/-- Start of the filter for output channel `d`, input channel `c` and input orientation `o`. -/
abbrev kernelStart (inChannels inOrientations d c o : Nat) :=
  ((d * inChannels + c) * inOrientations + o) * 9

/-- Convolve with the same filters in each of the four orientations. -/
abbrev forward (inOrientations inChannels outChannels : Nat) (w : B) :
    Layer 𝕜 inOrientations inChannels outChannels :=
  fun _ x d t i j =>
    sum inChannels fun c => sum inOrientations fun o =>
      let kernel := kernelStart inChannels inOrientations d.val c.val o.val
      if h : kernel + 9 ≤ s.size w then
        sum 3 fun a => sum 3 fun b =>
          let (u, v) := rotateOffset t.val a b
          let weight := s.read w (kernel + 3 * a.val + b.val) (by omega)
          weight * x c (rotateOrientation t.val o) ⟨i.val + u.val, by omega⟩ ⟨j.val + v.val, by omega⟩
      else panic! "convolution kernel extends past end of buffer"

/-- Accumulate the correlations for all four uses of a reference weight. -/
abbrev backwardWeights (inOrientations inChannels outChannels n : Nat) (_w x g : B) : B :=
  let planes := inChannels * inOrientations
  maps s (outChannels * planes) 3 fun pair a b =>
    let d := pair / planes
    let c := (pair / inOrientations) % inChannels
    let o := pair % inOrientations
    sum 4 fun t =>
      let (u, v) := rotateOffset t.val (Fin.ofNat 3 a) (Fin.ofNat 3 b)
      let plane := c * inOrientations + (o + t.val) % inOrientations
      sum n fun i =>
        dot s n g x (index n (4 * d + t.val) i.val 0) (index (n + 2) plane (i.val + u.val) v.val)

/-- Input gradient from the weights and the upstream output gradient `g`.
Reverse each gradient plane and pad it by two zeros on each edge so we can
reuse our 3 × 3 dot product at every input position. -/
abbrev backwardInput (inOrientations inChannels outChannels n : Nat) (w _x g : B) : B :=
  let planes := inChannels * inOrientations
  let side := n + 2
  let paddedSide := n + 4
  let padded := maps s (4 * outChannels) paddedSide fun o i j =>
    if 2 ≤ i ∧ i < side ∧ 2 ≤ j ∧ j < side then
      let k := index n o (n + 1 - i) (n + 1 - j)
      if h : k < s.size g then s.read g k h else panic! "output gradient index out of bounds"
    else 0
  -- For the transpose convolution, lay out each oriented kernel in physical order once.
  let dense := maps s (4 * outChannels * planes) 3 fun pair u v =>
    let outPlane := pair / planes
    let inv := (4 - outPlane % 4) % 4
    let c := (pair / inOrientations) % inChannels
    let o := (pair % inOrientations + inv) % inOrientations
    let (a, b) := rotateOffset inv (Fin.ofNat 3 u) (Fin.ofNat 3 v)
    let k := kernelStart inChannels inOrientations (outPlane / 4) c o + 3 * a.val + b.val
    if h : k < s.size w then s.read w k h else panic! "kernel index out of bounds"
  maps s planes side fun c i j =>
    sum (4 * outChannels) fun o =>
      patch s dense padded ((o.val * planes + c) * 9)
        (index paddedSide o.val (n + 1 - i) (n + 1 - j)) paddedSide

end RotatedMNIST
