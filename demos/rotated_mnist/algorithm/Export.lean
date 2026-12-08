import Bridge
import demos.rotated_mnist.algorithm.Methods

/-!
# Executable for the rotated MNIST demo

This is the file that will be compiled such that it can be called from Python.
Python first sends the maximum number of parallel workers Lean may use per
batch. Each request then starts with the operation, the number of input
orientations (1 or 4), and the numbers of input and output channels. Requests
for outputs or gradients go on with the output side `n`; the input side is
`n + 2`. Maps are stored by channel, orientation, row and column, the column varying
fastest.

* `0` answers with the layer's number of weights.
* `1, …, weights, inputs` answers with the outputs for the batch.
* `2, …, weights, inputs, output gradients` answers with the weight gradient,
  summed over the batch. Operation `3` also appends each example's input
  gradient.
-/

open RotatedMNIST
open Bridge (require)

/-- Packed arrays of floats for running the method. -/
abbrev RotatedMNIST.packed : Storage Float FloatArray where
  toArray := FloatArray.data
  empty := FloatArray.emptyWithCapacity
  push := FloatArray.push
  size := FloatArray.size
  read x i h := x.get i h

-- `Spec.lean` reads the layer with these array operations. Pin them, as
-- `Methods.lean` can be edited.
example (α : Type) : arrays α =
    ⟨id, Array.emptyWithCapacity, Array.push, Array.size, fun a i h => a[i]⟩ := rfl

/-- The fixed-width block for example `i`, from a batch starting at `start`. -/
def block (request : Array Float) (start width i : Nat) : FloatArray :=
  let offset := start + width * i
  FloatArray.mk (request.extract offset (offset + width))

/-- Read one example's maps, stored by channel, orientation, row and column. -/
private abbrev readMaps (request : Array Float) (start channels orientations side : Nat) :
    Maps Float channels orientations side :=
  -- The complete request fits in a machine index, as checked before this call.
  let offset := start.toUSize
  let planeStride := orientations.toUSize
  let width := side.toUSize
  fun c o i j =>
    let plane := c.val.toUSize * planeStride + o.val.toUSize
    let row := plane * width + i.val.toUSize
    let k := offset + row * width + j.val.toUSize
    if h : k.toNat < request.size then request.uget k h else panic! "input map index out of bounds"

/-- Write every output entry in the same order. -/
private abbrev writeMaps {channels orientations side : Nat} (y : Maps Float channels orientations side) :
    FloatArray := Id.run do
  let mut out := FloatArray.emptyWithCapacity (channels * orientations * side * side)
  for hc : c in [:channels] do
    for ho : o in [:orientations] do
      for hi : i in [:side] do
        for hj : j in [:side] do
          out := out.push (y ⟨c, hc.upper⟩ ⟨o, ho.upper⟩ ⟨i, hi.upper⟩ ⟨j, hj.upper⟩)
  return out

/-- Split the batch across parallel workers and collect the results in batch order. -/
def mapBatch {α : Type} (maxWorkers batch : Nat) (f : Nat → α) : IO (Array α) := do
  let per := (batch + maxWorkers - 1) / maxWorkers
  let mut workers := #[]
  for chunk in [0:min maxWorkers batch] do
    let lo := chunk * per
    let hi := min batch (lo + per)
    workers := workers.push (← IO.asTask do
      let mut out := Array.emptyWithCapacity (hi - lo)
      for i in [lo:hi] do out := out.push (f i)
      return out)
  let mut out := Array.emptyWithCapacity batch
  for worker in workers do out := out ++ (← IO.ofExcept (← IO.wait worker))
  return out

def main : IO UInt32 := Bridge.serve fun header => do
  let #[limit] := header | throw <| IO.userError "the header must contain the worker limit"
  let maxWorkers ← Bridge.count "worker limit" limit 1
  require (maxWorkers ≤ 256) "expected at most 256 parallel workers"
  return fun request => do
    let #[op, s, c, d] := request.extract 0 4
      | throw <| IO.userError "expected an operation, input orientations, input channels and output channels"
    let inOrientations ← Bridge.count "orientations" s 1
    require (inOrientations == 1 || inOrientations == 4) "expected one or four input orientations"
    let inChannels ← Bridge.count "input channels" c 1
    let outChannels ← Bridge.count "output channels" d 1
    let weights := params inOrientations inChannels outChannels
    if op == 0 then
      require (request.size == 4) "the parameter-count request takes only orientation and channel counts"
      return #[weights.toFloat]
    require (op == 1 || op == 2 || op == 3) "unknown layer operation"
    let some side := request[4]? | throw <| IO.userError "expected the output side"
    let n ← Bridge.count "output side" side 0
    Bridge.requireFinite "layer request" request
    let nx := inChannels * inOrientations * (n + 2) ^ 2
    let ny := outChannels * 4 * n ^ 2
    let start := 5 + weights
    let width := if op == 1 then nx else nx + ny
    require (start ≤ request.size && (request.size - start) % width == 0)
      "expected weights and a whole batch of layer maps"
    let batch := (request.size - start) / width
    let w := block request 5 weights 0
    if op == 1 then
      require (request.size < USize.size) "batch exceeds native address space"
      let ys ← mapBatch maxWorkers batch fun i =>
        let x := readMaps request (start + i * nx) inChannels inOrientations (n + 2)
        writeMaps (forward packed inOrientations inChannels outChannels w n x)
      return ys.flatMap FloatArray.data
    let grads ← mapBatch maxWorkers batch fun i =>
      let x := block request start nx i
      let g := block request (start + batch * nx) ny i
      let dw := backwardWeights packed inOrientations inChannels outChannels n w x g
      let dx := if op == 3 then backwardInput packed inOrientations inChannels outChannels n w x g else FloatArray.empty
      (dw, dx)
    require (grads.all fun (dw, dx) => dw.size == weights && (op == 2 || dx.size == nx))
      "backward returned the wrong gradient shape"
    let dw := Array.ofFn (n := weights) fun k => grads.foldl (fun acc p => acc + p.1.get! k.val) 0
    if op == 2 then return dw
    return dw ++ grads.flatMap (fun p => p.2.data)
