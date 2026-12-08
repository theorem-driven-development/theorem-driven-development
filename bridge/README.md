# The bridge

The bridge lets a Python experiment communicate with Lean to run a verified algorithm. Here, we demonstrate a simple bridge with no foreign function interface (FFI), and no shared memory. Instead, Python and Lean can send each other lists of float64s over the executable's standard input and output. This bridge implementation sits in `Bridge.lean` (Lean) and `lean_bridge.py` (Python).


## Use

A demo's `algorithm/Export.lean` reads the header that Python sends first (hyperparameters, a starting point), then answers each request, usually by calling the method in `algorithm/Methods.lean`:

```lean
def main : IO UInt32 := Bridge.serve fun header => do
  ...  -- read the header, and refuse settings that no theorem covers
  return fun request => ...  -- answer one request with the method
```

Python talks to it through `LeanProcess`:

```python
from lean_bridge import LeanProcess

with LeanProcess("adam", header, proof="demos.adam.proofs.Proof") as lean:
    x = lean.call(g)  # one request, one result
```

Some methods need a function that Python runs (such as a neural network, on GPU). If Python kept the loop and called Lean once per step, the theorem would cover each step but not the loop. So the method keeps the loop in Lean and asks Python for the function's values as it goes. Its `Export.lean` uses `Bridge.serveAsking` instead of `serve`, and `lean.call(request, oracle)` answers each of Lean's questions with `oracle(question)`. The joint sampling demo works this way, because its claim is about which prefixes the sampler asks the model about, and how many calls it makes.

## Why what runs is what is proved

The method is one definition in `Methods.lean`, generic in its number type and, when it asks Python, in a monad. `Spec.lean` makes its claim about that definition read with `ℝ` and `Id`. `Export.lean` runs the same definition with `Float` and `IO`. In the joint sampling demo:

```lean
-- Methods.lean: the sampler, written once
def sample {m : Type → Type} [Monad m] (ask : List (List Nat) → m (List (List (List 𝕜))))
    (settings : List Nat) (noise : List (List 𝕜)) : m (List Nat)

-- Spec.lean: the claim is about this reading, with ℝ, Id, and the model q as `ask`
Id.run (sample (fun prefixes => pure (answer K q prefixes)) settings (noiseList u))

-- Export.lean: what runs, with Float, IO, and an `ask` that sends Python a question
let labels ← sample ask settings noise
```

Each link between the two is proved, checked or trusted:

- Proved: `proofs/Proof.lean` proves `Spec`, the claim about the `ℝ` reading.
- Checked by `check.sh` on the working tree: only the permitted method, proof and notebook edits were made relative to the baseline, and `proof` proves exactly `Spec` using only the standard axioms (see `AGENTS.md`).
- Checked at run time: given `proof=`, `LeanProcess` runs `lake build --wfail` on the proof before the session starts, so a `sorry`, or a change to `Methods.lean` that breaks the proof, stops the run. With `unproved="warn"` it prints a warning and runs anyway, for a demo whose proof is unfinished. It is a lighter check than `check.sh`, and without `proof=` nothing ties the executable to a proof.
- Trusted: the `Float` run computes what the `ℝ` reading does, operation for operation, and with `IO` the method asks the same questions it asks with `Id`. This holds for any definition that doesn't inspect its number type or its monad (parametricity), and `check.sh`'s forbidden words help keep it that way.

## What you have to trust

- The bridge (`Bridge.lean` and `lean_bridge.py`) and the interpretation of its `Float` operations over `ℝ` in [Adam’s specification](../demos/adam/Spec.lean).
- Each demo's `Export.lean`, which a human reads, and its Python oracle, assumed to give the same answer to the same question every time (up to rounding: a GPU kernel can round the same question differently in different batches). The joint sampling demo's claim holds for every model whose predictions are distributions, which its `Export.lean` checks, so nothing else about the model needs trusting.
- That `Float` matches `ℝ` up to rounding while every number stays finite. The theorem says nothing about rounding, or about inf and NaN: Mathlib has `x / 0 = 0`, and a proof may rely on it.
- That the method is numerically honest. With nothing but arithmetic, a method can make its `Float` run differ from its `ℝ` reading by far more than rounding: `1 - ((2^64 + 1) - 2^64)` is 0 over `ℝ` and 1 over `Float`, and a branch on it runs a different method from the one that was proved. `check.sh` accepts such a method. A human reading the diff of `Methods.lean`, and the demo's tests, are the only guard against it.
- Parametricity, the Lean compiler and runtime, Lake (which decides which binary runs), and, for a method that draws random numbers, Lean's `IO.rand`.

Nothing covers the glue: whatever Python does to the numbers it sends or gets back, such as normalising, casting or clamping.

## Limits

The bridge is a proof of concept. Lean runs on the CPU, and each request copies numbers through a pipe. Reuse one session for many requests to pay the cost of starting the executable and checking the proof only once. It has been run on macOS, and on Linux: with CUDA for a tabular foundation model, and on an x86-64 CPU for active learning. Windows was not tested, and would need a change, since `LeanProcess` ends a session with `os.killpg`.

A fuller version could share memory instead of copying numbers through a pipe, run a method's heavy tensor operations on the GPU, and check that the binary that runs was built from the checked sources. This version trusts Lake's build directory for that.
