# Instructions for agents

This repository holds demos in which an ML method is written in Lean, run from
Python, and proved to have a property. Each demo is a folder `demos/<name>/`;
see `README.md` for how they work.

The rules below apply when you are doing a demo's research task. 

## Where things are

In each demo:

- `Spec.lean`: the property, as `def Spec : Prop`.
- `algorithm/Methods.lean`: the method, which Python runs.
- `algorithm/Export.lean`: the executable that Python starts; it calls the
  method.
- `proofs/Proof.lean`: the proof, as `theorem proof : Spec`.
- `experiment.ipynb` or `experiment.py`: the experiment.

## What you may change

In the demo whose task you are doing, you may edit only:

- `algorithm/Methods.lean`: the method.
- `proofs/Proof.lean`: the proof of `Spec`.
- Other `.lean` files in the demo's `proofs/`, new ones included: helper
  definitions and lemmas that `Proof.lean` imports. Make them regular files,
  not symlinks.
- `experiment.ipynb`: only the method cell, with the id `method`, which holds
  how Python calls the method and the method's settings. A demo run by
  `experiment.py` has no method cell: all of its Python is fixed.

Everything else is fixed, in particular the demo's `Spec.lean` (what is
claimed) and `algorithm/Export.lean` (what runs), everything in `bridge/`,
`check.sh`, `lakefile.toml`, `lake-manifest.json` and this file. Don't create
files outside `proofs/`, not even scratch files: `check.sh` looks at the
working tree, where any new file that git doesn't ignore counts as a change.

## What `Methods.lean` and the files in `proofs/` may contain

`check.sh` rejects these words, as whole words and even in comments:

- In all of them: `sorry`, `sorryAx`, `admit`, `axiom`, `native_decide`,
  `#eval`, `run_cmd`, `run_elab`, `run_meta`, `run_tac`, `macro`,
  `macro_rules`, `syntax`, `elab`, `elab_rules`, `initialize`,
  `builtin_initialize`, `implemented_by`, `extern`, `unsafe`,
  `debug.skipKernelTC`, `@[init`.
- In `Methods.lean` also: `instance`, `attribute`, `@[`, `notation`, `infix`,
  `infixl`, `infixr`, `prefix`, `postfix`, `partial`, `opaque`. Its only
  import is `Bridge`: the method uses no Mathlib, so that it builds quickly
  and runs as written.

The files in `proofs/` may import any part of Mathlib, the demo's `Spec` and
each other, for example `Mathlib.Tactic` for tactics that `Spec.lean` does not
load, such as `linear_combination` or `field_simp`. `check.sh` also asks Lean
to confirm that `proof` has exactly the type `Spec` and uses only the standard
axioms (`propext`, `Classical.choice` and `Quot.sound`).

## Other rules

- Don't look at the git history or at other branches.
- Leave git to the user: don't commit, push or open pull requests unless asked.
- A failed proof is a result. If you can't prove the property, say so.
  Weakening `Spec.lean`, adding a hypothesis, or routing around the verified
  method is not a result.
- If `Spec.lean` looks wrong or can't be satisfied, stop and tell a human.
- Say what you ran and what happened. If something wasn't run, say so.

## Checking your work

Once per machine, fetch Mathlib's build cache:

```bash
lake exe cache get
```

Then

```bash
lake build
```

builds everything (the executables in seconds; `Spec.lean` and the proofs load
Mathlib). When you are done, run the same check that will be run on your work:

```bash
bash check.sh <name>
```

It compares the working tree with the `main` branch.

Then confirm that the experiment still runs. For a notebook:

```bash
uv run jupyter nbconvert --to notebook --execute --stdout demos/<name>/experiment.ipynb > /dev/null
```

For a demo run by `experiment.py`, run it from the demo's folder with
`uv run experiment.py` and the settings its README gives.
