# Theorem-Driven Development: Insight, Control, and Trust in Automated Research

![The four parts of a research task. The experiment and the method run; the specification of the method's desired properties and the proof of the specification are only checked, and never run. The experiment and the specification are fixed, and the agent develops the method and the proof.](docs/workflow.svg)

Frameworks such as [autoresearch](https://github.com/karpathy/autoresearch) aim to automate the ML research pipeline with AI agents that autonomously develop methods towards a given research goal. Human verification remains an important part of this pipeline, because a good result on a benchmark does not by itself show that a method can be trusted. But as these agents become more powerful, the goals they can achieve and the methods they develop will become more complex, and their research will become harder for humans to verify.

Mathematics faces the same problem, and has started to address it with formal proofs. Recent AI breakthroughs such as the resolution of the [Navier–Stokes Millennium Problem](https://openai.com/index/navier-stokes-solution/) and the refutation of the [Exponential Time Hypothesis](https://openai.com/index/building-scientific-understanding-with-academic-communities/) come with [Lean](https://lean-lang.org/) certificates. A Lean certificate is a formal proof in which a computer has checked every step against the rules of logic.[^lean] So humans need not check every step themselves, only that the formal statement says what was intended. That is why many researchers already believe these results, even though, as of October 2026, humans have not finished checking the written proofs.

This repository brings the same idea to the ML research pipeline. The method being researched, such as an optimiser or an estimator, is written in Lean and compiled into a program, and the rest of the pipeline stays in Python and calls this program whenever it needs the method. The human researcher states the *theoretical properties* the method must have, such as convergence or unbiasedness, as theorems about that same Lean code, read over the real numbers, so the proofs are about the code that actually runs rather than a separate description of it ([what the theorem covers](#what-the-theorem-covers) says exactly how far this goes). The AI agent then develops the method and proves these theorems, and Lean checks the proofs. The agent is therefore free to choose the method, while the human retains control over what properties it must provably satisfy.


## How it works

This repository contains five demos of this workflow, which all follow the same approach. Each demo starts from a desired property, stated formally in Lean, which stays fixed. In the four notebook exercises, the method is not yet finished, and in three of them neither is its proof. In the rotated MNIST demo, for example, the method starts out as an ordinary convolutional layer, and the proof that it is equivariant to quarter turns is still a placeholder. The notebook then walks through how to use an AI agent to finish them, and how to check the result. In active learning, the method and its proof are finished, and its README shows the results.

The agent should be free to change the method and its proof, since that is the research, but it must not be able to change what is claimed or what is run. If it could edit the statement of a property, it could weaken the claim until it found something it could prove. If it could edit the code that runs the method, it could run something other than what it proved.

Each demo therefore splits its Lean code into four files. Two files are fixed and checked by a human, and two are changed by the agent. Keeping them separate lets us confirm that the agent did not change the definition of the desired theoretical property. Further, two files are used when the experiment runs, and two are used "only" for the property specification and proof.

| | Executed during the experiment | Formal Proof Statement |
| -- | -- | -- |
| **Fixed, checked by human** | [`Export.lean`](demos/adam/algorithm/Export.lean): Adapter to run for Python | [`Spec.lean`](demos/adam/Spec.lean): Statement of desired property |
| **Changed by agent** | [`Methods.lean`](demos/adam/algorithm/Methods.lean): Method being developed | [`Proof.lean`](demos/adam/proofs/Proof.lean): Proof that method has property |

During an experiment, Python holds the data, the model and the training loop. Whenever it needs the method, it sends numbers through a pipe to a compiled Lean program, [`Export.lean`](demos/adam/algorithm/Export.lean), which runs [`Methods.lean`](demos/adam/algorithm/Methods.lean) with `Float` and sends numbers back. A method that needs a function it cannot run itself, such as a neural network on a GPU, asks Python for it over the same pipe, as the joint sampling demo does with its model. The [bridge](bridge/README.md) describes the pipe.

Further, each of the four notebook exercises comes with an `experiment.ipynb` Jupyter notebook, which sets up the experiment in Python, and walks you through the entire demo from start to finish. It introduces the background, implements the Python side, communicates with Lean, explains how to use the research agents, and checks the results.

### What the theorem covers

The proof works with the same code that runs. [`Spec.lean`](demos/adam/Spec.lean) states the desired property of the method, reading it with the real numbers `ℝ` in place of `Float`, and [`Proof.lean`](demos/adam/proofs/Proof.lean) proves that property, which Lean checks when the demo is built. Thus, the theorem is about the code that runs, up to the difference between floating point and real arithmetic and, where a method uses randomness, between pseudo-random and truly random numbers.


## Quickstart

First install [elan](https://github.com/leanprover/elan), which manages Lean, and [uv](https://docs.astral.sh/uv/), which manages Python:

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, download the compiled Mathlib and set up the Python environment.

```bash
lake exe cache get
uv sync
```

Once the required packages are installed, follow one of the provided demos. The four notebooks walk through how the workflow runs from start to finish on a specific research task, and the finished demo describes its experiment and results in its README.

| Demo | Research goal | Desired property |
| -- | -- | -- |
| [Adam](demos/adam/experiment.ipynb) | Find an Adam-like optimiser that provably converges. | The average regret, i.e. the extra per-step loss compared to the best parameters in hindsight, goes to zero over time. |
| [Forward Gradient](demos/forward_gradient/experiment.ipynb) | Find a forward-gradient method that is provably unbiased and trains much better than the plain forward gradient. | The method is unbiased: on average over its coin flips, each step equals a step of gradient descent with the exact gradient. |
| [Rotated MNIST](demos/rotated_mnist/experiment.ipynb) | Find a convolutional layer with learned weights, trained in PyTorch, that is provably equivariant to quarter turns, so that a classifier trained on upright digits recognises turned ones. | For all weights, turning the input a quarter turn turns the layer's output a quarter turn. |
| [Joint Sampling](demos/joint_sampling/experiment.ipynb) | Find a sampler that draws joint samples of many test labels from a tabular foundation model in far fewer calls of the model than one per label. | The labels have exactly the model's joint distribution, the distribution of drawing them one at a time, and a joint sample never takes more calls than that. |
| [Active Learning](demos/active_learning/README.md) | Choose the next experiment when the model's structure, such as whether the function is additive, is itself uncertain. | The score counts what a label reveals about the hyperparameters, which the usual averaged EPIG can miss, and is exactly EPIG when they are known. |


## Project structure

```
demos/<name>/                   one demo
  Spec.lean                     the desired property (fixed)
  algorithm/Export.lean         the adapter Python runs (fixed)
  algorithm/Methods.lean        the method (changed by the agent)
  proofs/Proof.lean             the proof (changed by the agent)
  experiment.ipynb              for notebook exercises: experiment and walkthrough
  experiment.py, README.md      for finished demos: experiment, results and what is verified
bridge/                         connects Python and Lean, shared by every demo
check.sh                        checks an agent's work
AGENTS.md                       the rules for research agents
lakefile.toml, pyproject.toml   one Lean workspace, one Python environment
```

## Limitations

Lean programs run on the CPU, and so do the methods in these demos. The Python side can still use a GPU, but every call to the method then has to move its data to the CPU and back, which gets slow for large models. Libraries such as [lean4-mlir](https://github.com/brettkoonce/lean4-mlir) and [TorchLean](https://github.com/lean-dojo/TorchLean) attempt to bridge this gap by handing computations to XLA or LibTorch, but this introduces additional complications and inefficiencies into the setup. Further, code that runs on the GPU lies outside of Lean, thus requiring an extra layer of trust between the proofs and the code that runs. Hence, these demos should be regarded as testbeds for developing new methods in an isolated small-scale setting, with optimised training pipelines likely remaining outside of Lean for the moment.

[^lean]: Lean is not a complete guarantee either. It confirms that the formal proof establishes the formal statement, but [a human must still check](https://lean-lang.org/doc/reference/latest/ValidatingProofs/) that this statement says what was intended, and the formal proof [may not match the written one](https://arxiv.org/abs/2610.08144). Lean's own checker can also have bugs: [one fixed in version 4.32.2](https://lean-lang.org/doc/reference/4.34.0/releases/v4.32.2/) let a malicious program make it accept a proof of `False`.
