# Theorem-Driven Development: Insight, Control, and Trust in Automated Research

This repository accompanies our blog post *Theorem-Driven Development: Insight, Control, and Trust in Automated Research*. It contains five demonstrations of how formal verification can be incorporated into automated machine learning research.

In Theorem-Driven Development, we steer the research process by specifying theorems that a method must satisfy. An AI agent develops the method together with proofs of these theorems. We use [Lean](https://lean-lang.org/) to implement the method and check the proofs, and run experiments in Python that call the same Lean implementation.

## Demonstrations

The blog post discusses the first three demonstrations. The other two explore optimisation and gradient estimation.

| Demonstration | Research task | Solution or results |
| --- | --- | --- |
| [Equivariant architectures](demos/rotated_mnist/experiment.ipynb) | Develop a convolutional layer that is provably equivariant to 90° rotations and evaluate it on rotated MNIST digits. | [Worked solution](https://github.com/theorem-driven-development/theorem-driven-development/blob/solution/rotated-mnist/demos/rotated_mnist/experiment.ipynb) |
| [Fast sampling from tabular foundation models](demos/joint_sampling/experiment.ipynb) | Draw joint samples with fewer model calls and prove that the sampler preserves the model's joint distribution. | [Worked solution](https://github.com/theorem-driven-development/theorem-driven-development/blob/solution/joint-sampling/demos/joint_sampling/experiment.ipynb) |
| [Active learning](demos/active_learning/README.md) | Prove properties of an acquisition function that accounts for uncertainty about the model's hyperparameters and investigate when this improves predictions. | [Results](demos/active_learning/README.md#results-held-out-seeds-20-to-59) |
| [Adam](demos/adam/experiment.ipynb) | Develop an Adam-like optimiser with a provable $O(\sqrt{T})$ regret bound over $T$ steps of online convex optimisation. | [Worked solution](https://github.com/theorem-driven-development/theorem-driven-development/blob/solution/adam/demos/adam/experiment.ipynb) |
| [Forward gradients](demos/forward_gradient/experiment.ipynb) | Develop a provably unbiased forward-gradient method that achieves a lower loss than the plain forward gradient after the same number of steps. | [Worked solution](https://github.com/theorem-driven-development/theorem-driven-development/blob/solution/forward-gradient/demos/forward_gradient/experiment.ipynb) |

Four demonstrations are Jupyter notebooks. Each introduces the problem and a starting implementation, gives a prompt for a coding agent, and shows how to check the proof and evaluate the method.

In the active learning demonstration, we designed the method ourselves and asked an agent to write the proof. The [walkthrough](demos/active_learning/README.md) describes the experiment, the results and what we verified.

## Getting started

Install [elan](https://github.com/leanprover/elan) to manage Lean and [uv](https://docs.astral.sh/uv/) to manage the Python environment.

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the repository root, download the Mathlib build cache and set up the Python environment.

```bash
lake exe cache get
uv sync
```

### Try a notebook

We suggest starting with rotated MNIST.

```bash
uv run jupyter lab demos/rotated_mnist/experiment.ipynb
```

Work through the notebook up to *The Research Task*. You can then give the prompt to a coding agent running in the repository root or read the worked solution linked above.

Expect a warning about a missing proof when you first run the rotated MNIST, Adam or forward gradient notebook. The joint sampling notebook starts with a proof for the sequential sampler. The task is to find a faster sampler and prove that it meets the same specification.

### Run the active learning experiment

From the repository root, run

```bash
cd demos/active_learning
uv run experiment.py
```

See the [run instructions](demos/active_learning/README.md#run-it) for shorter runs and additional experiments.

## How it works

Each research task has four parts. A human researcher reviews the experiment and the specification. Both stay fixed while the agent develops the method and its proof.

| Part | File in `demos/<name>/` | Purpose |
| --- | --- | --- |
| Experiment | `experiment.ipynb` or `experiment.py` | Evaluates the method empirically. |
| Specification | `Spec.lean` | States the properties the method must satisfy. |
| Method | `algorithm/Methods.lean` | Implements the algorithm under investigation. |
| Proof | `proofs/Proof.lean` | Proves that the method satisfies the specification. |

The [`bridge/`](bridge/README.md) directory contains the code that connects Python and Lean across all five demonstrations. Python starts a compiled Lean program (`algorithm/Export.lean`) and exchanges data with it through standard input and output.

[`AGENTS.md`](AGENTS.md) describes the changes an agent may make. In the notebooks, the agent can also edit the `method` cell to adjust the method's settings and how Python calls it. [`check.sh`](check.sh) checks that only permitted files and cells have changed and that the proof establishes the original specification.

## What the proofs cover

We define each method once in Lean. The compiled program uses floating-point arithmetic and, where needed, pseudorandom numbers. The specification interprets the same definition using real arithmetic and ideal random distributions.

Lean checks the proofs under these mathematical idealisations. They do not cover floating-point errors, the Python experiment or the communication between Python and Lean. The [bridge documentation](bridge/README.md) describes the assumptions in more detail.

In these demonstrations, the Lean methods run on the CPU. Python can still run a model on a GPU, but transferring data between the two processes adds overhead.
