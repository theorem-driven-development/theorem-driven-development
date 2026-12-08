"""The model and the data of the notebook: Kumo Tabular as a model of prefixes, and four
classification datasets from OpenML.

This file is fixed: a research agent may not change it.

A tabular foundation model predicts the class of a test point from a labelled context. To
sample the labels of K test points x_1, ..., x_K jointly, each label is drawn from the model
given the context and the labels drawn before it. `PrefixModel` lays the rows out once as
[context; x_1; ...; x_K] and fits Kumo Tabular's preprocessing on the context only, so that
calls differ only in how many test points are labelled, and with which labels: the *prefix*.
For a prefix of length t, the model treats the first t test points as labelled context, and
predicts every test point at once. The predictions for the labelled points are not used.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import sdm
import torch
from sdm.models import KumoTabular
from sdm.models.base.icl import _categorical_mask
from sdm.processing.execution import RecipeExecution
from sklearn.datasets import fetch_openml
from torch import Tensor

CACHE = Path(__file__).resolve().parent / "cache"

# Name -> OpenML data id. All features are numerical or integer-coded.
DATASETS = {
    "blood": 1464,  # 748 rows, 4 features, 2 classes
    "diabetes": 37,  # 768 rows, 8 features, 2 classes
    "cmc": 23,  # 1473 rows, 9 features, 3 classes
    "vehicle": 54,  # 846 rows, 18 features, 4 classes
}


def load(name: str) -> tuple[Tensor, Tensor]:
    """Features [N, d] (float64) and labels [N] in {0, ..., C-1}. Downloaded once into
    `cache/openml`."""
    bunch = fetch_openml(
        data_id=DATASETS[name],
        as_frame=True,
        data_home=str(CACHE / "openml"),
        parser="liac-arff",  # the pandas parser fails on numeric class labels
    )
    frame = bunch.data.apply(lambda c: c.cat.codes if c.dtype.name == "category" else c)
    X = frame.to_numpy(dtype=np.float64)
    y = np.unique(bunch.target.astype(str).to_numpy(), return_inverse=True)[1]
    return torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.long)


def split(X: Tensor, y: Tensor, n: int, K: int, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """A random context of n rows that contains every class, and K test points in a random
    order: the context's features and labels, and the test points' features."""
    C = int(y.max()) + 1
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(y), generator=g)
    # One row of each class first, so that every class occurs in the context.
    firsts = torch.stack([perm[(y[perm] == c).nonzero()[0, 0]] for c in range(C)])
    rest = perm[~torch.isin(perm, firsts)]
    order = torch.cat([firsts, rest])
    context, test = order[:n], order[n : n + K]
    return X[context], y[context], X[test]


class PrefixModel:
    """The model's predictions for every test point, given each of a batch of prefixes.

    Args:
        kumo: Kumo Tabular for classification, already loaded.
        x_context: Features of the labelled context, [n, d].
        y_context: Labels of the context in {0, ..., C-1}, [n]. Every class must occur.
        x_test: Features of the K test points, in sampling order, [K, d].
        seed: Seed of the preprocessing's randomness.
    """

    def __init__(
        self, kumo: KumoTabular, x_context: Tensor, y_context: Tensor, x_test: Tensor, seed: int
    ) -> None:
        self.net = kumo.models[next(iter(kumo.models.keys()))]
        self.net.requires_grad_(False)
        self.device = next(self.net.parameters()).device
        self.n, self.K = len(x_context), len(x_test)
        self.C = int(y_context.max()) + 1

        columns = [f"f{i}" for i in range(x_context.shape[1])]
        context = sdm.TableTensor(columns={"numerical": columns}, numerical=x_context.double())
        test = sdm.TableTensor(columns={"numerical": columns}, numerical=x_test.double())
        target = sdm.TableTensor.from_pandas(
            pd.DataFrame({"target": y_context.numpy()}),
            stypes={"target": sdm.Stype.categorical},
        )
        # Fit the preprocessing once, on the context only, with one ensemble member.
        recipe = RecipeExecution(kumo.default_recipe())
        g = torch.Generator().manual_seed(seed)
        (member,) = recipe.fit_transform(
            x=context, y=target, related_tables=None, num_members=1, generator=g
        )
        (query,) = recipe.transform(x=test, related_tables=None)
        classes = member.y.categorical.categories[0].long()  # code -> class
        if len(classes) != self.C:
            raise ValueError("every class must occur in the context")
        self.x = torch.cat([member.x.numerical, query.x.numerical]).float().to(self.device)
        self.y_context = member.y.categorical.code.squeeze(-1).long().to(self.device)  # codes
        self.class_to_code = torch.argsort(classes).to(self.device)
        self.categorical = _categorical_mask([member]).reshape(1, -1).to(self.device)

    @torch.inference_mode()
    def predict(self, prefixes: list[list[int]]) -> np.ndarray:
        """One call of the model: for each prefix, the class probabilities of every test point
        given the context and the prefix's labels, [B, K, C] (float64 copies of the model's
        float32 softmax). Each prefix must have fewer than K labels."""
        B, K, R = len(prefixes), self.K, self.n + self.K
        padded = torch.tensor([ys + [0] * (K - len(ys)) for ys in prefixes], device=self.device)
        t = torch.tensor([len(ys) for ys in prefixes], device=self.device)
        labels = self.class_to_code[padded]  # [B, K], as codes
        y = torch.cat([self.y_context.expand(B, self.n), labels], -1)  # [B, R]
        logits = self.net.forward_train(
            x=self.x.expand(B, R, -1).contiguous(),
            y=y,
            categorical_mask=self.categorical.expand(B, -1),
            train_size=(self.n + t).to(torch.int32),
        )[..., self.n :, : self.C]  # [B, K, C], in code order
        logits = logits.float()[..., self.class_to_code]  # in class order
        return logits.softmax(-1).cpu().double().numpy()

    def answer(self, question: np.ndarray) -> np.ndarray:
        """The answer to one of Lean's questions (`encode` and `decode` in `Export.lean`): the
        prefixes, each as its length followed by its labels; answered with the predictions for
        every test point given each prefix, as one flat list of numbers."""
        xs = [int(x) for x in question]
        prefixes, i = [], 0
        while i < len(xs):
            prefixes.append(xs[i + 1 : i + 1 + xs[i]])
            i += 1 + xs[i]
        return self.predict(prefixes).ravel()
