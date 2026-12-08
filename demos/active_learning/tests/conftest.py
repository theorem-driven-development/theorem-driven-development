"""Test setup: this demo's code under its full name, and the `lean` fixture.

experiment.py and support/ import `support` by its bare name, as `uv run experiment.py` needs, and
every demo uses those bare names. So this file imports them once, with this folder on the import
path, and files them under `demos.active_learning.…`, which frees the bare names.
"""

import importlib
import pkgutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

DEMO = Path(__file__).resolve().parents[1]
PACKAGE = "demos.active_learning"
BARE = ("experiment", "support")


def import_demo() -> None:
    """Import experiment.py and support/ as `PACKAGE.experiment` and `PACKAGE.support...`."""
    stale = [name for name in sys.modules if name.split(".")[0] in BARE]
    if stale:
        raise RuntimeError(f"another demo's code is imported by its bare name: {stale}")
    sys.path.insert(0, str(DEMO))
    try:
        importlib.import_module("experiment")
        for module in pkgutil.iter_modules([str(DEMO / "support")]):
            importlib.import_module(f"support.{module.name}")
    finally:
        sys.path.remove(str(DEMO))
    for name in [name for name in sys.modules if name.split(".")[0] in BARE]:
        sys.modules[f"{PACKAGE}.{name}"] = sys.modules.pop(name)


import_demo()


@pytest.fixture(scope="session")
def lean() -> Iterator[Any]:
    """`LeanHpEpig` as experiment.py starts it: 36 targets, and the experiment's rule."""
    experiment = sys.modules[f"{PACKAGE}.experiment"]
    with experiment.LeanHpEpig(
        len(experiment.ACQUISITION), *experiment.gauss_hermite(experiment.NODES)
    ) as session:
        yield session
