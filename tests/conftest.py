"""Synthetic stand-ins for the OpenML datasets."""

from pathlib import Path

import pytest
from offline import table

from ageml_benchmarks.datasets import store


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = tmp_path / "data"
    for name, task in {
        "wilt": "classification",
        "auto_mpg": "regression",
        "iris": "clustering",
    }.items():
        frame, target = table(task)
        store(folder, name, frame, target, {"version": 1})
    return folder
