"""Datasets are stored once, identified by content, and read back unchanged."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from ageml_benchmarks.datasets import DATASETS, download, load, sample, store


def test_the_paper_and_clustering_datasets_are_declared() -> None:
    tasks = [declared.task for declared in DATASETS.values()]
    assert [tasks.count(t) for t in ("classification", "regression", "clustering")] == [6, 3, 6]
    assert DATASETS["ames_housing"].openml == 42165


def test_download_stores_a_dataset_once(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    def fetch(**options: Any) -> Any:
        calls.append(options)
        data = pd.DataFrame({"n": ["1", "2.5", None], "c": ["None", "x", None]}, dtype="category")
        target = pd.Series(["1", "2", "1"], name="class", dtype="category")
        details = {"name": "wilt", "version": "2", "md5_checksum": "abc"}
        return SimpleNamespace(data=data, target=target, details=details)

    first = download("wilt", tmp_path, fetch)
    assert download("wilt", tmp_path, fetch) == first
    assert [call["data_id"] for call in calls] == [40983]
    assert (first.numeric, first.categorical, first.target) == (("n",), ("c",), "class")
    assert first.source["version"] == "2"
    _, frame = load("wilt", tmp_path)
    assert frame["n"].tolist()[:2] == [1.0, 2.5] and pd.isna(frame["n"][2])
    assert frame["c"].tolist()[:2] == ["None", "x"] and pd.isna(frame["c"][2])
    assert frame["class"].tolist() == ["1", "2", "1"]  # classes stay text


def test_a_changed_or_missing_file_is_refused(data: Path) -> None:
    with (data / "wilt.csv").open("a") as stream:
        stream.write("1,1,red,x\n")
    with pytest.raises(ValueError, match="changed since it was downloaded"):
        load("wilt", data)
    with pytest.raises(ValueError, match="ageml-benchmarks download"):
        load("adult", data)
    with pytest.raises(ValueError, match="unknown dataset"):
        load("nope", data)


def test_a_target_without_values_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="target"):
        store(tmp_path, "wilt", pd.DataFrame({"n": [1.0, 2.0], "t": ["a", None]}), "t", {})


def test_samples_are_repeatable_and_keep_class_shares(data: Path) -> None:
    dataset, frame = load("wilt", data)
    small = sample(dataset, frame, 30, seed=1)
    assert small["kind"].value_counts().tolist() == [10, 10, 10]
    pd.testing.assert_frame_equal(small, sample(dataset, frame, 30, seed=1))
    assert not small.equals(sample(dataset, frame, 30, seed=2))
    pd.testing.assert_frame_equal(sample(dataset, frame, 5000, seed=1), frame)
    pd.testing.assert_frame_equal(sample(dataset, frame, None, seed=1), frame)
