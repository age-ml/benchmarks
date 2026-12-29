"""Datasets by OpenML identifier, stored once as text and identified by their content."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from ageml.domain import ColumnRoles, Record, Task, digest
from ruamel.yaml import YAML

from ageml_benchmarks.resources import FILE_DATASETS


class Source(Record):
    openml: int
    task: Task


class Dataset(Record):
    """What is known of a stored dataset. The target of clustering is only its known groups."""

    task: Task
    target: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    rows: int = 0
    sha256: str = ""
    source: Mapping[str, Any] = {}

    @property
    def columns(self) -> ColumnRoles:
        hidden = self.task == "clustering"
        return ColumnRoles(
            target=None if hidden else self.target,
            numeric=self.numeric,
            categorical=self.categorical,
            ignored=(self.target,) if hidden else (),
        )


def read_yaml(file: Path) -> Any:
    return YAML(typ="safe", pure=True).load(file.read_text(encoding="utf-8"))


DATASETS = {name: Source(**declared) for name, declared in read_yaml(FILE_DATASETS).items()}


def _fetch(**options: Any) -> Any:
    from sklearn.datasets import fetch_openml

    return fetch_openml(**options)


def download(name: str, folder: Path, fetch: Callable[..., Any] = _fetch) -> Dataset:
    """Fetch a declared dataset from OpenML, unless it is already stored."""
    if (folder / f"{name}.json").is_file():
        return load(name, folder)[0]
    cache = str(folder / "openml")
    found = fetch(data_id=_declared(name).openml, as_frame=True, parser="pandas", data_home=cache)
    frame, target = found.data, found.target
    if not isinstance(frame, pd.DataFrame) or not isinstance(target, pd.Series):
        raise ValueError(f"{name}: expected one table with a single target")
    kept = ("id", "name", "version", "url", "md5_checksum")
    source = {"openml": _declared(name).openml} | {
        key: str(found.details[key]) for key in kept if key in found.details
    }
    table = pd.concat([frame, target], axis=1)
    return store(folder, name, table, str(target.name), source)


def store(
    folder: Path, name: str, frame: pd.DataFrame, target: str, source: Mapping[str, Any]
) -> Dataset:
    """Write a table and its description; a feature is numeric if all its known values are."""
    if frame[target].isna().any():
        raise ValueError(f"{name}: the target has missing values")
    features = [str(column) for column in frame.columns if column != target]
    numeric = tuple(column for column in features if _is_numeric(frame[column]))
    folder.mkdir(parents=True, exist_ok=True)
    content = frame.to_csv(index=False, lineterminator="\n").encode()
    dataset = Dataset(
        task=_declared(name).task,
        target=target,
        numeric=numeric,
        categorical=tuple(column for column in features if column not in numeric),
        rows=len(frame),
        sha256=digest(content),
        source=source,
    )
    (folder / f"{name}.csv").write_bytes(content)
    # Written last: its presence means the dataset is complete.
    (folder / f"{name}.json").write_text(dataset.model_dump_json(indent=2), encoding="utf-8")
    return dataset


def load(name: str, folder: Path) -> tuple[Dataset, pd.DataFrame]:
    """Read a stored dataset, refusing one whose content is not what was stored."""
    _declared(name)
    file = folder / f"{name}.csv"
    description = folder / f"{name}.json"
    if not description.is_file():
        raise ValueError(f"{name} is not in {folder}; run: ageml-benchmarks download")
    dataset = Dataset.model_validate_json(description.read_text(encoding="utf-8"))
    if digest(file.read_bytes()) != dataset.sha256:
        raise ValueError(f"{file} changed since it was downloaded; delete it to download it again")
    text = [*dataset.categorical, *([dataset.target] if dataset.task != "regression" else [])]
    # Only an empty cell is missing: "None" and "NA" are ordinary categories in some datasets.
    frame = pd.read_csv(
        file, dtype=dict.fromkeys(text, "str"), keep_default_na=False, na_values=[""]
    )
    return dataset, frame


def sample(dataset: Dataset, frame: pd.DataFrame, rows: int | None, seed: int) -> pd.DataFrame:
    """A repeatable subset in the original order, keeping the shares of classes."""
    if rows is None or rows >= len(frame):
        return frame
    from sklearn.model_selection import train_test_split

    labels = frame[dataset.target] if dataset.task != "regression" else None
    kept, _ = train_test_split(
        frame.index.to_numpy(), train_size=rows, random_state=seed, stratify=labels
    )
    return frame.loc[sorted(kept)].reset_index(drop=True)


def _declared(name: str) -> Source:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; use one of {', '.join(DATASETS)}")
    return DATASETS[name]


def _is_numeric(column: "pd.Series[Any]") -> bool:
    known = column.dropna()
    return bool(pd.to_numeric(known.astype(str), errors="coerce").notna().all())
