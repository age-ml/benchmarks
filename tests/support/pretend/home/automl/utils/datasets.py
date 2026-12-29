"""Reads a dataset from where HAMLET keeps its own."""

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_from_csv(id: Any, input_path: str = "") -> tuple[Any, Any, list[bool]]:
    folder = Path(input_path or Path(__file__).parents[2] / "resources" / "datasets")
    frame = pd.read_csv(folder / f"{id}.csv")
    indicators = json.loads((folder / "categorical_indicators.json").read_text())
    return frame.iloc[:, :-1].to_numpy(), frame.iloc[:, -1].to_numpy(), indicators[str(id)]
