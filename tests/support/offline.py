"""Stand-ins for the datasets, the container and the language model."""

import json
import sys
from importlib import import_module
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from ageml.execution import LocalBackend
from ageml.llm import Broker, Completion, LLMRequest

MODELS = {
    "main": {"provider": "ollama", "model": "one", "seed": 1, "max_attempts": 1},
    "second": {"provider": "ollama", "model": "two", "seed": 1, "max_attempts": 1},
}
TINY = {
    "repeats": 2,
    "folds": 2,
    "trials": 2,
    "max_time": "1m",
    "max_fit_time": "20s",
    "workers": 4,
}


def runs_flaml() -> bool:
    """Whether XGBoost, which FLAML imports, finds the OpenMP library that macOS lacks."""
    if sys.platform != "darwin":
        return True  # elsewhere a failure to load is a failure
    try:
        import_module("xgboost")
    except Exception:
        return False
    return True


def table(task: str, rows: int = 90) -> tuple[pd.DataFrame, str]:
    generator = np.random.default_rng(0)
    group = np.arange(rows) % 3
    frame = pd.DataFrame(
        {
            "a": group * 4 + generator.normal(size=rows),
            "b": generator.normal(size=rows) - group * 3,
            "colour": [["red", "green", "None"][g] for g in group],
        }
    )
    frame.loc[5, "a"] = np.nan
    if task == "regression":
        return frame.assign(price=frame["b"] * 2 + generator.normal(size=rows)), "price"
    return frame.assign(kind=[["x", "y", "z"][g] for g in group]), "kind"


class PretendContainer(LocalBackend):
    """Fits locally, but lets the library accept source that a language model wrote."""

    image = "pretend"


class OfflineBroker(Broker):
    """Writes correct steps, and always the same plan, which breaks the paper's constraints."""

    selection: ClassVar[dict[str, Any]] = {
        "imputation": "simple_imputer@1",
        "discretization": None,
        "normalization": "standard_scaler@1",
        "filling": "categorical_imputer@1",
        "encoding": "one_hot_encoder@1",
        "features": None,
        "rebalancing": None,
        "model": "decision_tree_classifier@1",
    }

    def _send(self, request: LLMRequest) -> Completion:
        names = json.loads(request.response_schema)["required"]
        if request.purpose == "preference":
            scaled = {"step": "normalization", "options": ["robust_scaler@1"]}
            advice = {"preferences": [{**scaled, "reason": "a guess", "confidence": 0.5}]}
            return Completion(text=json.dumps(advice), model="offline")
        if request.purpose == "judgment":
            answer = {name: self.selection[name] for name in names}
        else:
            start = request.text.index("{\n", request.text.index('"class"') - 60)
            steps = json.JSONDecoder().raw_decode(request.text[start:])[0]
            answer = {
                name: f"{steps[name]['class']}("
                + (f"{fixed}, " if (fixed := steps[name]["fixed arguments"]) else "")
                + f"**context.arguments({name!r}))"
                for name in names
            }
        return Completion(text=json.dumps(answer), model="offline", input_tokens=7, output_tokens=3)
