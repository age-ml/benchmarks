"""The two functions of HAMLET's module that are needed to rebuild a pipeline."""

from typing import Any

from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier


def get_prototype(config: dict[str, Any]) -> list[str]:
    return str(config["prototype"]).split("_")


def instantiate_pipeline(
    prototype: list[str], categorical: list[bool], X: Any, y: Any, seed: int, config: dict[str, Any]
) -> Any:
    depth = config["classification"]["max_depth"]
    return make_pipeline(
        SimpleImputer(), DecisionTreeClassifier(max_depth=depth, random_state=seed)
    )
