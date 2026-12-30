"""Specifications for a dataset, and the ways the paper's ablations change them."""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from math import ceil
from typing import Any

import pandas as pd
from ageml.specification import Specification, load_specification

from ageml_benchmarks.campaigns import METRICS, Profile
from ageml_benchmarks.datasets import Dataset, read_yaml
from ageml_benchmarks.resources import DIR_SPECIFICATIONS

PINNED = "pinned"

# Thresholds of the paper's dataset-specific specifications.
MIN_FEATURES_FOR_SELECTION = 20
MAX_FEATURES_FOR_DISCRETIZATION = 50
MIN_NUMERIC_SHARE_FOR_DISCRETIZATION = 0.5
MIN_IMBALANCE_FOR_REBALANCING = 1.5
HEAVY_SKEW = 2.0
MAX_CELLS_FOR_QUADRATIC_MODELS = 1_000_000
MIN_ROWS_FOR_NETWORKS = 1_000
QUADRATIC = ("k_neighbors_classifier@1", "k_neighbors_regressor@1", "svr@1")
NETWORKS = ("mlp_classifier@1", "mlp_regressor@1")


@dataclass(frozen=True)
class Draft:
    """A specification document that variants can still change."""

    document: Mapping[str, Any]

    def specification(self) -> Specification:
        return load_specification(json.dumps(self.document))

    def changed(self, **sections: Any) -> "Draft":
        return Draft({**deepcopy(dict(self.document)), **sections})

    def unconstrained(self) -> "Draft":
        """Without constraints, apart from the pinned plan if there is one."""
        rules = [rule for rule in self.document["constraints"] if rule["id"] == PINNED]
        return self.changed(constraints=rules)


def compose(dataset: Dataset, profile: Profile, seed: int, split_seed: int) -> Draft:
    """The general specification of a task, for one dataset and one profile."""
    document = read_yaml(DIR_SPECIFICATIONS / f"{dataset.task}.yaml")
    kinds = {"numeric": dataset.numeric, "categorical": dataset.categorical}
    routed = document["pipeline"][0]
    routed["routes"] = [route for route in routed["routes"] if kinds[route["columns"]]]
    return _pruned(
        {
            "constraints": [],
            **document,
            "columns": dataset.columns.model_dump(mode="json"),
            "evaluation": {
                "metric": METRICS[dataset.task],
                "split_seed": split_seed,
                "folds": profile.folds,
            },
            "budget": {
                "trials": profile.trials,
                "plans": profile.plans or profile.trials,
                "max_time": profile.max_time,
                "llm_requests": 10 * profile.trials,
            },
            "seeds": {"planning": seed, "search": seed, "estimator": [seed]},
            "execution": {"workers": profile.workers, "max_fit_time": profile.max_fit_time},
        }
    )


def pin(draft: Draft, selection: Mapping[str, str | None]) -> Draft:
    """Admit only the plan with these candidates; the other constraints still apply."""
    rule = {
        "id": PINNED,
        "require": [{"step": s, "use": [use]} for s, use in selection.items() if use],
        "forbid": [{"step": s} for s, use in selection.items() if not use],
    }
    return draft.changed(constraints=[*draft.document["constraints"], rule])


def specialize(draft: Draft, development: pd.DataFrame) -> Draft:
    """Leave out what the paper's rules consider unsuited to the development rows."""
    document = deepcopy(dict(draft.document))
    columns = document["columns"]
    numeric = development[list(columns["numeric"])]
    features = len(columns["numeric"]) + len(columns["categorical"])
    rows = len(development)
    dropped: set[str] = set()  # step ids
    unsuited: set[str] = set()  # candidates
    if not numeric.isna().any(axis=None):
        dropped.add("imputation")
    if document["task"] == "classification":
        sizes = development[columns["target"]].value_counts()
        if sizes.max() / sizes.min() < MIN_IMBALANCE_FOR_REBALANCING:
            dropped.add("rebalancing")
    if features < MIN_FEATURES_FOR_SELECTION:
        dropped.add("features")
    share = len(columns["numeric"]) / features
    if features > MAX_FEATURES_FOR_DISCRETIZATION or share < MIN_NUMERIC_SHARE_FOR_DISCRETIZATION:
        dropped.add("discretization")
    skewed = bool((numeric.skew().abs() >= HEAVY_SKEW).any())
    unsuited.add("min_max_scaler@1" if skewed else "power_transformer@1")
    if rows * features > MAX_CELLS_FOR_QUADRATIC_MODELS:
        unsuited.update(QUADRATIC)
    if rows < MIN_ROWS_FOR_NETWORKS:
        unsuited.update(NETWORKS)

    def kept(steps: list[Any]) -> list[Any]:
        steps = [step for step in steps if step["id"] not in dropped]
        for step in steps:
            if "routes" in step:
                for route in step["routes"]:
                    route["steps"] = kept(route["steps"])
                continue
            step["candidates"] = [c for c in step["candidates"] if c["use"] not in unsuited]
            for candidate in step["candidates"]:
                if candidate["use"].startswith("select_k_best"):
                    fewer = {max(5, ceil(features / 10)), max(10, ceil(features / 4))}
                    candidate["parameters"] = {"k": sorted(min(k, features) for k in fewer)}
        return steps

    document["pipeline"] = kept(document["pipeline"])
    return _pruned(document)


def _pruned(document: dict[str, Any]) -> Draft:
    """Drop what constraints say about steps and candidates that are no longer there."""
    present: dict[str, set[str]] = {}
    for stage in document["pipeline"]:
        for step in (stage, *(s for r in stage.get("routes", []) for s in r["steps"])):
            present[step["id"]] = {c["use"] for c in step.get("candidates", [])}

    def alive(atom: Mapping[str, Any]) -> dict[str, Any] | None:
        if atom["step"] not in present:
            return None
        if "use" not in atom:
            return dict(atom)
        uses = [use for use in atom["use"] if use in present[atom["step"]]]
        return {"step": atom["step"], "use": uses} if uses else None

    rules = []
    for rule in document["constraints"]:
        when = [alive(atom) for atom in rule["when"]["steps"]]
        effects = {
            effect: [atom for atom in map(alive, rule.get(effect, [])) if atom]
            for effect in ("require", "forbid")
        }
        if None not in when and any(effects.values()):
            rules.append({"id": rule["id"], "when": {"steps": when}, **effects})
    return Draft({**document, "constraints": rules})
