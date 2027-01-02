"""Specifications for a dataset, and the ways the paper's ablations change them."""

import itertools
import json
from collections.abc import Mapping, Set
from copy import deepcopy
from dataclasses import dataclass
from math import ceil, prod
from typing import Any

import pandas as pd
from ageml.domain import ColumnRoles
from ageml.specification import BoundSpecification, bind, load_specification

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
    """A specification document, with its task and columns, that variants can still change."""

    document: Mapping[str, Any]

    def specification(self) -> BoundSpecification:
        reusable = {k: v for k, v in self.document.items() if k not in ("task", "columns")}
        columns = ColumnRoles.model_validate_json(json.dumps(self.document["columns"]))
        return bind(load_specification(json.dumps(reusable)), self.document["task"], columns)

    def changed(self, **sections: Any) -> "Draft":
        return Draft({**deepcopy(dict(self.document)), **sections})

    def unconstrained(self) -> "Draft":
        """Without constraints, apart from the pinned plan if there is one."""
        rules = self.document["constraints"]
        return self.changed(constraints={n: rule for n, rule in rules.items() if n == PINNED})


def compose(
    dataset: Dataset, profile: Profile, seed: int, split_seed: int, strategy: str | None = None
) -> Draft:
    """The general specification of a task, for one dataset and one profile.

    Strategies are compared on ranges: the paper's short lists of values leave nothing to learn.
    """
    name = f"{dataset.task}-ranges" if strategy else dataset.task
    document = read_yaml(DIR_SPECIFICATIONS / f"{name}.yaml")
    search = {**document["search"], "prioritizer": "none"}  # a model helps only where declared
    if strategy:
        search["strategy"] = strategy
    if strategy == "grid":
        model = document["steps"]["model"]
        share = profile.trials // len(model["candidates"])
        grids = {use: _grid(axes, share) for use, axes in model["candidates"].items()}
        document["steps"]["model"] = {**model, "candidates": grids}
    kinds = {"numeric": dataset.numeric, "categorical": dataset.categorical}
    parts = document["pipeline"][0]["parallel"]
    return _without(
        {step for kind, steps in parts.items() if not kinds[kind] for step in steps},
        {
            "constraints": {},
            **document,
            "search": search,
            "assistance": {"mode": "off"},
            "task": dataset.task,
            "columns": dataset.columns.model_dump(mode="json"),
            "evaluation": {
                "metric": METRICS[dataset.task],
                "split_seed": split_seed,
                "folds": profile.folds,
            },
            "budget": {
                "trials": profile.trials,
                "plans": profile.trials,
                "max_time": profile.max_time,
                "llm_requests": 10 * profile.trials,
            },
            "seeds": {"planning": seed, "search": seed, "estimator": [seed]},
            "execution": {"workers": profile.workers, "max_fit_time": profile.max_fit_time},
        },
    )


def _grid(axes: Mapping[str, Any], most: int) -> dict[str, list[Any]]:
    """The largest grid of at most `most` points, with about as many values for each range."""
    counts = {name: 1 for name, domain in axes.items() if isinstance(domain, dict)}

    def grid() -> dict[str, list[Any]]:
        return {n: _spread(d, counts[n]) if n in counts else d for n, d in axes.items()}

    growing = [*counts]
    while growing:
        name = min(growing, key=counts.__getitem__)
        counts[name] += 1
        found = grid()
        if len(found[name]) < counts[name] or prod(map(len, found.values())) > most:
            counts[name] -= 1
            growing.remove(name)
    return grid()


def _spread(domain: Mapping[str, Any], count: int) -> list[Any]:
    """The middles of `count` equal parts of a range, or all its integers if they are fewer."""
    low, high = domain["low"], domain["high"]
    whole = isinstance(low, int) and isinstance(high, int)
    if whole:
        count = min(count, high - low + 1)
    for parts in itertools.count(count):  # more, where rounding makes some equal
        shares = [(i + 0.5) / parts for i in range(parts)]
        if domain.get("log"):
            values = [low * (high / low) ** share for share in shares]
        else:
            values = [low + (high - low) * share for share in shares]
        if not whole:
            return values
        if len(distinct := sorted({round(value) for value in values})) >= count:
            return distinct[:count]
    raise AssertionError


def pin(draft: Draft, selection: Mapping[str, str | None]) -> Draft:
    """Admit only the plan with these candidates; the other constraints still apply."""
    rule = {
        "require": {step: use for step, use in selection.items() if use},
        "forbid": {step: "any" for step, use in selection.items() if not use},
    }
    return draft.changed(constraints={**draft.document["constraints"], PINNED: rule})


def specialize(draft: Draft, development: pd.DataFrame) -> Draft:
    """Leave out what the paper's rules consider unsuited to the development rows."""
    document = deepcopy(dict(draft.document))
    columns = document["columns"]
    numeric = development[list(columns["numeric"])]
    features = len(columns["numeric"]) + len(columns["categorical"])
    rows = len(development)
    dropped: set[str] = set()  # steps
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

    for step in document["steps"].values():
        for use in step["candidates"]:
            if use.startswith("select_k_best"):
                fewer = {max(5, ceil(features / 10)), max(10, ceil(features / 4))}
                step["candidates"][use] = {"k": sorted(min(k, features) for k in fewer)}
    return _without(dropped, document, unsuited)


def _without(
    dropped: Set[str], document: Mapping[str, Any], unsuited: Set[str] = frozenset()
) -> Draft:
    """Leave out steps and candidates, with what the constraints say about them."""
    first, *others = document["pipeline"]
    parts = {
        kind: [step for step in steps if step not in dropped]
        for kind, steps in first["parallel"].items()
    }
    pipeline = [
        {"parallel": {kind: steps for kind, steps in parts.items() if steps}},
        *(step for step in others if step not in dropped),
    ]
    steps = {
        name: {
            **step,
            "candidates": {u: p for u, p in step["candidates"].items() if u not in unsuited},
        }
        for name, step in document["steps"].items()
        if name not in dropped
    }

    def alive(selected: Mapping[str, Any]) -> dict[str, Any]:
        left = {}
        for name, wanted in selected.items():
            uses = [wanted] if isinstance(wanted, str) else wanted
            offered = steps[name]["candidates"] if name in steps else {}
            if remaining := [use for use in uses if use in offered or (use == "any" and offered)]:
                left[name] = "any" if wanted == "any" else remaining
        return left

    rules = {}
    for name, rule in document["constraints"].items():
        condition = alive(rule["if"])
        effects = {effect: alive(rule.get(effect, {})) for effect in ("require", "forbid")}
        if len(condition) == len(rule["if"]) and any(effects.values()):
            rules[name] = {"if": condition, **effects}
    return Draft({**document, "pipeline": pipeline, "steps": steps, "constraints": rules})
