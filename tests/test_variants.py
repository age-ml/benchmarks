"""The specifications of the paper and their ablation variants."""

from collections.abc import Mapping
from math import prod
from typing import Any

import numpy as np
import pandas as pd
import pytest
from ageml import api

from ageml_benchmarks.campaigns import load_campaign
from ageml_benchmarks.datasets import Dataset
from ageml_benchmarks.systems.variants import compose, pin, specialize

SHORT = load_campaign("paper").profiles["short"]
ALL = Dataset(task="regression", target="t", numeric=("n",), categorical=("c",))


def steps(document: Mapping[str, Any]) -> dict[str, list[str]]:
    return {name: list(step["candidates"]) for name, step in document["steps"].items()}


@pytest.mark.parametrize("task", ["classification", "regression", "clustering"])
@pytest.mark.parametrize("kinds", ["numeric", "mixed"])
def test_specifications_are_valid_for_every_kind_of_data(task: str, kinds: str) -> None:
    dataset = Dataset(
        task=task,  # type: ignore[arg-type]
        target="t",
        numeric=("n",),
        categorical=("c",) if kinds == "mixed" else (),
    )
    spec = compose(dataset, SHORT, 7, 5).specification()
    assert spec.task == task
    assert (spec.columns.target is None) == (task == "clustering")
    assert spec.columns.ignored == (("t",) if task == "clustering" else ())
    assert (spec.budget.trials, spec.budget.plans, spec.evaluation.folds) == (3, 3, 3)
    assert (spec.evaluation.split_seed, spec.seeds.planning, spec.seeds.estimator) == (5, 7, (7,))
    assert spec.search.strategy == "random" and spec.budget.max_time == 120


def test_specific_specifications_follow_the_facts_of_the_data() -> None:
    rng = np.random.default_rng(0)
    plain = pd.DataFrame(rng.normal(size=(1500, 3)), columns=["a", "b", "c"])
    plain["t"] = ["x", "y", "y"] * 500
    names = tuple("abc")
    dataset = Dataset(task="classification", target="t", numeric=names, categorical=())
    draft = compose(dataset, SHORT, 0, 0)
    specific = steps(specialize(draft, plain).document)
    assert "imputation" not in specific and "features" not in specific
    assert "rebalancing" in specific  # two to one
    assert "power_transformer@1" not in specific["normalization"]
    assert "min_max_scaler@1" in specific["normalization"]
    assert "mlp_classifier@1" in specific["model"]
    assert "k_neighbors_classifier@1" in specific["model"]

    skewed = plain.assign(a=np.exp(plain["a"] * 3), t=["x", "y", "z"] * 500).iloc[:600]
    skewed.loc[0, "b"] = np.nan
    changed = steps(specialize(draft, skewed).document)
    assert "imputation" in changed and "rebalancing" not in changed
    assert "min_max_scaler@1" not in changed["normalization"]
    assert "power_transformer@1" in changed["normalization"]
    assert "mlp_classifier@1" not in changed["model"]
    assert steps(draft.document)["imputation"]  # the draft itself is untouched


def test_wide_data_is_reduced_without_slow_steps() -> None:
    wide = pd.DataFrame(np.random.default_rng(0).normal(size=(2500, 500)))
    wide.columns = [f"f{i}" for i in range(500)]
    names = tuple(wide.columns)
    dataset = Dataset(task="classification", target="t", numeric=names, categorical=())
    draft = specialize(compose(dataset, SHORT, 0, 0), wide.assign(t=["x", "y"] * 1250))
    assert "discretization" not in steps(draft.document)
    assert "k_neighbors_classifier@1" not in steps(draft.document)["model"]
    candidates = draft.document["steps"]["features"]["candidates"]
    assert candidates["select_k_best_classification@1"] == {"k": [50, 125]}
    draft.specification()  # its constraints name only what is left


def test_pinning_selects_one_plan_and_reveals_violations() -> None:
    rng = np.random.default_rng(0)
    data = pd.DataFrame({"n": rng.normal(size=60), "c": ["u", "v"] * 30, "t": rng.normal(size=60)})
    draft = compose(ALL, SHORT, 0, 0)
    choice = {
        "imputation": None,
        "discretization": None,
        "normalization": "standard_scaler@1",
        "filling": "categorical_imputer@1",
        "encoding": "one_hot_encoder@1",
        "features": None,
        "model": "ridge@1",
    }
    (only,) = api.plan(data, pin(draft, choice).specification()).plans
    assert only.plan.nodes[-1].candidate_id == "ridge@1"
    broken = pin(draft, {**choice, "normalization": None})
    report = api.plan(data, broken.specification())
    assert not report.plans and "model-needs-normalization" in report.conflicting_rules
    assert len(api.plan(data, broken.unconstrained().specification()).plans) == 1


def test_a_grid_lists_evenly_spread_values_within_its_share_of_the_trials() -> None:
    ranges = compose(ALL, SHORT, 0, 0, "random").document["steps"]["model"]["candidates"]
    size = SHORT.model_copy(update={"trials": 200})
    draft = compose(ALL, size, 0, 0, "grid")
    assert draft.specification().search.strategy == "grid"
    grids = draft.document["steps"]["model"]["candidates"]
    assert grids.keys() == ranges.keys()
    for use, axes in grids.items():
        assert 40 < prod(len(values) for values in axes.values()) <= 50
        for name, values in axes.items():
            assert len({*values}) == len(values)
            if isinstance(domain := ranges[use][name], dict):
                assert all(domain["low"] <= value <= domain["high"] for value in values)
                assert {type(v) for v in values} == {type(domain["low"])}
            else:
                assert values == domain
    boosting = grids["hist_gradient_boosting_regressor@1"]
    assert [len(values) for values in boosting.values()] == [3, 2, 2, 2, 2]
    assert boosting["l2_regularization"] == pytest.approx([10**-4.25, 10**-0.75])
    assert grids["random_forest_regressor@1"]["max_depth"] == [8, 16, 26]
