"""Evaluates three fixed pipelines the way HAMLET does: its own ten folds, and its own report."""

import json
import sys
from typing import Any

from hamlet.objective import instantiate_pipeline
from sklearn.model_selection import cross_validate
from utils.datasets import load_from_csv

options = dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True))
metric = options["--metric"]
X, y, categorical = load_from_csv(options["--dataset"])


def configuration(depth: int) -> dict[str, Any]:
    return {
        "prototype": "imputation_classification",
        "imputation": {"type": "SimpleImputer"},
        "classification": {"type": "DecisionTreeClassifier", "max_depth": depth},
    }


tried, rewards = [], []
for depth in (1, 5):
    config = configuration(depth)
    model = instantiate_pipeline(
        config["prototype"].split("_"), categorical, X, y, int(options["--seed"]), config
    )
    scores = cross_validate(model, X, y, scoring=[metric], cv=10)["test_" + metric]
    tried.append(config)
    rewards.append({metric: scores.mean(), "status": "success", "folds": len(scores)})
tried += [configuration(0), configuration(9)]
rewards += [{metric: "-inf", "status": "fail"}, {metric: "-inf", "status": "previous_constraint"}]
with open(options["--output_path"], "w") as stream:
    json.dump({"points_to_evaluate": tried, "evaluated_rewards": rewards}, stream)
