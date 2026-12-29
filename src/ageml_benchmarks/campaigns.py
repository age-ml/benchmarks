"""Declarative campaigns: which systems meet which datasets, and under what budgets."""

import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from ageml.domain import Duration, Record, Task
from ageml.llm import LLM
from pydantic import Field, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from ageml_benchmarks.datasets import DATASETS
from ageml_benchmarks.resources import DIR_CAMPAIGNS

METRICS: Mapping[Task, str] = {
    "classification": "balanced_accuracy",
    "regression": "rmse",
    "clustering": "silhouette",
}

type Name = Annotated[str, Field(pattern=r"^[A-Za-z0-9][\w.-]*$")]  # also names folders


class System(Record):
    name: Name
    kind: Literal["constant", "k-means", "flaml", "age-ml"]
    model: str | None = None  # the language model that writes pipelines, if any
    variant: Literal["reference", "no-csp", "no-repair", "poor", "specific"] = "reference"

    @model_validator(mode="after")
    def _consistent(self) -> "System":
        if self.kind != "age-ml" and (self.model or self.variant != "reference"):
            raise ValueError(f"{self.name}: only age-ml has models and variants")
        if self.variant in ("no-csp", "no-repair") and self.model is None:
            raise ValueError(f"{self.name}: {self.variant} needs a model")
        return self


class Profile(Record):
    """The size of a campaign. Every system gets the same rows, folds, trials and time."""

    rows: int | None = Field(default=None, ge=50)  # of each dataset; None for all
    repeats: int = Field(ge=1)
    folds: int = Field(ge=2)
    trials: int = Field(ge=1)
    max_time: Duration = Field(gt=0)
    max_fit_time: Duration = Field(gt=0)
    workers: int = Field(ge=1)


class Campaign(Record):
    name: Name
    seed: int = Field(ge=0)
    datasets: tuple[str, ...] = Field(min_length=1)
    models: Mapping[str, LLM] = {}
    systems: tuple[System, ...] = Field(min_length=1)
    profiles: Mapping[Name, Profile] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> "Campaign":
        if unknown := set(self.datasets) - set(DATASETS):
            raise ValueError(f"unknown dataset: {', '.join(sorted(unknown))}")
        names = [system.name for system in self.systems]
        if max(Counter((*names, *self.datasets)).values()) > 1:
            raise ValueError("systems and datasets need distinct names")
        if unknown := {s.model for s in self.systems if s.model} - set(self.models):
            raise ValueError(f"unknown model: {', '.join(sorted(unknown))}")
        tasks = {DATASETS[name].task for name in self.datasets}
        if "clustering" in tasks and len(tasks) > 1:
            raise ValueError("clustering needs a campaign of its own")
        unsuited = {"constant", "flaml"} if "clustering" in tasks else {"k-means"}
        if found := [s.name for s in self.systems if s.kind in unsuited]:
            raise ValueError(f"unsuited to these datasets: {', '.join(found)}")
        return self

    @classmethod
    def read(cls, text: str) -> "Campaign":
        try:
            document = YAML(typ="safe", pure=True).load(text)
        except YAMLError as error:
            raise ValueError(f"invalid YAML: {error}") from None
        return cls.model_validate_json(json.dumps(document))


def load_campaign(name: str) -> Campaign:
    """Read a packaged campaign by name, or any campaign from its file."""
    packaged = {file.stem: file for file in DIR_CAMPAIGNS.glob("*.yaml")}
    file = packaged.get(name, Path(name))
    if not file.is_file():
        raise ValueError(f"{name} is neither a file nor one of: {', '.join(sorted(packaged))}")
    return Campaign.read(file.read_text(encoding="utf-8"))
