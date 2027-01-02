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
    kind: Literal["constant", "k-means", "flaml", "hamlet", "mlzero", "age-ml"]
    model: str | None = (
        None  # the language model that writes pipelines or says what to try first, if any
    )
    variant: Literal[
        "reference",
        "no-csp",
        "no-repair",
        "poor",
        "specific",
        "advised",
        "few-plans",
        "adaptive",
    ] = "reference"
    strategy: Literal["grid", "random", "tpe", "guided"] | None = (
        None  # set: wide ranges are searched
    )
    # Folds after which trials clearly worse than the best end, if there are more; None for never.
    stop_after: int | None = Field(default=None, ge=2)
    plans: int | None = Field(default=None, ge=1)  # None for as many as trials
    shortlist: int | None = Field(default=None, ge=1)  # preferred plans at most; None for usual

    @model_validator(mode="after")
    def _consistent(self) -> "System":
        if self.kind != "age-ml" and (self.variant != "reference" or self.plans is not None):
            raise ValueError(f"{self.name}: only age-ml has variants and plans")
        if self.strategy and self.variant not in ("reference", "adaptive"):
            raise ValueError(f"{self.name}: this variant has no choice of strategy")
        if (self.strategy or self.stop_after) and self.kind != "age-ml":
            raise ValueError(f"{self.name}: only age-ml has a choice of strategy")
        if self.kind not in ("age-ml", "mlzero") and self.model:
            raise ValueError(f"{self.name}: only age-ml and mlzero have models")
        written = self.kind == "mlzero" or self.variant in ("no-csp", "no-repair", "advised")
        if written and self.model is None:
            raise ValueError(f"{self.name} needs a model")
        if self.variant == "few-plans" and self.model:
            raise ValueError(f"{self.name} uses no model")
        if self.variant != "advised" and self.shortlist is not None:
            raise ValueError(f"{self.name} has no shortlist")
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
    skip: tuple[Name, ...] = ()  # systems this profile leaves out


class Campaign(Record):
    name: Name
    seed: int = Field(ge=0)
    resplit: bool = False  # give each repeat its own test rows and folds, the same for all systems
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
        for profile in self.profiles.values():
            if unknown := set(profile.skip) - set(names):
                raise ValueError(f"a profile skips an unknown system: {', '.join(sorted(unknown))}")
        unsuited = (
            {"constant", "flaml", "hamlet", "mlzero"} if "clustering" in tasks else {"k-means"}
        )
        if found := [s.name for s in self.systems if s.kind in unsuited]:
            raise ValueError(f"unsuited to these datasets: {', '.join(found)}")
        return self

    def cells(self, profile: str) -> list[tuple[System, str]]:
        """The systems of a profile, each with the datasets whose task it supports."""
        return [
            (system, name)
            for system in self.systems
            if system.name not in self.profiles[profile].skip
            for name in self.datasets
            if system.kind != "hamlet" or DATASETS[name].task == "classification"
        ]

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
