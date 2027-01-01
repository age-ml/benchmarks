"""What one cell of a campaign asks of a system, and what the system answers."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np
import pandas as pd
from ageml.domain import EvaluationPlan, Partition, Record
from ageml.evaluation import LABEL_SCORERS, partition
from ageml.execution import Backend
from ageml.llm import LLM, Broker

from ageml_benchmarks.campaigns import METRICS, Profile, System
from ageml_benchmarks.datasets import Dataset


class Unreachable(Exception):
    """A language model or the cluster is away, which says nothing about the system under test."""


class Outcome(Record):
    """What one system achieved on one dataset, in the metric's own unit."""

    validation: float | None = None  # mean over folds of the selected model: optimistic
    test: float | None = None  # of the selected model, refitted on all development rows
    agreement: float | None = None  # adjusted Rand index with known groups, on test rows
    evaluated: int = 0  # distinct alternatives with a score
    failed: int = 0
    timed_out: int = 0
    violation: str | None = None  # constraints of the general specification the winner breaks
    failure: str | None = None  # why validation or test is missing
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    pipeline: str = ""
    run: str | None = None  # the AGE-ML run that holds the evidence


@dataclass(frozen=True)
class Job:
    system: System
    dataset: Dataset
    data: pd.DataFrame
    profile: Profile
    repeat: int
    seed: int
    split_seed: int
    folder: Path
    llm: LLM | None = None
    backend: Backend | None = None  # where model-written source may run
    broker: Callable[[LLM], Broker] = Broker.open
    fits: Backend | None = None  # where reviewed templates run, if not in local processes
    cancel: Event = field(default_factory=Event)  # shared by the cells that run at once

    @cached_property
    def split(self) -> Partition:
        plan = EvaluationPlan(
            metric=METRICS[self.dataset.task], split_seed=self.split_seed, folds=self.profile.folds
        )
        return partition(self.data, self.dataset.columns, self.dataset.task, plan)

    @property
    def development(self) -> pd.DataFrame:
        return self.data.iloc[list(self.split.development)]

    @property
    def test(self) -> pd.DataFrame:
        return self.data.iloc[list(self.split.test)]

    def rows(self, positions: tuple[int, ...]) -> tuple[pd.DataFrame, "pd.Series[Any]"]:
        chosen = self.data.iloc[list(positions)]
        return chosen[list(self.dataset.columns.features)], chosen[self.dataset.target]

    @property
    def positions(self) -> list[tuple[Any, Any]]:
        """The folds, as positions among the development rows."""
        rows = np.asarray(self.split.development)
        return [
            (np.searchsorted(rows, f.train), np.searchsorted(rows, f.validation))
            for f in self.split.folds
        ]

    def score(self, truth: Any, labels: Any) -> float:
        return float(LABEL_SCORERS[METRICS[self.dataset.task]](truth, labels))


def agreement(job: Job, labels: Any) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(job.test[job.dataset.target], labels))
