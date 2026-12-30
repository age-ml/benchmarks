"""Runs the cells of a campaign one after another, recording each as soon as it ends."""

import json
import os
import platform
import time
from collections.abc import Callable, Collection
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from itertools import product
from pathlib import Path
from typing import Any

from ageml.domain import Task, digest
from ageml.execution import Backend
from ageml.llm import LLM, Broker

from ageml_benchmarks.campaigns import METRICS, Campaign
from ageml_benchmarks.datasets import load, sample
from ageml_benchmarks.systems import KINDS, Job, Outcome, Unreachable, constant, identify

__all__ = ["Result", "Unreachable", "run_campaign"]

FILE_CAMPAIGN = "campaign.json"
PACKAGES = ("age-ml", "numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn")
OVERRUN = 2  # a cell also asks a language model, refits and tests, outside its budget
OPTIONAL = ("flaml", "lightgbm", "xgboost")


class Result(Outcome):
    """One cell: a system on a dataset, in one repetition."""

    system: str
    dataset: str
    task: Task
    repeat: int
    seed: int
    metric: str
    partition: str
    constant_validation: float | None  # RMSE of predicting the mean, on the same rows
    constant_test: float | None
    seconds: float

    @property
    def eligible(self) -> bool:
        return self.validation is not None and self.violation is None

    def relative(self, score: float | None, role: str) -> float | None:
        """The paper's unit: RMSE as a share of that of predicting the mean."""
        base = self.constant_validation if role == "validation" else self.constant_test
        return score if score is None or base is None else score / base

    def value(self, role: str) -> float:
        """The paper's performance, where higher is better and an ineligible run has none."""
        score = self.relative(self.validation if role == "validation" else self.test, role)
        if score is None or not self.eligible:
            return 0.0
        return max(0.0, 1 - score if self.task == "regression" else score)


def run_campaign(
    campaign: Campaign,
    profile: str,
    data: Path,
    results: Path,
    *,
    backend: Backend | None = None,
    broker: Callable[[LLM], Broker] = Broker.open,
    base_url: str | None = None,
    systems: Collection[str] = (),
    datasets: Collection[str] = (),
    until: float | None = None,
    progress: Callable[[Result], object] = lambda _: None,
) -> Path:
    """Run every cell that has no result yet, or only those of some systems or datasets.

    The folder is named after everything that can change a result, so a campaign continues only
    where nothing changed. The address of the model's server is not part of it. No cell starts that
    could end after `until`, in seconds since the epoch.
    """
    if profile not in campaign.profiles:
        raise ValueError(f"unknown profile {profile!r}; use one of {', '.join(campaign.profiles)}")
    if unknown := {*systems} - {s.name for s in campaign.systems}:
        raise ValueError(f"unknown system: {', '.join(sorted(unknown))}")
    if unknown := {*datasets} - {*campaign.datasets}:
        raise ValueError(f"not in this campaign: {', '.join(sorted(unknown))}")
    size = campaign.profiles[profile]
    if skipped := {*systems} & {*size.skip}:
        raise ValueError(f"profile {profile} skips {', '.join(sorted(skipped))}")
    cells = [
        (system, name)
        for system, name in campaign.cells(profile)
        if (not systems or system.name in systems) and (not datasets or name in datasets)
    ]
    external = identify({system.kind for system, _ in cells})
    stored = {name: load(name, data) for name in campaign.datasets}
    record = {
        "campaign": campaign.model_dump(mode="json"),
        "profile": profile,
        "provenance": {
            "library": package_digest("ageml"),
            "runner": package_digest("ageml_benchmarks"),
            "packages": _versions(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "image": backend.image if backend else None,
            **({"external": external} if external else {}),
            "datasets": {name: dataset.sha256 for name, (dataset, _) in stored.items()},
        },
    }
    text = json.dumps(record, indent=2, sort_keys=True)
    folder = results / f"{campaign.name}-{profile}-{digest(text.encode())[:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / FILE_CAMPAIGN, text)
    frames = {
        name: sample(dataset, frame, size.rows, campaign.seed)
        for name, (dataset, frame) in stored.items()
    }
    # One repetition of everything after another, so that stopping early leaves whole ones.
    for repeat, (system, name) in product(range(size.repeats), cells):
        file = folder / "cells" / system.name / name / f"{repeat}.json"
        if file.is_file():
            continue
        if until is not None and time.time() + OVERRUN * size.max_time > until:
            break
        llm = campaign.models[system.model] if system.model else None
        if llm is not None and base_url is not None:
            llm = llm.model_copy(update={"base_url": base_url})
        job = Job(
            system=system,
            dataset=stored[name][0],
            data=frames[name],
            profile=size,
            repeat=repeat,
            # As in the paper: when a language model writes, repetitions show its variability.
            # One that only advises is compared pairwise, so it needs the seeds of the others.
            seed=campaign.seed + (0 if llm and system.variant != "advised" else repeat),
            split_seed=campaign.seed,
            folder=folder / "runs" / system.name / name / str(repeat),
            llm=llm,
            backend=backend,
            broker=broker,
        )
        result = _cell(job, name)
        file.parent.mkdir(parents=True, exist_ok=True)
        _write(file, result.model_dump_json(indent=2))
        progress(result)
    return folder


def _cell(job: Job, name: str) -> Result:
    started = time.monotonic()
    try:
        outcome = KINDS[job.system.kind](job)
    except Unreachable:
        raise
    except Exception as error:  # an observation about the system, not a reason to stop
        outcome = Outcome(failure=f"{type(error).__name__}: {error}")
    elapsed = time.monotonic() - started
    base = constant(job) if job.dataset.task == "regression" else None
    return Result(
        **outcome.model_dump(),
        system=job.system.name,
        dataset=name,
        task=job.dataset.task,
        repeat=job.repeat,
        seed=job.seed,
        metric=METRICS[job.dataset.task],
        partition=job.split.fingerprint,
        constant_validation=base.validation if base else None,
        constant_test=base.test if base else None,
        seconds=elapsed,
    )


def package_digest(name: str) -> str:
    """Identify an installed package by the content of its files."""
    folder = Path(str(import_module(name).__file__)).parent
    files = sorted(f for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
    return digest(
        "\n".join(
            f"{f.relative_to(folder).as_posix()} {digest(f.read_bytes())}" for f in files
        ).encode()
    )


def _versions() -> dict[str, str]:
    found: dict[str, Any] = {name: version(name) for name in PACKAGES}
    for name in OPTIONAL:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def _write(file: Path, text: str) -> None:
    """Replace a file at once, so that an interruption leaves no partial record."""
    partial = file.with_suffix(".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, file)
