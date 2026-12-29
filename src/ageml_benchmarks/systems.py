"""The compared systems. Each gets the same development rows, folds and final test rows."""

import json
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from statistics import fmean
from string import Template
from typing import Any

import numpy as np
import pandas as pd
from ageml import api
from ageml.backends import Backend, LocalBackend
from ageml.domain import EvaluationPlan, Partition, Record, digest
from ageml.evaluation import LABEL_SCORERS, partition, reference
from ageml.llm import LLM, Broker, Exchange, Journal, LLMFailure, LLMRequest
from ageml.reports import RunReport

from ageml_benchmarks.campaigns import METRICS, Profile, System
from ageml_benchmarks.datasets import Dataset
from ageml_benchmarks.resources import FILE_PLAN_PROMPT
from ageml_benchmarks.variants import Draft, compose, pin, specialize

REPAIRS = 2


class Unreachable(Exception):
    """The language model did not answer, which says nothing about the system under test."""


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

    def score(self, truth: Any, labels: Any) -> float:
        return float(LABEL_SCORERS[METRICS[self.dataset.task]](truth, labels))


def constant(job: Job) -> Outcome:
    """Predict the most frequent class, or the mean."""
    from sklearn.dummy import DummyClassifier, DummyRegressor

    def fitted(train: tuple[int, ...], held: tuple[int, ...]) -> float:
        model = DummyRegressor() if job.dataset.task == "regression" else DummyClassifier()
        features, truth = job.rows(held)
        return job.score(truth, model.fit(*job.rows(train)).predict(features))

    return Outcome(
        validation=fmean(fitted(fold.train, fold.validation) for fold in job.split.folds),
        test=fitted(job.split.development, job.split.test),
        evaluated=1,
        pipeline="constant",
    )


def k_means(job: Job) -> Outcome:
    """Standardize, then choose the number of clusters by silhouette."""
    from sklearn.cluster import KMeans

    space = reference(job.data, job.dataset.columns, job.dataset.task, job.split).to_numpy()

    def fitted(clusters: int, train: tuple[int, ...], held: tuple[int, ...]) -> Any:
        model = KMeans(clusters, n_init=10, random_state=job.seed).fit(space[list(train)])
        return model.predict(space[list(held)])

    def validated(clusters: int) -> float:
        return fmean(
            job.score(space[list(f.validation)], fitted(clusters, f.train, f.validation))
            for f in job.split.folds
        )

    scores = {k: validated(k) for k in range(2, 2 + min(job.profile.trials, 11))}
    best = max(scores, key=scores.__getitem__)
    labels = fitted(best, job.split.development, job.split.test)
    return Outcome(
        validation=scores[best],
        test=job.score(space[list(job.split.test)], labels),
        agreement=_agreement(job, labels),
        evaluated=len(scores),
        pipeline=f"k_means({best})",
    )


class _Folds:
    """Gives FLAML the shared folds, as positions among the development rows."""

    shuffle = False

    def __init__(self, split: Partition) -> None:
        rows = np.asarray(split.development)
        self.folds = [
            (np.searchsorted(rows, f.train), np.searchsorted(rows, f.validation))
            for f in split.folds
        ]

    def get_n_splits(self, *_: Any) -> int:
        return len(self.folds)

    def split(self, *_: Any) -> list[tuple[Any, Any]]:
        return self.folds


def flaml(job: Job) -> Outcome:
    """FLAML's own search space, budget-limited by trials and time.

    It treats the time as a target, and handles missing values and categories by itself.
    """
    try:
        from flaml import AutoML
    except ImportError as error:
        raise ValueError("this system needs age-ml-benchmarks[flaml]") from error
    regression = job.dataset.task == "regression"
    scored = 0

    def loss(held: Any, truth: Any, estimator: Any, *_: Any, **__: Any) -> tuple[float, Any]:
        nonlocal scored
        scored += 1
        score = job.score(truth, estimator.predict(held))
        return (score if regression else 1 - score), {}

    features, target = job.rows(job.split.development)
    held, truth = job.rows(job.split.test)
    model = AutoML()
    with warnings.catch_warnings():
        # One line for each rare category that a fold lacks.
        warnings.filterwarnings("ignore", message="Column .* contains values unseen")
        model.fit(
            X_train=features,
            y_train=target,
            task=job.dataset.task,
            metric=loss,
            eval_method="cv",
            split_type=_Folds(job.split),
            time_budget=job.profile.max_time,
            max_iter=job.profile.trials,
            n_jobs=job.profile.workers,
            seed=job.seed,
            verbose=0,
        )
        test = job.score(truth, model.predict(held))
    return Outcome(
        validation=float(model.best_loss if regression else 1 - model.best_loss),
        test=test,
        evaluated=scored // len(job.split.folds),
        pipeline=str(model.best_estimator),
    )


def age_ml(job: Job) -> Outcome:
    """AGE-ML with the paper's specification or one of its variants."""
    draft = compose(job.dataset, job.profile, job.seed, job.split_seed)
    variant, violation = job.system.variant, None
    journal = Journal(10)
    broker = None if job.llm is None else job.broker(job.llm)
    if variant == "poor":
        draft = draft.unconstrained()
    elif variant == "specific":
        draft = specialize(draft, job.development)
    try:
        if variant == "no-csp":
            assert broker is not None
            pinned = pin(draft, _proposed(draft, job, broker, journal))
            violation = _violation(pinned, job)
            draft = pinned.unconstrained()
        if job.llm is not None:
            repairs = 0 if variant == "no-repair" else REPAIRS
            draft = draft.changed(
                llm=job.llm.model_dump(mode="json"),
                generation={"source": "llm", "repairs": repairs},
            )
        report = api.run(
            job.data,
            draft.specification(),
            runs_dir=job.folder,
            backend=LocalBackend() if job.llm is None else job.backend,
            broker=broker,
        )
    except ValueError as error:
        return _used(Outcome(violation=violation, failure=str(error)), journal.exchanges)
    return _used(_read(job, report, violation), [*journal.exchanges, *report.exchanges])


KINDS: dict[str, Callable[[Job], Outcome]] = {
    "constant": constant,
    "k-means": k_means,
    "flaml": flaml,
    "age-ml": age_ml,
}


def _proposed(draft: Draft, job: Job, broker: Broker, journal: Journal) -> Mapping[str, str | None]:
    """The plan a language model proposes when no solver restricts it."""
    options: dict[str, list[str | None]] = {}
    for stage in draft.document["pipeline"]:
        for step in (stage, *(s for r in stage.get("routes", []) for s in r["steps"])):
            if uses := [c["use"] for c in step.get("candidates", [])]:
                options[step["id"]] = [*uses, *([None] if step.get("optional") else [])]
    template = FILE_PLAN_PROMPT.read_text(encoding="utf-8")
    shown = {key: draft.document[key] for key in ("task", "pipeline", "constraints")}
    facts = api.plan(job.data, draft.specification()).profile
    request = LLMRequest(
        purpose="judgment",
        subject=draft.specification().fingerprint,
        llm=broker.llm,
        prompt="no-csp@1",
        prompt_digest=digest(template.encode()),
        text=Template(template).substitute(
            specification=json.dumps(shown, indent=1), facts=facts.model_dump_json(indent=1)
        ),
        response_schema=json.dumps(
            {
                "type": "object",
                "properties": {step: {"enum": uses} for step, uses in options.items()},
                "required": list(options),
            }
        ),
    )
    reply = broker.ask(request, journal)
    if isinstance(reply, LLMFailure):
        raise ValueError(f"no plan was proposed: {reply.message}")
    answer = json.loads(reply.text)
    return {
        step: use if isinstance(use := answer.get(step), str) and use else None for step in options
    }


def _violation(pinned: Draft, job: Job) -> str | None:
    """What the general specification has against the only plan it is left with."""
    try:
        report = api.plan(job.data, pinned.specification())
    except ValueError as error:
        return str(error)
    if report.plans:
        return None
    return ", ".join(r for r in report.conflicting_rules if r != "pinned") or report.status


def _read(job: Job, report: RunReport, violation: str | None) -> Outcome:
    failures = [
        {a.failure.kind for t in c.trials for a in t.attempts if a.failure}
        for c in report.configurations
        if c.status == "failed"
    ]
    late = sum("timeout" in kinds for kinds in failures)
    refused = sum(written.accepted is None for written in report.generations)
    best, final = report.best, report.final_evaluation
    result = final.result if final else None
    failure = None
    if best is None:
        messages = [a.failure for c in report.configurations for t in c.trials for a in t.attempts]
        first = next((f"; {f.kind}: {f.message}" for f in messages if f), "")
        failure = f"no pipeline completed ({report.reason}){first}"
    elif result is None:
        reason = (final and final.failure) or (report.final_model and report.final_model.failure)
        failure = f"no final test: {reason.message if reason else report.reason}"
    agreement = None
    if result is not None and job.dataset.task == "clustering":
        rows = sorted(result.predictions, key=lambda item: item.row_id)
        agreement = _agreement(job, [item.label for item in rows])
    return Outcome(
        validation=best.score if best else None,
        test=result.score if result else None,
        agreement=agreement,
        evaluated=sum(c.status == "complete" for c in report.configurations),
        failed=len(failures) - late + refused,
        timed_out=late,
        violation=violation,
        failure=failure,
        pipeline=" > ".join(n.candidate_id for n in best.plan.walk()) if best else "",
        run=report.run_id,
    )


def _used(outcome: Outcome, exchanges: list[Exchange]) -> Outcome:
    """Add what the language model was asked, unless it was away for part of the time."""
    answered = {e.request.fingerprint for e in exchanges if e.completion}
    for exchange in exchanges:
        lost = exchange.failure is not None and exchange.failure.kind == "unavailable"
        if lost and exchange.request.fingerprint not in answered:
            assert exchange.failure is not None
            raise Unreachable(f"{exchange.request.llm.model}: {exchange.failure.message}")
    completions = [e.completion for e in exchanges if e.completion]
    return outcome.model_copy(
        update={
            "requests": len(exchanges),
            "input_tokens": sum(c.input_tokens or 0 for c in completions),
            "output_tokens": sum(c.output_tokens or 0 for c in completions),
        }
    )


def _agreement(job: Job, labels: Any) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(job.test[job.dataset.target], labels))
