"""Reference points that need no specification."""

import warnings
from statistics import fmean
from typing import Any

from ageml.evaluation import reference

from ageml_benchmarks.systems.jobs import Job, Outcome, agreement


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
        agreement=agreement(job, labels),
        evaluated=len(scores),
        pipeline=f"k_means({best})",
    )


class _Folds:
    """Gives FLAML the shared folds."""

    shuffle = False

    def __init__(self, folds: list[tuple[Any, Any]]) -> None:
        self.folds = folds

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
            split_type=_Folds(job.positions),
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
