"""What each kind of campaign reports, next to the numbers published in the paper."""

from collections.abc import Iterable, Sequence
from statistics import fmean, pstdev

from ageml_benchmarks.campaigns import System
from ageml_benchmarks.datasets import read_yaml
from ageml_benchmarks.report.study import Study
from ageml_benchmarks.report.tables import MISSING, average, percent, scores_table, table
from ageml_benchmarks.resources import FILE_PUBLISHED
from ageml_benchmarks.runner import Result

ROLES = ("validation", "test")
RUNS = 5  # of each published configuration, on each dataset


def clustering(study: Study) -> list[str]:
    return [
        "## Clustering",
        "Mean ± sample standard deviation; higher is better. Pipelines are chosen by the "
        "silhouette on validation folds.",
        "### Silhouette on validation folds",
        scores_table(study, study.systems, lambda r: r.validation),
        "### Silhouette on test rows",
        scores_table(study, study.systems, lambda r: r.test),
        "### Agreement with known groups",
        "Adjusted Rand index on the test rows. No system ever saw the groups.",
        scores_table(study, study.systems, lambda r: r.agreement),
    ]


def prioritization(study: Study) -> list[str]:
    return [
        "## Which plans to try first",
        "All systems obey the same constraints, and get the same folds, trials and seeds. "
        "`advised` ones spend three turns in four on plans that follow a model's preferences. "
        "`few-plans` ones spend all turns on as many arbitrary plans, which separates the effect "
        "of the model's preferences from that of trying fewer plans more often. `advised-wide` has "
        "so many preferred plans that few get a second turn. `adaptive` ones give more turns to "
        "the plans that score well on validation folds. Time spent on "
        "asking is not part of the search's budget; see the cost below.",
        *_compared(study),
    ]


def tuning(study: Study) -> list[str]:
    return [
        "## How to choose values",
        "All systems search the same pipelines and ranges, and get the same folds, trials, time "
        "and seeds. `random` ones draw values blindly; `tpe` ones learn from earlier scores, after "
        "ten random trials of each pipeline; `grid` ones try every combination of a few values "
        "spread evenly over each range, as many as fit the trials. Where time ends before the "
        "trials, `Trials` below is what each completed, counting those that `tpe-early` and "
        "`guided` gave up as clearly worse. `guided` is `tpe-adaptive` and `tpe-early` in one.",
        *_compared(study),
        "### Trials",
        scores_table(study, study.systems, lambda r: r.evaluated),
    ]


def _compared(study: Study) -> list[str]:
    """Scores of every system, and the differences from the first one, pair by pair."""
    baseline, *others = study.systems
    parts = [
        "Balanced accuracy for classification (higher is better); for regression, RMSE relative "
        "to predicting the mean (lower is better). The average turns the latter into 1 - score.",
    ]
    for title, role in zip(("Validation folds", "Test rows"), ROLES, strict=True):

        def score(result: Result, role: str = role) -> float | None:
            return result.relative(getattr(result, role), role)

        parts += [f"### {title}", scores_table(study, study.systems, score, role)]
    rows = [[s.name, *_paired(study, baseline, s, role)] for s in others for role in ROLES]
    header = ["System", "Scores", "Mean difference", "Better", "Equal", "Worse"]
    return [
        *parts,
        f"### Compared with `{baseline.name}`",
        "Each run against the baseline's run on the same dataset with the same seeds. Positive "
        "differences are improvements.",
        table(header, rows),
    ]


def _paired(study: Study, baseline: System, system: System, role: str) -> list[str]:
    base = {(r.dataset, r.repeat): r.value(role) for r in study.of(baseline)}
    gains = [
        round(r.value(role) - base[r.dataset, r.repeat], 6)
        for r in study.of(system)
        if (r.dataset, r.repeat) in base
    ]
    counts = sum(g > 0 for g in gains), sum(g == 0 for g in gains), sum(g < 0 for g in gains)
    return [role, f"{fmean(gains):+.3f}" if gains else MISSING, *map(str, counts)]


def supervised(study: Study) -> list[str]:
    published = read_yaml(FILE_PUBLISHED)
    systems = [s for s in study.systems if s.variant == "reference"]
    variants = [s for s in study.systems if s.variant != "reference"]
    parts = [
        "## RQ1: predictive performance",
        "Balanced accuracy for classification (higher is better); for regression, RMSE relative "
        "to predicting the mean (lower is better). Mean ± sample standard deviation over eligible "
        "runs, with their number if some are missing. The average counts the others as zero and "
        "turns each regression score into 1 - score. HAMLET supports only classification, so its "
        "average covers fewer datasets.",
        "### Validation folds, as in the paper",
        scores_table(
            study, systems, lambda r: r.relative(r.validation, "validation"), "validation"
        ),
        "### Test rows",
        scores_table(study, systems, lambda r: r.relative(r.test, "test"), "test"),
        "### Published (validation folds)",
        _published(study.campaign.datasets, published["performance"]),
        "## RQ2: operational governance",
        "From 0 to 100, higher is better, as defined in the paper; based on validation scores.",
        _governance(study, systems, published["governance"]),
    ]
    if variants:
        models = {s.model for s in variants}
        compared = [s for s in systems if s.kind == "age-ml" and s.model in models]
        parts += [
            "## RQ3: safeguards and specification detail",
            "Performance is the average on validation folds; a run without an eligible winner "
            "counts as zero, and a winner that violates the general specification is not eligible.",
            _ablation(study, [*compared, *variants], published["ablation"]),
        ]
        if violations := sorted({r.violation for r in study.results if r.violation}):
            parts.append("Violated constraints: " + "; ".join(violations) + ".")
    return parts


def _published(datasets: Iterable[str], performance: dict[str, dict[str, list[float]]]) -> str:
    def cell(scores: dict[str, list[float]], name: str) -> str:
        if name not in scores:
            return MISSING
        mean, deviation, runs = scores[name]
        text = f"{mean:.2f}" + ("" if deviation is None else f" ± {deviation:.2f}")
        return text if runs == RUNS else f"{text} ({runs}/{RUNS})"

    rows = [[name, *(cell(s, name) for s in performance.values())] for name in datasets]
    return table(["Dataset", *performance], rows)


def _governance(study: Study, systems: Sequence[System], published: dict[str, list[float]]) -> str:
    pairs = [[s for s in systems if s.model and s.kind == kind] for kind in ("age-ml", "mlzero")]
    consistency = {
        s.name: _consistency(study, pair) for pair in pairs if len(pair) == 2 for s in pair
    }
    rows = []
    for system in systems:
        found = study.of(system)
        if not found:
            continue
        spreads = [
            pstdev(scores)
            for name in study.campaign.datasets
            if len(scores := [r.value("validation") for r in study.of(system, name) if r.eligible])
            > 1
        ]
        rows.append(
            [
                system.name,
                percent(fmean(r.eligible for r in found)),
                percent(max(0.0, 1 - 2 * fmean(spreads)) if spreads else None),
                percent(consistency.get(system.name)),
                percent(min(1.0, fmean(r.evaluated for r in found) / study.profile.trials)),
            ]
        )
    rows += [
        [f"*{name} (published)*", *(f"{v:.1f}" for v in values)]
        for name, values in published.items()
    ]
    return table(
        [
            "System",
            "Reliability",
            "Repeatability",
            "Cross-LLM consistency",
            "Explored alternatives",
        ],
        rows,
    )


def _consistency(study: Study, pair: Sequence[System]) -> float | None:
    if not all(study.finished(system) for system in pair):
        return None

    def performance(system: System, dataset: str) -> float:
        return fmean(r.value("validation") for r in study.of(system, dataset))

    return 1 - fmean(
        abs(performance(pair[0], name) - performance(pair[1], name))
        for name in study.campaign.datasets
    )


def _ablation(study: Study, systems: Sequence[System], published: dict[str, list[float]]) -> str:
    rows = []
    for system in systems:
        found = study.of(system)
        if not found:
            continue
        rows.append(
            [
                system.name,
                f"{sum(r.eligible for r in found)}/{len(found)}",
                *(str(sum(getattr(r, n) for r in found)) for n in ("evaluated", "failed")),
                str(sum(r.timed_out for r in found)),
                average(study, system, "validation"),
            ]
        )
    rows += [
        [f"*{name} (published)*", f"{values[0]}/45", *map(str, values[1:4]), f"{values[4]:.2f}"]
        for name, values in published.items()
    ]
    return table(
        ["Configuration", "Eligible winners", "Completed", "Failed", "Timed out", "Performance"],
        rows,
    )


def cost(study: Study) -> list[str]:
    rows = []
    for system in study.systems:
        if found := study.of(system):
            each = (r.requests for r in found), (r.input_tokens + r.output_tokens for r in found)
            rows.append(
                [
                    system.name,
                    f"{fmean(r.seconds for r in found):.1f}",
                    *(f"{fmean(values):.0f}" for values in each),
                ]
            )
    header = ["System", "Seconds", "LLM requests", "Tokens"]
    return ["## Cost", "Mean of each run.", table(header, rows)]


def failures(study: Study) -> list[str]:
    lines = [
        f"- {r.system}, {r.dataset}, repeat {r.repeat}: {' '.join(r.failure.split())[:300]}"
        for r in study.results
        if r.failure
    ]
    return ["## Failed runs", "\n".join(lines) if lines else "None."]
