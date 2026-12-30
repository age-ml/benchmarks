"""Tables derived only from recorded results, next to the numbers published in the paper."""

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from statistics import fmean, pstdev, stdev

import pandas as pd

from ageml_benchmarks.campaigns import Campaign, Profile, System
from ageml_benchmarks.datasets import DATASETS, read_yaml
from ageml_benchmarks.resources import FILE_DIFFERENCES, FILE_PUBLISHED
from ageml_benchmarks.runner import FILE_CAMPAIGN, Result

MISSING = "\u2013"
ROLES = ("validation", "test")
RUNS = 5  # of each published configuration, on each dataset


@dataclass(frozen=True)
class Study:
    campaign: Campaign
    profile_name: str
    results: tuple[Result, ...]

    @property
    def profile(self) -> Profile:
        return self.campaign.profiles[self.profile_name]

    @cached_property
    def pairs(self) -> list[tuple[System, str]]:
        return self.campaign.cells(self.profile_name)

    @property
    def systems(self) -> list[System]:
        return [s for s in self.campaign.systems if s.name not in self.profile.skip]

    @property
    def cells(self) -> int:
        return len(self.pairs) * self.profile.repeats

    def of(self, system: System, dataset: str | None = None) -> list[Result]:
        return [r for r in self.results if r.system == system.name and dataset in (None, r.dataset)]

    def finished(self, system: System) -> bool:
        expected = sum(system == other for other, _ in self.pairs) * self.profile.repeats
        return len(self.of(system)) == expected


def read(folder: Path) -> Study:
    """Recover a campaign, finished or not, from its folder."""
    file = folder / FILE_CAMPAIGN
    if not file.is_file():
        raise ValueError(f"{folder} does not hold a campaign")
    record = json.loads(file.read_text(encoding="utf-8"))
    campaign = Campaign.read(json.dumps(record["campaign"]))
    order = [s.name for s in campaign.systems]
    results = [
        Result.model_validate_json(cell.read_text(encoding="utf-8"))
        for cell in (folder / "cells").glob("*/*/*.json")
    ]
    results.sort(
        key=lambda r: (order.index(r.system), campaign.datasets.index(r.dataset), r.repeat)
    )
    return Study(campaign, record["profile"], tuple(results))


def write(folder: Path) -> str:
    """Write `report.md` and `results.csv` beside the results, and return the report."""
    study = read(folder)
    text = render(study)
    (folder / "report.md").write_text(text, encoding="utf-8")
    pd.DataFrame([r.model_dump() for r in study.results]).to_csv(
        folder / "results.csv", index=False
    )
    return text


def render(study: Study) -> str:
    clustering = DATASETS[study.campaign.datasets[0]].task == "clustering"
    size = study.profile
    rows = f"at most {size.rows} rows" if size.rows else "all rows"
    parts = [
        f"# Campaign `{study.campaign.name}`, profile `{study.profile_name}`",
        f"{len(study.results)} of {study.cells} cells have a result. Each dataset has {rows}; each "
        f"system gets {size.folds} folds, {size.trials} trials and {size.max_time:g} seconds, "
        f"{size.repeats} times.",
    ]
    if size.rows:
        parts.append(
            "**This profile checks that the experiments work. Its scores support no conclusion.**"
        )
    if size.skip:
        parts.append(f"Not in this profile: {', '.join(size.skip)}.")
    advised = any(s.variant in ("advised", "adaptive") for s in study.systems)
    if advised:
        parts += _prioritization(study)
    else:
        parts += _clustering(study) if clustering else _supervised(study)
    parts += _cost(study) + _failures(study)
    if not clustering and not advised:
        parts += ["## Differences from the paper", FILE_DIFFERENCES.read_text(encoding="utf-8")]
    return "\n\n".join(part.strip() for part in parts) + "\n"


def _clustering(study: Study) -> list[str]:
    return [
        "## Clustering",
        "Mean ± sample standard deviation; higher is better. Pipelines are chosen by the "
        "silhouette on validation folds.",
        "### Silhouette on validation folds",
        _scores(study, study.systems, lambda r: r.validation),
        "### Silhouette on test rows",
        _scores(study, study.systems, lambda r: r.test),
        "### Agreement with known groups",
        "Adjusted Rand index on the test rows. No system ever saw the groups.",
        _scores(study, study.systems, lambda r: r.agreement),
    ]


def _prioritization(study: Study) -> list[str]:
    baseline, *others = study.systems
    parts = [
        "## Which plans to try first",
        "All systems obey the same constraints, and get the same folds, trials and seeds. "
        "`advised` ones spend three turns in four on plans that follow a model's preferences. "
        "`few-plans` ones spend all turns on as many arbitrary plans, which separates the effect "
        "of the model's preferences from that of trying fewer plans more often. `advised-wide` has "
        "so many preferred plans that few get a second turn. `adaptive` ones give more turns to "
        "the plans that score well on validation folds. Time spent on "
        "asking is not part of the search's budget; see the cost below.",
        "Balanced accuracy for classification (higher is better); for regression, RMSE relative "
        "to predicting the mean (lower is better). The average turns the latter into 1 - score.",
    ]
    for title, role in zip(("Validation folds", "Test rows"), ROLES, strict=True):

        def score(result: Result, role: str = role) -> float | None:
            return result.relative(getattr(result, role), role)

        parts += [f"### {title}", _scores(study, study.systems, score, role)]
    rows = [[s.name, *_paired(study, baseline, s, role)] for s in others for role in ROLES]
    header = ["System", "Scores", "Mean difference", "Better", "Equal", "Worse"]
    return [
        *parts,
        f"### Compared with `{baseline.name}`",
        "Each run against the baseline's run on the same dataset with the same seeds. Positive "
        "differences are improvements.",
        _table(header, rows),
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


def _supervised(study: Study) -> list[str]:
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
        _scores(study, systems, lambda r: r.relative(r.validation, "validation"), "validation"),
        "### Test rows",
        _scores(study, systems, lambda r: r.relative(r.test, "test"), "test"),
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


def _scores(
    study: Study,
    systems: Sequence[System],
    score: Callable[[Result], float | None],
    role: str | None = None,
) -> str:
    def cell(system: System, dataset: str) -> str:
        found = study.of(system, dataset)
        scores = [s for r in found if r.eligible and (s := score(r)) is not None]
        return _spread(scores, study.profile.repeats)

    rows = [[name, *(cell(s, name) for s in systems)] for name in study.campaign.datasets]
    if role is not None:
        rows.append(["**Average**", *(_average(study, s, role) for s in systems)])
    return _table(["Dataset", *(s.name for s in systems)], rows)


def _spread(scores: Sequence[float], expected: int) -> str:
    if not scores:
        return MISSING
    text = f"{fmean(scores):.2f}"
    if len(scores) > 1:
        text += f" ± {stdev(scores):.2f}"
    return text if len(scores) == expected else f"{text} ({len(scores)}/{expected})"


def _average(study: Study, system: System, role: str) -> str:
    """No average exists until every declared run has a result."""
    if not study.finished(system):
        return MISSING
    return f"{fmean(r.value(role) for r in study.of(system)):.2f}"


def _published(datasets: Iterable[str], performance: dict[str, dict[str, list[float]]]) -> str:
    def cell(scores: dict[str, list[float]], name: str) -> str:
        if name not in scores:
            return MISSING
        mean, deviation, runs = scores[name]
        text = f"{mean:.2f}" + ("" if deviation is None else f" ± {deviation:.2f}")
        return text if runs == RUNS else f"{text} ({runs}/{RUNS})"

    rows = [[name, *(cell(s, name) for s in performance.values())] for name in datasets]
    return _table(["Dataset", *performance], rows)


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
                _percent(fmean(r.eligible for r in found)),
                _percent(max(0.0, 1 - 2 * fmean(spreads)) if spreads else None),
                _percent(consistency.get(system.name)),
                _percent(min(1.0, fmean(r.evaluated for r in found) / study.profile.trials)),
            ]
        )
    rows += [
        [f"*{name} (published)*", *(f"{v:.1f}" for v in values)]
        for name, values in published.items()
    ]
    return _table(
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


def _percent(share: float | None) -> str:
    return MISSING if share is None else f"{100 * share:.1f}"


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
                _average(study, system, "validation"),
            ]
        )
    rows += [
        [f"*{name} (published)*", f"{values[0]}/45", *map(str, values[1:4]), f"{values[4]:.2f}"]
        for name, values in published.items()
    ]
    return _table(
        ["Configuration", "Eligible winners", "Completed", "Failed", "Timed out", "Performance"],
        rows,
    )


def _cost(study: Study) -> list[str]:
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
    return ["## Cost", "Mean of each run.", _table(header, rows)]


def _failures(study: Study) -> list[str]:
    lines = [
        f"- {r.system}, {r.dataset}, repeat {r.repeat}: {' '.join(r.failure.split())[:300]}"
        for r in study.results
        if r.failure
    ]
    return ["## Failed runs", "\n".join(lines) if lines else "None."]


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)
