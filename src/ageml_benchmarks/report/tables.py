"""Scores as Markdown tables."""

from collections.abc import Callable, Iterable, Sequence
from statistics import fmean, stdev

from ageml_benchmarks.campaigns import System
from ageml_benchmarks.report.study import Study
from ageml_benchmarks.runner import Result

MISSING = "\u2013"


def scores_table(
    study: Study,
    systems: Sequence[System],
    score: Callable[[Result], float | None],
    role: str | None = None,
) -> str:
    def cell(system: System, dataset: str) -> str:
        found = study.of(system, dataset)
        scores = [s for r in found if r.eligible and (s := score(r)) is not None]
        return spread(scores, study.profile.repeats)

    rows = [[name, *(cell(s, name) for s in systems)] for name in study.campaign.datasets]
    if role is not None:
        rows.append(["**Average**", *(average(study, s, role) for s in systems)])
    return table(["Dataset", *(s.name for s in systems)], rows)


def spread(scores: Sequence[float], expected: int) -> str:
    if not scores:
        return MISSING
    text = f"{fmean(scores):.2f}"
    if len(scores) > 1:
        text += f" ± {stdev(scores):.2f}"
    return text if len(scores) == expected else f"{text} ({len(scores)}/{expected})"


def average(study: Study, system: System, role: str) -> str:
    """No average exists until every declared run has a result."""
    if not study.finished(system):
        return MISSING
    return f"{fmean(r.value(role) for r in study.of(system)):.2f}"


def percent(share: float | None) -> str:
    return MISSING if share is None else f"{100 * share:.1f}"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)
