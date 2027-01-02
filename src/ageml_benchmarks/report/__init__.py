"""Reports derived only from recorded results."""

from pathlib import Path

import pandas as pd

from ageml_benchmarks.datasets import DATASETS
from ageml_benchmarks.report import sections
from ageml_benchmarks.report.study import Study, read
from ageml_benchmarks.resources import FILE_DIFFERENCES

__all__ = ["Study", "read", "render", "write"]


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
    clusters = DATASETS[study.campaign.datasets[0]].task == "clustering"
    size = study.profile
    rows = f"at most {size.rows} rows" if size.rows else "all rows"
    parts = [
        f"# Campaign `{study.campaign.name}`, profile `{study.profile_name}`",
        f"{len(study.results)} of {study.cells} cells have a result. Each dataset has {rows}; each "
        f"system gets {size.folds} folds, {size.trials} trials and {size.max_time:g} seconds, "
        f"{size.repeats} times"
        f"{', each on a partition of its own' if study.campaign.resplit else ''}.",
    ]
    if size.rows:
        parts.append(
            "**This profile checks that the experiments work. Its scores support no conclusion.**"
        )
    if size.skip:
        parts.append(f"Not in this profile: {', '.join(size.skip)}.")
    advised = any(s.variant in ("advised", "adaptive") for s in study.systems)
    tuned = any(s.strategy for s in study.systems)
    if tuned:
        parts += sections.tuning(study)
    elif advised:
        parts += sections.prioritization(study)
    else:
        parts += sections.clustering(study) if clusters else sections.supervised(study)
    parts += sections.cost(study) + sections.failures(study)
    if not clusters and not advised and not tuned:
        parts += ["## Differences from the paper", FILE_DIFFERENCES.read_text(encoding="utf-8")]
    return "\n\n".join(part.strip() for part in parts) + "\n"
