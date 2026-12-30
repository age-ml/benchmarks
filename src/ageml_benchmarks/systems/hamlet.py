"""HAMLET, from its released jar."""

import json
import os
import shutil
from string import Template

import pandas as pd
from ageml.domain import digest

from ageml_benchmarks.campaigns import METRICS
from ageml_benchmarks.resources import DIR_HAMLET
from ageml_benchmarks.systems.jobs import Job, Outcome
from ageml_benchmarks.systems.programs import (
    MEMORY,
    execute,
    fresh,
    program,
    required_file,
    tail,
    write_json,
)

ENV_JAR = "AGEML_HAMLET_JAR"
GRACE = 1200  # seconds beyond the budget: HAMLET lets one pipeline last 900


def identity() -> str:
    """Name the exact program, or explain what is missing."""
    found = digest(required_file(ENV_JAR, "HAMLET's released jar").read_bytes())
    program("java")
    program("podman")
    return found


def solve(job: Job) -> Outcome:
    """HAMLET's own search, over its knowledge base for the paper's space."""
    root = fresh(job.folder)
    columns = job.dataset.columns
    features, target = job.rows(job.split.development)
    held, truth = job.rows(job.split.test)
    encoded, held = features.copy(), held.copy()
    for name in columns.categorical:  # HAMLET reads numbers only
        known = {level: code for code, level in enumerate(features[name].dropna().unique())}
        encoded[name] = features[name].map(known).astype(float)
        unseen = held[name].map(known).astype(float).fillna(len(known))
        held[name] = unseen.where(held[name].notna())
    classes = sorted(target.unique())
    data, guest, workspace = root / "data", root / "guest", root / "workspace"
    for folder in (data, guest, workspace, root / "bin"):
        folder.mkdir()
    encoded.assign(**{"": target.map(classes.index)}).to_csv(data / "0.csv", index=False)
    indicators = [name in columns.categorical for name in encoded.columns]
    write_json(data / "categorical_indicators.json", {"0": indicators})
    held.to_csv(guest / "test.csv", index=False)
    folds = [(train.tolist(), kept.tolist()) for train, kept in job.positions]
    metric = METRICS[job.dataset.task]
    write_json(guest / "job.json", {"folds": folds, "seed": job.seed, "metric": metric})
    for name in ("finish.py", "sitecustomize.py"):
        shutil.copyfile(DIR_HAMLET / name, guest / name)
    shutil.copyfile(DIR_HAMLET / "docker", root / "bin" / "docker")
    (root / "bin" / "docker").chmod(0o755)
    (root / "knowledge.txt").write_text(_knowledge(encoded), encoding="utf-8")
    budget = round(job.profile.max_time)
    arguments = [workspace, 0, metric, "max", job.profile.trials, budget, job.seed, "false"]
    log = execute(
        [
            program("java"),
            "-jar",
            str(required_file(ENV_JAR, "HAMLET's released jar")),
            *map(str, arguments),
            str(root / "knowledge.txt"),
        ],
        root,
        budget + job.profile.max_fit_time + GRACE,
        {
            "PATH": f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "AGEML_ROOT": str(root),
            "AGEML_CPUS": str(job.profile.workers),
            "AGEML_MEMORY": MEMORY,
        },
    )
    file = workspace / "result.json"
    if not file.is_file():
        return Outcome(failure=f"HAMLET left no result: {tail(log)}")
    result = json.loads(file.read_text(encoding="utf-8"))
    labels = result.pop("labels")
    test = None if labels is None else job.score(truth, [classes[int(i)] for i in labels])
    return Outcome(**result, test=test)


def _knowledge(encoded: pd.DataFrame) -> str:
    template = Template((DIR_HAMLET / "knowledge.txt").read_text(encoding="utf-8"))
    width = len(encoded.columns)
    text = template.substitute(sizes=sorted({min(size, width) for size in (5, 10)}))
    if encoded.isna().any(axis=None):
        text += "\nmissing :=> mandatory([imputation], classification).\n"
    return text
