"""MLZero, from a checkout adapted to score its candidates on given folds."""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import fmean
from string import Template
from typing import Any

import pandas as pd
from ageml.domain import digest
from ruamel.yaml import YAML

from ageml_benchmarks.campaigns import METRICS
from ageml_benchmarks.datasets import read_yaml
from ageml_benchmarks.resources import DIR_MLZERO
from ageml_benchmarks.systems.jobs import Job, Outcome, Unreachable
from ageml_benchmarks.systems.programs import (
    MEMORY,
    execute,
    fresh,
    program,
    required_file,
    tail,
    write_json,
)

ENV_CHECKOUT = "AGEML_MLZERO_HOME"
ENV_IMAGE = "AGEML_MLZERO_IMAGE"
IMAGE = "localhost/ageml-mlzero:f228cd7"
FILE_EVALUATOR = "environments/mlzero/evaluate_cv.py"
FILE_SETTINGS = "configs/mlzero/upstream-default-f228cd7.yaml"
FOLDS = 10  # the only number its evaluator accepts
KEY = "OPENAI_API_KEY"  # where the patched MLZero looks for any provider's key
GOOGLE = "https://generativelanguage.googleapis.com"


def identity() -> dict[str, str]:
    """Name the exact image and files, or explain what is missing."""
    checkout = required_file(ENV_CHECKOUT, "a checkout of the adapted MLZero")
    image = os.environ.get(ENV_IMAGE) or IMAGE
    shown = subprocess.run(
        [program("podman"), "image", "inspect", "--format", "{{.Id}}", image],
        capture_output=True,
        text=True,
    )
    if shown.returncode:
        raise ValueError(f"mlzero needs the image {image}; build it from {checkout}")
    files = {n: digest((checkout / n).read_bytes()) for n in (FILE_EVALUATOR, FILE_SETTINGS)}
    return {"image": shown.stdout.strip(), **files}


def solve(job: Job) -> Outcome:
    """MLZero with the patches that score its candidates on given folds."""
    if job.profile.folds != FOLDS:
        raise ValueError("mlzero needs a profile with ten folds")
    checkout = required_file(ENV_CHECKOUT, "a checkout of the adapted MLZero")
    root = fresh(job.folder)
    prepared, run, guest = root / "input", root / "run", root / "guest"
    cache = checkout / "artifacts" / "cache"  # shared, where that project warms it
    for folder in (prepared, run / "bench", guest, cache):
        folder.mkdir(parents=True, exist_ok=True)
    features, target = job.rows(job.split.development)
    held, truth = job.rows(job.split.test)
    features.assign(**{job.dataset.target: target}).to_csv(prepared / "data.csv", index=False)
    held.to_csv(guest / "test.csv", index=False)
    contract = {
        "task": job.dataset.task,
        "target_column": job.dataset.target,
        "source_sha256": digest((prepared / "data.csv").read_bytes()),
        "cv_folds": [{"train": t.tolist(), "validation": v.tolist()} for t, v in job.positions],
    }
    write_json(prepared / "cv_contract.json", contract)
    shutil.copyfile(checkout / FILE_EVALUATOR, prepared / "evaluate_cv.py")
    metric = METRICS[job.dataset.task]
    task = Template((DIR_MLZERO / "task.md").read_text(encoding="utf-8")).substitute(
        task=job.dataset.task,
        target=job.dataset.target,
        metric=metric,
        better="higher" if job.dataset.task == "classification" else "lower",
    )
    (prepared / "README.md").write_text(task, encoding="utf-8")
    shutil.copyfile(DIR_MLZERO / "refit.py", guest / "refit.py")
    used, secret = settings(job, read_yaml(checkout / FILE_SETTINGS))
    with (run / "mlzero.yaml").open("w", encoding="utf-8") as stream:
        YAML(typ="safe", pure=True).dump(used, stream)

    budget = round(job.profile.max_time)
    deadline = time.time() + budget
    environment = {
        "AGEML_BENCH_DIR": "/bench/run/bench",
        "AGEML_CV_INPUT": "/bench/input",
        "AGEML_CV_DEADLINE": str(deadline),
        "AGEML_CV_DATA_SHA256": contract["source_sha256"],
        "AGEML_CV_CONTRACT_SHA256": digest((prepared / "cv_contract.json").read_bytes()),
        "AGEML_CV_EVALUATOR_SHA256": digest((prepared / "evaluate_cv.py").read_bytes()),
        "AGEML_SEARCH_SEED": str(job.seed),
        "PYTHONHASHSEED": str(job.seed),
        "PYTHONPATH": "/opt/bench/search-seed:/opt/bench/cv-harness",
        "OPENAI_BASE_URL": used["llm"]["proxy_url"],
        "UV_CACHE_DIR": "/bench/cache/uv",
        "CONDA_PKGS_DIRS": "/bench/cache/conda",
    }
    volumes = {prepared: "/bench/input:ro", run: "/bench/run", cache: "/bench/cache"}
    instruction = "Follow README.md. The harness fits and scores every candidate."
    search = ["mlzero", "-i", "/bench/input", "-o", "/bench/run/mlzero"]
    search += ["-c", "/bench/run/mlzero.yaml", "-n", "10000", "--continuous_improvement"]
    search += ["-t", instruction, "-v", "2"]
    supervised = ["python", "/opt/bench/supervise.py", "/bench/run/bench/resources.json", "--"]
    log = _contain(
        job,
        root,
        ["timeout", "--signal=TERM", "--kill-after=30s", f"{budget}s", *supervised, *search],
        volumes,
        environment,
        budget + 120,
        secret,
    )

    usage = _rows(run / "bench" / "usage.jsonl")
    if not usage:
        assert job.llm is not None
        raise Unreachable(f"{job.llm.model} never answered MLZero: {tail(log)}")
    known = [row["usage_metadata"] for row in usage if row["usage_metadata"]]
    events = _rows(run / "bench" / "events.jsonl")
    steps = [event["success"] for event in events if event["event"] == "step"]
    outcome = Outcome(
        evaluated=steps.count(True),
        failed=steps.count(False),
        requests=len(usage),
        input_tokens=sum(row["input_tokens"] for row in known),
        output_tokens=sum(row["output_tokens"] for row in known),
    )

    def ended(**found: Any) -> Outcome:
        return outcome.model_copy(update=found)

    chosen = [e for e in events if e["event"] == "incumbent_committed" and e["ts"] <= deadline]
    if not chosen:
        return ended(failure=f"MLZero chose no model in time: {tail(log)}")
    node = str(chosen[-1]["node_folder"])
    output = run / Path(node).relative_to("/bench/run") / "output"
    try:
        validation = _validated(job, output / "cv_predictions.csv")
    except (OSError, ValueError, KeyError) as error:
        return ended(failure=f"MLZero's predictions do not match the folds: {error}")
    log = _contain(
        job,
        root,
        [
            "timeout",
            f"{round(job.profile.max_fit_time)}s",
            f"{node}/conda_env/bin/python",
            "/bench/guest/refit.py",
            f"{node}/output/model_factory.py",
            "/bench/input",
            "/bench/guest/test.csv",
            "/bench/run/labels.json",
        ],
        volumes | {guest: "/bench/guest:ro"},
        {"PYTHONHASHSEED": str(job.seed)},
        job.profile.max_fit_time + 120,
    )
    found = {"validation": validation, "pipeline": str(chosen[-1].get("tool") or "")}
    file = run / "labels.json"
    if not file.is_file():
        return ended(**found, failure=f"no final test: {tail(log)}")
    labels = json.loads(file.read_text(encoding="utf-8"))
    return ended(**found, test=_scored(job, truth, labels))


def settings(job: Job, defaults: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """MLZero's settings with one language model for all its agents, and that model's key."""
    llm = job.llm
    assert llm is not None
    used: dict[str, Any] = {
        "model": llm.model,
        "temperature": llm.temperature,
        "seed": llm.seed or 0,
        "max_tokens": llm.max_output_tokens,
    }
    google = llm.provider == "google_genai"
    address = llm.base_url or (GOOGLE if google else None)
    if address is None:
        raise ValueError(f"mlzero needs the base_url of {llm.provider}")
    # All others are reached through the interface that Ollama shares with OpenAI.
    provider, version = ("gemini", "v1beta") if google else ("openai", "v1")
    used |= {"provider": provider, "proxy_url": f"{address.rstrip('/')}/{version}"}
    changed = {
        name: {**value, **used} if isinstance(value, dict) and "provider" in value else value
        for name, value in defaults.items()
    }
    secret = os.environ.get(llm.api_key_env, "") if llm.api_key_env else "unused"
    if not secret:
        raise ValueError(f"{llm.api_key_env} is not set")
    changed |= {"continuous_improvement": True, "remove_current_iteration_folder": False}
    return changed, secret


def _validated(job: Job, file: Path) -> float:
    """Score the predictions here; a row missing from its fold is an error."""
    predictions = pd.read_csv(file, dtype={"prediction": str}, keep_default_na=False)
    _, target = job.rows(job.split.development)
    scores = []
    for number, (_, kept) in enumerate(job.positions):
        part = predictions[predictions["fold"] == number].set_index("row_id")
        scores.append(_scored(job, target.iloc[kept], part.loc[kept, "prediction"]))
    return fmean(scores)


def _scored(job: Job, truth: Any, labels: Iterable[Any]) -> float:
    """MLZero's labels went through text files, so classes are compared as text."""
    kind = str if job.dataset.task == "classification" else float
    return job.score([kind(value) for value in truth], [kind(value) for value in labels])


def _contain(
    job: Job,
    root: Path,
    command: list[str],
    volumes: Mapping[Path, str],
    environment: Mapping[str, str],
    limit: float,
    secret: str | None = None,
) -> str:
    """Run one command in MLZero's image. Only with a secret does it have a network."""
    arguments = [program("podman"), "run", "--cidfile", str(root / "container")]
    arguments += [f"--cpus={job.profile.workers}", f"--memory={MEMORY}", f"--memory-swap={MEMORY}"]
    if secret is None:
        arguments += ["--network", "none"]
    for source, target in volumes.items():
        arguments += ["--volume", f"{source}:{target}"]
    for name, value in environment.items():
        arguments += ["--env", f"{name}={value}"]
    if secret is not None:
        arguments += ["--env", KEY]  # by name, so that no process list shows it
    arguments += [os.environ.get(ENV_IMAGE) or IMAGE, *command]
    return execute(arguments, root, limit, {} if secret is None else {KEY: secret})


def _rows(file: Path) -> list[dict[str, Any]]:
    if not file.is_file():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
