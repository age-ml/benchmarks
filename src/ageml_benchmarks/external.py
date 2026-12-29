"""Systems that run as programs of their own, in containers: HAMLET and MLZero.

Both get only development rows and the shared folds. The rows of the final test reach them without
labels, after the choice, and every score reported here is computed or repeated by this package.
"""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from statistics import fmean
from string import Template
from typing import Any

import pandas as pd
from ageml.domain import digest
from ruamel.yaml import YAML

from ageml_benchmarks.campaigns import METRICS
from ageml_benchmarks.datasets import read_yaml
from ageml_benchmarks.jobs import Job, Outcome, Unreachable
from ageml_benchmarks.resources import DIR_HAMLET, DIR_MLZERO

ENV_JAR = "AGEML_HAMLET_JAR"
ENV_CHECKOUT = "AGEML_MLZERO_HOME"
ENV_IMAGE = "AGEML_MLZERO_IMAGE"
IMAGE = "localhost/ageml-mlzero:f228cd7"
FILE_EVALUATOR = "environments/mlzero/evaluate_cv.py"
FILE_SETTINGS = "configs/mlzero/upstream-default-f228cd7.yaml"
MLZERO_FOLDS = 10  # the only number its evaluator accepts
MEMORY = "50g"  # as in the paper's runs
GRACE = 1200  # seconds beyond the budget: HAMLET lets one pipeline last 900
KEY = "OPENAI_API_KEY"  # where the patched MLZero looks for any provider's key


def identify(kinds: Collection[str]) -> dict[str, Any]:
    """Name the exact programs these systems use, or explain what is missing."""
    found: dict[str, Any] = {}
    if "hamlet" in kinds:
        found["hamlet"] = digest(_file(ENV_JAR, "HAMLET's released jar").read_bytes())
        _program("java")
        _program("podman")
    if "mlzero" in kinds:
        checkout = _file(ENV_CHECKOUT, "a checkout of the adapted MLZero")
        image = os.environ.get(ENV_IMAGE) or IMAGE
        shown = subprocess.run(
            [_program("podman"), "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
        )
        if shown.returncode:
            raise ValueError(f"mlzero needs the image {image}; build it from {checkout}")
        files = {n: digest((checkout / n).read_bytes()) for n in (FILE_EVALUATOR, FILE_SETTINGS)}
        found["mlzero"] = {"image": shown.stdout.strip(), **files}
    return found


def hamlet(job: Job) -> Outcome:
    """HAMLET's own search, over its knowledge base for the paper's space."""
    root = _fresh(job.folder)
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
    _write(data / "categorical_indicators.json", {"0": indicators})
    held.to_csv(guest / "test.csv", index=False)
    folds = [(train.tolist(), kept.tolist()) for train, kept in job.positions]
    metric = METRICS[job.dataset.task]
    _write(guest / "job.json", {"folds": folds, "seed": job.seed, "metric": metric})
    for name in ("finish.py", "sitecustomize.py"):
        shutil.copyfile(DIR_HAMLET / name, guest / name)
    shutil.copyfile(DIR_HAMLET / "docker", root / "bin" / "docker")
    (root / "bin" / "docker").chmod(0o755)
    (root / "knowledge.txt").write_text(_knowledge(encoded), encoding="utf-8")
    budget = round(job.profile.max_time)
    arguments = [workspace, 0, metric, "max", job.profile.trials, budget, job.seed, "false"]
    log = _execute(
        [
            _program("java"),
            "-jar",
            str(_file(ENV_JAR, "HAMLET's released jar")),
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
        return Outcome(failure=f"HAMLET left no result: {_tail(log)}")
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


def mlzero(job: Job) -> Outcome:
    """MLZero with the patches that score its candidates on given folds."""
    if job.profile.folds != MLZERO_FOLDS:
        raise ValueError("mlzero needs a profile with ten folds")
    checkout = _file(ENV_CHECKOUT, "a checkout of the adapted MLZero")
    root = _fresh(job.folder)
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
    _write(prepared / "cv_contract.json", contract)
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
    settings, secret = _settings(job, read_yaml(checkout / FILE_SETTINGS))
    with (run / "mlzero.yaml").open("w", encoding="utf-8") as stream:
        YAML(typ="safe", pure=True).dump(settings, stream)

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
        "OPENAI_BASE_URL": settings["llm"]["proxy_url"],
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
        raise Unreachable(f"{job.llm.model} never answered MLZero: {_tail(log)}")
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
        return ended(failure=f"MLZero chose no model in time: {_tail(log)}")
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
        return ended(**found, failure=f"no final test: {_tail(log)}")
    labels = json.loads(file.read_text(encoding="utf-8"))
    return ended(**found, test=_scored(job, truth, labels))


def _settings(job: Job, defaults: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """MLZero's settings with one language model for all its agents, and that model's key."""
    llm = job.llm
    assert llm is not None
    used: dict[str, Any] = {
        "model": llm.model,
        "temperature": llm.temperature,
        "seed": llm.seed or 0,
        "max_tokens": llm.max_output_tokens,
    }
    if llm.provider == "gemini":
        used |= {"provider": "gemini", "proxy_url": f"{llm.base_url.rstrip('/')}/v1beta"}
    else:  # through the interface that Ollama shares with OpenAI
        used |= {"provider": "openai", "proxy_url": f"{llm.base_url.rstrip('/')}/v1"}
    settings = {
        name: {**value, **used} if isinstance(value, dict) and "provider" in value else value
        for name, value in defaults.items()
    }
    changed = {"continuous_improvement": True, "remove_current_iteration_folder": False}
    secret = os.environ.get(llm.api_key_env, "") if llm.api_key_env else "unused"
    if not secret:
        raise ValueError(f"{llm.api_key_env} is not set")
    return settings | changed, secret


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
    arguments = [_program("podman"), "run", "--cidfile", str(root / "container")]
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
    return _execute(arguments, root, limit, {} if secret is None else {KEY: secret})


def _execute(command: list[str], root: Path, limit: float, extra: Mapping[str, str]) -> str:
    """Run a program to its end or limit, then remove the container it may have left."""
    log, container = root / "log.txt", root / "container"
    try:
        with log.open("a", encoding="utf-8") as stream:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=root,
                env={**os.environ, **extra},
                timeout=limit,
            )
    except subprocess.TimeoutExpired:
        pass  # what it left behind still counts
    finally:
        if container.is_file():
            remove = ["rm", "--force", "--ignore", "--time=0", "--cidfile", str(container)]
            subprocess.run([_program("podman"), *remove], capture_output=True)
            container.unlink()
    return log.read_text(encoding="utf-8", errors="replace")


def _fresh(folder: Path) -> Path:
    """An empty folder for a cell; an interrupted attempt may have left one."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder.resolve()


def _file(variable: str, what: str) -> Path:
    path = Path(os.environ.get(variable) or "/nowhere")
    if not path.exists():
        raise ValueError(f"set {variable} to {what}; see docs/external-systems.md")
    return path.resolve()


def _program(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise ValueError(f"{name} is not on PATH")
    return found


def _rows(file: Path) -> list[dict[str, Any]]:
    if not file.is_file():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def _tail(log: str) -> str:
    return " ".join(log.split())[-300:]


def _write(file: Path, content: Any) -> None:
    file.write_text(json.dumps(content), encoding="utf-8")
