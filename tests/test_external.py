"""HAMLET and MLZero get the shared rows and folds, and only AGE-ML's own scorer judges them.

Nothing here runs the real systems: `support/pretend` answers as their sources say they do.
"""

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from ageml.llm import LLM
from offline import MODELS, TINY, table

from ageml_benchmarks.campaigns import Campaign, Profile, load_campaign
from ageml_benchmarks.datasets import load, read_yaml, store
from ageml_benchmarks.report import read, render
from ageml_benchmarks.resources import DIR_HAMLET, DIR_SPECIFICATIONS
from ageml_benchmarks.runner import run_campaign
from ageml_benchmarks.systems import Job, Unreachable, hamlet, mlzero

PRETEND = Path(__file__).parent / "support" / "pretend"
CHECKOUT = PRETEND / "checkout"
posix = pytest.mark.skipif(os.name == "nt", reason="these systems run in Linux containers")


@pytest.fixture
def programs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Put the pretend programs on PATH, and return the folder that stands for the container."""
    root, folder = tmp_path / "container", tmp_path / "bin"
    (root / "home").mkdir(parents=True)
    folder.mkdir()
    for file in (PRETEND / "bin").iterdir():
        program = folder / file.name
        program.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{file}" "$@"\n')
        program.chmod(0o755)
    jar = tmp_path / "hamlet-1.0.0-all.jar"
    jar.write_bytes(b"jar")
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PRETEND_ROOT", str(root))
    monkeypatch.setenv("AGEML_HAMLET_JAR", str(jar))
    monkeypatch.setenv("AGEML_MLZERO_HOME", str(CHECKOUT))
    return root


def declared(systems: list[dict[str, str]], datasets: list[str], **profile: Any) -> Campaign:
    document = {"name": "tiny", "seed": 3, "datasets": datasets, "models": MODELS}
    document |= {"systems": systems, "profiles": {"short": TINY | {"repeats": 1} | profile}}
    return Campaign.read(json.dumps(document))


HAMLET = {"name": "hamlet", "kind": "hamlet"}
MLZERO = {"name": "mlzero", "kind": "mlzero", "model": "main"}


def job(system: dict[str, str], name: str, data: Path, tmp_path: Path, **profile: Any) -> Job:
    campaign = declared([system], [name], **profile)
    dataset, frame = load(name, data)
    return Job(
        system=campaign.systems[0],
        dataset=dataset,
        data=frame,
        profile=campaign.profiles["short"],
        repeat=0,
        seed=0,
        split_seed=0,
        folder=tmp_path / "cell",
        llm=campaign.models["main"] if "model" in system else None,
    )


def test_only_the_full_profile_runs_the_external_systems() -> None:
    campaign = load_campaign("paper")
    kinds = {
        name: {system.kind for system, _ in campaign.cells(name)} for name in campaign.profiles
    }
    assert {"hamlet", "mlzero"} <= kinds["full"]
    assert not {"hamlet", "mlzero"} & kinds["short"]


def test_hamlet_is_not_asked_for_regression(data: Path, tmp_path: Path) -> None:
    campaign = declared([HAMLET, {"name": "constant", "kind": "constant"}], ["wilt", "auto_mpg"])
    assert [(s.name, d) for s, d in campaign.cells("short")] == [
        ("hamlet", "wilt"),
        ("constant", "wilt"),
        ("constant", "auto_mpg"),
    ]


def test_a_skipped_system_cannot_be_requested(data: Path, tmp_path: Path) -> None:
    campaign = declared([HAMLET, {"name": "constant", "kind": "constant"}], ["wilt"])
    profile = campaign.profiles["short"].model_copy(update={"skip": ("hamlet",)})
    campaign = campaign.model_copy(update={"profiles": {"short": profile}})
    with pytest.raises(ValueError, match="skips hamlet"):
        run_campaign(campaign, "short", data, tmp_path / "results", systems=["hamlet"])
    text = render(read(run_campaign(campaign, "short", data, tmp_path / "results")))
    assert "1 of 1 cells" in text and "Not in this profile: hamlet." in text


def test_profiles_skip_only_declared_systems() -> None:
    with pytest.raises(ValueError, match="skips an unknown system: nope"):
        declared([HAMLET], ["wilt"], skip=["nope"])
    with pytest.raises(ValueError, match="needs a model"):
        declared([{"name": "mlzero", "kind": "mlzero"}], ["wilt"])


@pytest.mark.parametrize(
    ("system", "missing", "message"),
    [(HAMLET, "AGEML_HAMLET_JAR", "HAMLET_JAR"), (MLZERO, "AGEML_MLZERO_HOME", "MLZERO_HOME")],
)
def test_missing_programs_are_reported_before_anything_runs(
    system: dict[str, str],
    missing: str,
    message: str,
    data: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(missing, raising=False)
    with pytest.raises(ValueError, match=message):
        run_campaign(declared([system], ["wilt"]), "short", data, tmp_path / "results")
    assert not (tmp_path / "results").exists()


def test_the_knowledge_base_offers_the_models_of_the_specification() -> None:
    document = read_yaml(DIR_SPECIFICATIONS / "classification.yaml")
    text = (DIR_HAMLET / "knowledge.txt").read_text(encoding="utf-8")
    numeric, *others = document["pipeline"]
    for step in [*numeric["parallel"]["numeric"], *others]:
        name = "classification" if step == "model" else step
        candidates = document["steps"][step]["candidates"]
        assert text.count(f"operator({name}, ") == len(candidates), name


@posix
def test_hamlet_uses_the_shared_folds_and_never_sees_test_labels(
    data: Path, tmp_path: Path, programs: Path
) -> None:
    asked = job(HAMLET, "wilt", data, tmp_path)
    outcome = hamlet.solve(asked)
    assert outcome.failure is None and outcome.validation is not None and outcome.test is not None
    assert outcome.validation > 0.8 and outcome.test > 0.8
    assert (outcome.evaluated, outcome.failed) == (2, 1)  # refused configurations do not count
    assert outcome.pipeline == "SimpleImputer > DecisionTreeClassifier"
    report = json.loads((asked.folder / "workspace/automl/output/automl_output_1.json").read_text())
    assert report["evaluated_rewards"][0]["folds"] == asked.profile.folds  # not HAMLET's ten
    given = (asked.folder / "guest" / "test.csv").read_text().splitlines()
    assert len(given) == len(asked.test) + 1
    assert asked.dataset.target not in given[0].split(",")
    calls = [json.loads(line) for line in (programs / "calls").read_text().splitlines()]
    assert calls[0][calls[0].index("--network") + 1] == "none"
    assert calls[-1][:2] == ["rm", "--force"]


@posix
def test_hamlet_gets_numbers_and_is_told_about_missing_ones(
    data: Path, tmp_path: Path, programs: Path
) -> None:
    asked = job(HAMLET, "wilt", data, tmp_path)
    column = asked.dataset.categorical[0]
    first = asked.split.test[0]
    changed = asked.data.copy()
    changed.loc[changed.index[first], column] = "unseen"
    asked = replace(asked, data=changed)
    hamlet.solve(asked)
    rows = pd.read_csv(asked.folder / "guest" / "test.csv")
    assert rows[column].iloc[0] == 3  # after the codes of the three known categories
    rule = "mandatory([imputation], classification)"
    assert rule in (asked.folder / "knowledge.txt").read_text()
    asked = replace(asked, data=changed.fillna({"a": 0.0}))
    hamlet.solve(asked)
    assert rule not in (asked.folder / "knowledge.txt").read_text()


@posix
def test_hamlet_without_a_pipeline_is_a_failure(
    data: Path, tmp_path: Path, programs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (programs.parent / "bin" / "java").write_text("#!/bin/sh\necho broken theory\n")
    outcome = hamlet.solve(job(HAMLET, "wilt", data, tmp_path))
    assert outcome.failure and "broken theory" in outcome.failure and outcome.validation is None


@posix
@pytest.mark.parametrize("name", ["wilt", "auto_mpg"])
def test_mlzero_is_scored_here_on_the_shared_folds(
    name: str, data: Path, tmp_path: Path, programs: Path
) -> None:
    asked = job(MLZERO, name, data, tmp_path, folds=10)
    outcome = mlzero.solve(asked)
    assert outcome.failure is None and outcome.validation is not None and outcome.test is not None
    if name == "wilt":
        assert outcome.validation > 0.8 and outcome.test > 0.8
    assert (outcome.evaluated, outcome.failed) == (1, 1)
    assert (outcome.requests, outcome.input_tokens, outcome.output_tokens) == (2, 5, 2)
    assert outcome.pipeline == "sklearn"  # not the candidate committed after the deadline
    contract = json.loads((asked.folder / "input" / "cv_contract.json").read_text())
    assert len(contract["cv_folds"]) == 10
    settings = read_yaml(asked.folder / "run" / "mlzero.yaml")
    assert settings["llm"]["model"] == settings["python_coder"]["model"] == "one"
    assert settings["python_coder"]["provider"] == "openai"
    assert settings["python_coder"]["proxy_url"].endswith("/v1")
    assert settings["max_debug_depth"] == 3 and settings["continuous_improvement"] is True
    calls = [json.loads(line) for line in (programs / "calls").read_text().splitlines()]
    refit = calls[-2]
    assert refit[refit.index("--network") + 1] == "none"
    assert not any("input_tokens" in part or "secret" in part for call in calls for part in call)


@posix
def test_predictions_from_other_folds_are_refused(
    data: Path, tmp_path: Path, programs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = job(MLZERO, "wilt", data, tmp_path, folds=10)
    evaluator = mlzero.FILE_EVALUATOR
    changed = tmp_path / "checkout"
    for file in CHECKOUT.rglob("*.*"):
        if file.is_file():
            (changed / file.relative_to(CHECKOUT)).parent.mkdir(parents=True, exist_ok=True)
            (changed / file.relative_to(CHECKOUT)).write_bytes(file.read_bytes())
    text = (changed / evaluator).read_text()
    (changed / evaluator).write_text(text.replace('"fold": fold', '"fold": 9 - fold'))
    monkeypatch.setenv("AGEML_MLZERO_HOME", str(changed))
    outcome = mlzero.solve(asked)
    assert outcome.validation is None and "folds" in str(outcome.failure)


@posix
def test_a_silent_model_stops_mlzero(
    data: Path, tmp_path: Path, programs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (programs.parent / "bin" / "podman").write_text("#!/bin/sh\necho no route to host\n")
    with pytest.raises(Unreachable, match="no route to host"):
        mlzero.solve(job(MLZERO, "wilt", data, tmp_path, folds=10))


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            {"provider": "google_genai"},
            ("gemini", "https://generativelanguage.googleapis.com/v1beta"),
        ),
        (
            {"provider": "google_genai", "base_url": "http://proxy/"},
            ("gemini", "http://proxy/v1beta"),
        ),
        ({"provider": "openai", "base_url": "http://proxy"}, ("openai", "http://proxy/v1")),
        ({"provider": "openai"}, None),
    ],
)
def test_mlzero_reaches_the_declared_provider(
    model: dict[str, str], expected: tuple[str, str] | None, data: Path, tmp_path: Path
) -> None:
    asked = replace(
        job(MLZERO, "wilt", data, tmp_path), llm=LLM.model_validate({"model": "one", **model})
    )
    if expected is None:
        with pytest.raises(ValueError, match="base_url"):
            mlzero.settings(asked, {"llm": {"provider": "bedrock"}})
        return
    settings, _ = mlzero.settings(asked, {"llm": {"provider": "bedrock"}})
    assert (settings["llm"]["provider"], settings["llm"]["proxy_url"]) == expected


def test_mlzero_needs_ten_folds(data: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="ten folds"):
        mlzero.solve(job(MLZERO, "wilt", data, tmp_path))


@posix
def test_a_campaign_with_external_systems_is_reported(
    data: Path, tmp_path: Path, programs: Path
) -> None:
    store(data, "wilt", *table("classification", rows=150), {})
    second = MLZERO | {"name": "mlzero-second", "model": "second"}
    campaign = declared([HAMLET, MLZERO, second], ["wilt"], folds=10)
    folder = run_campaign(campaign, "short", data, tmp_path / "results")
    study = read(folder)
    assert not [r.failure for r in study.results if r.failure]
    provenance = json.loads((folder / "campaign.json").read_text())["provenance"]
    assert len(provenance["external"]["hamlet"]) == 64
    assert provenance["external"]["mlzero"]["image"] == "sha256:pretend"
    text = render(study)
    assert "| mlzero-second | 100.0 | \u2013 | 100.0 |" in text  # compared with the other model


def test_a_profile_can_be_written_without_skipping() -> None:
    assert Profile.model_validate({**TINY, "max_time": 60.0, "max_fit_time": 20.0}).skip == ()
