"""Exercise the installed module and console entry point outside the checkout."""

import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from ageml_benchmarks.__main__ import main


def run_module(arguments: list[str], directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-m", "ageml_benchmarks", *arguments],
        cwd=directory,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_documents_the_available_options(tmp_path: Path) -> None:
    result = run_module(["--help"], tmp_path)
    assert result.returncode == 0
    assert "usage: ageml-benchmarks" in result.stdout
    assert "--version" in result.stdout
    assert result.stderr == ""


def test_no_arguments_prints_help(tmp_path: Path) -> None:
    result = run_module([], tmp_path)
    assert result.returncode == 0
    assert "usage: ageml-benchmarks" in result.stdout
    assert result.stderr == ""


def test_module_reports_the_installed_version(tmp_path: Path) -> None:
    result = run_module(["--version"], tmp_path)
    assert result.returncode == 0
    assert result.stdout.strip() == f"ageml-benchmarks {version('age-ml-benchmarks')}"
    assert result.stderr == ""


def test_console_script_matches_module_version(tmp_path: Path) -> None:
    entry_point = shutil.which("ageml-benchmarks")
    assert entry_point is not None
    result = subprocess.run(
        [entry_point, "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    module_result = run_module(["--version"], tmp_path)
    assert result.stdout == module_result.stdout
    assert result.stderr == ""


def test_unknown_option_is_an_error(tmp_path: Path) -> None:
    result = run_module(["--unsupported-bootstrap-option"], tmp_path)
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr


def test_a_campaign_file_runs_and_is_reported(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "mine.yaml"
    profile = {"repeats": 1, "folds": 2, "trials": 1, "max_time": "9s", "max_fit_time": "9s"}
    declared = {
        "name": "mine",
        "seed": 0,
        "datasets": ["wilt", "auto_mpg"],
        "systems": [{"name": "constant", "kind": "constant"}],
        "profiles": {"short": profile | {"workers": 1}},
    }
    file.write_text(json.dumps(declared))
    places = ["--data", str(data), "--results", str(tmp_path / "results")]
    assert main(["run", str(file), *places, "--until", "2020-01-01 09:00"]) == 0
    assert "0 of 2 cells" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["run", str(file), *places, "--until", "nine"])
    assert main(["run", str(file), *places, "--dataset", "wilt"]) == 0
    assert "1 of 2 cells" in capsys.readouterr().out
    assert main(["run", str(file), *places]) == 0
    assert "2 of 2 cells" in capsys.readouterr().out
    (folder,) = (tmp_path / "results").iterdir()
    assert (folder / "report.md").is_file() and (folder / "results.csv").is_file()
    assert main(["report", str(folder)]) == 0
    assert "auto_mpg" in capsys.readouterr().out


def test_mistakes_are_explained(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "clustering", "--data", str(tmp_path)]) == 2
    assert "ageml-benchmarks download" in capsys.readouterr().err
    assert main(["run", "nope"]) == 2
    assert "paper" in capsys.readouterr().err


def test_only_campaigns_that_run_model_written_source_need_a_container(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def absent(*_: object) -> None:
        raise ValueError("no container")

    monkeypatch.setattr("ageml.execution.ContainerBackend", absent)
    assert main(["run", "paper", "--data", str(tmp_path)]) == 2
    assert "no container" in capsys.readouterr().err
    assert main(["run", "prioritization", "--data", str(tmp_path)]) == 2
    assert "ageml-benchmarks download" in capsys.readouterr().err
