"""Exercise the installed module and console entry point outside the checkout."""

import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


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
