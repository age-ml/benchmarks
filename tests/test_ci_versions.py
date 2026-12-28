import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def find(pattern: str, file: str) -> str:
    match = re.search(pattern, (ROOT / file).read_text(encoding="utf-8"), re.MULTILINE)
    assert match is not None, f"{pattern} not found in {file}"
    return match[1]


def test_python_support_is_consistent_across_package_tools_and_ci() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = project["project"]["requires-python"]
    assert isinstance(requirement, str)
    match = re.fullmatch(r">=(3\.(\d+)),<(3\.(\d+))", requirement)
    assert match is not None, "declare the initial single-minor support interval explicitly"
    oldest, minor, newest, next_minor = match.groups()
    assert int(next_minor) == int(minor) + 1
    assert newest != oldest

    pinned = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    tested = find(r"^  versions: \['(3\.\d+)'\]$", "gha.config.yaml")
    generated = find(r"uv sync --locked --python (3\.\d+)$", ".github/workflows/ci.yml")
    assert oldest == pinned == tested == generated
    assert project["tool"]["ruff"]["target-version"] == f"py{oldest.replace('.', '')}"
