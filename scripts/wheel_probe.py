"""Probe a wheel installation using only the wheel and its runtime dependencies."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import sys
from pathlib import Path


def main() -> int:
    """Verify installed identity, type marker, resource data and environment isolation."""
    distribution, expected_version, module_name = sys.argv[1:]
    package = importlib.import_module(module_name)
    actual_version = importlib.metadata.version(distribution)
    if actual_version != expected_version or package.__version__ != expected_version:
        raise RuntimeError("Installed distribution and module versions disagree")
    if package.__file__ is None:
        raise RuntimeError("The installed package has no file location")
    package_file = Path(package.__file__).resolve()
    if not package_file.is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError(f"Imported package is outside the isolated environment: {package_file}")
    resources = importlib.resources.files(module_name)
    if not resources.joinpath("py.typed").is_file():
        raise RuntimeError("The wheel omitted py.typed")
    metadata = json.loads(resources.joinpath("resources", "bootstrap.json").read_text("utf-8"))
    if metadata["distribution"] != distribution or metadata["schema_version"] != 1:
        raise RuntimeError("The wheel contains incorrect bootstrap metadata")
    module_resources = importlib.import_module(f"{module_name}.resources")
    if module_resources.FILE_BOOTSTRAP.read_bytes() != (
        resources.joinpath("resources", "bootstrap.json").read_bytes()
    ):
        raise RuntimeError("Packaged resource constant points to different bytes")
    campaigns = importlib.import_module(f"{module_name}.campaigns")
    if {len(campaigns.load_campaign(name).datasets) for name in ("paper", "clustering")} != {9, 6}:
        raise RuntimeError("The wheel contains incorrect campaigns")
    for development_module in ("pytest", "mypy", "ruff", "coverage", "poethepoet", "flaml"):
        if importlib.util.find_spec(development_module) is not None:
            raise RuntimeError(
                f"Development dependency leaked into wheel environment: {development_module}"
            )
    print(
        f"Verified installed package, typing marker and resources: {distribution} {actual_version}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
