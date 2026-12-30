"""Public package and resource contracts."""

import logging
from importlib import import_module
from importlib.metadata import version


def test_version_comes_from_distribution_metadata() -> None:
    package = import_module("ageml_benchmarks")
    assert package.__version__ == version("age-ml-benchmarks")


def test_package_exposes_its_own_logger() -> None:
    package = import_module("ageml_benchmarks")
    assert isinstance(package.logger, logging.Logger)
    assert package.logger.name == "ageml_benchmarks"


def test_campaign_checklist_is_packaged() -> None:
    resources = import_module("ageml_benchmarks.resources")
    assert resources.FILE_CAMPAIGN_CHECKLIST.parent == resources.DIR_RESOURCES
    assert resources.FILE_CAMPAIGN_CHECKLIST.read_text(encoding="utf-8").startswith(
        "# Campaign checklist"
    )
