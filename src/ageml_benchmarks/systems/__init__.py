"""The compared systems. Each gets the same development rows, folds and final test rows."""

from collections.abc import Callable, Collection
from typing import Any

from ageml_benchmarks.systems import hamlet, mlzero
from ageml_benchmarks.systems.baselines import constant, flaml, k_means
from ageml_benchmarks.systems.jobs import Job, Outcome, Unreachable
from ageml_benchmarks.systems.library import age_ml

__all__ = ["KINDS", "Job", "Outcome", "Unreachable", "constant", "identify", "k_means"]

KINDS: dict[str, Callable[[Job], Outcome]] = {
    "constant": constant,
    "k-means": k_means,
    "flaml": flaml,
    "hamlet": hamlet.solve,
    "mlzero": mlzero.solve,
    "age-ml": age_ml,
}


def identify(kinds: Collection[str]) -> dict[str, Any]:
    """Name the exact external programs these systems use, or explain what is missing."""
    external = {"hamlet": hamlet.identity, "mlzero": mlzero.identity}
    return {kind: identity() for kind, identity in external.items() if kind in kinds}
