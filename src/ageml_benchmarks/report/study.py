"""A campaign with the results it has so far."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from ageml_benchmarks.campaigns import Campaign, Profile, System
from ageml_benchmarks.runner import FILE_CAMPAIGN, Result


@dataclass(frozen=True)
class Study:
    campaign: Campaign
    profile_name: str
    results: tuple[Result, ...]

    @property
    def profile(self) -> Profile:
        return self.campaign.profiles[self.profile_name]

    @cached_property
    def pairs(self) -> list[tuple[System, str]]:
        return self.campaign.cells(self.profile_name)

    @property
    def systems(self) -> list[System]:
        return [s for s in self.campaign.systems if s.name not in self.profile.skip]

    @property
    def cells(self) -> int:
        return len(self.pairs) * self.profile.repeats

    def of(self, system: System, dataset: str | None = None) -> list[Result]:
        return [r for r in self.results if r.system == system.name and dataset in (None, r.dataset)]

    def finished(self, system: System) -> bool:
        expected = sum(system == other for other, _ in self.pairs) * self.profile.repeats
        return len(self.of(system)) == expected


def read(folder: Path) -> Study:
    """Recover a campaign, finished or not, from its folder."""
    file = folder / FILE_CAMPAIGN
    if not file.is_file():
        raise ValueError(f"{folder} does not hold a campaign")
    record = json.loads(file.read_text(encoding="utf-8"))
    campaign = Campaign.read(json.dumps(record["campaign"]))
    order = [s.name for s in campaign.systems]
    results = [
        Result.model_validate_json(cell.read_text(encoding="utf-8"))
        for cell in (folder / "cells").glob("*/*/*.json")
    ]
    results.sort(
        key=lambda r: (order.index(r.system), campaign.datasets.index(r.dataset), r.repeat)
    )
    return Study(campaign, record["profile"], tuple(results))
