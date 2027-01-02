"""Campaigns run every declared cell, survive failures, resume, and report honestly."""

import json
import time
from pathlib import Path
from threading import Event
from typing import Any, ClassVar

import pytest
from ageml import api
from ageml.domain import Failure
from ageml.execution import LocalBackend
from ageml.llm import Completion, LLMRequest, ProviderError
from offline import MODELS, TINY, OfflineBroker, PretendContainer, runs_flaml, table
from sklearn.cluster import KMeans

from ageml_benchmarks import systems
from ageml_benchmarks.campaigns import Campaign, System, load_campaign
from ageml_benchmarks.datasets import load, store
from ageml_benchmarks.report import Study, read, render
from ageml_benchmarks.runner import Unreachable, run_campaign


def campaign(systems: list[dict[str, Any]], datasets: list[str], **profile: Any) -> Campaign:
    return Campaign.read(
        json.dumps(
            {
                "name": "tiny",
                "seed": 3,
                "datasets": datasets,
                "models": MODELS,
                "systems": systems,
                "profiles": {"short": TINY | profile},
            }
        )
    )


def go(what: Campaign, data: Path, tmp_path: Path, **options: Any) -> Path:
    options = {"backend": PretendContainer(), "broker": OfflineBroker.open, **options}
    return run_campaign(what, "short", data, tmp_path / "results", **options)


@pytest.mark.parametrize("name", ["paper", "clustering", "prioritization", "turns", "tpe"])
def test_packaged_campaigns_have_a_short_and_a_full_profile(name: str) -> None:
    found = load_campaign(name)
    assert {"short", "full"} <= set(found.profiles) <= {"short", "overnight", "full"}
    full, short = found.profiles["full"], found.profiles["short"]
    assert full.rows is None and (full.folds, full.repeats) == (10, 5)
    assert short.rows == 1000 and short.trials < full.trials


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"datasets": ["nope"]}, "unknown dataset"),
        ({"systems": [{"name": "a", "kind": "age-ml", "model": "absent"}]}, "unknown model"),
        ({"systems": [{"name": "a", "kind": "constant"}] * 2}, "distinct"),
        ({"systems": [{"name": "a", "kind": "age-ml", "variant": "no-csp"}]}, "needs a model"),
        ({"systems": [{"name": "a", "kind": "age-ml", "variant": "advised"}]}, "needs a model"),
        (
            {"systems": [{"name": "a", "kind": "age-ml", "variant": "few-plans", "model": "main"}]},
            "uses no model",
        ),
        ({"systems": [{"name": "a", "kind": "age-ml", "shortlist": 7}]}, "no shortlist"),
        ({"systems": [{"name": "a", "kind": "flaml", "plans": 3}]}, "only age-ml"),
        ({"systems": [{"name": "../a", "kind": "constant"}]}, "pattern"),
        ({"systems": [{"name": "a", "kind": "flaml", "variant": "poor"}]}, "only age-ml"),
    ],
)
def test_inconsistent_campaigns_are_refused(change: dict[str, Any], message: str) -> None:
    valid = campaign([{"name": "constant", "kind": "constant"}], ["wilt"])
    with pytest.raises(ValueError, match=message):
        Campaign.read(json.dumps(valid.model_dump(mode="json") | change))


needs_flaml = pytest.mark.skipif(not runs_flaml(), reason="needs `brew install libomp`")


@needs_flaml
def test_supervised_systems_share_partitions_and_are_compared(data: Path, tmp_path: Path) -> None:
    declared = campaign(
        [
            {"name": "constant", "kind": "constant"},
            {"name": "flaml", "kind": "flaml"},
            {"name": "age-ml", "kind": "age-ml"},
        ],
        ["wilt", "auto_mpg"],
    )
    folder = go(declared, data, tmp_path)
    study = read(folder)
    assert len(study.results) == 12 and not any(r.failure for r in study.results)
    cells = {(r.system, r.dataset, r.repeat): r for r in study.results}
    for name in ("wilt", "auto_mpg"):
        assert len({cells[s, name, 0].partition for s in ("constant", "flaml", "age-ml")}) == 1
        assert len({r.partition for r in study.results if r.dataset == name}) == 1  # always
    assert cells["constant", "wilt", 0].validation == pytest.approx(1 / 3)
    constant = cells["constant", "auto_mpg", 1]
    assert constant.relative(constant.test, "test") == 1.0
    learned = cells["age-ml", "wilt", 0]
    assert learned.validation is not None and learned.validation > 0.8
    assert learned.evaluated == 2 and learned.test is not None and learned.requests == 0
    assert cells["flaml", "auto_mpg", 0].value("test") > 0.2
    # As in the paper, seeds of systems without a language model change with each repeat.
    assert [cells["flaml", "wilt", i].seed for i in (0, 1)] == [3, 4]


def job(kind: str, name: str, data: Path, tmp_path: Path) -> systems.Job:
    declared = campaign([{"name": "it", "kind": "constant"}], ["wilt"])
    dataset, frame = load(name, data)
    return systems.Job(
        system=System(name="it", kind=kind),  # type: ignore[arg-type]
        dataset=dataset,
        data=frame,
        profile=declared.profiles["short"],
        repeat=0,
        seed=0,
        split_seed=0,
        folder=tmp_path,
    )


@pytest.mark.parametrize("kind", ["constant", pytest.param("flaml", marks=needs_flaml)])
def test_baselines_are_scored_on_the_shared_folds(
    kind: str, data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = job(kind, "auto_mpg", data, tmp_path)
    seen = set()
    score = systems.Job.score

    def spy(self: systems.Job, truth: Any, labels: Any) -> float:
        seen.add(tuple(sorted(truth)))
        return score(self, truth, labels)

    monkeypatch.setattr(systems.Job, "score", spy)
    systems.KINDS[kind](asked)
    held = [fold.validation for fold in asked.split.folds] + [asked.split.test]
    assert seen == {tuple(sorted(asked.rows(rows)[1])) for rows in held}


def test_k_means_never_learns_from_the_rows_that_score_it(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = job("k-means", "iris", data, tmp_path)
    learned = []
    fit = KMeans.fit

    def spy(self: Any, rows: Any) -> Any:
        learned.append(len(rows))
        return fit(self, rows)

    monkeypatch.setattr(KMeans, "fit", spy)
    systems.k_means(asked)
    assert learned[-1] == len(asked.split.development)
    assert set(learned[:-1]) == {len(fold.train) for fold in asked.split.folds}


def written(data: Path, tmp_path: Path, *named: dict[str, str]) -> Study:
    """One repeat of AGE-ML with a model, for each of the given systems."""
    systems = [{"kind": "age-ml", "model": "main", **system} for system in named]
    study = read(go(campaign(systems, ["wilt"], repeats=1), data, tmp_path))
    assert len(study.results) == len(named) and not any(r.failure for r in study.results)
    return study


def test_two_language_models_are_compared(data: Path, tmp_path: Path) -> None:
    study = written(data, tmp_path, {"name": "first"}, {"name": "other", "model": "second"})
    first = study.results[0]
    assert first.requests == 2 and first.input_tokens == 14 and first.eligible
    text = render(study)
    assert "| other | 100.0 | \u2013 | 100.0 | 100.0 |" in text
    assert "HAMLET" in text and "No runtime retry" in text  # published


def test_a_plan_without_a_solver_can_violate_constraints(data: Path, tmp_path: Path) -> None:
    study = written(data, tmp_path, {"name": "no-csp", "variant": "no-csp"})
    (broken,) = study.results
    assert broken.violation == "tree-needs-no-preparation" and not broken.eligible
    assert broken.validation is not None and broken.value("validation") == 0
    assert "| no-csp | 0/1 |" in render(study)


@pytest.mark.parametrize("variant", ["no-repair", "poor", "specific"])
def test_other_ablations_change_one_thing(variant: str, data: Path, tmp_path: Path) -> None:
    (result,) = written(data, tmp_path, {"name": "changed", "variant": variant}).results
    (run,) = (tmp_path / "results").glob(f"*/runs/changed/wilt/0/{result.run}")
    used = api.load_run(run).specification
    assert result.eligible and used is not None
    assert used.generation.source == "llm"
    assert (used.generation.repairs == 0) == (variant == "no-repair")
    assert (not used.constraints) == (variant == "poor")
    # Three features leave nothing to select.
    assert ("features" not in used.steps) == (variant == "specific")


def test_an_invented_plan_is_a_violation_and_a_failure(data: Path, tmp_path: Path) -> None:
    class Inventive(OfflineBroker):
        selection: ClassVar[dict[str, Any]] = OfflineBroker.selection | {"model": "crystal_ball@1"}

    only = [{"name": "no-csp", "kind": "age-ml", "model": "main", "variant": "no-csp"}]
    folder = go(campaign(only, ["wilt"], repeats=1), data, tmp_path, broker=Inventive.open)
    (result,) = read(folder).results
    assert result.violation and "crystal_ball@1" in result.violation
    assert result.failure and not result.eligible


def test_clustering_is_selected_without_the_known_groups(data: Path, tmp_path: Path) -> None:
    both = [{"name": "k-means", "kind": "k-means"}, {"name": "age-ml", "kind": "age-ml"}]
    folder = go(campaign(both, ["iris"], trials=4), data, tmp_path)
    study = read(folder)
    assert len(study.results) == 4 and not any(r.failure for r in study.results)
    assert {r.metric for r in study.results} == {"silhouette"}
    best = {r.system: r.agreement for r in study.results if r.repeat == 0}
    assert best["k-means"] is not None and best["k-means"] > 0.8
    assert best["age-ml"] is not None
    assert "Agreement with known groups" in render(study)


def test_a_campaign_can_limit_the_preferred_plans(data: Path, tmp_path: Path) -> None:
    narrow = {"kind": "age-ml", "variant": "advised", "model": "main", "shortlist": 1}
    folder = go(
        campaign([{"name": "narrow"} | narrow], ["wilt"], trials=6, repeats=1), data, tmp_path
    )
    (result,) = read(folder).results
    planning = api.load_run(folder / "runs/narrow/wilt/0" / str(result.run)).planning
    assert planning and len(planning.shortlist) == 1 and len(planning.plans) == 6


@pytest.mark.parametrize("dataset", ["wilt", "auto_mpg"])
def test_prioritization_is_compared_under_equal_budgets(
    dataset: str, data: Path, tmp_path: Path
) -> None:
    declared = campaign(
        [
            {"name": "seeded", "kind": "age-ml"},
            {"name": "few", "kind": "age-ml", "variant": "few-plans"},
            {"name": "advised", "kind": "age-ml", "variant": "advised", "model": "main"},
        ],
        [dataset],
        trials=6,
    )
    folder = go(declared, data, tmp_path)
    study = read(folder)
    assert not any(r.failure for r in study.results)
    assert {(r.system, r.requests) for r in study.results} == {
        ("seeded", 0),
        ("few", 0),
        ("advised", 1),
    }
    for repeat in (0, 1):
        cells = [r for r in study.results if r.repeat == repeat]
        assert len({(r.seed, r.partition) for r in cells}) == 1  # so they can be paired
    assert {r.seed for r in study.results} == {3, 4}
    runs = {
        r.system: api.load_run(folder / "runs" / r.system / r.dataset / "0" / str(r.run))
        for r in study.results
        if r.repeat == 0
    }
    planned = {name: run.planning for name, run in runs.items()}
    assert planned["few"] and planned["seeded"] and planned["advised"]
    assert planned["few"].plans == planned["seeded"].plans[:5]
    assert len(planned["seeded"].plans) == len(planned["advised"].plans) == 6
    assert len(planned["advised"].shortlist) > 1
    first = runs["advised"].proposals[0].plan
    assert first.fingerprint in planned["advised"].shortlist
    assert "robust_scaler@1" in {node.candidate_id for node in first.walk()}
    assert all(c.revision.origin == "template" for c in runs["advised"].configurations)
    text = render(study)
    assert "Compared with `seeded`" in text and "| advised |" in text
    assert "RQ1" not in text and "Differences from the paper" not in text


def test_equal_and_adaptive_turns_are_compared_on_the_same_plans(
    data: Path, tmp_path: Path
) -> None:
    declared = campaign(
        [
            {"name": "equal", "kind": "age-ml", "plans": 3},
            {"name": "adaptive", "kind": "age-ml", "plans": 3, "variant": "adaptive"},
        ],
        ["wilt"],
        trials=6,
        repeats=1,
    )
    folder = go(declared, data, tmp_path)
    study = read(folder)
    runs = {
        r.system: api.load_run(folder / "runs" / r.system / "wilt/0" / str(r.run))
        for r in study.results
    }
    equal, adaptive = runs["equal"], runs["adaptive"]
    assert equal.planning and adaptive.planning and equal.planning.plans == adaptive.planning.plans
    assert len(equal.planning.plans) == 3 and len(equal.proposals) == len(adaptive.proposals) == 6
    assert (equal.request.search.turns, adaptive.request.search.turns) == ("equal", "adaptive")
    text = render(study)
    assert "Compared with `equal`" in text and "RQ1" not in text


def test_failures_are_recorded_and_counted(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = systems.KINDS["constant"]

    def sometimes(job: systems.Job) -> systems.Outcome:
        if job.repeat == 1:
            raise RuntimeError("no luck")
        return real(job)

    monkeypatch.setitem(systems.KINDS, "constant", sometimes)
    declared = campaign([{"name": "constant", "kind": "constant"}], ["wilt"])
    study = read(go(declared, data, tmp_path))
    assert [r.failure for r in study.results] == [None, "RuntimeError: no luck"]
    text = render(study)
    assert "(1/2)" in text and "no luck" in text
    assert "| constant | 50.0 |" in text  # reliability


def test_a_campaign_resumes_only_as_itself(data: Path, tmp_path: Path) -> None:
    calls = []

    def stop(result: Any) -> None:
        calls.append(result)
        if len(calls) == 1:
            raise KeyboardInterrupt

    declared = campaign([{"name": "constant", "kind": "constant"}], ["wilt", "auto_mpg"])
    with pytest.raises(KeyboardInterrupt):
        go(declared, data, tmp_path, progress=stop)
    (folder,) = (tmp_path / "results").iterdir()
    text = render(read(folder))
    assert "1 of 4 cells" in text
    assert "| **Average** | \u2013 |" in text  # not that of the runs that happen to be there
    assert go(declared, data, tmp_path, progress=calls.append) == folder
    assert len(calls) == 4  # the finished cell was not repeated
    other = campaign([{"name": "constant", "kind": "constant"}], ["wilt"], folds=3)
    assert go(other, data, tmp_path) != folder
    store(data, "wilt", *table("classification", rows=99), {})
    assert go(declared, data, tmp_path) != folder


def test_repetitions_are_completed_one_after_another(data: Path, tmp_path: Path) -> None:
    order: list[tuple[int, str]] = []
    both = [{"name": "a", "kind": "constant"}, {"name": "b", "kind": "constant"}]
    done = go(
        campaign(both, ["wilt"]),
        data,
        tmp_path,
        progress=lambda r: order.append((r.repeat, r.system)),
    )
    assert order == [(0, "a"), (0, "b"), (1, "a"), (1, "b")]
    assert len(read(done).results) == 4


def test_no_cell_starts_that_could_pass_the_deadline(data: Path, tmp_path: Path) -> None:
    declared = campaign([{"name": "constant", "kind": "constant"}], ["wilt"])
    limit = declared.profiles["short"].max_time
    late = go(declared, data, tmp_path, until=time.time() + limit / 2)
    assert "0 of 2 cells" in render(read(late))
    assert go(declared, data, tmp_path, until=time.time() + 100 * limit) == late
    assert "2 of 2 cells" in render(read(late))


def test_an_unreachable_model_stops_the_campaign(data: Path, tmp_path: Path) -> None:
    class Down(OfflineBroker):
        def _send(self, request: LLMRequest) -> Completion:
            raise ProviderError("unavailable", "connection refused")

    only = [{"name": "age-ml", "kind": "age-ml", "model": "main"}]
    with pytest.raises(Unreachable, match="connection refused"):
        go(campaign(only, ["wilt"]), data, tmp_path, broker=Down.open)
    assert not list((tmp_path / "results").glob("*/cells/**/*.json"))


def test_provenance_is_recorded(data: Path, tmp_path: Path) -> None:
    folder = go(campaign([{"name": "constant", "kind": "constant"}], ["wilt"]), data, tmp_path)
    provenance = json.loads((folder / "campaign.json").read_text())["provenance"]
    assert {"age-ml", "scikit-learn", "flaml"} <= set(provenance["packages"])
    assert len(provenance["library"]) == len(provenance["runner"]) == 64
    assert set(provenance["datasets"]) == {"wilt"} and provenance["image"] == "pretend"


def test_strategies_are_compared_on_the_same_pipelines_and_ranges(
    data: Path, tmp_path: Path
) -> None:
    packaged = load_campaign("tpe")
    declared = campaign(
        [s.model_dump(mode="json") for s in packaged.systems],
        ["wilt", "auto_mpg"],
        trials=8,
        folds=3,
        repeats=1,
    )
    folder = go(declared, data, tmp_path)
    study = read(folder)
    assert not [r.failure for r in study.results if r.failure]
    for name in ("wilt", "auto_mpg"):
        blind, learning, listing, sharing, racing, guided = (
            api.load_run(folder / "runs" / r.system / name / "0" / str(r.run))
            for r in study.results
            if r.dataset == name
        )
        assert blind.planning and learning.planning and listing.planning
        assert len(blind.planning.plans) == 4
        assert blind.planning.plans == learning.planning.plans
        assert len(listing.planning.plans) == 4
        strategies = [
            run.request.search.strategy
            for run in (blind, learning, listing, sharing, racing, guided)
        ]
        assert strategies == ["random", "tpe", "grid", "tpe", "tpe", "guided"]
        assert (learning.request.search.turns, sharing.request.search.turns) == (
            "equal",
            "adaptive",
        )
        assert learning.request.search.stop_after is None
        assert guided.request.search.turns == "adaptive"
        assert racing.request.search.stop_after == 2  # not 5: there are only three folds
        assert sharing.planning and sharing.planning.plans == learning.planning.plans
    text = render(study)
    assert all(r.evaluated == 8 for r in study.results if r.system == "tpe-early")
    assert "Compared with `random`" in text and "### Trials" in text and "RQ1" not in text


def test_repeats_can_have_partitions_of_their_own(data: Path, tmp_path: Path) -> None:
    for name in ("prioritization", "turns", "tpe"):
        assert load_campaign(name).resplit
    assert not load_campaign("paper").resplit  # its repetitions share one
    declared = campaign(
        [{"name": "constant", "kind": "constant"}, {"name": "age-ml", "kind": "age-ml"}], ["wilt"]
    )
    study = read(go(declared.model_copy(update={"resplit": True}), data, tmp_path))
    found = {(r.system, r.repeat): r.partition for r in study.results}
    assert found["constant", 0] == found["age-ml", 0] != found["constant", 1]
    assert found["constant", 1] == found["age-ml", 1]
    assert "each on a partition of its own" in render(study)


def test_a_run_can_be_limited_to_some_repeats(data: Path, tmp_path: Path) -> None:
    declared = campaign([{"name": "constant", "kind": "constant"}], ["wilt"])
    done = read(go(declared, data, tmp_path, repeats=[1]))
    assert [r.repeat for r in done.results] == [1]
    with pytest.raises(ValueError, match="no repeat 2"):
        go(declared, data, tmp_path, repeats=[2])


def test_cells_can_share_a_cluster(data: Path, tmp_path: Path) -> None:
    class Shared(LocalBackend):
        cells: ClassVar[set[str]] = set()
        most = 0

        def execute(self, workspace: Path, seconds: float, cancel: Event) -> Any:
            run = workspace.parents[1].name
            self.cells.add(run)
            Shared.most = max(Shared.most, len(self.cells))
            return super().execute(workspace, seconds, cancel)

    # One fit at a time in each cell, and patience, since small machines run four cells at once.
    patient = {"workers": 1, "max_time": "10m", "max_fit_time": "5m"}
    declared = campaign([{"name": "a", "kind": "age-ml"}], ["wilt", "auto_mpg"], **patient)
    folder = go(declared, data, tmp_path, fits=Shared(), at_once=4)
    alone = go(declared, data, tmp_path)
    assert folder != alone  # where fits ran is part of a campaign's identity
    assert Shared.most == 4
    together, apart = read(folder).results, read(alone).results
    assert not [r.failure for r in (*together, *apart) if r.failure]
    assert [(r.validation, r.test) for r in together] == [(r.validation, r.test) for r in apart]


def test_a_cluster_that_is_lost_leaves_no_result(data: Path, tmp_path: Path) -> None:
    class Expired(LocalBackend):
        stopped = "403 token expired"

        def execute(self, workspace: Path, seconds: float, cancel: Event) -> Any:
            cancel.set()
            return Failure(kind="cancelled", message=self.stopped)

    declared = campaign([{"name": "a", "kind": "age-ml"}], ["wilt", "auto_mpg"])
    with pytest.raises(Unreachable):
        go(declared, data, tmp_path, fits=Expired(), at_once=4)
    (folder,) = (tmp_path / "results").iterdir()
    assert not read(folder).results
    fine = go(declared, data, tmp_path, fits=type("Expired", (LocalBackend,), {})(), at_once=4)
    assert fine == folder and len(read(folder).results) == 4
