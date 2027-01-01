"""Command-line entry point for the benchmark workspace."""

import argparse
import os
import sys
from collections.abc import Sequence
from datetime import datetime
from math import ceil
from pathlib import Path

from ageml_benchmarks import __version__

IMAGE = "localhost/ageml-worker"  # built in the library's repository by `poe worker-image`


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ageml-benchmarks",
        description="Reproducible benchmark workspace for AGE-ML.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")
    campaign = "packaged campaign (paper, clustering) or a YAML file"

    download = commands.add_parser("download", help="fetch the datasets of campaigns from OpenML")
    download.add_argument("campaigns", nargs="*", default=["paper", "clustering"], help=campaign)

    run = commands.add_parser("run", help="run what a campaign still lacks, then report")
    run.add_argument("campaign", help=campaign)
    run.add_argument("--profile", default="short", help="size of the campaign (default: short)")
    run.add_argument(
        "--results", type=Path, default=Path("results"), help="output folder (default: results)"
    )
    run.add_argument("--system", action="append", default=[], help="only this system (repeatable)")
    run.add_argument("--dataset", action="append", default=[], help="only this one (repeatable)")
    run.add_argument(
        "--llm-base-url",
        default=os.environ.get("AGEML_LLM_BASE_URL") or None,
        help="address of the models' server (default: AGEML_LLM_BASE_URL, or the campaign's)",
    )
    run.add_argument(
        "--image",
        default=os.environ.get("AGEML_IMAGE") or IMAGE,
        help=f"worker image for model-written source (default: AGEML_IMAGE, or {IMAGE})",
    )
    run.add_argument(
        "--until",
        type=datetime.fromisoformat,
        help="start no run that could end later than this local time, such as '2027-01-31 09:00'",
    )
    run.add_argument(
        "--repeat", type=int, action="append", default=[], help="only this one, from 0 (repeatable)"
    )
    run.add_argument(
        "--nomad",
        type=int,
        metavar="CONTAINERS",
        help="fit reviewed templates on the cluster that the NOMAD_ variables name",
    )
    run.add_argument(
        "--at-once",
        type=int,
        default=1,
        metavar="CELLS",
        help="cells to run together, sharing the cluster's containers (default: 1)",
    )
    for command in (download, run):
        command.add_argument(
            "--data", type=Path, default=Path("data"), help="dataset folder (default: data)"
        )

    report = commands.add_parser("report", help="rebuild the tables of a campaign folder")
    report.add_argument("folder", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; mistakes in its input are explained without a traceback."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command is None:
        parser.print_help()
        return 0
    try:
        {"download": _download, "run": _run, "report": _report}[arguments.command](arguments)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; the same command continues from here", file=sys.stderr)
        return 130
    return 0


def _download(arguments: argparse.Namespace) -> None:
    from ageml_benchmarks.campaigns import load_campaign
    from ageml_benchmarks.datasets import download

    names = [name for c in arguments.campaigns for name in load_campaign(c).datasets]
    for name in dict.fromkeys(names):
        dataset = download(name, arguments.data)
        print(f"{name}: {dataset.rows} rows, {len(dataset.columns.features)} features", flush=True)


def _run(arguments: argparse.Namespace) -> None:
    from ageml_benchmarks.campaigns import load_campaign
    from ageml_benchmarks.report import write
    from ageml_benchmarks.runner import Result, Unreachable, run_campaign

    def show(result: Result) -> None:
        outcome = result.failure or f"{result.metric} {result.validation:.3f}"
        print(
            f"{result.system} · {result.dataset} · {result.repeat}: "
            f"{outcome.splitlines()[0]} ({result.seconds:.0f}s)",
            file=sys.stderr,
            flush=True,
        )

    campaign = load_campaign(arguments.campaign)
    backend = None
    if any(s.model and s.variant != "advised" for s in campaign.systems):
        from ageml.execution import ContainerBackend

        backend = ContainerBackend(arguments.image)
    if arguments.at_once < 1 or (arguments.at_once > 1 and not arguments.nomad):
        raise ValueError("--at-once needs --nomad: cells on one machine would disturb each other")
    fits = None
    if arguments.nomad:
        from ageml.execution import NomadBackend

        if any(s.kind != "age-ml" for s in campaign.systems):
            raise ValueError("--nomad suits only campaigns made of age-ml systems")
        if arguments.profile not in campaign.profiles:
            raise ValueError(f"unknown profile {arguments.profile!r}")
        workers = campaign.profiles[arguments.profile].workers * arguments.at_once
        fits = NomadBackend(arguments.nomad, slots=ceil(workers / arguments.nomad))
        fits.start(lambda message: print(message, file=sys.stderr, flush=True))
    try:
        folder = run_campaign(
            campaign,
            arguments.profile,
            arguments.data,
            arguments.results,
            backend=backend,
            base_url=arguments.llm_base_url,
            systems=arguments.system,
            datasets=arguments.dataset,
            until=arguments.until and arguments.until.timestamp(),
            progress=show,
            repeats=arguments.repeat,
            fits=fits,
            at_once=arguments.at_once,
        )
    except Unreachable as error:
        message = f"{error}; the same command continues once this is solved"
        raise ValueError(message) from None
    finally:
        if fits is not None:
            fits.close()
    print(write(folder))
    print(f"Results: {folder}", file=sys.stderr)


def _report(arguments: argparse.Namespace) -> None:
    from ageml_benchmarks.report import write

    print(write(arguments.folder))


if __name__ == "__main__":
    raise SystemExit(main())
