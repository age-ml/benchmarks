"""Command-line entry point for the benchmark workspace."""

import argparse
from collections.abc import Sequence

from ageml_benchmarks import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Display the available bootstrap commands."""
    parser = argparse.ArgumentParser(
        prog="ageml-benchmarks",
        description="Reproducible benchmark workspace for AGE-ML.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
