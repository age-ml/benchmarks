"""Systems that run as programs of their own, in containers.

They get only development rows and the shared folds. The rows of the final test reach them without
labels, after the choice, and every score reported here is computed or repeated by this package.
"""

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

MEMORY = "50g"  # as in the paper's runs


def execute(command: list[str], root: Path, limit: float, extra: Mapping[str, str]) -> str:
    """Run a program to its end or limit, then remove the container it may have left."""
    log, container = root / "log.txt", root / "container"
    try:
        with log.open("a", encoding="utf-8") as stream:
            subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
                cwd=root,
                env={**os.environ, **extra},
                timeout=limit,
            )
    except subprocess.TimeoutExpired:
        pass  # what it left behind still counts
    finally:
        if container.is_file():
            remove = ["rm", "--force", "--ignore", "--time=0", "--cidfile", str(container)]
            subprocess.run([program("podman"), *remove], capture_output=True)
            container.unlink()
    return log.read_text(encoding="utf-8", errors="replace")


def fresh(folder: Path) -> Path:
    """An empty folder for a cell; an interrupted attempt may have left one."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    return folder.resolve()


def required_file(variable: str, what: str) -> Path:
    path = Path(os.environ.get(variable) or "/nowhere")
    if not path.exists():
        raise ValueError(f"set {variable} to {what}; see docs/external-systems.md")
    return path.resolve()


def program(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise ValueError(f"{name} is not on PATH")
    return found


def tail(log: str) -> str:
    return " ".join(log.split())[-300:]


def write_json(file: Path, content: Any) -> None:
    file.write_text(json.dumps(content), encoding="utf-8")
