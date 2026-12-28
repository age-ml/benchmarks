"""Importing the library must not take ownership of application state."""

import subprocess
import sys
from pathlib import Path


def test_import_preserves_process_configuration(tmp_path: Path) -> None:
    probe = Path(__file__).parent / "support" / "probe_import.py"
    result = subprocess.run(
        [sys.executable, "-I", str(probe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
