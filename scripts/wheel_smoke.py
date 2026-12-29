"""Build and smoke-test the wheel in a fresh runtime-only environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def run(command: list[str], cwd: Path, env: dict[str, str]) -> str:
    """Run one checked command without shell interpolation."""
    result = subprocess.run(command, cwd=cwd, env=env, check=False, capture_output=True, text=True)
    if result.stdout.strip():
        print(result.stdout.strip())
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    result.check_returncode()
    return result.stdout


def main() -> int:
    """Check packaging independently of the source checkout and development tools."""
    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as stream:
        config = tomllib.load(stream)
    project = config["project"]
    backend = config["tool"]["uv"]["build-backend"]
    distribution = project["name"]
    version = project["version"]
    module = backend["module-name"]
    scripts = project["scripts"]
    if not all(isinstance(item, str) for item in (distribution, version, module)):
        raise TypeError("Project name, version and module-name must be strings")
    if not isinstance(scripts, dict) or not all(isinstance(key, str) for key in scripts):
        raise TypeError("Project scripts must be a mapping with string names")
    # Unpublished dependencies, such as the library, are installed from the commit in the lock.
    with (root / "uv.lock").open("rb") as stream:
        locked = tomllib.load(stream)["package"]
    unpublished = {}
    for package in locked:
        if "git" in package["source"]:
            address, _, commit = package["source"]["git"].partition("#")
            unpublished[package["name"]] = f"git+{address.partition('?')[0]}@{commit}"
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv must be available on PATH")
    env = dict(os.environ)
    for name in (
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONPATH",
        "PYTHONHOME",
        "UV_PROJECT",
        "UV_PROJECT_ENVIRONMENT",
        "UV_WORKING_DIR",
        "UV_PYTHON",
    ):
        env.pop(name, None)
    env["UV_OFFLINE"] = "1"
    env["UV_PYTHON_DOWNLOADS"] = "never"
    with tempfile.TemporaryDirectory(prefix="ageml-wheel-") as directory:
        temporary = Path(directory).resolve()
        if temporary.is_relative_to(root):
            raise RuntimeError(
                "The wheel smoke-test temporary directory must be outside the checkout"
            )
        wheel_dir = temporary / "wheels"
        environment = temporary / "runtime"
        working = temporary / "work"
        working.mkdir()
        constraints = temporary / "runtime-requirements.txt"
        run(
            [
                uv,
                "export",
                "--offline",
                "--locked",
                "--python",
                sys.executable,
                "--no-default-groups",
                "--no-dev",
                "--no-emit-project",
                *(f"--no-emit-package={name}" for name in unpublished),
                "--no-hashes",
                "--format",
                "requirements.txt",
                "--output-file",
                str(constraints),
            ],
            root,
            env,
        )
        run(
            [
                uv,
                "build",
                "--offline",
                "--wheel",
                "--python",
                sys.executable,
                "--out-dir",
                str(wheel_dir),
            ],
            root,
            env,
        )
        wheels = list(wheel_dir.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"Expected exactly one wheel, found {len(wheels)}")
        run([uv, "venv", "--offline", "--python", sys.executable, str(environment)], working, env)
        executables = environment / ("Scripts" if os.name == "nt" else "bin")
        python = executables / ("python.exe" if os.name == "nt" else "python")
        run(
            [
                uv,
                "pip",
                "install",
                "--offline",
                "--python",
                str(python),
                "--constraints",
                str(constraints),
                str(wheels[0]),
                *(f"{name} @ {source}" for name, source in unpublished.items()),
            ],
            working,
            env,
        )
        probe = working / "wheel_probe.py"
        shutil.copyfile(root / "scripts" / "wheel_probe.py", probe)
        run([str(python), "-I", str(probe), distribution, version, module], working, env)
        for arguments in (["--help"], ["--version"]):
            result = run([str(python), "-I", "-m", module, *arguments], working, env)
            if arguments == ["--version"] and version not in result:
                raise RuntimeError("Module CLI did not report the installed version")
        for command in scripts:
            executable = executables / (f"{command}.exe" if os.name == "nt" else command)
            for arguments in (["--help"], ["--version"]):
                result = run([str(executable), *arguments], working, env)
                if arguments == ["--version"] and version not in result:
                    raise RuntimeError(f"{command} did not report the installed version")
    print(f"Installed-wheel smoke passed: {distribution} {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
