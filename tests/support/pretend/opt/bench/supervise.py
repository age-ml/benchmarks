"""Stands for MLZero: writes a model, has the trusted evaluator score it, and commits it."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

options = dict(zip(sys.argv[4::2], sys.argv[5::2], strict=False))
prepared, bench = Path(options["-i"]), Path(os.environ["AGEML_BENCH_DIR"])
node = bench.parent / "mlzero" / "node_1"
output = node / "output"
output.mkdir(parents=True)
python = node / "conda_env" / "bin" / "python"
python.parent.mkdir(parents=True)
python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
python.chmod(0o755)
contract = json.loads((prepared / "cv_contract.json").read_text())
kind = "Classifier" if contract["task"] == "classification" else "Regressor"
(output / "model_factory.py").write_text(
    "from sklearn.compose import make_column_selector as only, make_column_transformer\n"
    "from sklearn.impute import SimpleImputer\n"
    "from sklearn.pipeline import make_pipeline\n"
    f"from sklearn.tree import DecisionTree{kind}\n"
    "def build_model(X, y):\n"
    "    numbers = make_column_transformer((SimpleImputer(), only(dtype_include='number')))\n"
    f"    return make_pipeline(numbers, DecisionTree{kind}(random_state=0))\n"
)
evaluator = [str(python), str(prepared / "evaluate_cv.py")]
subprocess.run(
    [*evaluator, "--factory", str(output / "model_factory.py"), "--output", str(output)], check=True
)


def note(file: str, **row: object) -> None:
    with (bench / file).open("a") as stream:
        stream.write(json.dumps({"ts": time.time(), **row}) + "\n")


inside = "/bench/run/mlzero/node_1"
note("usage.jsonl", usage_metadata={"input_tokens": 5, "output_tokens": 2})
note("usage.jsonl", usage_metadata=None)
note("events.jsonl", event="step", success=False)
note("events.jsonl", event="step", success=True)
note("events.jsonl", event="incumbent_committed", node_folder=inside, tool="sklearn")
late = {"ts": time.time() + 10**6, "node_folder": "/bench/run/late", "tool": "late"}
note("events.jsonl", event="incumbent_committed", **late)
