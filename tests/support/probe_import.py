"""Run in a fresh interpreter to check import effects without pytest interference."""

import importlib
import logging
import os
import sys
from pathlib import Path

root_logger = logging.getLogger()
root_logger.addHandler(logging.NullHandler())
root_logger.setLevel(logging.WARNING)
original_handlers = tuple(root_logger.handlers)
original_level = root_logger.level
original_environment = dict(os.environ)
original_directory = Path.cwd()
original_files = set(original_directory.iterdir())

importlib.import_module("ageml_benchmarks")

assert tuple(root_logger.handlers) == original_handlers
assert root_logger.level == original_level
assert dict(os.environ) == original_environment
assert Path.cwd() == original_directory
assert set(original_directory.iterdir()) == original_files
assert not {"numpy", "pandas", "sklearn", "mlflow", "langchain", "ollama"} & sys.modules.keys()
