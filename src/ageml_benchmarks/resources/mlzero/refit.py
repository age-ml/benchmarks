"""Inside MLZero's own environment: fits its chosen model on all development rows."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

factory, prepared, test, output = map(Path, sys.argv[1:])
target = json.loads((prepared / "cv_contract.json").read_text())["target_column"]
random.seed(42)  # as in the evaluator that scored it
np.random.seed(42)
spec = importlib.util.spec_from_file_location("candidate_factory", factory)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
data = pd.read_csv(prepared / "data.csv")
X, y = data.drop(columns=[target]), data[target]
model = module.build_model(X.copy(), y.copy())
model.fit(X, y)
labels = np.asarray(model.predict(pd.read_csv(test))).tolist()
output.write_text(json.dumps(labels, default=str))
