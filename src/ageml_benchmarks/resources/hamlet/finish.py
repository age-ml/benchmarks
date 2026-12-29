"""Python 3.9, inside HAMLET's container: refits its best pipeline and labels the test rows."""

import json
import math
import sys
from pathlib import Path

import pandas as pd

HOME = Path(sys.argv[1])
sys.path.insert(0, str(HOME / "automl"))

from hamlet.objective import get_prototype, instantiate_pipeline  # noqa: E402
from utils.datasets import load_from_csv  # noqa: E402

job = json.loads((HOME / "guest" / "job.json").read_text())
report = HOME / "workspace" / "automl" / "output" / "automl_output_1.json"
found = json.loads(report.read_text())
tried = list(zip(found["points_to_evaluate"], found["evaluated_rewards"]))  # noqa: B905
scored = [(float(r[job["metric"]]), c) for c, r in tried if r["status"] == "success"]
scored = [(score, config) for score, config in scored if math.isfinite(score)]
result = {
    "evaluated": len(scored),
    "failed": sum(r["status"] == "fail" for _, r in tried),
    "labels": None,
}
if not scored:
    result["failure"] = "HAMLET completed no pipeline"
else:
    score, config = max(scored, key=lambda item: item[0])
    steps = get_prototype(config)
    result["validation"] = score
    result["pipeline"] = " > ".join(config[step]["type"] for step in steps)
    try:
        X, y, categorical = load_from_csv("0", str(HOME / "resources" / "datasets"))
        model = instantiate_pipeline(steps, categorical, X, y, job["seed"], config).fit(X, y)
        rows = pd.read_csv(HOME / "guest" / "test.csv").to_numpy()
        result["labels"] = model.predict(rows).tolist()
    except Exception as error:
        result["failure"] = f"no final test: {error}"
(HOME / "workspace" / "result.json").write_text(json.dumps(result))
