"""Python 3.9, inside HAMLET's container: replaces its fixed ten folds with the shared ones."""

import json
from pathlib import Path
from typing import Any

try:
    from sklearn import model_selection
except ImportError:  # another interpreter of the image
    pass
else:
    validate = model_selection.cross_validate
    job = json.loads((Path(__file__).parent / "job.json").read_text())

    def cross_validate(*arguments: Any, **options: Any) -> Any:
        return validate(*arguments, **{**options, "cv": job["folds"]})

    model_selection.cross_validate = cross_validate
