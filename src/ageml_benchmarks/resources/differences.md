- **Rows used for selection.** The paper selects and scores on ten folds of all rows. Here a fifth
  of the rows is first set aside, the folds divide the rest, and the winner is refitted and tested
  once on the reserved rows. Compare the published scores with the validation table; prefer the
  test table for conclusions.
- **Iterations.** A trial is one pipeline with one value for each hyperparameter. In the paper an
  iteration was a pipeline with a small grid search inside.
- **Language models.** The packaged campaign uses local models instead of the paper's Gemini ones.
- **Categories.** The paper left their encoding to the language model; here they are always filled
  and one-hot encoded.
- **HAMLET and MLZero are not run.** Their published numbers are shown instead. HAMLET is not on
  PyPI, and MLZero needs an environment of its own with Python 3.11 and AutoGluon 1.2.
- **No semantic retry** becomes `no-repair`: source that the verifier refuses gets no second
  attempt. Version 6 never runs refused source, so this costs pipelines and cannot cause violations.
- **No runtime retry has no counterpart.** Version 6 never asks for new source after a runtime
  error, because source is checked against its plan before it runs.
- **FLAML** gets the same folds, trials and time, searches its own space, and exceeds its time by up
  to one trial.
