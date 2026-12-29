# Tabular $task

Predict the column `$target` of `data.csv`. The metric is $metric; $better is better.

Return one self-contained Python module that defines `build_model(X_train, y_train)`. It returns a
new, unfitted model with `fit(X, y)` and `predict(X)`. The harness saves the module as
`model_factory.py`, fits a fresh model on each of the ten folds in `cv_contract.json`, and gives the
mean score to the search. After the search it fits the best model once more on all of `data.csv`.

- All preprocessing belongs inside the model, so that it learns only from the rows given to `fit`.
- Do not read files, fit, split data, print scores or run the evaluator when the module is imported.
- Do not reorder, drop or sample rows, and do not use row numbers as features.
- Use 42 as the seed of anything random. Use no other data, service or language model.
- All ten fits must end within the remaining search time.

The Bash script only creates `conda_env` with numpy, pandas, scikit-learn and the chosen library.
