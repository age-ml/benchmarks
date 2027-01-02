# AGE-ML Benchmarks

Experiments, baselines and scientific analyses for the AGE-ML library.

It repeats the experiments of the AGE-ML paper with version 6 of the library, and adds
clustering and three comparisons of how to spend the search budget: on plans that a language model
prefers, on those that score well, or on values that earlier scores suggest (TPE), rather than random ones or a grid.
Each campaign has a `short` profile, which checks in under an hour that everything works, and a
`full` one with the paper's budgets. All but `clustering` and `tpe` have an `overnight` one between them: all
rows, folds and trials of the paper, but four repetitions, twelve minutes per search and fewer
systems.

## Run the experiments

~~~bash
uv sync --locked
uv run ageml-benchmarks download                        # OpenML datasets, 230 MB in ./data
uv run ageml-benchmarks run clustering                  # no language model
uv run ageml-benchmarks run turns                       # do good plans deserve more trials?
export AGEML_LLM_BASE_URL=http://localhost:11434        # Ollama with the campaign's two models
uv run ageml-benchmarks run prioritization              # does a model pick better plans?
uv run ageml-benchmarks run tpe                         # does TPE beat random search and a grid, and guided search TPE?
uv run ageml-benchmarks run paper                       # --profile full for the real thing
uv run ageml-benchmarks run turns --profile overnight --until "2027-01-31 08:00"
uv run ageml-benchmarks report results/paper-short-ID   # rebuild the tables
~~~

On macOS, `flaml` also needs `brew install libomp`. The paper campaign needs Podman and the library's worker image (`uv run poe worker-image` there),
because source written by a model runs only in a container. Interrupting is safe: the same command
continues with the cells that lack a result. `--system` and `--dataset` restrict a run. Each result
folder holds `report.md`, `results.csv`, one record per cell and every AGE-ML run.

Campaigns made only of AGE-ML can use a [Nomad cluster](https://github.com/age-ml/ageml/blob/develop/docs/api.md#nomad),
which needs no preparation. Cells then run together and share its containers; here 14 cells with
7 fits each, on 7 containers of 14 cores:

~~~bash
uv run ageml-benchmarks run tpe --profile full --nomad 7 --at-once 14
~~~

| Paper | Systems in `paper` |
|---|---|
| RQ1, predictive performance | `constant`, `flaml`, `age-ml-template`, `age-ml-main`, `age-ml-second` |
| RQ2, governance | the same |
| RQ3, safeguards | `no-csp`, `no-repair`, `poor-spec`, `specific-spec` |

`hamlet`, `mlzero-main` and `mlzero-second` belong to the `full` profile only and need
[programs of their own](docs/external-systems.md); reports always show their published numbers. The
[differences from the paper](src/ageml_benchmarks/resources/differences.md) are part of each report.
To change models, budgets or datasets, copy a
[campaign](src/ageml_benchmarks/resources/campaigns/paper.yaml) and pass the file instead of its name.

## Repository boundary

The AGE-ML implementation belongs in the separate age-ml repository. This repository owns dataset adapters, experiment matrices, baseline integrations, analysis and reporting. It consumes exact library distributions.

Until the library is published, it is installed from a commit of its `develop` branch; see
[library integration](docs/library-integration.md).

## Finish the delivered bootstrap

Run the outer archive's bootstrap.py from the archive root. It resolves lockfiles,
generates CI, runs all quality gates and creates the initial commits as
Giovanni Ciatto <giovanni.ciatto@unibo.it>.

The source archive has no initial commits because registry access was blocked during
preparation. See the outer PREPARATION_STATUS.json.

## Development

After bootstrap, use Python 3.12 and uv.

~~~bash
uv sync --locked
uv run ageml-benchmarks --help
uv run ageml-benchmarks --version
uv run python -m ageml_benchmarks --version
~~~

Both the module and console command expose the same entry point. Invoking the CLI without arguments displays help.

Run the quality gates before committing:

~~~bash
uv run poe test
uv run poe static-checks
uv run poe ci-coverage
uv run poe coverage-report
uv build
~~~

Install the optional local contributor hooks:

~~~bash
uv run poe install-hooks
~~~

CI additionally checks the built distribution in a fresh environment outside the source checkout. Tests use synthetic/local fixtures and never call external datasets, providers or tracking services.

## CI and release policy

Edit gha.config.yaml, then regenerate its derived files using the Node version selected by package.json:

~~~bash
npm ci
npx gha-gen generate
npx gha-gen check
~~~

Commit the configuration and generated files together. Publishing is disabled in this bootstrap. The package version is read from distribution metadata; pyproject.toml is the version source.

## Campaign design

Read [campaign requirements](docs/campaigns.md) before changing the runner. A copy of the short campaign checklist is shipped as a package resource at ageml_benchmarks.resources.FILE_CAMPAIGN_CHECKLIST.

## License and provenance

Apache-2.0; see LICENSE. The repository derives from the pinned pslab-foundry/template-python-project-uv template. See [template provenance](docs/provenance.md). The completed initializer records the bootstrap commits in the outer BOOTSTRAP_STATUS.json.

