# AGE-ML Benchmarks

Experiments, baselines and scientific analyses for the AGE-ML library.

This repository prepares **S0: bootstrap**. It contains the package, help/version CLI, offline tests, static-check configuration and CI generator input. Campaign execution will be introduced through tested slices after the core library has its first executable API.

## Repository boundary

The AGE-ML implementation belongs in the separate age-ml repository. This repository owns dataset adapters, experiment matrices, baseline integrations, analysis and reporting. It will consume exact library distributions through their public API.

The bootstrap has no AGE-ML runtime dependency because no implemented command uses one yet. This keeps both repositories independently installable. [Library integration](docs/library-integration.md) defines how the first consumer slice adds a pinned wheel or released package.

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

Read [campaign requirements](docs/campaigns.md) before introducing a runner. A copy of the short campaign checklist is shipped as a package resource at ageml_benchmarks.resources.FILE_CAMPAIGN_CHECKLIST.

The first consumer slice should run one tiny frozen comparison through the public AGE-ML API and produce a provenance-complete result. Add baseline families, repeated seeds and larger datasets only after that contract passes its offline tests.

## License and provenance

Apache-2.0; see LICENSE. The repository derives from the pinned pslab-foundry/template-python-project-uv template. See [template provenance](docs/provenance.md). The completed initializer records the bootstrap commits in the outer BOOTSTRAP_STATUS.json.

