# Contributor and agent instructions

## Scope and layout

This repository contains scientific experiments and comparisons. The AGE-ML implementation belongs in the separate core repository.

- src/ageml_benchmarks contains the public benchmark package.
- __init__.py exposes the distribution version and package logger.
- __main__.py provides main() for the console script and module entry point.
- datasets, campaigns and runner hold stored data, declared experiments and their execution.
- systems is a package with one module per compared system or group of them (baselines, library for AGE-ML itself, hamlet, mlzero), what each is asked and answers (jobs), specification variants, and programs for those that run outside this process.
- report is a package: study reads recorded results, sections says what each kind of campaign shows, tables formats scores.
- resources contains packaged non-code assets, exposed through DIR_* and FILE_* Path constants.
- tests contains offline behavior and contract tests.
- scripts contains development and packaging checks.
- docs contains campaign and integration requirements.

Add modules when their first tested behavior is introduced. Keep campaign orchestration out of the core library, and keep copied core implementation out of this repository.

## Development discipline

1. Write a failing behavioral test and confirm the intended failure.
2. Implement the smallest complete change.
3. Refactor with tests green.
4. Run static checks, offline tests and any affected distribution/integration checks.
5. Commit one green, reviewable behavior with its documentation.

Use Conventional Commits and a linear merge history. Bootstrap commits use Giovanni Ciatto <giovanni.ciatto@unibo.it>. Do not add AI-assistant signatures or trailers.

Static checks and tests must pass before committing. Keep substantive tests of public behavior, scientific protocol and packaging. Do not retain placeholder tests as product coverage.

## Tooling

- Use uv add / uv add --dev for dependency changes; never edit uv.lock by hand.
- Python support is initially >=3.12,<3.13. Keep requires-python, .python-version, Ruff target and generated CI consistent.
- Keep strict mypy and configured Ruff rules enabled.
- Library imports do not configure logging, mutate environment variables or create directories.
- Long prompts, templates and non-code assets live in packaged resource files.
- Tests must not hit the network. External campaigns are explicit user operations, not ordinary CI dependencies.

CI is generated. Edit gha.config.yaml; run npm ci, npx gha-gen generate and npx gha-gen check; commit all generated changes. Never edit generated ci.yml by hand.

## Scientific contracts

Pin the library distribution, benchmark runner, environment, datasets and evaluation protocol for every campaign. Keep score roles explicit. Record incomplete and failed repetitions, resource use and all seed axes.

Resume must check provenance compatibility. Configuration edits produce new campaign identities. Independent test outcomes cannot select a pipeline, repair source or choose a replacement candidate.

Expose provider and baseline integrations through narrow adapters with deterministic local fakes. Follow docs/campaigns.md and docs/library-integration.md when introducing the first consumer slice.

## Releases

Publishing is disabled during bootstrap. The initial benchmark version is 0.1.0.dev0. pyproject.toml is the version source; __version__ comes from installed metadata.

The first published release needs a deliberate version/tag handoff. Enable automated releases only after package ownership, naming and release gates are established. Subsequent versions should be managed by the configured release tooling.

