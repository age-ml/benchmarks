# Consuming the AGE-ML library

The package depends on `age-ml[imbalance]==6.0.0.dev0`, taken from the `develop` branch of
<https://github.com/age-ml/ageml> until the library is published; `uv.lock` names the exact commit.
Campaigns record a digest of the installed files, so results of different builds never mix.

- After the library's `develop` moves: `uv lock --upgrade-package age-ml && uv sync`, then commit
  `uv.lock`.
- To try library changes that are not pushed: `uv pip install ../age-ml`, then `uv run --no-sync`.
  A plain `uv sync` returns to the locked commit.

Beyond `ageml.api` the runner uses `ageml.evaluation` for partitions and scoring, so that baselines are
measured exactly like AGE-ML, and `ageml.llm` for the ablation without a solver.

## Stable campaigns

Prefer an exact published version or an immutable built wheel. Pin its version and hash, remove the Git source from pyproject.toml, regenerate the lock through uv, and run the installed-distribution tests.

Before a campaign starts, record:

- Library distribution version, wheel hash and source commit where available.
- Benchmark runner commit and dependency lock identity.
- Python, operating system and relevant native-library/runtime details.
- Protocol, dataset, split, source-revision and seed identities.

A wheel build should be consumed as a package, never by adding the core source directory to sys.path or importing an old experiment runner. Add an adapter in this repository if a baseline needs a different invocation contract.

## Compatibility

The rebuilt library introduces new API and specification contracts. Legacy experiments remain a separately pinned archival baseline. Compare behavior under the same protocol where possible and report intentional differences; known-buggy legacy outputs are not acceptance targets.

