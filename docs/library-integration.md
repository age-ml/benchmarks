# Consuming the AGE-ML library

The package depends on `age-ml[imbalance]==6.0.0.dev0`, built from the sibling checkout `../age-ml`
and installed as a wheel, never as editable source. After the library changes, run
`uv sync --reinstall-package age-ml`. Campaigns record a digest of the installed files, so results of
different builds never mix.

Beyond `ageml.api` the runner uses `ageml.evaluation` for partitions and scoring, so that baselines are
measured exactly like AGE-ML, and `ageml.llm` for the ablation without a solver.

## Local development before publication

The ZIP places the two independent Git repositories beside each other. A first consumer slice can use an explicit version requirement and a noneditable local source:

~~~toml
[project]
dependencies = ["age-ml==6.0.0.dev0"]

[tool.uv.sources]
age-ml = { path = "../age-ml", editable = false }
~~~

Use uv to add the dependency and generate the lock rather than copying this fragment into an existing dependency list blindly. Record the exact core commit and require a clean source tree for reproducible campaigns.

This source override requires a sibling core checkout. Benchmark CI must check out that exact commit at the same relative path, which needs the repository URLs that are still to be assigned; until then, or until the library is published, CI cannot pass here.

## Stable campaigns

Prefer an exact published version or an immutable built wheel. Pin its version and hash, remove the local source override, regenerate the lock through uv, and run the installed-distribution tests.

Before a campaign starts, record:

- Library distribution version, wheel hash and source commit where available.
- Benchmark runner commit and dependency lock identity.
- Python, operating system and relevant native-library/runtime details.
- Protocol, dataset, split, source-revision and seed identities.

A wheel build should be consumed as a package, never by adding the core source directory to sys.path or importing an old experiment runner. Add an adapter in this repository if a baseline needs a different invocation contract.

## Compatibility

The rebuilt library introduces new API and specification contracts. Legacy experiments remain a separately pinned archival baseline. Compare behavior under the same protocol where possible and report intentional differences; known-buggy legacy outputs are not acceptance targets.

