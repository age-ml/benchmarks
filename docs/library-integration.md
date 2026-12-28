# Consuming the AGE-ML library

The bootstrap benchmark package has no AGE-ML runtime dependency. Its implemented help/version commands do not call the library.

The first experiment slice must consume a complete library distribution through the public API. Add the dependency when that behavior is implemented, together with a test that executes a tiny deterministic experiment.

## Local development before publication

The ZIP places the two independent Git repositories beside each other. A first consumer slice can use an explicit version requirement and a noneditable local source:

~~~toml
[project]
dependencies = ["age-ml==6.0.0.dev0"]

[tool.uv.sources]
age-ml = { path = "../age-ml", editable = false }
~~~

Use uv to add the dependency and generate the lock rather than copying this fragment into an existing dependency list blindly. Record the exact core commit and require a clean source tree for reproducible campaigns.

This source override requires a sibling core checkout. If committed, benchmark CI must check out that exact commit at the same relative path. The current bootstrap leaves this coupling absent so its CI is independently runnable before organization/repository URLs are assigned.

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

