# Bootstrap provenance

- Template: https://github.com/pslab-foundry/template-python-project-uv
- Template commit: f7e194d43873fdacc66efa64e3b04cd2c8f3a769
- Template date: 26 December 2026
- Source preparation date: 28 December 2026
- License: Apache-2.0; the original license and attribution are retained.
- Bootstrap author and committer: Giovanni Ciatto <giovanni.ciatto@unibo.it>.

The template's files were materialized from its pinned GitHub tree. Their Git blob
hashes were checked before adaptation. CHANGELOG.md was intentionally omitted because
its release history belongs to the template.

The template rename helper was run in an initialized Git index. The final package
layout was then established as src/ageml_benchmarks. Demonstration code/tests and the one-shot
initializer were removed. Contributor hooks, uv build/tasks, generated-CI conventions
and the release tooling are inherited with the documented project adaptations.

The scaffold adds strict typing/lint settings, package/resource/CLI acceptance tests,
an installed-wheel check, and campaign/integration requirements.

The previous AGE-ML implementation at b187a6647c5365db3ae1365aee5094601a41d05a is
reference material for later selective reuse. No legacy runtime implementation is
included in this S0 source tree.

Registry access was denied during preparation. The outer initializer regenerates
uv.lock and CI and runs the required gates before making the first commit. Stale
template-generated CI and the template's Python lock were excluded from the delivery.

## Files from other projects

- `tests/support/pretend/checkout/environments/mlzero/evaluate_cv.py` is an unmodified copy from
  https://github.com/gciatto/experiments-ageml-mlzero-benchmark at 2a19170 (Apache-2.0).
- HAMLET (https://github.com/QueueInc/HAMLET) has no license, so nothing is copied from it. The
  stand-ins under `tests/support/pretend` were written for the tests.
