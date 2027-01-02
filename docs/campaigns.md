# Campaign requirements

These requirements bind the runner.

## What is implemented

A campaign is a YAML file: datasets, systems, language models and profiles. Its cells (system,
dataset, repetition) run one after another, each repetition of all systems before the next, and each is recorded in
`cells/SYSTEM/DATASET/REPEAT.json` once it ends, whether it succeeded or not.

- **Identity.** The result folder is named after a digest of the campaign, the profile, the content
  of the library and of this package, package versions, platform, worker image and datasets. Any
  change starts a new folder. The address of the model's server does not count.
- **Protocol.** All systems get the same sampled rows, test rows and folds. The scores used for
  selection (`validation`) and the single final test (`test`) are kept apart.
- **Seeds.** As in the paper, seeds change between repetitions only for systems without a language
  model. Partitions stay the same too, unless a campaign says `resplit: true`, as those that
  compare ways to search do: each repetition then has its own, which all systems share.
- **Failures.** A failing system leaves a record with the reason and counts as zero in averages. If
  a model's server cannot be reached, the campaign stops instead, and the cell is not recorded.
- **Clusters.** With `--nomad`, only fits go to the cluster; `--at-once` cells share its containers,
  at most three of one dataset. Scores and records stay here. If the cluster is lost, the cells
  that were running leave no record. Seconds then include waiting for slots and moving files.
- **Limits.** An interrupted cell starts again from the beginning. FLAML treats its time as a
  target. The size of the space of admissible plans, which the paper reports, is not computed.

## First vertical slice

Use one small local dataset, one explicit protocol, one AGE-ML configuration and one simple baseline. Exercise the installed public API, write a durable result, and check its provenance in an offline acceptance test.

The result must identify the library artifact, benchmark commit/environment, data snapshot, split, configuration, source revision, metric definitions, seeds and actual outcome. The scientific result remains accessible if optional tracking or report export fails.

## Data and evaluation

Declare the task and feature, target, group, sensitive, time and sample-weight roles explicitly. Freeze splits before model selection. Keep the independent test partition outside search, generation and prioritization inputs.

Apply the same selection/evaluation protocol to each comparable system. Record protocol differences when a baseline cannot support the chosen contract. Distinguish a validation/CV selection score from an independent test score.

Freeze the winner and final-refit policy before testing. An interrupted or failed final evaluation must not trigger selection of another candidate using test information.

## Repetitions and resource accounting

Treat generation repetitions, split seeds, planning/HPO seeds and estimator seeds as separate axes. Training-seed experiments should reuse verified source when generation variability is not the subject of study.

Aggregate the complete declared repetition set. Preserve failed, cancelled and incomplete repetitions explicitly; successful-only averages are not comparable aggregate objectives.

Declare fit, trial, LLM and elapsed-time budgets. Record actual consumption and the policy for queueing, retries and final refitting. Comparative studies should state which budgets are equalized.

## Resume and artifacts

Resume only when the relevant library, runner, environment, data, protocol and configuration identities match. Preserve earlier results when inputs change.

Use run-owned directories and immutable artifact references. Keep dataset downloads, raw data, fitted models, credentials and generated campaign output out of Git. Tiny synthetic fixtures needed by offline tests belong under tests.

Optional tracking is a projection of durable result records. It must not be required to recover a completed campaign or reconstruct the provenance of a selected artifact.

## Baselines and reports

Keep baseline dependencies in explicit extras or separately isolated environments. Each adapter must declare its version, capabilities and protocol limitations.

Generate tables and plots from validated result records. Retain the filter, aggregation and exclusion policy with each report. Compliance, failure rate, quality, cost and timing are separate measurements; do not silently change a predictive metric to encode another measurement.

