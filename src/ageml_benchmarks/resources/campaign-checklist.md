# Campaign checklist

Before starting a campaign, record:

- The exact AGE-ML distribution version and wheel hash.
- The benchmark runner commit, dependency lock, Python version and execution environment.
- Dataset snapshot identity, explicit target/metadata roles and fixed split identities.
- Evaluation protocol, metric definitions, aggregation rules and final-refit policy.
- Separate generation, planning, HPO, split and estimator seed schedules.
- Resource budgets and actual completion/failure/cancellation accounting.
- Provider/model identity and approved request settings, with credentials excluded.
- Pipeline/source revisions and the verification policy applied to them.
- Baseline versions and an identical comparison protocol where supported.

Keep validation/model-selection evidence separate from independent-test evaluation.
Preserve incomplete and failed outcomes; do not silently average only successful repeats.
Store generated datasets, models and campaign outputs outside Git.

