# Evaluation protocol
- Manifests are in config/evaluation. final.yaml is sealed before the test run, and its case-set sha256 is recorded.
- Arms: base Lightning, adapter, no_intervention, restart_only, fixed_runbook. Every arm runs the same cases with the same seeds.
- Primary metric: verified recovery rate on recoverable cases. Comparisons use a paired, case-clustered bootstrap 95% CI.
- Every failure and invalid environment is reported. Invalid environments are excluded from rates, but their count is shown.
