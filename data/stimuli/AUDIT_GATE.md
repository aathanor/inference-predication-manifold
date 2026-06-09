# Human Audit Gate

Human auditors must inspect `candidate_stimuli.csv`, fill item labels, resolve
disagreements, and write a curated stimulus CSV before the pipeline may continue.

Required sign-off file: `data/stimuli/human_signoff.yaml`

Required fields:

```yaml
auditors:
  - name: Auditor One
  - name: Auditor Two
agreement:
  type: cohen_kappa
  value: 0.72
  per_item_recorded: true
curated_stimuli_csv: data/stimuli/curated_stimuli.csv
notes: "Short description of adjudication."
```

The configured default threshold is kappa >= 0.7. If the file is missing, the
curated CSV is missing, fewer than two auditors are listed, per-item agreement is
not recorded, or kappa is below threshold, `gate_human_audit.py` exits nonzero.
