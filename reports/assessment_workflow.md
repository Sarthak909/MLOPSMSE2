# Respiratory Risk Model Monitoring Report

- Run: `20261120T051414Z`
- Incoming batch: `data/incoming_batch.csv` (60 labelled rows)
- Data-quality check: passed; 0 missing values and 0 duplicate date IDs
- Target distribution: {"Low": 0, "Moderate": 25, "High": 35}
- Candidate training rows: 312
- Shared chronological evaluation window: 2026-10-30 to 2026-11-18 (20 rows)

## Model metrics

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Champion | 0.800 | 0.476 | 0.521 | 0.489 |
| Candidate | 0.650 | 0.333 | 0.333 | 0.332 |

## Quality gate

Macro F1 is the gate metric because the project predicts three risk classes and a macro average gives each class equal weight. Accuracy, macro precision, macro recall, and per-class metrics are also recorded for context.
- Minimum improvement required: 0.000 macro F1
- Decision: **retain_champion**
- Reason: Candidate macro F1 (0.3321) does not exceed champion macro F1 (0.4889) plus the required margin (0.0000).
- Candidate artifact: `models/candidates/20261120T051414Z/model.joblib`
- MLflow tracking: skipped_not_installed

This is an offline replay of labelled rows after the current champion's recorded training cutoff. It provides a reproducible monitoring demonstration; the assessment data use a rule-based respiratory-risk proxy, not clinical outcomes.
