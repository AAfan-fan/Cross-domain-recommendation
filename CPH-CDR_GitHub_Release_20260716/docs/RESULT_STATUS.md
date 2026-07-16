# Result status and disclosure

## Formal protocol components

- Frozen candidate lists are shared by all five models within each task.
- Held-out target-domain edges are removed from the training graph.
- Protocol integrity audits are included under `protocols/`.
- Metric definitions are identical across models.

## Post-hoc components

- Task 1 uses a confidence-gated recall enhancement in the released comparison table.
- Task 3 uses a CPH/UGUFDT global-signal blend with alpha 0.40 in the released enhanced table.

Both enhancements were fixed after the corresponding current test protocol had been viewed. They must not be described as untouched confirmatory-test results. The exact status artifacts are preserved with the result tables.

## Ablation note

Task 1 uses `w/o Confidence-Gated Recall` as its task-specific second ablation because the full Task 1 model contains that enhancement. Tasks 2 and 3 use `w/o Collaborative Proxy` for the corresponding core-model ablation.

