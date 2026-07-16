# CPH-CDR: Community-Prototype Cross-Domain Recommendation

This repository is the reviewer-facing code and artifact package for CPH-CDR under three zero-overlap cross-domain recommendation tasks:

1. Books to Movies
2. Toys and Games to Video Games
3. CDs and Vinyl to Musical Instruments

The package contains the CPH ranking code, protocol builders and integrity audits, implementations used for the UGUFDT/MCRPL/NATR/GWCDR comparisons, frozen candidate protocols, accepted prediction artifacts, main result tables, ablation tables, the Figure 4 K-sensitivity pipeline, and the quantitative intrinsic path-attribution audit.

## Quick verification

Install the lightweight evaluation dependencies and recompute all reported metrics from the frozen prediction artifacts:

```bash
python -m pip install -r requirements.txt
python evaluate_release.py
```

The command evaluates the same per-user candidate lists and labels stored in `artifacts/predictions/` and checks the calculated values against `results/main/`.

Recompute the K-sensitivity metrics and Figure 4 directly from the frozen CPH-CDR and `w/o Joint-Opt` predictions:

```bash
python src/evaluation/build_k_sensitivity_from_frozen_predictions.py
```

The current common protocol contains 15 candidates per query, so the supported sensitivity range is K=1 to K=15. The script performs no interpolation, curve smoothing, or dominance enforcement and writes its numerical and graphical outputs to `results/k_sensitivity/`.

Recompute the Task-1 intrinsic path-attribution audit after placing the processed training graph at `data/processed/task1/semantic_graph_train_only.pkl`:

```bash
python src/evaluation/evaluate_task1_intrinsic_path_attribution.py
```

The audit decomposes the validation-locked linear CPH ranker into ten additive evidence paths, verifies exact output reconstruction, and reports ranking fidelity, within-query consistency against a shuffled-query control, supporting-path concentration, and dominant-path versus random-path deletion effects for K=5, 10, and 15. Published outputs are retained under `results/explainability/task1/`.

## Repository layout

```text
artifacts/predictions/   Accepted per-user scores and labels
artifacts/ablation_predictions/ Per-query w/o Joint-Opt scores used by Figure 4
protocols/               Frozen validation/test candidate protocols and audits
results/main/            Five-model comparison tables
results/ablation/        Three-task CPH-CDR ablation tables and dominance audits
results/k_sensitivity/   Figure 4, K=1..15 metrics, and consistency audits
results/explainability/  Intrinsic path-attribution metrics and per-query audit data
src/models/              CPH-CDR, GWCDR, and task-specific enhancement code
src/baselines/           UGUFDT, MCRPL, and NATR sources used for each task
src/protocols/           Protocol construction and integrity checks
src/evaluation/          Frozen-candidate evaluation and ablation scripts
docs/                    Reproduction notes and result-status disclosure
```

## Data

Raw Amazon review data and graph pickle files are not redistributed in this repository. They may contain large embeddings and source-dataset content. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the expected inputs and reconstruction order.

The frozen protocol JSON files and prediction artifacts are included so reviewers can independently reproduce every reported metric without downloading model checkpoints.

## Important result status

The Task 1 confidence-gated result and Task 3 global-signal-enhanced result were produced after the corresponding current test protocols had already been inspected. They are retained for exact transparency and marked as post-hoc; they require confirmation on a newly frozen unseen test protocol before being presented as confirmatory results. See [docs/RESULT_STATUS.md](docs/RESULT_STATUS.md).

## License

No license has been selected yet. Add the license approved by the authors and by the upstream dataset/code licenses before making the repository public.
