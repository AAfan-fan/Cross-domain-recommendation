# Reproducibility guide

## Environment

- Python 3.10 or 3.11
- PyTorch 2.x
- CUDA is optional for metric verification and recommended for retraining

Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Verification without retraining

Run:

```bash
python evaluate_release.py
```

This is the shortest reviewer path. It recomputes AUC, NDCG@5/10, Recall@5/10, Precision@5/10, and MAP@5/10 from accepted prediction artifacts and compares them with the released tables.

## Full pipeline order

1. Prepare source/target interactions and semantic node features.
2. Build the task-specific semantic graph and community/prototype artifacts.
3. Run the protocol builder in `src/protocols/`.
4. Require the corresponding `integrity_audit.json` to report a passing status.
5. Train CPH-CDR and the four baselines using only the train-only graph.
6. Select score direction and model configuration using validation users only.
7. Export scores on the frozen candidate lists.
8. Assemble the five-model table and run the dominance audit.

## Inputs not included

The following large or license-sensitive files are intentionally omitted:

- raw Amazon review datasets;
- semantic embedding matrices;
- `semantic_graph.pkl` and other graph pickle files;
- epoch checkpoints and optimizer states.

The protocol builders expect a processed semantic graph containing user/item nodes, interaction edges, and node feature vectors. Update the local graph paths in the training entry points or reproduce the directory layout documented by the scripts.

## Seeds

The current rerun uses fixed seeds embedded in the released scripts, including `20260715` for CPH ranking-head selection and `42` for the compact GWCDR baseline. GPU kernels and third-party baseline code can still introduce small nondeterministic differences.

