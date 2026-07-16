"""Recompute released metrics and compare them with the published CSV tables."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parent
METRICS = [
    "AUC", "NDCG@5", "Recall@5", "Precision@5", "MAP@5",
    "NDCG@10", "Recall@10", "Precision@10", "MAP@10",
]


def evaluate(grouped):
    values = defaultdict(list)
    for record in grouped.values():
        labels = np.asarray(record["labels"], dtype=int)
        scores = np.asarray(record["scores"], dtype=float)
        values["AUC"].append(roc_auc_score(labels, scores))
        order = np.argsort(-scores)
        positives = int(labels.sum())
        for k in (5, 10):
            top = labels[order[:k]]
            discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
            ideal = (1.0 / np.log2(np.arange(2, min(positives, k) + 2))).sum()
            values[f"NDCG@{k}"].append(float((top * discounts).sum() / ideal))
            values[f"Recall@{k}"].append(float(top.sum() / positives))
            values[f"Precision@{k}"].append(float(top.mean()))
            hits = average_precision = 0.0
            for rank, hit in enumerate(top, 1):
                if hit:
                    hits += 1
                    average_precision += hits / rank
            values[f"MAP@{k}"].append(average_precision / min(positives, k))
    return {metric: float(np.mean(values[metric])) for metric in METRICS}


def load_table(task):
    path = ROOT / "results" / "main" / f"task{task}" / "five_model_common_protocol.csv"
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["Model"]: row for row in csv.DictReader(handle)}


def main():
    failed = False
    for task in (1, 2, 3):
        expected = load_table(task)
        print(f"Task {task}")
        for model in ("CPH-CDR", "UGUFDT", "MCRPL", "NATR", "GWCDR"):
            path = ROOT / "artifacts" / "predictions" / f"task{task}" / f"{model}.json"
            actual = evaluate(json.loads(path.read_text(encoding="utf8")))
            deltas = {metric: abs(actual[metric] - float(expected[model][metric])) for metric in METRICS}
            passed = max(deltas.values()) < 1e-12
            failed = failed or not passed
            print(f"  {model:8s} {'PASS' if passed else 'FAIL'} AUC={actual['AUC']:.4f}")
    if failed:
        raise SystemExit("Released predictions do not exactly match one or more result tables.")
    print("All released predictions exactly reproduce the three comparison tables.")


if __name__ == "__main__":
    main()
