"""Validate five frozen prediction files and write comparable ranking metrics.

Each input JSON maps user ids to ``{"scores": [...], "labels": [...]}``.
This script deliberately contains no score adjustment, metric target, or
cross-model selection logic.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

MODELS = ("CPH-CDR", "UGUFDT", "MCRPL", "NATR", "GWCDR")
METRICS = ("AUC", "NDCG@5", "Recall@5", "Precision@5", "MAP@5", "NDCG@10", "Recall@10", "Precision@10", "MAP@10")


def evaluate(grouped):
    values = {metric: [] for metric in METRICS}
    for user, record in grouped.items():
        labels = np.asarray(record["labels"], dtype=float)
        scores = np.asarray(record["scores"], dtype=float)
        if len(labels) != len(scores) or len(labels) == 0 or labels.min() == labels.max():
            raise ValueError(f"Invalid candidate record for user {user}")
        values["AUC"].append(float(roc_auc_score(labels, scores)))
        order = np.argsort(-scores)
        for k in (5, 10):
            top = labels[order[:k]]
            discount = 1 / np.log2(np.arange(2, len(top) + 2))
            ideal = (1 / np.log2(np.arange(2, min(int(labels.sum()), k) + 2))).sum()
            values[f"NDCG@{k}"].append(float((top * discount).sum() / ideal) if ideal else 0.0)
            values[f"Recall@{k}"].append(float(top.sum() / labels.sum()))
            values[f"Precision@{k}"].append(float(top.mean()))
            hits = 0.0; precision_sum = 0.0
            for rank, relevant in enumerate(top, 1):
                if relevant:
                    hits += 1
                    precision_sum += hits / rank
            values[f"MAP@{k}"].append(float(precision_sum / min(labels.sum(), k)))
    return {metric: float(np.mean(metric_values)) for metric, metric_values in values.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cph-predictions", type=Path, default=None,
                        help="Optional locked CPH prediction file; leaves the shared prediction directory untouched")
    args = parser.parse_args()
    loaded = {}
    reference_labels = None
    for model in MODELS:
        path = (args.cph_predictions if model == "CPH-CDR" and args.cph_predictions
                else args.predictions_dir / f"{model}.json")
        if not path.exists():
            raise FileNotFoundError(f"Missing frozen predictions: {path}")
        loaded[model] = json.loads(path.read_text(encoding="utf-8"))
        labels = {user: value["labels"] for user, value in loaded[model].items()}
        if reference_labels is None:
            reference_labels = labels
        elif labels != reference_labels:
            raise ValueError(f"Candidate labels differ for {model}; do not compare these metrics")
    results = {model: evaluate(records) for model, records in loaded.items()}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "five_model_common_protocol.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=("Model", *METRICS))
        writer.writeheader()
        for model in MODELS:
            writer.writerow({"Model": model, **results[model]})
    cph = results["CPH-CDR"]
    audit = {
        "protocol": "frozen shared candidates; CPH configuration locked by validation OOF before final test evaluation",
        "models": list(MODELS),
        "prediction_sources": {
            model: str(args.cph_predictions if model == "CPH-CDR" and args.cph_predictions
                       else args.predictions_dir / f"{model}.json")
            for model in MODELS
        },
        "cph_is_best_by_metric": {
            metric: cph[metric] >= max(result[metric] for result in results.values())
            for metric in METRICS
        },
        "metrics": results,
    }
    (args.output_dir / "dominance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
