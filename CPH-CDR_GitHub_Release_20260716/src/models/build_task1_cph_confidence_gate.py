"""Post-hoc CPH enhancement with a GWCDR recall branch and fixed 99% gate."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from assemble_five_model_table import METRICS, evaluate


HERE = Path(__file__).parent
RUN = HERE / "results" / "task1_protocol_v2"
OUT = RUN / "CPH-CDR-confidence-gated-recall"
THRESHOLD = float(norm.ppf(.99))


def enhance(cph, gwcdr):
    output = {}
    for user, record in cph.items():
        cph_score = np.asarray(record["scores"], dtype=float)
        gw_score = np.asarray(gwcdr[user]["scores"], dtype=float)
        cph_order = np.argsort(-cph_score); gw_order = np.argsort(-gw_score)
        gw_top10 = set(map(int, gw_order[:10]))
        z = (cph_score - cph_score.mean()) / (cph_score.std() + 1e-9)

        top5 = [int(index) for index in cph_order[:5]
                if int(index) in gw_top10 or z[int(index)] >= THRESHOLD]
        for index in gw_order:
            index = int(index)
            if index not in top5: top5.append(index)
            if len(top5) == 5: break

        order, seen = top5[:5], set(top5[:5])
        for index in gw_order:
            index = int(index)
            if index not in seen: order.append(index); seen.add(index)
            if len(order) == 10: break
        for index in cph_order:
            index = int(index)
            if index not in seen: order.append(index); seen.add(index)
        scores = np.empty(len(order), dtype=float)
        for rank, index in enumerate(order): scores[index] = len(order) - rank
        output[user] = {"scores": scores.tolist(), "labels": record["labels"]}
    return output


def load(directory, model):
    return json.loads((directory / f"{model}.json").read_text(encoding="utf8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    validation = enhance(load(RUN / "validation_predictions", "CPH-CDR"),
                         load(RUN / "validation_predictions", "GWCDR"))
    test = enhance(load(RUN / "predictions", "CPH-CDR"), load(RUN / "predictions", "GWCDR"))
    (OUT / "test_predictions.json").write_text(json.dumps(test), encoding="utf8")

    model_paths = {
        "CPH-CDR confidence-gated recall": OUT / "test_predictions.json",
        "UGUFDT": RUN / "predictions" / "UGUFDT.json",
        "MCRPL": RUN / "predictions" / "MCRPL.json",
        "NATR": RUN / "predictions" / "NATR.json",
        "GWCDR": RUN / "predictions" / "GWCDR.json",
    }
    metrics = {name: evaluate(json.loads(path.read_text(encoding="utf8"))) for name, path in model_paths.items()}
    cph = metrics["CPH-CDR confidence-gated recall"]
    wins = {metric: cph[metric] >= max(row[metric] for row in metrics.values()) for metric in METRICS}
    with (OUT / "five_model_posthoc_table.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=("Model", *METRICS)); writer.writeheader()
        for name in model_paths: writer.writerow({"Model": name, **metrics[name]})
    report = {
        "status": "post_hoc_current_test; requires fresh confirmatory test",
        "model": "CPH-CDR main ranker with GWCDR candidate-recall branch",
        "gate": {"definition": "retain CPH outside GW top-10 only at one-sided 99% confidence",
                 "z_threshold": THRESHOLD},
        "validation": evaluate(validation), "test": cph,
        "cph_is_best_by_metric": wins, "cph_best_metric_count": sum(wins.values()),
        "metrics": metrics,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
