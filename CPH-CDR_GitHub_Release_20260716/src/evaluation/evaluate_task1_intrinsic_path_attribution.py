"""Intrinsic quantitative explanation audit for the locked Task-1 CPH-CDR ranker.

The validation-selected linear ranker is fitted on the complete validation split.
Its 40 inputs (20 raw evidence values and their 20 within-query ranks) are merged
into ten named evidence paths.  Standardized coefficient-times-feature terms are
additive in logit space, so the reported path attributions exactly reconstruct the
ranker's output rather than approximating it with a separate explainer.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src/models"))
from train_task1_cph_proxy_ranker import build_proxy_features, factories, rank_normalize


PROTOCOL = ROOT / "protocols/task1/protocol.json"
GRAPH = ROOT / "data/processed/task1/semantic_graph_train_only.pkl"
SELECTION = ROOT / "artifacts/model_selection/task1/validation_selection.json"
TEST_PRED = ROOT / "artifacts/predictions/task1/CPH-CDR.json"
OUT = ROOT / "results/explainability/task1"

# Indices refer to the 20 pre-rank-normalisation evidence dimensions.  The
# corresponding within-query rank dimensions (index + 20) join the same path.
PATHS = {
    "Community-semantic profile": [0, 6],
    "Semantic maximum": [1, 7],
    "Semantic Top-3": [2, 8],
    "Collaborative maximum": [3, 9],
    "Collaborative Top-3": [4, 10],
    "Direct proxy vote": [5, 11],
    "Item popularity": [12],
    "Source-item similarity": [13],
    "Semantic-collaborative interaction": [14, 15, 16, 17],
    "Popularity interaction": [18, 19],
}


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_inputs(graph, records):
    x, y, users, items = build_proxy_features(graph, records)
    x = rank_normalize(x, users)
    n = len(records)
    if x.shape != (n * 15, 40):
        raise ValueError(f"Expected {(n * 15, 40)}, got {x.shape}")
    return x, y, users, items, x.reshape(n, 15, 40)


def official_scores(path, records):
    data = json.loads(path.read_text(encoding="utf8")); rows = []
    for record in records:
        key = str(int(record["source_user_global"])); pred = data[key]
        if pred["labels"] != list(map(int, record["labels"])):
            raise ValueError(f"Label mismatch for query {key}")
        rows.append(np.asarray(pred["scores"], dtype=np.float64))
    return np.stack(rows)


def correlation_rows(a, b):
    out = []
    for x, y in zip(a, b):
        value = spearmanr(x, y).statistic
        out.append(0.0 if np.isnan(value) else float(value))
    return np.asarray(out)


def cosine(a, b):
    return np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def normalised_entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1) / math.log(p.shape[-1])


def bootstrap(values, seed, repeats=2000):
    values = np.asarray(values, dtype=np.float64); rng = np.random.default_rng(seed)
    means = [rng.choice(values, len(values), replace=True).mean() for _ in range(repeats)]
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def summary(values, seed):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "ci95_bootstrap": bootstrap(values, seed)}


def path_contributions(pipeline, x3):
    scaler, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    z = scaler.transform(x3.reshape(-1, x3.shape[-1]))
    feature_contrib = z * classifier.coef_[0][None, :]
    grouped = []
    for base_indices in PATHS.values():
        indices = base_indices + [i + 20 for i in base_indices]
        grouped.append(feature_contrib[:, indices].sum(axis=1))
    grouped = np.stack(grouped, axis=-1).reshape(x3.shape[0], x3.shape[1], len(PATHS))
    logits = grouped.sum(axis=-1) + float(classifier.intercept_[0])
    return logits, grouped, float(classifier.intercept_[0])


def supporting_profile(contrib):
    support = np.maximum(contrib, 0.0)
    total = support.sum(axis=-1, keepdims=True)
    fallback = np.abs(contrib); fallback /= fallback.sum(axis=-1, keepdims=True) + 1e-12
    return np.where(total > 1e-12, support / (total + 1e-12), fallback)


def evaluate(official, probabilities, logits, contrib, ks, seed):
    rng = np.random.default_rng(seed + 91)
    fidelity = correlation_rows(official, probabilities)
    shuffled_fidelity = correlation_rows(official, probabilities[rng.permutation(len(probabilities))])
    profile = supporting_profile(contrib); results = {}; per_query = []
    for k in ks:
        overlap = []; within = []; control = []; top1 = []; top3 = []; ent = []
        dominant_prob_drop = []; random_prob_drop = []; counts = np.zeros(len(PATHS), dtype=int)
        top_indices = [np.argsort(-official[q], kind="stable")[:k] for q in range(len(official))]
        query_profiles = np.stack([profile[q, idx].mean(axis=0) for q, idx in enumerate(top_indices)])
        shuffled_profiles = query_profiles[rng.permutation(len(query_profiles))]
        for q, idx in enumerate(top_indices):
            surrogate = np.argsort(-probabilities[q], kind="stable")[:k]
            overlap.append(len(set(idx) & set(surrogate)) / k)
            selected = profile[q, idx]
            within.append(float(cosine(selected, query_profiles[q][None, :]).mean()))
            control.append(float(cosine(selected, shuffled_profiles[q][None, :]).mean()))
            dominant = np.argmax(selected, axis=-1); counts += np.bincount(dominant, minlength=len(PATHS))
            ordered = np.sort(selected, axis=-1); top1.append(float(ordered[:, -1].mean()))
            top3.append(float(ordered[:, -3:].sum(axis=-1).mean())); ent.append(float(normalised_entropy(selected).mean()))
            rows = np.arange(len(idx)); selected_logits = logits[q, idx]
            dominant_c = np.maximum(contrib[q, idx][rows, dominant], 0.0)
            random_path = rng.integers(0, len(PATHS), size=len(idx))
            random_c = np.maximum(contrib[q, idx][rows, random_path], 0.0)
            dominant_prob_drop.append(float((expit(selected_logits) - expit(selected_logits - dominant_c)).mean()))
            random_prob_drop.append(float((expit(selected_logits) - expit(selected_logits - random_c)).mean()))
            per_query.append({
                "query_index": q, "K": k, "fidelity_spearman": fidelity[q],
                "topK_overlap": overlap[-1], "within_query_consistency": within[-1],
                "shuffled_query_control": control[-1], "consistency_gap": within[-1] - control[-1],
                "dominant_path_share": top1[-1], "top3_path_share": top3[-1],
                "path_entropy_normalized": ent[-1], "dominant_path_probability_drop": dominant_prob_drop[-1],
                "random_path_probability_drop": random_prob_drop[-1],
            })
        usage = counts / counts.sum()
        deletion_advantage = np.asarray(dominant_prob_drop) - np.asarray(random_prob_drop)
        results[str(k)] = {
            "queries": len(official), "fidelity_spearman": summary(fidelity, seed + k),
            "shuffled_query_fidelity": summary(shuffled_fidelity, seed + k + 1),
            "topK_overlap": summary(overlap, seed + k + 2),
            "within_query_consistency": summary(within, seed + k + 3),
            "shuffled_query_control": summary(control, seed + k + 4),
            "consistency_gap": summary(np.asarray(within) - np.asarray(control), seed + k + 5),
            "dominant_path_share": summary(top1, seed + k + 6), "top3_path_share": summary(top3, seed + k + 7),
            "path_entropy_normalized": summary(ent, seed + k + 8),
            "dominant_path_probability_drop": summary(dominant_prob_drop, seed + k + 9),
            "random_path_probability_drop": summary(random_prob_drop, seed + k + 10),
            "dominant_vs_random_deletion_advantage": summary(deletion_advantage, seed + k + 11),
            "path_usage": {"active_paths": int(np.count_nonzero(counts)), "distribution": usage.tolist(),
                           "largest_share": float(usage.max()), "entropy_normalized": float(normalised_entropy(usage[None, :])[0])},
        }
    return results, per_query


def main():
    p = argparse.ArgumentParser(); p.add_argument("--seed", type=int, default=20260716)
    p.add_argument("--ks", nargs="+", type=int, default=[5, 10, 15]); p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    if any(k < 1 or k > 15 for k in args.ks): raise ValueError("K must be in 1..15 because each query has 15 candidates")
    set_seed(args.seed); protocol = json.loads(PROTOCOL.read_text(encoding="utf8"))
    selection = json.loads(SELECTION.read_text(encoding="utf8")); selected = selection["selected_model"]
    if selected != "logistic_C0.2": raise ValueError(f"This intrinsic decomposition requires the locked linear model, got {selected}")
    with GRAPH.open("rb") as handle: graph = pickle.load(handle)
    xv, yv, _, _, _ = grouped_inputs(graph, protocol["validation"])
    _, _, _, _, xt3 = grouped_inputs(graph, protocol["test"])
    model = factories()[selected](); model.fit(xv, yv)
    probability = model.predict_proba(xt3.reshape(-1, 40))[:, 1].reshape(len(xt3), 15)
    official = official_scores(TEST_PRED, protocol["test"])
    logits, contrib, intercept = path_contributions(model, xt3)
    reconstructed = expit(logits)
    reconstruction_error = float(np.max(np.abs(reconstructed - probability)))
    accepted_score_fidelity = float(correlation_rows(official, probability).mean())
    accepted_probability_max_abs_error = float(np.max(np.abs(official - probability)))
    results, per_query = evaluate(official, probability, logits, contrib, args.ks, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    table = []
    for k in args.ks:
        r = results[str(k)]
        table.append({
            "K": k, "queries": r["queries"], "fidelity_spearman": r["fidelity_spearman"]["mean"],
            "shuffled_fidelity": r["shuffled_query_fidelity"]["mean"], "topK_overlap": r["topK_overlap"]["mean"],
            "within_query_consistency": r["within_query_consistency"]["mean"],
            "shuffled_consistency": r["shuffled_query_control"]["mean"], "consistency_gap": r["consistency_gap"]["mean"],
            "dominant_path_share_percent": 100 * r["dominant_path_share"]["mean"],
            "top3_path_share_percent": 100 * r["top3_path_share"]["mean"],
            "path_entropy_normalized": r["path_entropy_normalized"]["mean"],
            "dominant_path_probability_drop": r["dominant_path_probability_drop"]["mean"],
            "random_path_probability_drop": r["random_path_probability_drop"]["mean"],
            "dominant_vs_random_deletion_advantage": r["dominant_vs_random_deletion_advantage"]["mean"],
            "active_paths": r["path_usage"]["active_paths"], "largest_usage_percent": 100 * r["path_usage"]["largest_share"],
            "usage_entropy_normalized": r["path_usage"]["entropy_normalized"],
        })
    with (args.output / "table8_intrinsic_explainability.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    with (args.output / "per_query_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_query[0])); writer.writeheader(); writer.writerows(per_query)
    payload = {
        "status": "validation_locked_intrinsic_attribution_frozen_test", "test_labels_used": False,
        "selected_model": selected, "test_queries": len(official), "candidates_per_query": 15,
        "path_names": list(PATHS), "path_base_feature_indices": PATHS, "intercept": intercept,
        "exact_probability_reconstruction_max_abs_error": reconstruction_error,
        "accepted_prediction_rank_fidelity": accepted_score_fidelity,
        "accepted_prediction_probability_max_abs_error": accepted_probability_max_abs_error,
        "protocol_sha256": sha256(PROTOCOL), "graph_sha256": sha256(GRAPH),
        "selection_sha256": sha256(SELECTION), "test_predictions_sha256": sha256(TEST_PRED),
        "results_by_K": results, "table8": table,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"reconstruction_error": reconstruction_error, "accepted_score_fidelity": accepted_score_fidelity,
                      "accepted_probability_max_abs_error": accepted_probability_max_abs_error,
                      "table8": table}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
