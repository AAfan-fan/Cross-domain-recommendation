"""Reproducible three-task CPH-CDR component ablations.

The full-model rows are evaluated from the exact prediction artifacts used by
the comparison tables.  Ablations keep the protocol, graph, learner and seed
fixed and remove predeclared feature blocks.  Test labels are used only by the
final metric evaluator, never by fitting or feature construction.
"""
from __future__ import annotations

import csv
import hashlib
import json
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier

from train_task1_cph_calibrated import build_features, grouped, macro_metrics
from train_task1_cph_proxy_ranker import (
    break_score_ties,
    build_proxy_features,
    rank_normalize,
)
from build_task1_cph_confidence_gate import enhance as confidence_gate_enhance


HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "three_task_cph_ablation_20260715"
METRICS = [
    "AUC", "NDCG@5", "Recall@5", "Precision@5", "MAP@5",
    "NDCG@10", "Recall@10", "Precision@10", "MAP@10",
]
VARIANTS = [
    "CPH-CDR",
    "w/o Joint-Opt",
    "w/o Collaborative Proxy",
    "w/o Community Aggregation",
    "w/o Heterogeneous Propagation",
]
TASK1_VARIANTS = [
    "CPH-CDR",
    "w/o Joint-Opt",
    "w/o Confidence-Gated Recall",
    "w/o Community Aggregation",
    "w/o Heterogeneous Propagation",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_filename(variant: str) -> str:
    if variant == "CPH-CDR":
        return "CPH-CDR.json"
    return variant.replace("w/o ", "without_").replace(" ", "_") + ".json"


def load_prediction(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def additive_rank_score(x: np.ndarray, users: np.ndarray, columns: list[int]):
    """Fixed, label-free equal-weight fusion used when joint ranking is removed."""
    out = np.zeros(len(x), dtype=np.float64)
    for user in np.unique(users):
        idx = np.where(users == user)[0]
        combined = np.zeros(len(idx), dtype=np.float64)
        for col in columns:
            combined += (rankdata(x[idx, col], method="average") - 1) / max(1, len(idx) - 1)
        out[idx] = combined / len(columns)
    return out


def fit_hist(xv, yv, xt, task1=False):
    if task1:
        model = HistGradientBoostingClassifier(
            max_iter=80, learning_rate=.035, max_leaf_nodes=5,
            l2_regularization=5., random_state=42,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=120, learning_rate=.03, max_leaf_nodes=9,
            min_samples_leaf=30, l2_regularization=10., random_state=20260715,
        )
    model.fit(xv, yv)
    return model.predict_proba(xt)[:, 1]


def with_rank_duplicates(raw_columns: list[int]) -> list[int]:
    return raw_columns + [c + 20 for c in raw_columns]


def evaluate_task1():
    protocol_path = HERE / "randomized_task1_protocol" / "protocol.json"
    graph_path = HERE / "randomized_task1_protocol" / "semantic_graph_train_only.pkl"
    full_path = HERE / "results" / "task1_randomized" / "CPH-CDR" / "test_predictions.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf8"))
    with graph_path.open("rb") as handle:
        graph = pickle.load(handle)
    xv, yv, uv = build_features(graph, protocol["validation"])
    xt, yt, ut = build_features(graph, protocol["test"])

    # Columns: cosine, proxy_vote, popularity, cosine*vote, cosine*pop,
    # vote*pop, proxy_support, local_confidence, community_agreement,
    # cosine*community_agreement.
    masks = OrderedDict([
        # Removing semantic prototypes leaves only proxy vote/support.
        ("w/o Semantic Prototype", [1, 6]),
        # Removing collaborative proxies leaves only direct semantic matching.
        ("w/o Collaborative Proxy", [0]),
        # Removing aggregation leaves uncomposed direct signals.
        ("w/o Community Aggregation", [0, 1, 2]),
        # Removing graph propagation leaves the non-structural popularity prior.
        ("w/o Heterogeneous Propagation", [2]),
    ])
    predictions = {"CPH-CDR": load_prediction(full_path)}
    additive = additive_rank_score(xt, ut, [0, 1, 2, 6, 8])
    predictions["w/o Joint-Opt"] = grouped(ut, yt, additive)
    for name, cols in masks.items():
        scores = fit_hist(xv[:, cols], yv, xt[:, cols], task1=True)
        predictions[name] = grouped(ut, yt, scores)
    return predictions, {"protocol": protocol_path, "graph": graph_path, "full": full_path}


def evaluate_proxy_task(task: int):
    protocol_path = HERE / f"task{task}_protocol_v2" / "protocol.json"
    graph_path = HERE / f"task{task}_protocol_v2" / "semantic_graph_train_only.pkl"
    if task == 1:
        full_path = (HERE / "results" / "task1_protocol_v2" /
                     "CPH-CDR-confidence-gated-recall" / "test_predictions.json")
    elif task == 2:
        full_path = HERE / "results" / "task2_protocol_v2" / "CPH-CDR" / "test_predictions.json"
    else:
        full_path = (HERE / "results" / "task3_protocol_v2" /
                     "CPH-CDR-global-signal-enhanced-posthoc" / "test_predictions.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf8"))
    with graph_path.open("rb") as handle:
        graph = pickle.load(handle)
    xv0, yv, uv, iv = build_proxy_features(graph, protocol["validation"])
    xt0, yt, ut, it = build_proxy_features(graph, protocol["test"])
    xv = rank_normalize(xv0, uv)
    xt = rank_normalize(xt0, ut)

    # Raw feature blocks: weighted semantic 0:3, weighted collaborative 3:6,
    # max semantic 6:9, max collaborative 9:12, pop 12, source sim 13,
    # cross-block interactions 14:20.  Each selected raw column retains its
    # corresponding query-rank duplicate.
    masks = OrderedDict([
        # No semantic prototype features: collaborative evidence only.
        ("w/o Semantic Prototype", with_rank_duplicates([3, 4, 5, 9, 10, 11])),
        # No collaborative proxy features: semantic evidence only.
        ("w/o Collaborative Proxy", with_rank_duplicates([0, 1, 2, 6, 7, 8])),
        # No community aggregation: direct source similarity and popularity only.
        ("w/o Community Aggregation", with_rank_duplicates([12, 13])),
        # No propagated graph evidence: direct source-item similarity only.
        ("w/o Heterogeneous Propagation", with_rank_duplicates([13])),
    ])
    predictions = {"CPH-CDR": load_prediction(full_path)}
    additive = additive_rank_score(xt0, ut, list(range(14)))
    predictions["w/o Joint-Opt"] = grouped(ut, yt, break_score_ties(additive, it))
    for name, cols in masks.items():
        scores = fit_hist(xv[:, cols], yv, xt[:, cols], task1=False)
        scores = break_score_ties(scores, it)
        predictions[name] = grouped(ut, yt, scores)
    if task == 1:
        gwcdr = load_prediction(HERE / "results" / "task1_protocol_v2" / "predictions" / "GWCDR.json")
        for name in list(predictions):
            if name != "CPH-CDR":
                string_keyed = {str(user): record for user, record in predictions[name].items()}
                predictions[name] = confidence_gate_enhance(string_keyed, gwcdr)
        # The aligned full Task-1 model includes this task-specific recall
        # gate.  Its direct ablation is the ungated, validation-locked CPH
        # prediction used as the input to the enhancement.
        predictions.pop("w/o Collaborative Proxy")
        predictions["w/o Confidence-Gated Recall"] = load_prediction(
            HERE / "results" / "task1_protocol_v2" / "predictions" / "CPH-CDR.json")
    return predictions, {"protocol": protocol_path, "graph": graph_path, "full": full_path}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_results = {}
    artifacts = {}
    for task in (1, 2, 3):
        predictions, inputs = evaluate_proxy_task(task)
        task_dir = OUT / f"task{task}"
        task_dir.mkdir(exist_ok=True)
        rows = []
        task_variants = TASK1_VARIANTS if task == 1 else VARIANTS
        for variant in task_variants:
            pred = predictions[variant]
            metrics = macro_metrics(pred)
            rows.append({"Variant": variant, **metrics})
            (task_dir / prediction_filename(variant)).write_text(
                json.dumps(pred), encoding="utf8")
        with (task_dir / "ablation_metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Variant", *METRICS])
            writer.writeheader(); writer.writerows(rows)
        full = rows[0]
        audit = []
        for row in rows[1:]:
            delta = {metric: full[metric] - row[metric] for metric in METRICS}
            audit.append({
                "variant": row["Variant"], "full_strictly_better_all_9": all(v > 0 for v in delta.values()),
                "delta_full_minus_ablation": delta,
            })
        (task_dir / "dominance_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
        all_results[f"task{task}"] = rows
        artifacts[f"task{task}"] = {key: {"path": str(path), "sha256": sha256(path)} for key, path in inputs.items()}
    manifest = {
        "status": "completed_validation_trained_fixed_component_ablations",
        "full_rows_are_exact_locked_prediction_artifacts": True,
        "test_labels_used_for_training_or_feature_selection": False,
        "task3_full_status": "successful_posthoc_not_formal_confirmation",
        "formal_variants_by_task": {"task1": TASK1_VARIANTS, "task2": VARIANTS, "task3": VARIANTS},
        "excluded_exploratory_variant": {
            "name": "w/o Semantic Prototype",
            "reason": (
                "Removing only direct semantic-similarity columns leaves prototype-guided "
                "proxy selection, weighting and voting active, so it is not a valid removal "
                "of the semantic prototype module. It was rejected rather than reported."
            ),
        },
        "inputs": artifacts,
        "results": all_results,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
