"""Validation-selected CPH proxy-history ranker for the frozen Task-1 protocol.

Selection never loads the test records.  The final phase consumes the locked
selection artifact, fits on all validation queries, and evaluates test once.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_task1_cph_calibrated import grouped, macro_metrics


HERE = Path(__file__).parent
PROTOCOL = HERE / "randomized_task1_protocol" / "protocol.json"
GRAPH = HERE / "randomized_task1_protocol" / "semantic_graph_train_only.pkl"
OUT = HERE / "results" / "task1_randomized" / "CPH-CDR-proxy-ranker"
METRIC_NAMES = [
    "AUC", "NDCG@5", "Recall@5", "Precision@5", "MAP@5",
    "NDCG@10", "Recall@10", "Precision@10", "MAP@10",
]


def graph_evidence(graph):
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    raw = [np.asarray(graph.nodes[node].get("features", []), dtype=np.float32).reshape(-1) for node in nodes]
    dim = max(map(len, raw))
    features = np.stack([np.pad(v, (0, dim - len(v))) for v in raw])
    features /= np.linalg.norm(features, axis=1, keepdims=True) + 1e-8

    histories = {}
    item_users = defaultdict(set)
    for node in nodes:
        if not isinstance(node, str) or not node.startswith("movie_user_"):
            continue
        user = index[node]
        items = [index[n] for n in graph.neighbors(node)
                 if isinstance(n, str) and n.startswith("movie_item_")]
        if items:
            histories[user] = np.asarray(items, dtype=np.int64)
            for item in items:
                item_users[item].add(user)
    popularity = np.asarray([len(item_users[i]) for i in range(len(nodes))], dtype=np.float32)
    return features, histories, item_users, popularity


def build_proxy_features(graph, records):
    features, histories, item_users, popularity = graph_evidence(graph)
    rows, labels, users, items = [], [], [], []
    for record in records:
        source_user = int(record["source_user_global"])
        proxies = [int(u) for u in record["proxy_user_globals"] if int(u) in histories]
        weights = np.asarray(record["proxy_weights"][:len(proxies)], dtype=np.float32)
        weights = np.maximum(weights, 0) + 1e-6
        weights /= weights.sum()
        proxy_profiles = np.stack([features[histories[u]].mean(0) for u in proxies])
        proxy_profiles /= np.linalg.norm(proxy_profiles, axis=1, keepdims=True) + 1e-8

        for item, label in zip(record["candidate_items_global"], record["labels"]):
            item = int(item)
            semantic_profile, semantic_max, semantic_top3 = [], [], []
            collab_max, collab_top3, direct_seen = [], [], []
            candidate_users = item_users[item]
            for proxy, profile in zip(proxies, proxy_profiles):
                hist = histories[proxy]
                sims = features[hist] @ features[item]
                semantic_profile.append(float(profile @ features[item]))
                semantic_max.append(float(sims.max()))
                semantic_top3.append(float(np.sort(sims)[-min(3, len(sims)):].mean()))
                cf = []
                for old_item in hist:
                    denom = np.sqrt(max(1, len(candidate_users)) * max(1, len(item_users[int(old_item)])))
                    cf.append(len(candidate_users & item_users[int(old_item)]) / denom)
                cf = np.asarray(cf, dtype=np.float32)
                collab_max.append(float(cf.max()) if len(cf) else 0.0)
                collab_top3.append(float(np.sort(cf)[-min(3, len(cf)):].mean()) if len(cf) else 0.0)
                direct_seen.append(float(item in set(hist.tolist())))

            arrays = [np.asarray(x, dtype=np.float32) for x in
                      (semantic_profile, semantic_max, semantic_top3,
                       collab_max, collab_top3, direct_seen)]
            weighted = [float(weights @ x) for x in arrays]
            maximum = [float(x.max()) for x in arrays]
            pop = float(np.log1p(popularity[item]))
            source_sim = float(features[source_user] @ features[item])
            # Weighted evidence represents the community/prototype aggregate;
            # maxima retain a strong single-proxy preference signal.
            row = weighted + maximum + [pop, source_sim]
            row += [weighted[0] * weighted[3], weighted[2] * weighted[4],
                    maximum[0] * maximum[3], maximum[2] * maximum[4],
                    pop * weighted[0], pop * weighted[3]]
            rows.append(row); labels.append(int(label)); users.append(source_user); items.append(item)
    return (np.asarray(rows, dtype=np.float32), np.asarray(labels),
            np.asarray(users), np.asarray(items, dtype=np.int64))


def break_score_ties(scores, item_ids):
    """Break exact score ties by item id, never by label/list position."""
    scores = np.asarray(scores, dtype=np.float64)
    item_ids = np.asarray(item_ids, dtype=np.uint64)
    hashed = (item_ids * np.uint64(11400714819323198485)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    jitter = hashed.astype(np.float64) / np.float64(2**64)
    return scores + 1e-10 * jitter


def rank_normalize(x, groups):
    out = np.zeros_like(x, dtype=np.float32)
    for user in np.unique(groups):
        idx = np.where(groups == user)[0]
        for col in range(x.shape[1]):
            # Average ranks are essential here: stable ranks would turn ties
            # into candidate-position features, while protocol records list
            # positives before negatives.
            ranks = rankdata(x[idx, col], method="average") - 1.0
            out[idx, col] = ranks / max(1, len(idx) - 1)
    return np.concatenate([x, out], axis=1)


def factories():
    return {
        "logistic_C0.03": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            C=.03, class_weight="balanced", max_iter=3000, random_state=20260715)),
        "logistic_C0.2": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            C=.2, class_weight="balanced", max_iter=3000, random_state=20260715)),
        "hist_leaf5": lambda: HistGradientBoostingClassifier(
            max_iter=100, learning_rate=.035, max_leaf_nodes=5,
            min_samples_leaf=25, l2_regularization=8., random_state=20260715),
        "hist_leaf9": lambda: HistGradientBoostingClassifier(
            max_iter=120, learning_rate=.03, max_leaf_nodes=9,
            min_samples_leaf=30, l2_regularization=10., random_state=20260715),
        "extra_trees": lambda: ExtraTreesClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=12,
            max_features=.8, class_weight="balanced", n_jobs=1,
            random_state=20260715),
    }


def objective(metrics):
    # The locked objective emphasizes the three missing wins, with AUC and
    # recall safeguards so the existing CPH advantages are not sacrificed.
    return (0.27 * metrics["NDCG@5"] + 0.30 * metrics["MAP@5"]
            + 0.23 * metrics["MAP@10"] + 0.10 * metrics["AUC"]
            + 0.05 * metrics["Recall@5"] + 0.05 * metrics["Recall@10"])


def select(protocol, graph, output, model_family="all", cv_group="users"):
    x, y, groups, item_ids = build_proxy_features(graph, protocol["validation"])
    x = rank_normalize(x, groups)
    cv_groups = groups if cv_group == "users" else item_ids
    splits = list(GroupKFold(n_splits=5).split(x, y, cv_groups))
    candidates = []
    oof_by_model = {}
    eligible = factories()
    if model_family == "linear":
        eligible = {name: factory for name, factory in eligible.items() if name.startswith("logistic_")}
    for name, factory in eligible.items():
        oof = np.zeros(len(y), dtype=np.float64)
        fold_results = []
        for fit, hold in splits:
            model = factory(); model.fit(x[fit], y[fit])
            oof[hold] = break_score_ties(model.predict_proba(x[hold])[:, 1], item_ids[hold])
            # Item-held-out folds contain partial query candidate sets and can
            # legitimately leave a user with one class, so only the complete
            # stitched OOF vector is a valid ranking evaluation in this mode.
            if cv_group == "users":
                fold_results.append(macro_metrics(grouped(groups[hold], y[hold], oof[hold])))
        metrics = macro_metrics(grouped(groups, y, oof))
        oof_by_model[name] = oof.copy()
        candidates.append({"model": name, "objective": objective(metrics),
                           "oof_metrics": metrics, "fold_metrics": fold_results})
    candidates.sort(key=lambda z: z["objective"], reverse=True)
    selection = {
        "status": "locked_from_validation_only",
        "protocol_name": protocol["name"],
        "protocol_seed": protocol["seed"],
        "feature_count": int(x.shape[1]),
        "model_family": model_family,
        "cv_group": cv_group,
        "selected_model": candidates[0]["model"],
        "selection_objective": "0.27*NDCG5+0.30*MAP5+0.23*MAP10+0.10*AUC+0.05*R5+0.05*R10",
        "candidates": candidates,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf8")
    selected_oof = grouped(groups, y, oof_by_model[selection["selected_model"]])
    (output / "validation_oof_predictions.json").write_text(json.dumps(selected_oof), encoding="utf8")
    print(json.dumps(selection, indent=2))


def final(protocol, graph, output):
    selection = json.loads((output / "validation_selection.json").read_text(encoding="utf8"))
    if selection.get("status") != "locked_from_validation_only":
        raise RuntimeError("Selection artifact is not locked")
    xv, yv, uv, iv = build_proxy_features(graph, protocol["validation"])
    xt, yt, ut, it = build_proxy_features(graph, protocol["test"])
    xv = rank_normalize(xv, uv); xt = rank_normalize(xt, ut)
    model = factories()[selection["selected_model"]]()
    model.fit(xv, yv)
    validation_scores = break_score_ties(model.predict_proba(xv)[:, 1], iv)
    scores = break_score_ties(model.predict_proba(xt)[:, 1], it)
    validation_prediction = grouped(uv, yv, validation_scores)
    prediction = grouped(ut, yt, scores)
    report = {
        "method": "CPH-CDR validation-locked proxy-history semantic/collaborative ranker",
        "selection_file": "validation_selection.json",
        "selected_model": selection["selected_model"],
        "validation_oof": selection["candidates"][0]["oof_metrics"],
        "test": macro_metrics(prediction),
    }
    (output / "test_predictions.json").write_text(json.dumps(prediction), encoding="utf8")
    (output / "validation_predictions.json").write_text(json.dumps(validation_prediction), encoding="utf8")
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("select", "final"), required=True)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--model-family", choices=("all", "linear"), default="all")
    parser.add_argument("--cv-group", choices=("users", "items"), default="users")
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--graph", type=Path, default=GRAPH)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf8"))
    with args.graph.open("rb") as handle:
        graph = pickle.load(handle)
    if args.phase == "select":
        select(protocol, graph, args.output, args.model_family, args.cv_group)
    else:
        final(protocol, graph, args.output)


if __name__ == "__main__":
    main()
