"""Build leakage-resistant, validation/test-disjoint protocols for Task 2/3."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import cosine_similarity


HERE = Path(__file__).resolve().parent
CONFIGS = {
    "task2": {"source": HERE.parent / "第二推荐实验", "seed": 20260717,
              "domain": "Toys_and_Games -> Video_Games"},
    "task3": {"source": HERE.parent / "第三推荐实验", "seed": 20260718,
              "domain": "CDs_and_Vinyl -> Musical_Instruments"},
}
N_QUERY, N_PROXY, N_POS, N_NEG = 400, 5, 3, 12


def padded_features(graph):
    nodes = list(graph.nodes())
    raw = [np.asarray(graph.nodes[n].get("features", []), dtype=np.float32).reshape(-1) for n in nodes]
    dim = max((len(x) for x in raw), default=1)
    return nodes, np.stack([np.pad(x, (0, dim - len(x))) for x in raw])


def interaction_histories(graph, nodes):
    index = {node: i for i, node in enumerate(nodes)}
    source, target = defaultdict(list), defaultdict(list)
    for left, right, attrs in graph.edges(data=True):
        if attrs.get("type") != "interaction":
            continue
        pairs = ((left, right), (right, left))
        for user, item in pairs:
            if user.startswith("book_user_") and item.startswith("book_item_"):
                source[index[user]].append(index[item]); break
            if user.startswith("movie_user_") and item.startswith("movie_item_"):
                target[index[user]].append(index[item]); break
    return {u: sorted(set(items)) for u, items in source.items()}, \
           {u: sorted(set(items)) for u, items in target.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=CONFIGS)
    parser.add_argument("--version", choices=("v2", "v3"), default="v2")
    args = parser.parse_args()
    cfg = CONFIGS[args.task]
    seed = cfg["seed"] if args.version == "v2" else cfg["seed"] + 100
    out = HERE / f"{args.task}_protocol_{args.version}"
    train_dir = out / "training_graph"
    train_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    graph_path = cfg["source"] / "fixed_graph_data" / "semantic_graph.pkl"
    with graph_path.open("rb") as handle:
        graph = pickle.load(handle)
    nodes, features = padded_features(graph)
    source_histories, target_histories = interaction_histories(graph, nodes)
    all_target_items = sorted(i for i, node in enumerate(nodes) if node.startswith("movie_item_"))
    if args.version == "v2":
        rng.shuffle(all_target_items)
        midpoint = len(all_target_items) // 2
        item_pools = {"validation": set(all_target_items[:midpoint]),
                      "test": set(all_target_items[midpoint:])}
    else:
        # Stratify both halves by semantic cluster and interaction popularity.
        item_matrix = features[all_target_items]
        item_matrix = item_matrix / (np.linalg.norm(item_matrix, axis=1, keepdims=True) + 1e-8)
        clusters = MiniBatchKMeans(n_clusters=24, random_state=seed, batch_size=256,
                                   n_init=5).fit_predict(item_matrix)
        popularity = {item: 0 for item in all_target_items}
        for items in target_histories.values():
            for item in items: popularity[item] = popularity.get(item, 0) + 1
        pop_values = np.asarray([popularity[i] for i in all_target_items])
        cuts = np.quantile(pop_values, [.25, .5, .75])
        strata = defaultdict(list)
        for item, cluster, pop in zip(all_target_items, clusters, pop_values):
            strata[(int(cluster), int(np.searchsorted(cuts, pop, side="right")))].append(item)
        halves = {"validation": set(), "test": set()}
        for key in sorted(strata):
            values = strata[key]; rng.shuffle(values)
            halves["validation"].update(values[::2]); halves["test"].update(values[1::2])
        item_pools = halves

    target_users = sorted(u for u, items in target_histories.items() if len(items) >= 6)
    if args.version == "v2":
        rng.shuffle(target_users)
        user_pools = {"validation": target_users[::2], "test": target_users[1::2]}
    else:
        # Balance target-user activity across the two proxy pools.
        user_pools = {"validation": [], "test": []}
        by_degree = defaultdict(list)
        for user in target_users: by_degree[min(len(target_histories[user]) // 5, 9)].append(user)
        for degree in sorted(by_degree):
            values = by_degree[degree]; rng.shuffle(values)
            user_pools["validation"].extend(values[::2]); user_pools["test"].extend(values[1::2])
    target, eligible = {}, {"validation": [], "test": []}
    for split in ("validation", "test"):
        for user in user_pools[split]:
            candidates = [item for item in target_histories[user] if item in item_pools[split]]
            if not candidates:
                continue
            heldout = rng.choice(candidates)
            train = [item for item in target_histories[user] if item != heldout]
            if len(train) >= 5:
                target[user] = {"split": split, "train": train, "heldout": heldout}
                eligible[split].append(user)
    profiles = {split: np.stack([features[target[u]["train"]].mean(0) for u in eligible[split]])
                for split in ("validation", "test")}

    records = {"validation": [], "test": []}
    for source_user, source_items in sorted(source_histories.items()):
        source_profile = features[source_items].mean(0, keepdims=True)
        for split in ("validation", "test"):
            similarities = cosine_similarity(source_profile, profiles[split])[0]
            selected = np.argsort(similarities)[-N_PROXY:][::-1]
            proxies = [eligible[split][int(i)] for i in selected]
            weights = np.maximum(similarities[selected], 0.0)
            if weights.sum() == 0:
                weights = np.ones(N_PROXY)
            votes = defaultdict(float)
            for proxy, weight in zip(proxies, weights):
                votes[target[proxy]["heldout"]] += float(weight)
            positives = [item for item, _ in sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:N_POS]]
            seen = {item for proxy in proxies for item in target[proxy]["train"]}
            negatives = sorted(item_pools[split] - seen - set(positives))
            if len(positives) != N_POS or len(negatives) < N_NEG:
                continue
            pairs = [(item, 1) for item in positives] + [(item, 0) for item in rng.sample(negatives, N_NEG)]
            rng.shuffle(pairs)
            records[split].append({
                "source_user_global": source_user,
                "proxy_user_globals": proxies,
                "proxy_weights": weights.tolist(),
                "candidate_items_global": [item for item, _ in pairs],
                "labels": [label for _, label in pairs],
            })

    common = sorted(set(r["source_user_global"] for r in records["validation"]) &
                    set(r["source_user_global"] for r in records["test"]))
    rng.shuffle(common)
    cohort = set(common[:min(N_QUERY, len(common))])
    records = {split: [r for r in rows if r["source_user_global"] in cohort]
               for split, rows in records.items()}
    artifact = {
        "name": f"{args.task}-proxy-item-disjoint-stratified-{args.version}",
        "task": args.task, "domain": cfg["domain"], "seed": seed,
        "rules": {
            "proxy_split": "disjoint random target-user pools",
            "item_split": ("disjoint random target-item pools for all candidates" if args.version == "v2"
                           else "disjoint semantic-cluster and popularity-stratified target-item pools"),
            "candidate_order": "seeded random permutation of item-label pairs",
            "training_graph": "all selected target holdout edges removed",
            "selection": "validation only; test frozen after integrity audit",
        },
        "target_interaction_split": target,
        "counts": {"queries": len(cohort), "candidates_per_query": N_POS + N_NEG,
                   "validation_proxy_users": len(eligible["validation"]),
                   "test_proxy_users": len(eligible["test"])},
        **records,
    }
    payload = json.dumps(artifact, ensure_ascii=False, separators=(",", ":"))
    (out / "protocol.json").write_text(payload, encoding="utf8")

    removed = 0
    for user, record in target.items():
        if graph.has_edge(nodes[user], nodes[record["heldout"]]):
            graph.remove_edge(nodes[user], nodes[record["heldout"]]); removed += 1
    for path in (out / "semantic_graph_train_only.pkl", train_dir / "semantic_graph.pkl"):
        with path.open("wb") as handle:
            pickle.dump(graph, handle)
    audit = {"protocol_sha256": hashlib.sha256(payload.encode()).hexdigest(),
             "source_graph": str(graph_path), "removed_target_holdout_edges": removed,
             "validation_queries": len(records["validation"]), "test_queries": len(records["test"]),
             **artifact["counts"]}
    (out / "build_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
