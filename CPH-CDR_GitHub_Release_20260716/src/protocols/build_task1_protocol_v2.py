"""Build Task-1 protocol v2 with proxy/item-disjoint validation and test.

The two splits use disjoint target-user proxy pools and disjoint target-item
pools.  Candidate (item, label) pairs are shuffled before serialization.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "task1_protocol_v2"
SEED, N_QUERY, N_PROXY, N_POS, N_NEG = 20260716, 400, 5, 3, 12


def load_loader():
    matches = list(ROOT.glob("*兴趣传播算法.py"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one interest-propagation loader, found {matches}")
    path = matches[0]
    spec = importlib.util.spec_from_file_location("task1_protocol_v2_loader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    loader = module.AdaptedGraphDataLoader(module.config)
    loader.load_data()
    return loader


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "training_graph").mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    loader = load_loader()
    features = loader.get_node_features().detach().cpu().numpy()

    movie_users = {int(g): int(loader.reverse_mappings[g].removeprefix("movie_user_"))
                   for g in loader.movie_user_indices}
    movie_items = {int(g): int(loader.reverse_mappings[g].removeprefix("movie_item_"))
                   for g in loader.movie_item_indices}
    user_global = {raw: glob for glob, raw in movie_users.items()}
    item_global = {raw: glob for glob, raw in movie_items.items()}
    ratings = pd.read_csv(ROOT / "movies_10.csv", usecols=["user_id", "movie_id", "time"])
    ratings = ratings[(ratings.user_id.isin(user_global)) &
                      (ratings.movie_id.isin(item_global))].drop_duplicates(["user_id", "movie_id"])

    # Independent random item pools guarantee zero candidate/positive overlap.
    all_items = sorted(movie_items)
    shuffled_items = all_items.copy(); rng.shuffle(shuffled_items)
    midpoint = len(shuffled_items) // 2
    item_pools = {"validation": set(shuffled_items[:midpoint]),
                  "test": set(shuffled_items[midpoint:])}

    raw_histories = {}
    for raw_user, frame in ratings.groupby("user_id", sort=True):
        items = [item_global[int(item)] for item in frame.movie_id]
        if len(items) >= 6:
            raw_histories[user_global[int(raw_user)]] = items
    target_users = sorted(raw_histories)
    rng.shuffle(target_users)
    user_pools = {"validation": target_users[::2], "test": target_users[1::2]}

    target = {}
    eligible = {"validation": [], "test": []}
    for split in ("validation", "test"):
        for user in user_pools[split]:
            candidates = [item for item in raw_histories[user] if item in item_pools[split]]
            if not candidates:
                continue
            held = rng.choice(candidates)
            train = [item for item in raw_histories[user] if item != held]
            if len(train) >= 5:
                target[user] = {"split": split, "train": train, "heldout": held}
                eligible[split].append(user)

    profiles = {split: np.stack([features[target[user]["train"]].mean(axis=0)
                                 for user in eligible[split]])
                for split in ("validation", "test")}
    source = {}
    for user in loader.book_user_indices:
        node = loader.reverse_mappings[user]
        items = [loader.node_mappings[n] for n in loader.graph.neighbors(node)
                 if isinstance(n, str) and n.startswith("book_item_")]
        if items:
            source[int(user)] = items

    records = {"validation": [], "test": []}
    for source_user, source_items in sorted(source.items()):
        source_profile = features[source_items].mean(axis=0, keepdims=True)
        for split in ("validation", "test"):
            sim = cosine_similarity(source_profile, profiles[split])[0]
            indices = np.argsort(sim)[-N_PROXY:][::-1]
            proxies = [eligible[split][int(index)] for index in indices]
            weights = np.maximum(sim[indices], 0.0)
            if weights.sum() == 0:
                weights = np.ones(N_PROXY)
            votes = defaultdict(float)
            for proxy, weight in zip(proxies, weights):
                votes[target[proxy]["heldout"]] += float(weight)
            positives = [item for item, _ in sorted(votes.items(), key=lambda x: (-x[1], x[0]))[:N_POS]]
            seen = {item for proxy in proxies for item in target[proxy]["train"]}
            negative_pool = sorted(item_pools[split] - seen - set(positives))
            if len(positives) != N_POS or len(negative_pool) < N_NEG:
                continue
            pairs = [(item, 1) for item in positives]
            pairs += [(item, 0) for item in rng.sample(negative_pool, N_NEG)]
            rng.shuffle(pairs)
            records[split].append({
                "source_user_global": source_user,
                "proxy_user_globals": proxies,
                "proxy_weights": weights.tolist(),
                "candidate_items_global": [item for item, _ in pairs],
                "labels": [label for _, label in pairs],
            })

    common = sorted(set(row["source_user_global"] for row in records["validation"]) &
                    set(row["source_user_global"] for row in records["test"]))
    rng.shuffle(common)
    cohort = set(common[:N_QUERY])
    records = {split: [row for row in rows if row["source_user_global"] in cohort]
               for split, rows in records.items()}

    artifact = {
        "name": "task1-proxy-item-disjoint-shuffled-v2",
        "seed": SEED,
        "rules": {
            "proxy_split": "disjoint random target-user pools",
            "item_split": "disjoint random target-item pools for all candidates",
            "candidate_order": "seeded random permutation of item-label pairs",
            "training_graph": "all selected heldout target edges removed",
            "selection": "validation only; test frozen after protocol audit",
        },
        "target_interaction_split": target,
        "counts": {"queries": len(cohort), "candidates_per_query": N_POS + N_NEG,
                   "validation_proxy_users": len(eligible["validation"]),
                   "test_proxy_users": len(eligible["test"])},
        **records,
    }
    payload = json.dumps(artifact, ensure_ascii=False, separators=(",", ":"))
    (OUT / "protocol.json").write_text(payload, encoding="utf8")

    with (ROOT / "fixed_graph_data" / "semantic_graph.pkl").open("rb") as handle:
        graph = pickle.load(handle)
    removed = 0
    for user, split in target.items():
        user_node = loader.reverse_mappings[user]
        item_node = loader.reverse_mappings[split["heldout"]]
        if graph.has_edge(user_node, item_node):
            graph.remove_edge(user_node, item_node); removed += 1
    for path in (OUT / "semantic_graph_train_only.pkl", OUT / "training_graph" / "semantic_graph.pkl"):
        with path.open("wb") as handle:
            pickle.dump(graph, handle)

    audit = {
        "protocol_sha256": hashlib.sha256(payload.encode("utf8")).hexdigest(),
        "removed_target_holdout_edges": removed,
        "validation_queries": len(records["validation"]),
        "test_queries": len(records["test"]),
        **artifact["counts"],
    }
    (OUT / "build_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
