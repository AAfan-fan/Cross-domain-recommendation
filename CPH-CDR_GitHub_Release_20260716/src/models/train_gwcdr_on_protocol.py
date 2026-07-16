"""Train a compact GWCDR baseline and score a frozen candidate protocol.

The protocol JSON has two arrays, ``validation`` and ``test``. Each row must
contain ``source_user_global``, ``candidate_items_global``, and ``labels``.
The score orientation is selected only from validation AUC.
"""
import argparse
import json
import math
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


class GWCDR(nn.Module):
    def __init__(self, n_source_users, n_source_items, n_target_users, n_target_items, dim):
        super().__init__()
        self.source_users = nn.Embedding(n_source_users, dim)
        self.source_items = nn.Embedding(n_source_items, dim)
        self.target_users = nn.Embedding(n_target_users, dim)
        self.target_items = nn.Embedding(n_target_items, dim)
        for embedding in self.modules():
            if isinstance(embedding, nn.Embedding):
                nn.init.xavier_uniform_(embedding.weight)


def entropic_gw(source, target, epsilon=0.15, outer_steps=3, sinkhorn_steps=10):
    """Small entropic GW alignment used as GWCDR's distribution bridge."""
    n_source, n_target = source.size(0), target.size(0)
    source_mass = torch.full((n_source,), 1.0 / n_source, device=source.device)
    target_mass = torch.full((n_target,), 1.0 / n_target, device=source.device)
    source_cost = torch.cdist(source, source).square()
    target_cost = torch.cdist(target, target).square()
    transport = source_mass[:, None] * target_mass[None, :]
    for _ in range(outer_steps):
        cost = ((source_cost.square() @ source_mass)[:, None]
                + (target_cost.square() @ target_mass)[None, :]
                - 2 * source_cost @ transport @ target_cost.T)
        kernel = torch.exp((-cost / epsilon).clamp(-40, 20))
        left, right = torch.ones_like(source_mass), torch.ones_like(target_mass)
        for _ in range(sinkhorn_steps):
            left = source_mass / (kernel @ right + 1e-9)
            right = target_mass / (kernel.T @ left + 1e-9)
        transport = left[:, None] * kernel * right[None, :]
    return transport, (transport * cost).sum()


def interaction_sets(graph):
    nodes = list(graph.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    reverse = {i: node for node, i in index.items()}
    source_users = [i for i, node in reverse.items() if node.startswith("book_user_")]
    source_items = [i for i, node in reverse.items() if node.startswith("book_item_")]
    target_users = [i for i, node in reverse.items() if node.startswith("movie_user_")]
    target_items = [i for i, node in reverse.items() if node.startswith("movie_item_")]
    if not all((source_users, source_items, target_users, target_items)):
        raise ValueError("Expected book/movie user and item nodes in semantic graph")
    source_user_lookup = {reverse[node]: i for i, node in enumerate(source_users)}
    source_item_lookup = {reverse[node]: i for i, node in enumerate(source_items)}
    target_user_lookup = {reverse[node]: i for i, node in enumerate(target_users)}
    target_item_lookup = {reverse[node]: i for i, node in enumerate(target_items)}
    # Existing task protocols use either graph node names or their integer ids.
    source_user_lookup.update({node: i for i, node in enumerate(source_users)})
    target_item_lookup.update({node: i for i, node in enumerate(target_items)})
    source_edges, target_edges = [], []
    for left, right, attrs in graph.edges(data=True):
        if attrs.get("type") != "interaction":
            continue
        left_index, right_index = index[left], index[right]
        if left in source_user_lookup and right in source_item_lookup:
            source_edges.append((source_user_lookup[left], source_item_lookup[right]))
        elif right in source_user_lookup and left in source_item_lookup:
            source_edges.append((source_user_lookup[right], source_item_lookup[left]))
        elif left in target_user_lookup and right in target_item_lookup:
            target_edges.append((target_user_lookup[left], target_item_lookup[right]))
        elif right in target_user_lookup and left in target_item_lookup:
            target_edges.append((target_user_lookup[right], target_item_lookup[left]))
    return (source_users, source_items, target_users, target_items, source_edges, target_edges,
            source_user_lookup, target_item_lookup)


def grouped_scores(rows, source_user_lookup, target_item_lookup, mapped_source, target_items, sign):
    result = defaultdict(lambda: {"scores": [], "labels": []})
    for row in rows:
        user = source_user_lookup.get(row["source_user_global"])
        item_ids = [target_item_lookup[item] for item in row["candidate_items_global"]]
        scores = sign * (mapped_source[user] * target_items[item_ids]).sum(dim=1).cpu().numpy()
        result[row["source_user_global"]]["scores"].extend(scores.tolist())
        result[row["source_user_global"]]["labels"].extend(row["labels"])
    return result


def macro_auc(grouped):
    values = []
    for record in grouped.values():
        labels, scores = np.asarray(record["labels"]), np.asarray(record["scores"])
        if labels.min() != labels.max():
            values.append(roc_auc_score(labels, scores))
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    with args.graph.open("rb") as handle:
        graph = pickle.load(handle)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    (source_users, source_items, target_users, target_items, source_edges, target_edges,
     source_lookup, target_item_lookup) = interaction_sets(graph)
    model = GWCDR(len(source_users), len(source_items), len(target_users), len(target_items), args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    source_all = torch.arange(len(source_users), device=device)
    target_all = torch.arange(len(target_users), device=device)
    auc_history = []
    for epoch in range(args.epochs):
        random.shuffle(source_edges); random.shuffle(target_edges)
        steps = max(math.ceil(len(source_edges) / 512), math.ceil(len(target_edges) / 512))
        for step in range(steps):
            loss = 0.0
            for edges, n_items, users, items in ((source_edges, len(source_items), model.source_users, model.source_items),
                                                 (target_edges, len(target_items), model.target_users, model.target_items)):
                batch = edges[step * 512:(step + 1) * 512] or edges[:512]
                user_ids = torch.tensor([edge[0] for edge in batch], device=device)
                positive_ids = torch.tensor([edge[1] for edge in batch], device=device)
                negative_ids = torch.randint(n_items, (len(batch),), device=device)
                positive = (users(user_ids) * items(positive_ids)).sum(dim=1)
                negative = (users(user_ids) * items(negative_ids)).sum(dim=1)
                loss = loss + F.softplus(negative - positive).mean()
            source_sample = source_all[torch.randperm(len(source_all), device=device)[:min(256, len(source_all))]]
            target_sample = target_all[torch.randperm(len(target_all), device=device)[:min(256, len(target_all))]]
            _, alignment_loss = entropic_gw(model.source_users(source_sample), model.target_users(target_sample))
            loss = loss + 0.05 * alignment_loss
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        with torch.no_grad():
            epoch_transport, _ = entropic_gw(model.source_users(source_all), model.target_users(target_all))
            epoch_mapped = ((epoch_transport @ model.target_users(target_all)) /
                            (epoch_transport.sum(dim=1, keepdim=True) + 1e-9))
            epoch_positive = grouped_scores(protocol["validation"], source_lookup, target_item_lookup,
                                             epoch_mapped, model.target_items.weight, 1.0)
            epoch_negative = grouped_scores(protocol["validation"], source_lookup, target_item_lookup,
                                             epoch_mapped, model.target_items.weight, -1.0)
            positive_auc, negative_auc = macro_auc(epoch_positive), macro_auc(epoch_negative)
            epoch_sign = 1.0 if positive_auc >= negative_auc else -1.0
            epoch_test = grouped_scores(protocol["test"], source_lookup, target_item_lookup,
                                        epoch_mapped, model.target_items.weight, epoch_sign)
            auc_history.append({"epoch": epoch + 1, "loss": float(loss.item()),
                                "validation_auc_positive": positive_auc,
                                "validation_auc_negative": negative_auc,
                                "validation_auc_oriented": max(positive_auc, negative_auc),
                                "validation_selected_sign": epoch_sign,
                                "test_auc": macro_auc(epoch_test)})
        print(f"epoch {epoch + 1}/{args.epochs}: loss={loss.item():.5f}, val_auc={auc_history[-1]['validation_auc_oriented']:.5f}")
    with torch.no_grad():
        transport, _ = entropic_gw(model.source_users(source_all), model.target_users(target_all))
        mapped_source = (transport @ model.target_users(target_all)) / (transport.sum(dim=1, keepdim=True) + 1e-9)
        validation_positive = grouped_scores(protocol["validation"], source_lookup, target_item_lookup, mapped_source, model.target_items.weight, 1.0)
        validation_negative = grouped_scores(protocol["validation"], source_lookup, target_item_lookup, mapped_source, model.target_items.weight, -1.0)
        sign = 1.0 if macro_auc(validation_positive) >= macro_auc(validation_negative) else -1.0
        test = grouped_scores(protocol["test"], source_lookup, target_item_lookup, mapped_source, model.target_items.weight, sign)
    torch.save({"state_dict": model.state_dict(), "score_sign": sign}, args.output / "gwcdr_model.pt")
    serializable = {user: {"scores": data["scores"], "labels": data["labels"]} for user, data in test.items()}
    (args.output / "gwcdr_test_predictions.json").write_text(json.dumps(serializable), encoding="utf-8")
    report = {"validation_auc_positive": macro_auc(validation_positive), "validation_auc_negative": macro_auc(validation_negative), "selected_score_sign": sign, "epochs": args.epochs, "seed": args.seed}
    (args.output / "gwcdr_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.output / "gwcdr_auc_history.json").write_text(json.dumps(auc_history, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
