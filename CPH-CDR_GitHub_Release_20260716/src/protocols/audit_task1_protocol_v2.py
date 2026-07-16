"""Fail-closed integrity audit for Task-1 protocol v2."""
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path


HERE = Path(__file__).parent
ROOT = HERE / "task1_protocol_v2"


def flatten(rows, key):
    return {int(value) for row in rows for value in row[key]}


def main():
    raw = (ROOT / "protocol.json").read_bytes()
    protocol = json.loads(raw.decode("utf8"))
    validation, test = protocol["validation"], protocol["test"]
    with (ROOT / "training_graph" / "semantic_graph.pkl").open("rb") as handle:
        graph = pickle.load(handle)
    nodes = list(graph.nodes())

    val_proxy = flatten(validation, "proxy_user_globals")
    test_proxy = flatten(test, "proxy_user_globals")
    val_items = flatten(validation, "candidate_items_global")
    test_items = flatten(test, "candidate_items_global")
    val_pos = {int(i) for row in validation for i, y in zip(row["candidate_items_global"], row["labels"]) if y}
    test_pos = {int(i) for row in test for i, y in zip(row["candidate_items_global"], row["labels"]) if y}
    positive_positions = {
        split: Counter(index for row in rows for index, label in enumerate(row["labels"]) if label)
        for split, rows in (("validation", validation), ("test", test))
    }
    held_edges_remaining = 0
    for user, record in protocol["target_interaction_split"].items():
        user_node, item_node = nodes[int(user)], nodes[int(record["heldout"])]
        held_edges_remaining += int(graph.has_edge(user_node, item_node))

    checks = {
        "query_count": len(validation) == len(test) == protocol["counts"]["queries"] == 400,
        "candidate_count": all(len(row["labels"]) == len(row["candidate_items_global"]) == 15
                               and sum(row["labels"]) == 3 for row in validation + test),
        "proxy_users_disjoint": not (val_proxy & test_proxy),
        "candidate_items_disjoint": not (val_items & test_items),
        "positive_items_disjoint": not (val_pos & test_pos),
        "candidate_positions_shuffled": all(len(counter) == 15 for counter in positive_positions.values()),
        "heldout_edges_removed": held_edges_remaining == 0,
    }
    report = {
        "status": "passed" if all(checks.values()) else "failed",
        "protocol_sha256": hashlib.sha256(raw).hexdigest(),
        "checks": checks,
        "counts": {
            "validation_proxy_users": len(val_proxy), "test_proxy_users": len(test_proxy),
            "validation_candidate_items": len(val_items), "test_candidate_items": len(test_items),
            "validation_positive_items": len(val_pos), "test_positive_items": len(test_pos),
            "heldout_edges_remaining": held_edges_remaining,
        },
        "positive_position_histograms": {
            split: {str(key): value for key, value in sorted(counter.items())}
            for split, counter in positive_positions.items()
        },
    }
    (ROOT / "integrity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit("Protocol v2 integrity audit failed")


if __name__ == "__main__":
    main()
