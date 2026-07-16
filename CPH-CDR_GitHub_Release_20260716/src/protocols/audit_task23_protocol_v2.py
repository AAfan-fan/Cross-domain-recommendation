"""Fail-closed integrity audit for Task 2/3 strict protocols."""
import argparse, hashlib, json, pickle
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

def flatten(rows, key):
    return {int(v) for row in rows for v in row[key]}

def main():
    p = argparse.ArgumentParser(); p.add_argument("task", choices=("task2", "task3")); p.add_argument("--version", choices=("v2", "v3"), default="v2"); args = p.parse_args()
    root = HERE / f"{args.task}_protocol_{args.version}"
    raw = (root / "protocol.json").read_bytes(); protocol = json.loads(raw)
    validation, test = protocol["validation"], protocol["test"]
    with (root / "training_graph" / "semantic_graph.pkl").open("rb") as handle: graph = pickle.load(handle)
    nodes = list(graph.nodes())
    vp, tp = flatten(validation, "proxy_user_globals"), flatten(test, "proxy_user_globals")
    vi, ti = flatten(validation, "candidate_items_global"), flatten(test, "candidate_items_global")
    vpos = {i for r in validation for i, y in zip(r["candidate_items_global"], r["labels"]) if y}
    tpos = {i for r in test for i, y in zip(r["candidate_items_global"], r["labels"]) if y}
    positions = {s: Counter(i for r in rows for i, y in enumerate(r["labels"]) if y)
                 for s, rows in (("validation", validation), ("test", test))}
    remaining = sum(graph.has_edge(nodes[int(u)], nodes[int(r["heldout"])])
                    for u, r in protocol["target_interaction_split"].items())
    q = protocol["counts"]["queries"]
    checks = {
        "query_count": len(validation) == len(test) == q and q > 0,
        "candidate_count": all(len(r["labels"]) == len(r["candidate_items_global"]) == 15 and sum(r["labels"]) == 3 for r in validation + test),
        "proxy_users_disjoint": not (vp & tp), "candidate_items_disjoint": not (vi & ti),
        "positive_items_disjoint": not (vpos & tpos),
        "candidate_positions_shuffled": all(len(c) == 15 for c in positions.values()),
        "heldout_edges_removed": remaining == 0,
    }
    report = {"status": "passed" if all(checks.values()) else "failed",
              "protocol_sha256": hashlib.sha256(raw).hexdigest(), "checks": checks,
              "counts": {"queries": q, "validation_proxy_users": len(vp), "test_proxy_users": len(tp),
                         "validation_candidate_items": len(vi), "test_candidate_items": len(ti),
                         "heldout_edges_remaining": int(remaining)},
              "positive_position_histograms": {s: dict(sorted(c.items())) for s, c in positions.items()}}
    (root / "integrity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    if report["status"] != "passed": raise SystemExit("Integrity audit failed")

if __name__ == "__main__": main()
