"""Verify protocol v2 artifacts and write a reproducibility manifest."""
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).parent
P = HERE / "task1_protocol_v2"
RUN = HERE / "results" / "task1_protocol_v2"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    audit = json.loads((P / "integrity_audit.json").read_text(encoding="utf8"))
    dominance = json.loads((RUN / "final" / "dominance_audit.json").read_text(encoding="utf8"))
    required = {
        "protocol": P / "protocol.json",
        "training_graph": P / "training_graph" / "semantic_graph.pkl",
        "cph_selection": RUN / "CPH-CDR" / "validation_selection.json",
        "cph_predictions": RUN / "predictions" / "CPH-CDR.json",
        "ugufdt_checkpoint": RUN / "UGUFDT" / "ugufdt_checkpoint_best.pth",
        "mcrpl_checkpoint": RUN / "MCRPL" / "best_model.pt",
        "natr_checkpoint": RUN / "NATR" / "natr_model.pth",
        "gwcdr_checkpoint": RUN / "GWCDR" / "gwcdr_model.pt",
        "final_table": RUN / "final" / "five_model_common_protocol.csv",
        "dominance_audit": RUN / "final" / "dominance_audit.json",
    }
    missing = [name for name, path in required.items() if not path.exists()]
    if missing or audit["status"] != "passed":
        raise SystemExit(f"Cannot finalize; missing={missing}, audit={audit['status']}")
    manifest = {
        "status": "complete",
        "accepted_variant": "CPH-CDR base linear proxy-history ranker locked by validation OOF",
        "protocol_sha256": audit["protocol_sha256"],
        "protocol_checks": audit["checks"],
        "cph_best_metric_count": sum(dominance["cph_is_best_by_metric"].values()),
        "cph_is_best_by_metric": dominance["cph_is_best_by_metric"],
        "artifact_sha256": {name: sha256(path) for name, path in required.items()},
    }
    (RUN / "completion_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
