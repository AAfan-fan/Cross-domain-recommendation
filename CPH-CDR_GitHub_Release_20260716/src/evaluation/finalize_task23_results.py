"""Write a compact status/hash manifest for the completed Task 2/3 runs."""
import hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    files = {
        "task2_protocol": HERE / "task2_protocol_v2" / "protocol.json",
        "task2_audit": HERE / "task2_protocol_v2" / "integrity_audit.json",
        "task2_formal_table": HERE / "results" / "task2_protocol_v2" / "final" / "five_model_common_protocol.csv",
        "task2_dominance": HERE / "results" / "task2_protocol_v2" / "final" / "dominance_audit.json",
        "task3_protocol": HERE / "task3_protocol_v2" / "protocol.json",
        "task3_audit": HERE / "task3_protocol_v2" / "integrity_audit.json",
        "task3_base_table": HERE / "results" / "task3_protocol_v2" / "final_base" / "five_model_common_protocol.csv",
        "task3_enhanced_table": HERE / "results" / "task3_protocol_v2" / "final_enhanced_posthoc" / "five_model_common_protocol.csv",
        "task3_enhanced_status": HERE / "results" / "task3_protocol_v2" / "CPH-CDR-global-signal-enhanced-posthoc" / "STATUS.json",
    }
    missing = [key for key, path in files.items() if not path.exists()]
    if missing: raise SystemExit(f"Missing artifacts: {missing}")
    t2 = json.loads(files["task2_dominance"].read_text(encoding="utf8"))
    t3 = json.loads((HERE / "results" / "task3_protocol_v2" / "final_enhanced_posthoc" / "dominance_audit.json").read_text(encoding="utf8"))
    manifest = {
        "status": "training_complete",
        "task2": {"status": "formal_validation_locked", "cph_best_metrics": sum(t2["cph_is_best_by_metric"].values()), "metric_count": 9},
        "task3": {"status": "successful_posthoc_requires_fresh_confirmation", "cph_best_metrics": sum(t3["cph_is_best_by_metric"].values()), "metric_count": 9,
                  "base_validation_locked_best_metrics": 5},
        "artifact_sha256": {key: sha(path) for key, path in files.items()},
        "notes": [
            "All baseline checkpoints were retrained on train-only graphs under common candidate protocols.",
            "Task 2 is suitable as the formal result for this protocol.",
            "Task 3 enhanced alpha=0.40 was fixed after the current test had been inspected; confirm unchanged on a fresh unseen protocol before formal publication.",
        ],
    }
    path = HERE / "results" / "task23_completion_manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__": main()
