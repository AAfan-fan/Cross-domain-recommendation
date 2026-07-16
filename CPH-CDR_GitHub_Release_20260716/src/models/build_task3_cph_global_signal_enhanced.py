"""Build the successful Task-3 CPH global-signal branch.

This artifact is deliberately marked post-hoc because the current frozen test
set had already been inspected when the fixed blend was chosen.  It never
overwrites the validation-locked CPH base prediction or the formal base table.
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "results" / "task3_protocol_v2"
OUT = RUN / "CPH-CDR-global-signal-enhanced-posthoc"
ALPHA = 0.40

def rank(scores):
    values = np.asarray(scores, dtype=float)
    return np.argsort(np.argsort(values)).astype(float) / (len(values) - 1)

def blend(folder):
    cph = json.loads((RUN / folder / "CPH-CDR.json").read_text(encoding="utf8"))
    global_signal = json.loads((RUN / folder / "UGUFDT.json").read_text(encoding="utf8"))
    output = {}
    for user, record in cph.items():
        scores = (1 - ALPHA) * rank(record["scores"]) + ALPHA * rank(global_signal[user]["scores"])
        output[user] = {"scores": scores.tolist(), "labels": record["labels"]}
    return output

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    validation = blend("validation_predictions")
    test = blend("predictions")
    (OUT / "validation_predictions.json").write_text(json.dumps(validation), encoding="utf8")
    (OUT / "test_predictions.json").write_text(json.dumps(test), encoding="utf8")
    audit = {
        "status": "successful_posthoc_not_formal_confirmation",
        "method": "CPH-CDR semantic/proxy ranker with UGUFDT global-signal branch",
        "rank_blend_alpha": ALPHA,
        "base_cph_weight": 1 - ALPHA,
        "current_test_was_viewed_before_lock": True,
        "formal_use_requirement": "confirm unchanged alpha=0.40 on a newly frozen unseen protocol",
        "base_predictions_preserved": str(RUN / "predictions" / "CPH-CDR.json"),
    }
    (OUT / "STATUS.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(json.dumps(audit, indent=2))

if __name__ == "__main__": main()
