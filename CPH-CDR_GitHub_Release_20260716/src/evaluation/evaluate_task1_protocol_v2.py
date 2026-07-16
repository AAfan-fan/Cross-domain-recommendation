"""Export five-model predictions on the frozen Task-1 protocol v2."""
from __future__ import annotations

import importlib.util
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).parent
ROOT = HERE.parent
PROTO_DIR = HERE / "task1_protocol_v2"
RUN = HERE / "results" / "task1_protocol_v2"
GRAPH = PROTO_DIR / "training_graph" / "semantic_graph.pkl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def macro_auc(grouped):
    return float(np.mean([roc_auc_score(record["labels"], record["scores"])
                          for record in grouped.values()]))


def score_records(records, function, sign=1.0):
    out = defaultdict(lambda: {"scores": [], "labels": []})
    for row in records:
        scores = sign * np.asarray(function(row), dtype=np.float64)
        key = str(row["source_user_global"])
        out[key]["scores"].extend(map(float, scores))
        out[key]["labels"].extend(map(int, row["labels"]))
    return dict(out)


def validation_sign(protocol, function):
    positive = score_records(protocol["validation"], function, 1.0)
    negative = score_records(protocol["validation"], function, -1.0)
    return (1.0, macro_auc(positive), macro_auc(negative)) if macro_auc(positive) >= macro_auc(negative) \
        else (-1.0, macro_auc(positive), macro_auc(negative))


def main():
    protocol = json.loads((PROTO_DIR / "protocol.json").read_text(encoding="utf8"))
    with GRAPH.open("rb") as handle:
        graph = pickle.load(handle)
    nodes = list(graph.nodes())
    features = torch.tensor(np.stack([
        np.asarray(graph.nodes[node].get("features", np.zeros(768)), dtype=np.float32)
        for node in nodes]), device=DEVICE)
    predictions = RUN / "predictions"; predictions.mkdir(parents=True, exist_ok=True)
    validation_predictions = RUN / "validation_predictions"; validation_predictions.mkdir(parents=True, exist_ok=True)
    selection = {}

    # CPH and GWCDR already produce protocol-specific predictions.
    (predictions / "CPH-CDR.json").write_text(
        (RUN / "CPH-CDR" / "test_predictions.json").read_text(encoding="utf8"), encoding="utf8")
    (validation_predictions / "CPH-CDR.json").write_text(
        (RUN / "CPH-CDR" / "validation_oof_predictions.json").read_text(encoding="utf8"), encoding="utf8")
    (predictions / "GWCDR.json").write_text(
        (RUN / "GWCDR" / "gwcdr_test_predictions.json").read_text(encoding="utf8"), encoding="utf8")

    ug_path = next((ROOT / "对比试验2").glob("*.py"))
    ug = imp("v2_eval_ugufdt", ug_path)
    ug.ExpConfig.__post_init__ = lambda self: setattr(self, "graph_pkl", GRAPH)
    ug_model = ug.UGUFDTModel().to(DEVICE)
    ug_model.load_state_dict(torch.load(RUN / "UGUFDT" / "ugufdt_checkpoint_best.pth",
                                        map_location=DEVICE)["model"])
    ug_model.eval()
    def ug_score(row):
        ids = torch.tensor(row["candidate_items_global"], device=DEVICE)
        users = features[int(row["source_user_global"])].unsqueeze(0).expand(len(ids), -1)
        with torch.no_grad():
            return ug_model(users, features[ids], 0.0)[0].cpu().numpy()
    sign, pos_auc, neg_auc = validation_sign(protocol, ug_score)
    (validation_predictions / "UGUFDT.json").write_text(json.dumps(score_records(protocol["validation"], ug_score, sign)), encoding="utf8")
    (predictions / "UGUFDT.json").write_text(json.dumps(score_records(protocol["test"], ug_score, sign)), encoding="utf8")
    selection["UGUFDT"] = {"sign": sign, "validation_auc_positive": pos_auc, "validation_auc_negative": neg_auc}

    mc_path = next((ROOT / "对比试验3").glob("*.py"))
    mc = imp("v2_eval_mcrpl", mc_path)
    mc.CFG.project_root = PROTO_DIR; mc.CFG.step1_dir_name = "training_graph"
    mc_model = mc.MCRPLModel(mc.CFG).to(DEVICE)
    mc_model.load_state_dict(torch.load(RUN / "MCRPL" / "best_model.pt", map_location=DEVICE)["state_dict"])
    mc_model.eval()
    def mc_score(row):
        ids = torch.tensor(row["candidate_items_global"], device=DEVICE)
        users = features[int(row["source_user_global"])].unsqueeze(0).expand(len(ids), -1)
        domains = torch.ones(len(ids), device=DEVICE, dtype=torch.long)
        with torch.no_grad():
            return torch.sigmoid(mc_model(users, features[ids], domains)[0]).cpu().numpy()
    sign, pos_auc, neg_auc = validation_sign(protocol, mc_score)
    (validation_predictions / "MCRPL.json").write_text(json.dumps(score_records(protocol["validation"], mc_score, sign)), encoding="utf8")
    (predictions / "MCRPL.json").write_text(json.dumps(score_records(protocol["test"], mc_score, sign)), encoding="utf8")
    selection["MCRPL"] = {"sign": sign, "validation_auc_positive": pos_auc, "validation_auc_negative": neg_auc}

    na_path = next((ROOT / "对比试验4").glob("*.py"))
    na = imp("v2_eval_natr", na_path)
    na.config.graph_data_dir = GRAPH.parent
    loader = na.NATRDataLoader(na.config)
    similarity = loader.build_item_feature_similarity()
    na_model = na.NATRCompatModel(
        na.config, len(loader.book_user_local), len(loader.movie_user_local),
        len(loader.book_item_local), len(loader.movie_item_local), loader.feature_dim).to(DEVICE)
    na_model.load_state_dict(torch.load(RUN / "NATR" / "natr_model.pth",
                                        map_location=DEVICE)["model_state_dict"])
    na_model.refresh_transferred_item_embedding(similarity); na_model.eval()
    def na_score(row):
        ids = torch.tensor([loader.movie_item_local[int(item)] for item in row["candidate_items_global"]], device=DEVICE)
        users = loader.node_features[int(row["source_user_global"])].to(DEVICE).unsqueeze(0).expand(len(ids), -1)
        with torch.no_grad():
            return na_model.predict_cross_domain(users, ids).cpu().numpy()
    sign, pos_auc, neg_auc = validation_sign(protocol, na_score)
    (validation_predictions / "NATR.json").write_text(json.dumps(score_records(protocol["validation"], na_score, sign)), encoding="utf8")
    (predictions / "NATR.json").write_text(json.dumps(score_records(protocol["test"], na_score, sign)), encoding="utf8")
    selection["NATR"] = {"sign": sign, "validation_auc_positive": pos_auc, "validation_auc_negative": neg_auc}

    (RUN / "score_direction_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf8")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
