"""Export five-model frozen-candidate predictions for Task 2 or Task 3."""
import argparse, importlib.util, json, pickle, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def imp(name, path):
    spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module; spec.loader.exec_module(module); return module
def script(source, number): return next((source / f"对比试验{number}").glob("*.py"))
def macro_auc(grouped): return float(np.mean([roc_auc_score(v["labels"], v["scores"]) for v in grouped.values()]))
def score_records(records, function, sign=1.0):
    out = defaultdict(lambda: {"scores": [], "labels": []})
    for row in records:
        scores = sign * np.asarray(function(row), dtype=np.float64); key = str(row["source_user_global"])
        out[key]["scores"].extend(map(float, scores)); out[key]["labels"].extend(map(int, row["labels"]))
    return dict(out)
def validation_sign(protocol, function):
    pos, neg = score_records(protocol["validation"], function), score_records(protocol["validation"], function, -1)
    pa, na = macro_auc(pos), macro_auc(neg); return ((1.0 if pa >= na else -1.0), pa, na)

def main():
    p = argparse.ArgumentParser(); p.add_argument("task", choices=("task2", "task3")); p.add_argument("--version", choices=("v2", "v3"), default="v2"); args = p.parse_args()
    proto_dir = HERE / f"{args.task}_protocol_{args.version}"; run = HERE / "results" / f"{args.task}_protocol_{args.version}"
    source = HERE.parent / ("第二推荐实验" if args.task == "task2" else "第三推荐实验")
    graph_path = proto_dir / "training_graph" / "semantic_graph.pkl"
    protocol = json.loads((proto_dir / "protocol.json").read_text(encoding="utf8"))
    with graph_path.open("rb") as handle: graph = pickle.load(handle)
    nodes = list(graph.nodes()); raw = [np.asarray(graph.nodes[n].get("features", []), dtype=np.float32).reshape(-1) for n in nodes]
    dim = max(map(len, raw)); features = torch.tensor(np.stack([np.pad(x, (0, dim-len(x))) for x in raw]), device=DEVICE)
    pred = run / "predictions"; val = run / "validation_predictions"; pred.mkdir(parents=True, exist_ok=True); val.mkdir(parents=True, exist_ok=True)
    (pred / "CPH-CDR.json").write_text((run / "CPH-CDR" / "test_predictions.json").read_text(encoding="utf8"), encoding="utf8")
    (val / "CPH-CDR.json").write_text((run / "CPH-CDR" / "validation_oof_predictions.json").read_text(encoding="utf8"), encoding="utf8")
    (pred / "GWCDR.json").write_text((run / "GWCDR" / "gwcdr_test_predictions.json").read_text(encoding="utf8"), encoding="utf8")
    selection = {}

    ug = imp(f"{args.task}_eval_ug", script(source, 2)); ug.ExpConfig.__post_init__ = lambda self: setattr(self, "graph_pkl", graph_path)
    ug_model = ug.UGUFDTModel().to(DEVICE); ug_model.load_state_dict(torch.load(run / "UGUFDT" / "ugufdt_checkpoint_best.pth", map_location=DEVICE)["model"]); ug_model.eval()
    def ug_score(row):
        ids = torch.tensor(row["candidate_items_global"], device=DEVICE); users = features[int(row["source_user_global"])].unsqueeze(0).expand(len(ids), -1)
        with torch.no_grad(): return ug_model(users, features[ids], 0.0)[0].cpu().numpy()
    sign, pa, na = validation_sign(protocol, ug_score); val.joinpath("UGUFDT.json").write_text(json.dumps(score_records(protocol["validation"], ug_score, sign))); pred.joinpath("UGUFDT.json").write_text(json.dumps(score_records(protocol["test"], ug_score, sign))); selection["UGUFDT"]={"sign":sign,"validation_auc_positive":pa,"validation_auc_negative":na}

    mc = imp(f"{args.task}_eval_mc", script(source, 3)); mc.CFG.project_root = proto_dir; mc.CFG.step1_dir_name = "training_graph"
    mc_model = mc.MCRPLModel(mc.CFG).to(DEVICE); mc_model.load_state_dict(torch.load(run / "MCRPL" / "best_model.pt", map_location=DEVICE)["state_dict"]); mc_model.eval()
    def mc_score(row):
        ids=torch.tensor(row["candidate_items_global"],device=DEVICE); users=features[int(row["source_user_global"])].unsqueeze(0).expand(len(ids),-1); domains=torch.ones(len(ids),device=DEVICE,dtype=torch.long)
        with torch.no_grad(): return torch.sigmoid(mc_model(users,features[ids],domains)[0]).cpu().numpy()
    sign,pa,na=validation_sign(protocol,mc_score); val.joinpath("MCRPL.json").write_text(json.dumps(score_records(protocol["validation"],mc_score,sign))); pred.joinpath("MCRPL.json").write_text(json.dumps(score_records(protocol["test"],mc_score,sign))); selection["MCRPL"]={"sign":sign,"validation_auc_positive":pa,"validation_auc_negative":na}

    na_mod=imp(f"{args.task}_eval_na",script(source,4)); na_mod.config.graph_data_dir=graph_path.parent; loader=na_mod.NATRDataLoader(na_mod.config); similarity=loader.build_item_feature_similarity()
    na_model=na_mod.NATRCompatModel(na_mod.config,len(loader.book_user_local),len(loader.movie_user_local),len(loader.book_item_local),len(loader.movie_item_local),loader.feature_dim).to(DEVICE)
    na_model.load_state_dict(torch.load(run/"NATR"/"natr_model.pth",map_location=DEVICE)["model_state_dict"]); na_model.refresh_transferred_item_embedding(similarity); na_model.eval()
    def na_score(row):
        ids=torch.tensor([loader.movie_item_local[int(i)] for i in row["candidate_items_global"]],device=DEVICE); users=loader.node_features[int(row["source_user_global"])].to(DEVICE).unsqueeze(0).expand(len(ids),-1)
        with torch.no_grad(): return na_model.predict_cross_domain(users,ids).cpu().numpy()
    sign,pa,na=validation_sign(protocol,na_score); val.joinpath("NATR.json").write_text(json.dumps(score_records(protocol["validation"],na_score,sign))); pred.joinpath("NATR.json").write_text(json.dumps(score_records(protocol["test"],na_score,sign))); selection["NATR"]={"sign":sign,"validation_auc_positive":pa,"validation_auc_negative":na}
    (run/"score_direction_selection.json").write_text(json.dumps(selection,indent=2),encoding="utf8"); print(json.dumps(selection,indent=2))

if __name__ == "__main__": main()
