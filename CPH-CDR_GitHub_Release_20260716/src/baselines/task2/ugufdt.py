# -*- coding: utf-8 -*-
"""
对比试验2：UGUFDT（Domain-Adversarial Distribution Alignment）
- 复用 fixed_graph_data/semantic_graph.pkl
- 负采样与第二/四步一致风格（每个正样本neg=4）
- 评估：AUC + NDCG@K + Recall@K + HitRate@K + Precision@K + MAP@K（按用户聚合）
- 模型：用户/项目编码 + CTR预测头 + Gradient Reversal 域对抗（对齐用户表征分布）
- 所有输出写入：项目根目录/对比试验2/
"""

import os
import json
import math
import random
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, DefaultDict
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt


# =========================
# 1) 工具：安全序列化
# =========================
def to_jsonable(obj: Any) -> Any:
    """把常见不可JSON序列化对象转成可序列化形式"""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.device):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(x) for x in obj]
    return obj


def dump_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)


# =========================
# 2) 配置
# =========================
@dataclass
class ExpConfig:
    # 路径
    project_root: Path = Path(__file__).resolve().parent.parent  # 当前脚本位于 第二推荐实验/对比试验2 时，parent.parent = 第二推荐实验
    step1_dir: Path = None
    exp_dir: Path = None

    # 数据/图
    graph_pkl: Path = None
    feature_dim: int = 768

    # 训练
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    epochs: int = 20
    batch_size: int = 1024
    lr: float = 5e-4
    weight_decay: float = 1e-5

    # 负采样/划分
    negative_samples: int = 4
    test_ratio: float = 0.2
    val_ratio: float = 0.1

    # 域对抗
    lambda_adv: float = 0.1          # 域对抗损失权重
    grl_max_lambda: float = 1.0      # GRL最大强度
    grl_warmup_epochs: int = 5       # 前几轮线性升到max

    # 评估
    top_k_list: Tuple[int, ...] = (5, 10, 20)

    # 输出文件名
    ckpt_best: str = "ugufdt_checkpoint_best.pth"
    ckpt_last: str = "ugufdt_checkpoint_last.pth"
    metrics_test: str = "ugufdt_metrics_test.json"
    metrics_val: str = "ugufdt_metrics_val.json"
    curve_png: str = "ugufdt_training_curve.png"
    rec_pkl: str = "ugufdt_recommendations.pkl"
    runlog_json: str = "ugufdt_runlog.json"

    def __post_init__(self):
        if self.step1_dir is None:
            self.step1_dir = self.project_root / "fixed_graph_data"
        if self.exp_dir is None:
            # 直接输出到当前脚本所在目录（第二推荐实验/对比试验2）
            self.exp_dir = Path(__file__).resolve().parent
        if self.graph_pkl is None:
            self.graph_pkl = self.step1_dir / "semantic_graph.pkl"
        self.exp_dir.mkdir(exist_ok=True, parents=True)


# =========================
# 3) 复用你step1图：加载 + 抽特征 + 抽交互
# =========================
class GraphLoader:
    def __init__(self, cfg: ExpConfig):
        self.cfg = cfg
        self.graph = None
        self.node2idx: Dict[str, int] = {}
        self.idx2node: Dict[int, str] = {}

        self.user_indices: List[int] = []
        self.item_indices: List[int] = []
        self.book_user_indices: List[int] = []
        self.movie_user_indices: List[int] = []
        self.book_item_indices: List[int] = []
        self.movie_item_indices: List[int] = []

    def load(self):
        assert self.cfg.graph_pkl.exists(), f"找不到图文件: {self.cfg.graph_pkl}"
        with open(self.cfg.graph_pkl, "rb") as f:
            self.graph = pickle.load(f)

        all_nodes = list(self.graph.nodes())
        self.node2idx = {n: i for i, n in enumerate(all_nodes)}
        self.idx2node = {i: n for n, i in self.node2idx.items()}

        for n, i in self.node2idx.items():
            if "user" in n:
                self.user_indices.append(i)
                if n.startswith("book_user_"):
                    self.book_user_indices.append(i)
                elif n.startswith("movie_user_"):
                    self.movie_user_indices.append(i)
            elif "item" in n:
                self.item_indices.append(i)
                if n.startswith("book_item_"):
                    self.book_item_indices.append(i)
                elif n.startswith("movie_item_"):
                    self.movie_item_indices.append(i)

        return self

    def get_node_features(self) -> torch.Tensor:
        num_nodes = len(self.node2idx)
        feats = torch.zeros(num_nodes, self.cfg.feature_dim, dtype=torch.float32, device=self.cfg.device)

        feat_count = 0
        for n, idx in tqdm(self.node2idx.items(), desc="提取节点特征"):
            nd = self.graph.nodes[n]
            if "features" in nd and nd["features"] is not None:
                x = nd["features"]
                if isinstance(x, np.ndarray):
                    x = torch.from_numpy(x).float()
                elif isinstance(x, torch.Tensor):
                    x = x.float().cpu()
                else:
                    continue

                if x.numel() >= self.cfg.feature_dim:
                    feats[idx] = x[: self.cfg.feature_dim].to(self.cfg.device)
                else:
                    feats[idx, : x.numel()] = x.to(self.cfg.device)
                feat_count += 1

        # 没特征的节点轻微随机初始化
        mask = feats.abs().sum(dim=1) == 0
        if mask.any():
            feats[mask] = torch.randn(int(mask.sum()), self.cfg.feature_dim, device=self.cfg.device) * 0.01

        print(f"特征矩阵: {feats.shape}, 有特征节点: {feat_count}/{num_nodes}")
        return feats

    def extract_interactions(self) -> Tuple[List[Tuple[int, int, float, str]], Dict[str, int]]:
        """
        返回：
        interactions: (user_idx_global, item_idx_global, weight, domain) domain in {"book","movie"}
        """
        book_inter = []
        movie_inter = []
        for u, v, data in self.graph.edges(data=True):
            if data.get("type") != "interaction":
                continue
            w = float(data.get("weight", 0.5))
            if u not in self.node2idx or v not in self.node2idx:
                continue
            ui = self.node2idx[u]
            vi = self.node2idx[v]

            # 图里你是 user->item 方向加的，但是无向图；这里保险判断
            if u.startswith("book_user_") and v.startswith("book_item_"):
                book_inter.append((ui, vi, w, "book"))
            elif u.startswith("movie_user_") and v.startswith("movie_item_"):
                movie_inter.append((ui, vi, w, "movie"))
            elif v.startswith("book_user_") and u.startswith("book_item_"):
                book_inter.append((vi, ui, w, "book"))
            elif v.startswith("movie_user_") and u.startswith("movie_item_"):
                movie_inter.append((vi, u, w, "movie"))

        print(f"交互边提取: book={len(book_inter)}, movie={len(movie_inter)}")
        return book_inter + movie_inter, {"book": len(book_inter), "movie": len(movie_inter)}


# =========================
# 4) 负采样 + 按用户划分（与你第二步一致风格）
# =========================
class Sampler:
    def __init__(self, cfg: ExpConfig, loader: GraphLoader):
        self.cfg = cfg
        self.loader = loader

        # 用于负采样排除正样本
        self.pos_set_book = set()
        self.pos_set_movie = set()

    def build_samples(self, interactions: List[Tuple[int, int, float, str]]) -> List[Dict[str, Any]]:
        cfg = self.cfg
        data_all: List[Dict[str, Any]] = []

        # 先建正样本集合
        for ui, ii, w, dom in interactions:
            if dom == "book":
                self.pos_set_book.add((ui, ii))
            else:
                self.pos_set_movie.add((ui, ii))

        # 采样候选 item 列表（域内）
        book_items = self.loader.book_item_indices
        movie_items = self.loader.movie_item_indices

        for dom in ["book", "movie"]:
            inter_dom = [x for x in interactions if x[3] == dom]
            pbar = tqdm(inter_dom, desc=f"构造样本({dom})")
            for ui, ii, w, _ in pbar:
                # 正样本
                data_all.append({
                    "user_idx": ui,
                    "item_idx": ii,
                    "label": 1.0,
                    "rating": w,
                    "domain": dom
                })

                # 负样本
                for _ in range(cfg.negative_samples):
                    cand_items = book_items if dom == "book" else movie_items
                    if not cand_items:
                        continue
                    tries = 0
                    while True:
                        neg = random.choice(cand_items)
                        tries += 1
                        if dom == "book":
                            if (ui, neg) not in self.pos_set_book:
                                break
                        else:
                            if (ui, neg) not in self.pos_set_movie:
                                break
                        if tries > 50:
                            # 极端情况下放弃严格排除
                            break
                    data_all.append({
                        "user_idx": ui,
                        "item_idx": neg,
                        "label": 0.0,
                        "rating": 0.0,
                        "domain": dom
                    })

        random.shuffle(data_all)
        print(f"样本总数: {len(data_all)} (neg={cfg.negative_samples} per pos)")
        return data_all

    def split_by_user(self, samples: List[Dict[str, Any]]):
        cfg = self.cfg
        by_user: DefaultDict[int, List[Dict[str, Any]]] = defaultdict(list)
        for s in samples:
            by_user[s["user_idx"]].append(s)

        users = list(by_user.keys())
        random.shuffle(users)

        n = len(users)
        n_test = int(n * cfg.test_ratio)
        n_val = int(n * cfg.val_ratio)

        test_users = set(users[:n_test])
        val_users = set(users[n_test:n_test + n_val])
        train_users = set(users[n_test + n_val:])

        train, val, test = [], [], []
        for u, lst in by_user.items():
            if u in train_users:
                train.extend(lst)
            elif u in val_users:
                val.extend(lst)
            else:
                test.extend(lst)

        print(f"划分: train={len(train)} (users={len(train_users)}), "
              f"val={len(val)} (users={len(val_users)}), "
              f"test={len(test)} (users={len(test_users)})")
        return train, val, test


# =========================
# 5) 指标（与你第二步对齐：按用户聚合的ranking指标 + 全局AUC）
# =========================
class Metrics:
    @staticmethod
    def ndcg_at_k(preds: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(preds) < k:
            return 0.0
        if labels.sum() <= 0:
            return 0.0
        idx = np.argsort(preds)[-k:][::-1]
        dcg = 0.0
        for i, j in enumerate(idx):
            rel = labels[j]
            dcg += (2 ** rel - 1) / math.log2(i + 2)
        ideal = np.sort(labels)[::-1]
        idcg = 0.0
        for i in range(min(k, len(ideal))):
            idcg += (2 ** ideal[i] - 1) / math.log2(i + 2)
        return float(dcg / idcg) if idcg > 0 else 0.0

    @staticmethod
    def recall_at_k(preds: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(preds) < k:
            return 0.0
        pos = np.where(labels > 0.5)[0]
        if len(pos) == 0:
            return 0.0
        idx = np.argsort(preds)[-k:][::-1]
        hit = len(set(idx) & set(pos))
        return float(hit / len(pos))

    @staticmethod
    def hitrate_at_k(preds: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(preds) < k:
            return 0.0
        pos = np.where(labels > 0.5)[0]
        if len(pos) == 0:
            return 0.0
        idx = np.argsort(preds)[-k:][::-1]
        return float(len(set(idx) & set(pos)) > 0)

    @staticmethod
    def precision_at_k(preds: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(preds) < k:
            return 0.0
        idx = np.argsort(preds)[-k:][::-1]
        return float(np.sum(labels[idx] > 0.5) / k)

    @staticmethod
    def map_at_k(preds: np.ndarray, labels: np.ndarray, k: int) -> float:
        if len(preds) == 0:
            return 0.0
        kk = min(k, len(preds))
        if kk <= 0:
            return 0.0
        idx = np.argsort(preds)[-kk:][::-1]
        hit_count = 0
        precision_sum = 0.0
        for rank, j in enumerate(idx, start=1):
            if labels[j] > 0.5:
                hit_count += 1
                precision_sum += hit_count / rank
        total_rel_cap = min(int(np.sum(labels > 0.5)), kk)
        if total_rel_cap == 0:
            return 0.0
        return float(precision_sum / total_rel_cap)

    @staticmethod
    def evaluate(samples: List[Dict[str, Any]], pred_list: List[float], k_list: Tuple[int, ...]):
        # 全局AUC
        y_true = np.array([s["label"] for s in samples], dtype=np.float32)
        y_pred = np.array(pred_list, dtype=np.float32)
        try:
            auc = float(roc_auc_score(y_true, y_pred))
        except Exception as e:
            print(f"警告：AUC计算失败，labels={len(y_true)}, preds={len(y_pred)}, error={e}")
            auc = 0.5

        # 按用户聚合ranking指标
        by_user_pred: DefaultDict[int, List[float]] = defaultdict(list)
        by_user_lab: DefaultDict[int, List[float]] = defaultdict(list)
        for s, p in zip(samples, pred_list):
            u = s["user_idx"]
            by_user_pred[u].append(float(p))
            by_user_lab[u].append(float(s["label"]))

        out = {
            "auc": auc,
            "ndcg": {},
            "recall": {},
            "hitrate": {},
            "precision": {},
            "map": {}
        }

        for k in k_list:
            ndcgs, recalls, hits, precs, maps = [], [], [], [], []
            for u in by_user_pred.keys():
                preds = np.array(by_user_pred[u], dtype=np.float32)
                labs = np.array(by_user_lab[u], dtype=np.float32)
                if len(preds) < k:
                    continue
                ndcgs.append(Metrics.ndcg_at_k(preds, labs, k))
                recalls.append(Metrics.recall_at_k(preds, labs, k))
                hits.append(Metrics.hitrate_at_k(preds, labs, k))
                precs.append(Metrics.precision_at_k(preds, labs, k))
                maps.append(Metrics.map_at_k(preds, labs, k))

            out["ndcg"][str(k)] = float(np.mean(ndcgs)) if ndcgs else 0.0
            out["recall"][str(k)] = float(np.mean(recalls)) if recalls else 0.0
            out["hitrate"][str(k)] = float(np.mean(hits)) if hits else 0.0
            out["precision"][str(k)] = float(np.mean(precs)) if precs else 0.0
            out["map"][str(k)] = float(np.mean(maps)) if maps else 0.0

        return out


# =========================
# 6) 模型：UGUFDT（用户域对抗）
# =========================
class GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x, lambd: float):
    return GradReverseFn.apply(x, lambd)


class UGUFDTModel(nn.Module):
    def __init__(self, feature_dim: int = 768, hidden: int = 512, emb: int = 256):
        super().__init__()
        # 用户编码器
        self.user_enc = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, emb),
            nn.ReLU(),
        )
        # 项目编码器
        self.item_enc = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, emb),
            nn.ReLU(),
        )
        # CTR 预测头
        self.ctr = nn.Sequential(
            nn.Linear(emb * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
        )
        # 域判别器（只对用户表征做域对抗）
        self.domain_disc = nn.Sequential(
            nn.Linear(emb, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2)  # 2域：book/movie
        )

    def forward(self, user_x, item_x, grl_lambda: float):
        u = self.user_enc(user_x)     # [B, emb]
        v = self.item_enc(item_x)     # [B, emb]

        # CTR
        logit = self.ctr(torch.cat([u, v], dim=1)).squeeze(-1)
        pred = torch.sigmoid(logit)

        # 域对抗（用户表征）
        u_grl = grad_reverse(u, grl_lambda)
        dom_logits = self.domain_disc(u_grl)  # [B, 2]

        return pred, dom_logits, u, v


# =========================
# 7) 训练器
# =========================
class Trainer:
    def __init__(self, cfg: ExpConfig, loader: GraphLoader, node_features: torch.Tensor):
        self.cfg = cfg
        self.loader = loader
        self.X = node_features

        self.model = UGUFDTModel(feature_dim=cfg.feature_dim).to(cfg.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        self.history = {
            "train_loss": [],
            "val_auc": [],
            "val_ndcg5": [],
            "val_ndcg10": [],
            "val_ndcg20": [],
        }

    def _grl_lambda(self, epoch: int) -> float:
        # 线性warmup到最大值
        if self.cfg.grl_warmup_epochs <= 0:
            return self.cfg.grl_max_lambda
        t = min(1.0, (epoch + 1) / float(self.cfg.grl_warmup_epochs))
        return float(t * self.cfg.grl_max_lambda)

    def _batch_iter(self, data: List[Dict[str, Any]], drop_last: bool = False):
        bs = self.cfg.batch_size
        for i in range(0, len(data), bs):
            batch = data[i:i+bs]
            if drop_last and len(batch) < 32:
                continue
            if len(batch) == 0:
                continue
            yield batch

    def _predict(self, data: List[Dict[str, Any]]) -> List[float]:
        self.model.eval()
        preds = []
        with torch.no_grad():
            for batch in self._batch_iter(data, drop_last=False):
                u_idx = torch.tensor([b["user_idx"] for b in batch], device=self.cfg.device, dtype=torch.long)
                i_idx = torch.tensor([b["item_idx"] for b in batch], device=self.cfg.device, dtype=torch.long)
                ux = self.X[u_idx]
                ix = self.X[i_idx]
                p, _, _, _ = self.model(ux, ix, grl_lambda=0.0)
                preds.extend(p.detach().cpu().numpy().tolist())
        return preds

    def fit(self, train_data: List[Dict[str, Any]], val_data: List[Dict[str, Any]]):
        cfg = self.cfg

        # 保存运行配置（修复WindowsPath序列化问题）
        dump_json(cfg.exp_dir / cfg.runlog_json, {
            "config": asdict(cfg),
            "note": "UGUFDT baseline with domain-adversarial alignment on user embeddings"
        })

        best_auc = -1.0
        best_state = None

        for epoch in range(cfg.epochs):
            self.model.train()
            grl_l = self._grl_lambda(epoch)

            total = 0.0
            steps = 0

            random.shuffle(train_data)

            pbar = tqdm(list(self._batch_iter(train_data, drop_last=False)), desc=f"Epoch {epoch+1}/{cfg.epochs}")
            for batch in pbar:
                u_idx = torch.tensor([b["user_idx"] for b in batch], device=cfg.device, dtype=torch.long)
                i_idx = torch.tensor([b["item_idx"] for b in batch], device=cfg.device, dtype=torch.long)

                y = torch.tensor([b["label"] for b in batch], device=cfg.device, dtype=torch.float32)

                # 域标签：book=0, movie=1
                dom = torch.tensor([0 if b["domain"] == "book" else 1 for b in batch],
                                   device=cfg.device, dtype=torch.long)

                ux = self.X[u_idx]
                ix = self.X[i_idx]

                pred, dom_logits, _, _ = self.model(ux, ix, grl_lambda=grl_l)

                # 推荐损失
                loss_rec = F.binary_cross_entropy(pred, y)

                # 域对抗损失
                loss_dom = F.cross_entropy(dom_logits, dom)

                loss = loss_rec + cfg.lambda_adv * loss_dom

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()

                total += float(loss.item())
                steps += 1
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "grl": f"{grl_l:.2f}",
                    "rec": f"{loss_rec.item():.4f}",
                    "dom": f"{loss_dom.item():.4f}",
                })

            avg_loss = total / max(1, steps)
            self.history["train_loss"].append(avg_loss)

            # 验证
            val_preds = self._predict(val_data)
            val_metrics = Metrics.evaluate(val_data, val_preds, cfg.top_k_list)

            self.history["val_auc"].append(val_metrics["auc"])
            # 记录常用k
            self.history["val_ndcg5"].append(val_metrics["ndcg"].get("5", 0.0))
            self.history["val_ndcg10"].append(val_metrics["ndcg"].get("10", 0.0))
            self.history["val_ndcg20"].append(val_metrics["ndcg"].get("20", 0.0))

            print("\n[VAL]")
            print(f"  AUC: {val_metrics['auc']:.4f}")
            for k in cfg.top_k_list:
                ks = str(k)
                print(f"  NDCG@{k}: {val_metrics['ndcg'][ks]:.4f} | "
                      f"Recall@{k}: {val_metrics['recall'][ks]:.4f} | "
                      f"HitRate@{k}: {val_metrics['hitrate'][ks]:.4f} | "
                      f"Precision@{k}: {val_metrics['precision'][ks]:.4f} | "
                      f"MAP@{k}: {val_metrics['map'][ks]:.4f}")

            epoch_ckpt_dir = cfg.exp_dir / "epoch_checkpoints"
            epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": self.model.state_dict(),
                    "cfg": asdict(cfg),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                    "history": self.history,
                },
                epoch_ckpt_dir / f"epoch_snapshot_{epoch + 1:03d}.pth",
            )

            # 保存最佳
            if val_metrics["auc"] > best_auc:
                best_auc = val_metrics["auc"]
                best_state = {
                    "model": self.model.state_dict(),
                    "cfg": asdict(cfg),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                    "history": self.history
                }
                torch.save(best_state, cfg.exp_dir / cfg.ckpt_best)
                print(f"✓ 保存最佳模型: {cfg.ckpt_best} (AUC={best_auc:.4f})")

        # 保存最后模型
        last_state = {
            "model": self.model.state_dict(),
            "cfg": asdict(cfg),
            "epoch": cfg.epochs,
            "history": self.history,
        }
        torch.save(last_state, cfg.exp_dir / cfg.ckpt_last)

        # 画曲线
        self.plot_curve()

        # 保存验证指标（最后一轮）
        dump_json(cfg.exp_dir / cfg.metrics_val, {
            "best_auc": best_auc,
            "history": self.history,
        })

        # 恢复best
        if best_state is not None:
            self.model.load_state_dict(best_state["model"])

        return self.model

    def plot_curve(self):
        cfg = self.cfg
        fig = plt.figure(figsize=(12, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.history["train_loss"])
        plt.title("Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.plot(self.history["val_auc"], label="AUC")
        plt.plot(self.history["val_ndcg5"], label="NDCG@5")
        plt.plot(self.history["val_ndcg10"], label="NDCG@10")
        plt.legend()
        plt.title("Validation Metrics")
        plt.xlabel("Epoch")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(cfg.exp_dir / cfg.curve_png, dpi=300)
        plt.close()
        print(f"训练曲线已保存: {cfg.exp_dir / cfg.curve_png}")


# =========================
# 8) 生成跨域推荐（可选输出，便于你和第二步对齐查看）
# =========================
def generate_cross_domain_recs(cfg: ExpConfig, loader: GraphLoader, model: UGUFDTModel,
                              X: torch.Tensor, num_users: int = 50, top_k: int = 20):
    model.eval()
    out = {}

    # book -> movie
    src_users = loader.book_user_indices[:min(num_users, len(loader.book_user_indices))]
    tgt_items = loader.movie_item_indices

    with torch.no_grad():
        for u in tqdm(src_users, desc="推荐 book->movie"):
            ux = X[torch.tensor([u], device=cfg.device)]
            # 批量评分
            scores = []
            batch = 1024
            for i in range(0, len(tgt_items), batch):
                idxs = tgt_items[i:i+batch]
                ix = X[torch.tensor(idxs, device=cfg.device)]
                ux_exp = ux.expand(ix.shape[0], -1)
                p, _, _, _ = model(ux_exp, ix, grl_lambda=0.0)
                scores.append(p.detach().cpu().numpy())
            scores = np.concatenate(scores, axis=0)
            top = np.argsort(scores)[::-1][:top_k]
            recs = []
            for j in top:
                node = loader.idx2node[tgt_items[j]]
                recs.append({
                    "item_node": node,
                    "item_id": node.split("_")[-1],
                    "score": float(scores[j])
                })
            out[loader.idx2node[u]] = {"target_domain": "movie", "recs": recs}

    # movie -> book
    src_users = loader.movie_user_indices[:min(num_users, len(loader.movie_user_indices))]
    tgt_items = loader.book_item_indices

    with torch.no_grad():
        for u in tqdm(src_users, desc="推荐 movie->book"):
            ux = X[torch.tensor([u], device=cfg.device)]
            scores = []
            batch = 1024
            for i in range(0, len(tgt_items), batch):
                idxs = tgt_items[i:i+batch]
                ix = X[torch.tensor(idxs, device=cfg.device)]
                ux_exp = ux.expand(ix.shape[0], -1)
                p, _, _, _ = model(ux_exp, ix, grl_lambda=0.0)
                scores.append(p.detach().cpu().numpy())
            scores = np.concatenate(scores, axis=0)
            top = np.argsort(scores)[::-1][:top_k]
            recs = []
            for j in top:
                node = loader.idx2node[tgt_items[j]]
                recs.append({
                    "item_node": node,
                    "item_id": node.split("_")[-1],
                    "score": float(scores[j])
                })
            out[loader.idx2node[u]] = {"target_domain": "book", "recs": recs}

    with open(cfg.exp_dir / cfg.rec_pkl, "wb") as f:
        pickle.dump(out, f)

    print(f"推荐结果已保存: {cfg.exp_dir / cfg.rec_pkl}")
    return out


# =========================
# 9) 主流程
# =========================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    cfg = ExpConfig()
    set_seed(cfg.seed)

    print("=" * 80)
    print("对比试验2：UGUFDT（第二推荐实验：Toys_and_Games -> Video_Games，AUC修正版）")
    print("=" * 80)
    print(f"project_root: {cfg.project_root}")
    print(f"exp_dir:      {cfg.exp_dir}")
    print(f"graph_pkl:    {cfg.graph_pkl}")
    print(f"device:       {cfg.device}")

    # 1) 加载图
    loader = GraphLoader(cfg).load()
    print(f"图加载完成: {loader.graph.number_of_nodes()} 节点, {loader.graph.number_of_edges()} 边")
    print(f"用户节点: {len(loader.user_indices)} (书籍: {len(loader.book_user_indices)}, 电影: {len(loader.movie_user_indices)})")
    print(f"项目节点: {len(loader.item_indices)} (书籍: {len(loader.book_item_indices)}, 电影: {len(loader.movie_item_indices)})")

    # 2) 特征
    X = loader.get_node_features()

    # 3) 交互+样本
    interactions, stat = loader.extract_interactions()
    sampler = Sampler(cfg, loader)
    samples = sampler.build_samples(interactions)
    train_data, val_data, test_data = sampler.split_by_user(samples)

    # 4) 训练
    trainer = Trainer(cfg, loader, X)
    model = trainer.fit(train_data, val_data)

    # 5) 测试评估
    test_preds = trainer._predict(test_data)
    test_metrics = Metrics.evaluate(test_data, test_preds, cfg.top_k_list)
    print("\n[TEST]")
    print(f"  AUC: {test_metrics['auc']:.4f}")
    for k in cfg.top_k_list:
        ks = str(k)
        print(f"  NDCG@{k}: {test_metrics['ndcg'][ks]:.4f} | "
              f"Recall@{k}: {test_metrics['recall'][ks]:.4f} | "
              f"HitRate@{k}: {test_metrics['hitrate'][ks]:.4f} | "
              f"Precision@{k}: {test_metrics['precision'][ks]:.4f} | "
              f"MAP@{k}: {test_metrics['map'][ks]:.4f}")

    dump_json(cfg.exp_dir / cfg.metrics_test, {
        "test": test_metrics,
        "config": asdict(cfg),
        "data_stat": stat,
    })
    print(f"测试指标已保存: {cfg.exp_dir / cfg.metrics_test}")

    # 6) 生成跨域推荐（和你第二步的输出形式类似，便于人工对照）
    generate_cross_domain_recs(cfg, loader, model, X, num_users=50, top_k=20)

    print("\n" + "=" * 80)
    print("UGUFDT 对比试验完成！")
    print("=" * 80)
    print(f"输出目录: {cfg.exp_dir}")


if __name__ == "__main__":
    main()
