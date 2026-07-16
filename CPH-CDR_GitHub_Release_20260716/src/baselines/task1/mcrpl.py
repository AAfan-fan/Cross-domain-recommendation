
# -*- coding: utf-8 -*-
"""
对比试验3：MCRPL（提示学习路线 / Prompt Learning Route）
---------------------------------------------------------
目标：
  - 在跨领域（book/movie）推荐里，引入“软提示（soft prompt）”对节点表征进行轻量适配；
  - 用批内的分布对齐正则（MMD）让两个领域的用户表征更接近，从而提升跨域泛化。

特点：
  - 不使用对抗训练（避免判别器不稳定）；
  - 记录日志、保存最优模型、输出测试集指标；
  - 重点修复：Config 内含 Path 导致 json.dumps 报错（WindowsPath not JSON serializable）。
"""

import os
import json
import math
import time
import random
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

# -----------------------------
# 工具：让配置/对象可 JSON 序列化
# -----------------------------
def to_jsonable(x: Any) -> Any:
    """递归把 Path / torch.device 等不可 JSON 的对象转成可序列化形式。"""
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, torch.device):
        return str(x)
    if isinstance(x, (np.integer, np.int64, np.int32)):
        return int(x)
    if isinstance(x, (np.floating, np.float32, np.float64)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]
    # dataclass
    if hasattr(x, "__dataclass_fields__"):
        return to_jsonable(asdict(x))
    return x


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# -----------------------------
# 配置
# -----------------------------
@dataclass
class Config:
    # 路径
    project_root: Path = Path(__file__).resolve().parent.parent  # 当前脚本位于 Community semantic neighbor/对比试验3 时，parent.parent = 第一实验
    exp_dir: Path = Path(__file__).resolve().parent  # 当前实验目录（第一实验/对比试验3）
    step1_dir_name: str = "fixed_graph_data"

    # 设备 & 随机种子
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    # 训练数据构造
    neg_per_pos: int = 4
    train_ratio: float = 0.7
    val_ratio: float = 0.1

    # 模型结构
    in_dim: int = 768
    hidden_dim: int = 256
    emb_dim: int = 128
    dropout: float = 0.2

    # Prompt（软提示）相关
    num_domains: int = 2  # 0=book, 1=movie
    prompt_gate: bool = True          # 是否用门控调节 prompt 强度
    prompt_init_std: float = 0.02     # prompt 初始化幅度

    # MMD 对齐损失
    lambda_mmd: float = 0.15          # 对齐强度（可调）
    mmd_sigma: float = 1.0            # RBF kernel sigma（可调）
    min_mmd_batch: int = 8            # 每个 domain 至少多少样本才计算 MMD

    # 优化
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 2048
    epochs: int = 30
    patience: int = 6
    grad_clip: float = 5.0

    # 评估
    eval_ks: Tuple[int, ...] = (5, 10, 20)  # ranking metrics at K
    eval_k: int = 10  # backward-compatible default (used if eval_ks missing)

    # 输出
    run_name: str = "MCRPL"
    save_best: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return to_jsonable(asdict(self))


CFG = Config()


# -----------------------------
# 数据加载：语义图 + 特征 + 样本
# -----------------------------
class GraphLoader:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def load_graph(self) -> Dict[str, Any]:
        graph_path = self.cfg.project_root / self.cfg.step1_dir_name / "semantic_graph.pkl"
        if not graph_path.exists():
            raise FileNotFoundError(f"找不到语义图文件：{graph_path}")
        with open(graph_path, "rb") as f:
            G = pickle.load(f)

        # 基本信息
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()

        # 提取 node 特征
        feats = []
        have_feat = 0
        node_list = list(G.nodes())
        for n in tqdm(node_list, desc="提取节点特征"):
            d = G.nodes[n]
            # Some graphs store embeddings under 'features' (plural) while others use 'feature'.
            feat_val = None
            if "features" in d and d["features"] is not None:
                feat_val = d["features"]
            elif "feature" in d and d["feature"] is not None:
                feat_val = d["feature"]

            if feat_val is not None:
                # Accept numpy arrays / lists / torch tensors
                try:
                    v = np.asarray(feat_val, dtype=np.float32).reshape(-1)
                except Exception:
                    v = None
                if v is not None and v.size > 0:
                    # Pad / truncate to in_dim for safety
                    if v.shape[0] < self.cfg.in_dim:
                        v = np.pad(v, (0, self.cfg.in_dim - v.shape[0]))
                    elif v.shape[0] > self.cfg.in_dim:
                        v = v[: self.cfg.in_dim]
                    have_feat += 1
                else:
                    v = np.zeros((self.cfg.in_dim,), dtype=np.float32)
            else:
                v = np.zeros((self.cfg.in_dim,), dtype=np.float32)

            feats.append(v)
        feats = np.stack(feats, axis=0)  # [N, 768]

        # 节点类型统计（依赖你 Step1 的命名：book_user_x / movie_user_x / book_item_x / movie_item_x）
        user_nodes = [n for n in node_list if str(n).startswith("book_user_") or str(n).startswith("movie_user_")]
        item_nodes = [n for n in node_list if str(n).startswith("book_item_") or str(n).startswith("movie_item_")]

        # 建立索引映射
        node2idx = {n: i for i, n in enumerate(node_list)}
        idx2node = {i: n for n, i in node2idx.items()}

        print(f"图加载完成: {num_nodes} 节点, {num_edges} 边")
        print(f"用户节点: {len([n for n in user_nodes if str(n).startswith('book_')]) + len([n for n in user_nodes if str(n).startswith('movie_')])} "
              f"(书籍: {len([n for n in user_nodes if str(n).startswith('book_')])}, 电影: {len([n for n in user_nodes if str(n).startswith('movie_')])})")
        print(f"项目节点: {len([n for n in item_nodes if str(n).startswith('book_')]) + len([n for n in item_nodes if str(n).startswith('movie_')])} "
              f"(书籍: {len([n for n in item_nodes if str(n).startswith('book_')])}, 电影: {len([n for n in item_nodes if str(n).startswith('movie_')])})")
        print(f"特征矩阵: {feats.shape}, 有特征节点: {have_feat}/{num_nodes}")

        return {
            "G": G,
            "node_list": node_list,
            "node2idx": node2idx,
            "idx2node": idx2node,
            "features": feats,
        }


def extract_interactions(G) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """提取两种交互边：book_user <-> book_item, movie_user <-> movie_item。
    规则：边两端一个 user 一个 item 且同域。
    """
    book_edges = []
    movie_edges = []
    for u, v in G.edges():
        su, sv = str(u), str(v)
        # book
        if (su.startswith("book_user_") and sv.startswith("book_item_")) or (su.startswith("book_item_") and sv.startswith("book_user_")):
            if su.startswith("book_user_"):
                book_edges.append((u, v))
            else:
                book_edges.append((v, u))
        # movie
        if (su.startswith("movie_user_") and sv.startswith("movie_item_")) or (su.startswith("movie_item_") and sv.startswith("movie_user_")):
            if su.startswith("movie_user_"):
                movie_edges.append((u, v))
            else:
                movie_edges.append((v, u))
    return book_edges, movie_edges


class NegativeSampler:
    def __init__(self, cfg: Config, node2idx: Dict[str, int], idx2node: Dict[int, str]):
        self.cfg = cfg
        self.node2idx = node2idx
        self.idx2node = idx2node

        # item 池（按域）
        self.book_items = [i for i, n in idx2node.items() if str(n).startswith("book_item_")]
        self.movie_items = [i for i, n in idx2node.items() if str(n).startswith("movie_item_")]

    def build_samples(self, pos_edges: List[Tuple[str, str]], domain_id: int) -> List[Dict[str, Any]]:
        """pos_edges: (user_node, item_node)"""
        samples = []
        if domain_id == 0:
            item_pool = self.book_items
        else:
            item_pool = self.movie_items

        # 正样本 + 负采样
        for (u, it) in tqdm(pos_edges, desc=f"构造样本({'book' if domain_id==0 else 'movie'})"):
            u_idx = self.node2idx[u]
            it_idx = self.node2idx[it]
            samples.append({"user_idx": u_idx, "item_idx": it_idx, "label": 1.0, "domain": domain_id})

            for _ in range(self.cfg.neg_per_pos):
                neg_it = random.choice(item_pool)
                samples.append({"user_idx": u_idx, "item_idx": neg_it, "label": 0.0, "domain": domain_id})
        return samples


def split_by_user(samples: List[Dict[str, Any]], train_ratio: float, val_ratio: float, seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """按 user 划分，避免泄漏。"""
    rnd = random.Random(seed)
    user_set = sorted(list({s["user_idx"] for s in samples}))
    rnd.shuffle(user_set)

    n = len(user_set)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_users = set(user_set[:n_train])
    val_users = set(user_set[n_train:n_train + n_val])
    test_users = set(user_set[n_train + n_val:])

    train = [s for s in samples if s["user_idx"] in train_users]
    val = [s for s in samples if s["user_idx"] in val_users]
    test = [s for s in samples if s["user_idx"] in test_users]
    return train, val, test


class SampleDataset(torch.utils.data.Dataset):
    def __init__(self, samples: List[Dict[str, Any]]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return (
            int(s["user_idx"]),
            int(s["item_idx"]),
            float(s["label"]),
            int(s["domain"]),
        )


def collate_fn(batch):
    u, it, y, d = zip(*batch)
    return (
        torch.tensor(u, dtype=torch.long),
        torch.tensor(it, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(d, dtype=torch.long),
    )


# -----------------------------
# 模型：Prompt + 编码 + 打分
# -----------------------------
class MLPEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class PromptRouter(nn.Module):
    """软提示模块：对不同域使用不同的 prompt，并可选门控。"""
    def __init__(self, dim: int, num_domains: int = 2, gate: bool = True, init_std: float = 0.02):
        super().__init__()
        self.dim = dim
        self.num_domains = num_domains
        self.gate = gate

        self.shared = nn.Parameter(torch.zeros(dim))
        self.domain = nn.Parameter(torch.zeros(num_domains, dim))

        if gate:
            self.gate_layer = nn.Linear(dim, dim)

        # init
        nn.init.normal_(self.shared, mean=0.0, std=init_std)
        nn.init.normal_(self.domain, mean=0.0, std=init_std)
        if gate:
            nn.init.xavier_uniform_(self.gate_layer.weight)
            nn.init.zeros_(self.gate_layer.bias)

    def forward(self, x: torch.Tensor, domain_id: torch.Tensor) -> torch.Tensor:
        """
        x: [B, D]
        domain_id: [B]
        """
        p = self.shared.unsqueeze(0) + self.domain[domain_id]  # [B, D]
        if self.gate:
            g = torch.sigmoid(self.gate_layer(x))  # [B, D]
            return x + g * p
        return x + p


class MCRPLModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.prompt = PromptRouter(cfg.in_dim, cfg.num_domains, gate=cfg.prompt_gate, init_std=cfg.prompt_init_std)
        self.user_enc = MLPEncoder(cfg.in_dim, cfg.hidden_dim, cfg.emb_dim, cfg.dropout)
        self.item_enc = MLPEncoder(cfg.in_dim, cfg.hidden_dim, cfg.emb_dim, cfg.dropout)

        self.scorer = nn.Sequential(
            nn.Linear(cfg.emb_dim * 2, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, user_x: torch.Tensor, item_x: torch.Tensor, domain_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回:
          logits: [B]
          u_emb:  [B, emb_dim]
          i_emb:  [B, emb_dim]
        """
        user_xp = self.prompt(user_x, domain_id)
        item_xp = self.prompt(item_x, domain_id)

        u = self.user_enc(user_xp)
        i = self.item_enc(item_xp)

        z = torch.cat([u, i], dim=-1)
        logits = self.scorer(z).squeeze(-1)
        return logits, u, i


# -----------------------------
# MMD loss (RBF)
# -----------------------------
def pairwise_sq_dists(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # ||x-y||^2 = x^2 + y^2 - 2xy
    x2 = (x * x).sum(dim=1, keepdim=True)   # [N,1]
    y2 = (y * y).sum(dim=1, keepdim=True).T # [1,M]
    xy = x @ y.T                            # [N,M]
    return (x2 + y2 - 2 * xy).clamp_min(0.0)


def mmd_rbf(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """无偏/近似 MMD：E[k(xx)] + E[k(yy)] - 2E[k(xy)]"""
    if x.numel() == 0 or y.numel() == 0:
        return torch.tensor(0.0, device=x.device)

    gamma = 1.0 / (2.0 * sigma * sigma)
    xx = torch.exp(-gamma * pairwise_sq_dists(x, x))
    yy = torch.exp(-gamma * pairwise_sq_dists(y, y))
    xy = torch.exp(-gamma * pairwise_sq_dists(x, y))

    # 去掉对角线以减少偏差（当样本足够时更稳定）
    if xx.shape[0] > 1:
        xx = xx - torch.diag(torch.diag(xx))
        xx_mean = xx.sum() / (xx.numel() - xx.shape[0])
    else:
        xx_mean = xx.mean()

    if yy.shape[0] > 1:
        yy = yy - torch.diag(torch.diag(yy))
        yy_mean = yy.sum() / (yy.numel() - yy.shape[0])
    else:
        yy_mean = yy.mean()

    xy_mean = xy.mean()
    return xx_mean + yy_mean - 2.0 * xy_mean


# -----------------------------
# 指标
# -----------------------------
@torch.no_grad()
def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # 简易 AUC（避免依赖 sklearn）
    # 排序后用秩统计计算
    order = np.argsort(y_score)
    y_true = y_true[order]
    n_pos = y_true.sum()
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.arange(1, len(y_true) + 1)
    rank_sum_pos = ranks[y_true == 1].sum()
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


@torch.no_grad()
def hit_at_k(y_true: List[int], y_score: List[float], k: int = 10) -> float:
    """Hit@K for a single user.

    Safely handles cases where the candidate list is smaller than K.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float32)
    n = int(y_score.shape[0])
    kk = min(int(k), n)
    if kk <= 0:
        return 0.0
    idx = np.argsort(-y_score)[:kk]
    return float(np.max(y_true[idx])) if y_true.size > 0 else 0.0


@torch.no_grad()
def recall_at_k(y_true: List[int], y_score: List[float], k: int = 10) -> float:
    """Recall@K = (#positives in topK) / (#positives total)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    n = int(y_true.shape[0])
    if n == 0:
        return 0.0
    pos = int(y_true.sum())
    if pos == 0:
        return 0.0
    kk = min(int(k), n)
    idx = np.argsort(-y_score)[:kk]
    return float(y_true[idx].sum() / pos)


@torch.no_grad()
def ndcg_at_k(y_true: List[int], y_score: List[float], k: int = 10) -> float:
    """NDCG@K for a single user.

    Safely handles cases where the candidate list is smaller than K.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float32)
    n = int(y_score.shape[0])
    kk = min(int(k), n)
    if kk <= 0:
        return 0.0

    order = np.argsort(-y_score)[:kk]
    gains = y_true[order]
    discounts = 1.0 / np.log2(np.arange(2, kk + 2))
    dcg = float((gains * discounts).sum())

    ideal = np.sort(y_true)[::-1][:kk]
    idcg = float((ideal * discounts).sum())
    return 0.0 if idcg <= 1e-12 else dcg / idcg


@torch.no_grad()
def precision_at_k(y_true: List[int], y_score: List[float], k: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    n = int(y_true.shape[0])
    kk = min(int(k), n)
    if kk <= 0:
        return 0.0
    idx = np.argsort(-y_score)[:kk]
    return float(y_true[idx].sum() / kk)


@torch.no_grad()
def map_at_k(y_true: List[int], y_score: List[float], k: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float32)
    n = int(y_true.shape[0])
    kk = min(int(k), n)
    if kk <= 0:
        return 0.0
    idx = np.argsort(-y_score)[:kk]
    hit_count = 0
    precision_sum = 0.0
    for rank, j in enumerate(idx, start=1):
        if y_true[j] > 0:
            hit_count += 1
            precision_sum += hit_count / rank
    total_rel_cap = min(int(y_true.sum()), kk)
    if total_rel_cap == 0:
        return 0.0
    return float(precision_sum / total_rel_cap)


# -----------------------------
# 训练器
# -----------------------------
class Trainer:
    def __init__(self, cfg: Config, node_features: torch.Tensor):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.node_features = node_features.to(self.device)

        self.model = MCRPLModel(cfg).to(self.device)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        self.best_val_auc = -1.0
        self.best_state = None
        self.early_stop_cnt = 0

        ensure_dir(cfg.exp_dir)
        self.log_path = cfg.exp_dir / "run_log.jsonl"
        self.ckpt_path = cfg.exp_dir / "best_model.pt"

        # 写入 config（修复 WindowsPath JSON 序列化）
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "config", "cfg": cfg.to_dict()}, ensure_ascii=False) + "\n")

    def _batch_forward(self, u_idx, it_idx, domain):
        user_x = self.node_features[u_idx]
        item_x = self.node_features[it_idx]
        logits, u_emb, i_emb = self.model(user_x, item_x, domain)
        return logits, u_emb, i_emb

    def train_one_epoch(self, loader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_bce = 0.0
        total_mmd = 0.0
        n = 0

        bce_fn = nn.BCEWithLogitsLoss()

        for u_idx, it_idx, y, domain in loader:
            u_idx = u_idx.to(self.device)
            it_idx = it_idx.to(self.device)
            y = y.to(self.device)
            domain = domain.to(self.device)

            logits, u_emb, _ = self._batch_forward(u_idx, it_idx, domain)
            bce = bce_fn(logits, y)

            # MMD：在 batch 内把 book/movie 的用户表征对齐
            mask0 = (domain == 0)
            mask1 = (domain == 1)
            mmd_loss = torch.tensor(0.0, device=self.device)
            if mask0.sum() >= self.cfg.min_mmd_batch and mask1.sum() >= self.cfg.min_mmd_batch:
                mmd_loss = mmd_rbf(u_emb[mask0], u_emb[mask1], sigma=self.cfg.mmd_sigma)

            loss = bce + self.cfg.lambda_mmd * mmd_loss

            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optim.step()

            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            total_bce += float(bce.item()) * bs
            total_mmd += float(mmd_loss.item()) * bs
            n += bs

        return {
            "loss": total_loss / max(n, 1),
            "bce": total_bce / max(n, 1),
            "mmd": total_mmd / max(n, 1),
        }

    @torch.no_grad()
    def evaluate(self, loader) -> Dict[str, float]:
        self.model.eval()
        ys = []
        ps = []
        total_loss = 0.0
        n = 0
        bce_fn = nn.BCEWithLogitsLoss()

        for u_idx, it_idx, y, domain in loader:
            u_idx = u_idx.to(self.device)
            it_idx = it_idx.to(self.device)
            y = y.to(self.device)
            domain = domain.to(self.device)

            logits, _, _ = self._batch_forward(u_idx, it_idx, domain)
            loss = bce_fn(logits, y)

            prob = torch.sigmoid(logits)
            ys.append(y.detach().cpu().numpy())
            ps.append(prob.detach().cpu().numpy())

            bs = y.size(0)
            total_loss += float(loss.item()) * bs
            n += bs

        y_true = np.concatenate(ys, axis=0)
        y_score = np.concatenate(ps, axis=0)

        return {
            "loss": total_loss / max(n, 1),
            "auc": auc_score(y_true, y_score),
        }

    def fit(self, train_samples: List[Dict[str, Any]], val_samples: List[Dict[str, Any]]):
        train_loader = torch.utils.data.DataLoader(
            SampleDataset(train_samples),
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=collate_fn,
            drop_last=False
        )
        val_loader = torch.utils.data.DataLoader(
            SampleDataset(val_samples),
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_fn,
            drop_last=False
        )

        summary = {"train": [], "val": []}

        for epoch in range(1, self.cfg.epochs + 1):
            t0 = time.time()
            tr = self.train_one_epoch(train_loader)
            va = self.evaluate(val_loader)
            dt = time.time() - t0

            summary["train"].append(tr)
            summary["val"].append(va)

            log_obj = {"type": "epoch", "epoch": epoch, "time_sec": dt, "train": tr, "val": va}
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(to_jsonable(log_obj), ensure_ascii=False) + "\n")

            print(f"[Epoch {epoch:02d}] "
                  f"train: loss={tr['loss']:.4f} bce={tr['bce']:.4f} mmd={tr['mmd']:.4f} | "
                  f"val: loss={va['loss']:.4f} auc={va['auc']:.4f} | "
                  f"time={dt:.1f}s")

            epoch_ckpt_dir = self.cfg.exp_dir / "epoch_checkpoints"
            epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "cfg": self.cfg.to_dict(),
                    "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "epoch": epoch,
                    "val_metrics": va,
                },
                epoch_ckpt_dir / f"epoch_snapshot_{epoch:03d}.pt",
            )

            # early stopping by val auc
            cur_auc = va["auc"]
            improved = (not math.isnan(cur_auc)) and (cur_auc > self.best_val_auc)
            if improved:
                self.best_val_auc = cur_auc
                self.best_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                self.early_stop_cnt = 0
                if self.cfg.save_best:
                    torch.save(
                        {
                            "cfg": self.cfg.to_dict(),   # jsonable
                            "state_dict": self.best_state,
                            "best_val_auc": self.best_val_auc,
                        },
                        self.ckpt_path
                    )
            else:
                self.early_stop_cnt += 1
                if self.early_stop_cnt >= self.cfg.patience:
                    print(f"早停触发：连续 {self.cfg.patience} 轮 val auc 未提升。")
                    break

        # restore best
        if self.best_state is not None:
            self.model.load_state_dict(self.best_state, strict=True)

        return self.model, summary


# -----------------------------
# 排序评估：Hit@K / NDCG@K / Recall@K
# -----------------------------
@torch.no_grad()
def rank_eval(
    model: nn.Module,
    cfg: CFG,
    node_features: torch.Tensor,
    test_samples: List[Dict[str, Any]],
    idx2node: Optional[Dict[int, Any]] = None,
) -> Dict[str, float]:
    """
    TopK 排序评估：HitRate@K, Recall@K, NDCG@K（多 K）。

    说明：
    - 在本项目里，test_samples 里的 user_idx/item_idx 通常已经是特征矩阵 node_features 的行索引（0..N-1）。
    - 某些图构建方式会让 idx2node 的 value 变成 tuple/str 等“原始节点ID”，无法直接用于张量索引。
      因此这里仅在 idx2node 映射结果为「整数索引」时才使用，否则回退到原始 idx。
    """
    device = torch.device(cfg.device)
    model.eval()

    # user -> list of samples
    by_user: Dict[int, List[Dict[str, Any]]] = {}
    for s in test_samples:
        by_user.setdefault(int(s["user_idx"]), []).append(s)

    # K 列表（优先 eval_ks，其次 eval_k）
    ks = list(getattr(cfg, "eval_ks", None) or [])
    if not ks:
        ks = [int(getattr(cfg, "eval_k", 10))]
    ks = sorted({int(k) for k in ks if int(k) > 0}) or [10]

    hits = {k: [] for k in ks}
    recalls = {k: [] for k in ks}
    ndcgs = {k: [] for k in ks}
    precisions = {k: [] for k in ks}
    maps = {k: [] for k in ks}

    n_nodes = int(node_features.shape[0])

    def _as_int_index(v: Any) -> Optional[int]:
        """Only accept a single integer-like index; otherwise return None."""
        try:
            # torch scalar / numpy scalar
            if isinstance(v, torch.Tensor):
                if v.numel() != 1:
                    return None
                v = v.item()
            if isinstance(v, (np.integer, int)):
                return int(v)
            # common case: list/tuple of length 1 holding an int
            if isinstance(v, (list, tuple)) and len(v) == 1 and isinstance(v[0], (np.integer, int)):
                return int(v[0])
        except Exception:
            return None
        return None

    def _map_idx(idx: int) -> int:
        """Map idx through idx2node only if it stays an integer index."""
        if idx2node is None:
            return int(idx)
        try:
            mapped = idx2node.get(int(idx), int(idx)) if hasattr(idx2node, "get") else int(idx)
        except Exception:
            return int(idx)
        mapped_i = _as_int_index(mapped)
        return mapped_i if mapped_i is not None else int(idx)

    pbar = tqdm(by_user.items(), desc="Ranking评估", total=len(by_user))
    for u, samples in pbar:
        # candidate set for this user
        items = [int(s["item_idx"]) for s in samples]
        y_true = [int(s["label"]) for s in samples]
        domains = [int(s["domain"]) for s in samples]

        user_idx = _map_idx(int(u))
        item_idx_list = [_map_idx(i) for i in items]

        # 防御：过滤越界索引，保持列表对齐
        keep = [
            (0 <= user_idx < n_nodes) and (0 <= ii < n_nodes)
            for ii in item_idx_list
        ]
        if not (0 <= user_idx < n_nodes):
            continue
        if not any(keep):
            continue
        if not all(keep):
            item_idx_list = [ii for ii, ok in zip(item_idx_list, keep) if ok]
            y_true = [yt for yt, ok in zip(y_true, keep) if ok]
            domains = [d for d, ok in zip(domains, keep) if ok]

        # 构造 batch
        user_x = node_features[user_idx].unsqueeze(0).repeat(len(item_idx_list), 1).to(device)
        item_x = node_features[item_idx_list].to(device)
        domain = torch.tensor(domains, dtype=torch.long, device=device)

        logits, _, _ = model(user_x, item_x, domain)
        y_score = torch.sigmoid(logits).detach().cpu().numpy().tolist()

        for k in ks:
            hits[k].append(hit_at_k(y_true, y_score, k=k))
            recalls[k].append(recall_at_k(y_true, y_score, k=k))
            ndcgs[k].append(ndcg_at_k(y_true, y_score, k=k))
            precisions[k].append(precision_at_k(y_true, y_score, k=k))
            maps[k].append(map_at_k(y_true, y_score, k=k))

    metrics: Dict[str, float] = {}
    for k in ks:
        metrics[f"HitRate@{k}"] = float(np.mean(hits[k])) if hits[k] else 0.0
        metrics[f"Recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0
        metrics[f"Precision@{k}"] = float(np.mean(precisions[k])) if precisions[k] else 0.0
        metrics[f"MAP@{k}"] = float(np.mean(maps[k])) if maps[k] else 0.0
    return metrics


# -----------------------------
# 主流程
# -----------------------------
def main():
    print("=" * 80)
    print("对比试验3：MCRPL（Prompt Learning Route）")
    print("=" * 80)

    # 路径准备
    CFG.exp_dir = Path(__file__).resolve().parent
    ensure_dir(CFG.exp_dir)

    print(f"project_root: {CFG.project_root}")
    print(f"exp_dir:      {CFG.exp_dir}")
    print(f"device:       {CFG.device}")

    set_seed(CFG.seed)

    # 加载图
    loader = GraphLoader(CFG)
    pack = loader.load_graph()
    G = pack["G"]
    node_features_np = pack["features"]
    node2idx = pack["node2idx"]
    idx2node = pack["idx2node"]

    node_features = torch.tensor(node_features_np, dtype=torch.float32)

    # 交互边
    book_edges, movie_edges = extract_interactions(G)
    print(f"交互边提取: book={len(book_edges)}, movie={len(movie_edges)}")

    # 构造样本
    sampler = NegativeSampler(CFG, node2idx=node2idx, idx2node=idx2node)
    samples_book = sampler.build_samples(book_edges, domain_id=0)
    samples_movie = sampler.build_samples(movie_edges, domain_id=1)
    all_samples = samples_book + samples_movie
    random.shuffle(all_samples)
    print(f"样本总数: {len(all_samples)} (neg={CFG.neg_per_pos} per pos)")

    # 划分（按 user）
    train_samples, val_samples, test_samples = split_by_user(
        all_samples, train_ratio=CFG.train_ratio, val_ratio=CFG.val_ratio, seed=CFG.seed
    )
    print(f"划分: train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")

    # 训练
    trainer = Trainer(CFG, node_features=node_features)
    trained_model, summary = trainer.fit(train_samples, val_samples)

    # 测试：AUC
    test_loader = torch.utils.data.DataLoader(
        SampleDataset(test_samples),
        batch_size=CFG.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False
    )
    test_metrics = trainer.evaluate(test_loader)

    # 测试：Ranking 指标
    rank_metrics = rank_eval(trained_model, CFG, node_features.to(torch.device(CFG.device)), test_samples, idx2node)

    final_report = {
        "test": test_metrics,
        "rank": rank_metrics,
        "best_val_auc": trainer.best_val_auc,
        "cfg": CFG.to_dict(),
    }

    # 保存报告（json-safe）
    report_path = CFG.exp_dir / "final_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(final_report), f, ensure_ascii=False, indent=2)

    compact_metrics = {
        "auc": float(test_metrics.get("auc", 0.0)),
        "ndcg": {str(k): float(rank_metrics.get(f"NDCG@{k}", 0.0)) for k in CFG.eval_ks},
        "recall": {str(k): float(rank_metrics.get(f"Recall@{k}", 0.0)) for k in CFG.eval_ks},
        "hitrate": {str(k): float(rank_metrics.get(f"HitRate@{k}", 0.0)) for k in CFG.eval_ks},
        "precision": {str(k): float(rank_metrics.get(f"Precision@{k}", 0.0)) for k in CFG.eval_ks},
        "map": {str(k): float(rank_metrics.get(f"MAP@{k}", 0.0)) for k in CFG.eval_ks},
    }
    with open(CFG.exp_dir / "mcrpl_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(compact_metrics), f, ensure_ascii=False, indent=2)

    print("-" * 80)
    print("测试集指标：")
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")
    for k, v in rank_metrics.items():
        print(f"  {k}: {v}")
    print(f"best_val_auc: {trainer.best_val_auc}")
    print(f"报告已保存: {report_path}")
    print(f"最优模型: {trainer.ckpt_path if CFG.save_best else '(未保存)'}")
    print("-" * 80)


if __name__ == "__main__":
    main()
