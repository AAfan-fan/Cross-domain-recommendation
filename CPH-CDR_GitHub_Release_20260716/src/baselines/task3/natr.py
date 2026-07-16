# -*- coding: utf-8 -*-
"""
对比试验4：NATR（第三推荐实验版）
任务：CDs_and_Vinyl -> Musical_Instruments

说明：
- 输入图：第三推荐实验/fixed_graph_data/semantic_graph.pkl
- 输出目录：当前脚本所在目录（对比试验4）
- 内部沿用 book/movie 节点命名兼容现有图数据
- 这是按 NATR 核心思想改写的兼容实现，面向你当前 fixed_graph_data 输入：
  1) 源域 / 目标域单域推荐预训练
  2) 基于 source item -> target item 的 transferred item embedding
  3) item-level attention + domain-level gate
  4) 基于伪对齐用户对构造零重叠跨域训练样本
- 评估指标统一为：AUC + NDCG@K + Recall@K + HitRate@K + Precision@K + MAP@K
- 本版本新增：自动保存每轮 val AUC 训练轨迹，并额外导出 9 个关键 AUC 点
"""

import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


class NATRConfig:
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent

    graph_data_dir = project_root / "fixed_graph_data"
    output_dir = current_dir
    output_dir.mkdir(exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    embedding_dim = 128
    hidden_dim = 256
    dropout = 0.2

    item_topk = 20
    aligned_user_max = 1000
    aligned_user_threshold = 0.30

    pretrain_epochs = 12
    transfer_epochs = 8
    cross_epochs = 20
    batch_size = 512
    learning_rate = 5e-4
    weight_decay = 1e-4
    negative_samples = 4

    top_k_list = [5, 10, 20]
    test_ratio = 0.20
    val_ratio = 0.10

    patience = 6
    min_delta = 1e-4
    seed = 42


config = NATRConfig()

torch.manual_seed(config.seed)
np.random.seed(config.seed)
random.seed(config.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(config.seed)


class NATRDataLoader:
    def __init__(self, cfg):
        self.cfg = cfg
        self._load_graph()
        self._build_node_mappings()
        self._load_node_features()

    def _load_graph(self):
        graph_path = self.cfg.graph_data_dir / "semantic_graph.pkl"
        with open(graph_path, "rb") as f:
            self.graph = pickle.load(f)
        print(f"图加载完成: {self.graph.number_of_nodes()} 节点, {self.graph.number_of_edges()} 边")

    def _build_node_mappings(self):
        all_nodes = list(self.graph.nodes())
        self.node_mappings = {node: idx for idx, node in enumerate(all_nodes)}

        self.book_user_indices = []
        self.movie_user_indices = []
        self.book_item_indices = []
        self.movie_item_indices = []

        for node, idx in self.node_mappings.items():
            name = str(node)
            if name.startswith("book_user_"):
                self.book_user_indices.append(idx)
            elif name.startswith("movie_user_"):
                self.movie_user_indices.append(idx)
            elif name.startswith("book_item_"):
                self.book_item_indices.append(idx)
            elif name.startswith("movie_item_"):
                self.movie_item_indices.append(idx)

        self.book_user_indices = sorted(self.book_user_indices)
        self.movie_user_indices = sorted(self.movie_user_indices)
        self.book_item_indices = sorted(self.book_item_indices)
        self.movie_item_indices = sorted(self.movie_item_indices)

        self.book_user_local = {g: i for i, g in enumerate(self.book_user_indices)}
        self.movie_user_local = {g: i for i, g in enumerate(self.movie_user_indices)}
        self.book_item_local = {g: i for i, g in enumerate(self.book_item_indices)}
        self.movie_item_local = {g: i for i, g in enumerate(self.movie_item_indices)}

        print(f"用户节点: 书籍={len(self.book_user_indices)}, 电影={len(self.movie_user_indices)}")
        print(f"项目节点: 书籍={len(self.book_item_indices)}, 电影={len(self.movie_item_indices)}")

    def _load_node_features(self):
        feature_dim = None
        features = []

        for node in self.node_mappings.keys():
            feat = self.graph.nodes[node].get("features", None)
            if feat is not None:
                feat = np.array(feat, dtype=np.float32).flatten()
                if feature_dim is None:
                    feature_dim = len(feat)
                features.append(feat)
            else:
                features.append(None)

        if feature_dim is None:
            feature_dim = 768

        fixed = []
        valid = 0
        for feat in features:
            if feat is None:
                fixed.append(np.zeros(feature_dim, dtype=np.float32))
            else:
                if len(feat) != feature_dim:
                    if len(feat) > feature_dim:
                        feat = feat[:feature_dim]
                    else:
                        feat = np.pad(feat, (0, feature_dim - len(feat)))
                fixed.append(feat.astype(np.float32))
                valid += 1

        self.node_features = torch.FloatTensor(np.stack(fixed))
        self.feature_dim = feature_dim
        print(f"特征矩阵: {tuple(self.node_features.shape)}, 有特征节点: {valid}/{len(features)}")

    def extract_interactions(self):
        interactions = {"book": [], "movie": []}
        for u, v, data in self.graph.edges(data=True):
            if data.get("type") != "interaction":
                continue
            weight = float(data.get("weight", 1.0))

            if str(u).startswith("book_user_") and str(v).startswith("book_item_"):
                ug = self.node_mappings[u]
                vg = self.node_mappings[v]
                interactions["book"].append((self.book_user_local[ug], self.book_item_local[vg], weight))
            elif str(u).startswith("movie_user_") and str(v).startswith("movie_item_"):
                ug = self.node_mappings[u]
                vg = self.node_mappings[v]
                interactions["movie"].append((self.movie_user_local[ug], self.movie_item_local[vg], weight))

        print(f"交互边提取: book={len(interactions['book'])}, movie={len(interactions['movie'])}")
        return interactions

    def build_user_item_sets(self, interactions, domain):
        user_items = defaultdict(set)
        for u, i, _ in interactions[domain]:
            user_items[u].add(i)
        return user_items

    def create_bce_dataset(self, interactions, domain):
        dataset = []
        user_items = self.build_user_item_sets(interactions, domain)
        num_items = len(self.book_item_local) if domain == "book" else len(self.movie_item_local)

        for u, i, _ in tqdm(interactions[domain], desc=f"构造样本(domain={domain})"):
            dataset.append((u, i, 1.0))
            for _ in range(self.cfg.negative_samples):
                neg_i = random.randint(0, num_items - 1)
                while neg_i in user_items[u]:
                    neg_i = random.randint(0, num_items - 1)
                dataset.append((u, neg_i, 0.0))
        return dataset

    def create_aligned_user_pairs(self):
        print("\n创建伪对齐用户对（基于特征相似度）...")
        book_feats = self.node_features[self.book_user_indices].numpy()
        movie_feats = self.node_features[self.movie_user_indices].numpy()

        sample_size = min(self.cfg.aligned_user_max, len(book_feats), len(movie_feats))
        if sample_size <= 0:
            return []

        book_idx = np.random.choice(len(book_feats), sample_size, replace=False)
        movie_idx = np.random.choice(len(movie_feats), sample_size, replace=False)

        sim = cosine_similarity(book_feats[book_idx], movie_feats[movie_idx])

        pairs = []
        used_movie = set()
        for i in range(sim.shape[0]):
            j = int(np.argmax(sim[i]))
            if sim[i, j] >= self.cfg.aligned_user_threshold and j not in used_movie:
                pairs.append((int(book_idx[i]), int(movie_idx[j]), float(sim[i, j])))
                used_movie.add(j)

        if len(pairs) == 0:
            n = min(300, len(book_feats), len(movie_feats))
            for i in range(n):
                pairs.append((i, i, 0.0))

        print(f"对齐用户对数量: {len(pairs)}")
        return pairs

    def create_cross_domain_samples(self, aligned_pairs, interactions):
        print("\n创建跨域训练/验证/测试样本...")
        target_user_items = defaultdict(set)
        for u, i, _ in interactions["movie"]:
            target_user_items[u].add(i)
        num_target_items = len(self.movie_item_local)

        samples = []
        for su, tu, sim in tqdm(aligned_pairs, desc="伪跨域监督"):
            pos_items = list(target_user_items.get(tu, []))
            if len(pos_items) == 0:
                continue
            for item in pos_items:
                samples.append({"source_user_idx": su, "target_item_idx": item, "label": 1.0, "pair_sim": sim})
                for _ in range(self.cfg.negative_samples):
                    neg_item = random.randint(0, num_target_items - 1)
                    while neg_item in target_user_items[tu]:
                        neg_item = random.randint(0, num_target_items - 1)
                    samples.append({"source_user_idx": su, "target_item_idx": neg_item, "label": 0.0, "pair_sim": sim})

        random.shuffle(samples)
        print(f"跨域样本总数: {len(samples)}")

        n = len(samples)
        n_test = int(n * self.cfg.test_ratio)
        n_val = int(n * self.cfg.val_ratio)

        val_data = samples[:n_val]
        test_data = samples[n_val:n_val + n_test]
        train_data = samples[n_val + n_test:]

        print(f"划分: train={len(train_data)}, val={len(val_data)}, test={len(test_data)}")
        return train_data, val_data, test_data

    def build_item_feature_similarity(self):
        print("\n构建 source-item -> target-item 特征相似度...")
        source_feats = self.node_features[self.book_item_indices].numpy()
        target_feats = self.node_features[self.movie_item_indices].numpy()
        sim = cosine_similarity(target_feats, source_feats)

        topk = self.cfg.item_topk
        mask = np.zeros_like(sim, dtype=np.float32)
        top_idx = np.argpartition(sim, -topk, axis=1)[:, -topk:]

        for row in range(sim.shape[0]):
            idx = top_idx[row]
            vals = np.maximum(sim[row, idx], 0.0)
            vals = np.ones_like(vals) / len(vals) if vals.sum() <= 1e-8 else vals / vals.sum()
            mask[row, idx] = vals
        return torch.FloatTensor(mask)


class SingleDomainMF(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim, feature_dim, dropout):
        super().__init__()
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        self.user_feat_proj = nn.Sequential(nn.Linear(feature_dim, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.item_feat_proj = nn.Sequential(nn.Linear(feature_dim, embedding_dim), nn.ReLU(), nn.Dropout(dropout))
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim * 3, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, 1),
            nn.Sigmoid()
        )
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def forward(self, user_idx, item_idx, user_feat=None, item_feat=None):
        ue = self.user_embedding(user_idx)
        ie = self.item_embedding(item_idx)
        if user_feat is not None:
            ue = ue + 0.2 * self.user_feat_proj(user_feat)
        if item_feat is not None:
            ie = ie + 0.2 * self.item_feat_proj(item_feat)
        x = torch.cat([ue, ie, ue * ie], dim=1)
        return self.predictor(x).squeeze(1)


class NATRCompatModel(nn.Module):
    def __init__(self, cfg, num_source_users, num_target_users, num_source_items, num_target_items, feature_dim):
        super().__init__()
        self.cfg = cfg
        self.source_cf = SingleDomainMF(num_source_users, num_source_items, cfg.embedding_dim, feature_dim, cfg.dropout)
        self.target_cf = SingleDomainMF(num_target_users, num_target_items, cfg.embedding_dim, feature_dim, cfg.dropout)

        self.user_transfer = nn.Sequential(
            nn.Linear(feature_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.embedding_dim)
        )

        self.item_att = nn.Sequential(
            nn.Linear(cfg.embedding_dim * 2, cfg.embedding_dim),
            nn.ReLU(),
            nn.Linear(cfg.embedding_dim, 1),
            nn.Sigmoid()
        )
        self.domain_gate = nn.Sequential(
            nn.Linear(cfg.embedding_dim * 2, cfg.embedding_dim),
            nn.ReLU(),
            nn.Linear(cfg.embedding_dim, 1),
            nn.Sigmoid()
        )
        self.cross_predictor = nn.Sequential(
            nn.Linear(cfg.embedding_dim * 3, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.embedding_dim),
            nn.ReLU(),
            nn.Linear(cfg.embedding_dim, 1),
            nn.Sigmoid()
        )
        self.register_buffer("transferred_target_item_emb", torch.zeros(num_target_items, cfg.embedding_dim))

    def refresh_transferred_item_embedding(self, similarity_matrix):
        with torch.no_grad():
            source_item_emb = self.source_cf.item_embedding.weight.detach()
            self.transferred_target_item_emb = similarity_matrix.to(source_item_emb.device) @ source_item_emb

    def predict_cross_domain(self, source_user_feat, target_item_idx):
        mapped_user = self.user_transfer(source_user_feat)
        target_item_emb = self.target_cf.item_embedding(target_item_idx)
        transferred_emb = self.transferred_target_item_emb[target_item_idx]

        alpha_item = self.item_att(torch.cat([target_item_emb, transferred_emb], dim=1))
        fused_item = alpha_item * target_item_emb + (1.0 - alpha_item) * transferred_emb

        alpha_domain = self.domain_gate(torch.cat([mapped_user, fused_item], dim=1))
        fused_item = alpha_domain * fused_item + (1.0 - alpha_domain) * target_item_emb

        x = torch.cat([mapped_user, fused_item, mapped_user * fused_item], dim=1)
        return self.cross_predictor(x).squeeze(1)

    def train_transfer_alignment(self, source_user_feat, target_user_idx):
        mapped = self.user_transfer(source_user_feat)
        target_emb = self.target_cf.user_embedding(target_user_idx)
        return F.mse_loss(mapped, target_emb)



def extract_auc_keypoints(history_dict, target_points=9):
    epochs = history_dict.get("cross_epoch", [])
    aucs = history_dict.get("val_auc", [])
    if not epochs or not aucs:
        return []

    n = min(len(epochs), len(aucs))
    epochs = epochs[:n]
    aucs = aucs[:n]

    if n <= target_points:
        return [{"point_id": i + 1, "epoch": int(epochs[i]), "auc": float(aucs[i])} for i in range(n)]

    idxs = sorted(set(round(i * (n - 1) / (target_points - 1)) for i in range(target_points)))
    keypoints = []
    for pid, idx in enumerate(idxs, start=1):
        keypoints.append({
            "point_id": pid,
            "epoch": int(epochs[idx]),
            "auc": float(aucs[idx])
        })
    return keypoints


def save_auc_history_files(output_dir, history_dict):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    epochs = history_dict.get("cross_epoch", [])
    train_losses = history_dict.get("train_loss", [])
    val_aucs = history_dict.get("val_auc", [])

    n = min(len(epochs), len(train_losses), len(val_aucs))
    rows = []
    for i in range(n):
        rows.append({
            "epoch": int(epochs[i]),
            "train_loss": float(train_losses[i]),
            "val_auc": float(val_aucs[i]),
        })

    # 完整历史
    with open(output_dir / "natr_auc_history.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    with open(output_dir / "natr_auc_history.csv", "w", encoding="utf-8-sig") as f:
        f.write("epoch,train_loss,val_auc\n")
        for r in rows:
            f.write(f"{r['epoch']},{r['train_loss']:.6f},{r['val_auc']:.6f}\n")

    # 9个关键点
    keypoints = extract_auc_keypoints(history_dict, target_points=9)

    with open(output_dir / "natr_auc_keypoints_9.json", "w", encoding="utf-8") as f:
        json.dump(keypoints, f, ensure_ascii=False, indent=2)

    with open(output_dir / "natr_auc_keypoints_9.txt", "w", encoding="utf-8") as f:
        f.write("Point\tEpoch\tAUC\n")
        for kp in keypoints:
            f.write(f"{kp['point_id']}\t{kp['epoch']}\t{kp['auc']:.4f}\n")

    return keypoints


class NATRTrainer:
    def __init__(self, cfg, model, data_loader, interactions, aligned_pairs, sim_matrix):
        self.cfg = cfg
        self.model = model.to(cfg.device)
        self.data_loader = data_loader
        self.interactions = interactions
        self.aligned_pairs = aligned_pairs
        self.sim_matrix = sim_matrix.to(cfg.device)

        self.bce_loss = nn.BCELoss()

        self.optim_source = optim.AdamW(self.model.source_cf.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self.optim_target = optim.AdamW(self.model.target_cf.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self.optim_transfer = optim.AdamW(
            list(self.model.user_transfer.parameters()) +
            list(self.model.item_att.parameters()) +
            list(self.model.domain_gate.parameters()) +
            list(self.model.cross_predictor.parameters()),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.history = defaultdict(list)

    def _iter_batches(self, data, batch_size):
        for i in range(0, len(data), batch_size):
            yield data[i:i + batch_size]

    def _get_source_user_feat(self, user_local_idx):
        return self.data_loader.node_features[self.data_loader.book_user_indices[user_local_idx]]

    def _get_target_user_feat(self, user_local_idx):
        return self.data_loader.node_features[self.data_loader.movie_user_indices[user_local_idx]]

    def _get_source_item_feat(self, item_local_idx):
        return self.data_loader.node_features[self.data_loader.book_item_indices[item_local_idx]]

    def _get_target_item_feat(self, item_local_idx):
        return self.data_loader.node_features[self.data_loader.movie_item_indices[item_local_idx]]

    def pretrain_single_domain(self, domain):
        print(f"\n开始预训练 {domain} 域...")
        dataset = self.data_loader.create_bce_dataset(self.interactions, domain)
        best_loss, stale = float("inf"), 0

        for epoch in range(1, self.cfg.pretrain_epochs + 1):
            random.shuffle(dataset)
            total_loss, steps = 0.0, 0

            for batch in self._iter_batches(dataset, self.cfg.batch_size):
                users = torch.LongTensor([x[0] for x in batch]).to(self.cfg.device)
                items = torch.LongTensor([x[1] for x in batch]).to(self.cfg.device)
                labels = torch.FloatTensor([x[2] for x in batch]).to(self.cfg.device)

                if domain == "book":
                    user_feat = torch.stack([self._get_source_user_feat(int(u)) for u in users.cpu().tolist()]).to(self.cfg.device)
                    item_feat = torch.stack([self._get_source_item_feat(int(i)) for i in items.cpu().tolist()]).to(self.cfg.device)
                    preds = self.model.source_cf(users, items, user_feat, item_feat)
                    loss = self.bce_loss(preds, labels)
                    self.optim_source.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.source_cf.parameters(), 1.0)
                    self.optim_source.step()
                else:
                    user_feat = torch.stack([self._get_target_user_feat(int(u)) for u in users.cpu().tolist()]).to(self.cfg.device)
                    item_feat = torch.stack([self._get_target_item_feat(int(i)) for i in items.cpu().tolist()]).to(self.cfg.device)
                    preds = self.model.target_cf(users, items, user_feat, item_feat)
                    loss = self.bce_loss(preds, labels)
                    self.optim_target.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.target_cf.parameters(), 1.0)
                    self.optim_target.step()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            print(f"  [{domain}] epoch={epoch:02d} loss={avg_loss:.4f}")
            if avg_loss + self.cfg.min_delta < best_loss:
                best_loss, stale = avg_loss, 0
            else:
                stale += 1
            if stale >= self.cfg.patience:
                print(f"  [{domain}] 早停触发。")
                break

    def train_user_transfer(self):
        print("\n开始训练 user transfer ...")
        if len(self.aligned_pairs) == 0:
            print("  没有对齐用户对，跳过。")
            return

        best_loss, stale = float("inf"), 0
        for epoch in range(1, self.cfg.transfer_epochs + 1):
            random.shuffle(self.aligned_pairs)
            total_loss, steps = 0.0, 0

            for batch in self._iter_batches(self.aligned_pairs, self.cfg.batch_size):
                source_users = torch.LongTensor([x[0] for x in batch]).to(self.cfg.device)
                target_users = torch.LongTensor([x[1] for x in batch]).to(self.cfg.device)

                source_feat = torch.stack([self._get_source_user_feat(int(u)) for u in source_users.cpu().tolist()]).to(self.cfg.device)
                loss = self.model.train_transfer_alignment(source_feat, target_users)

                self.optim_transfer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.user_transfer.parameters(), 1.0)
                self.optim_transfer.step()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            print(f"  [transfer] epoch={epoch:02d} loss={avg_loss:.4f}")
            if avg_loss + self.cfg.min_delta < best_loss:
                best_loss, stale = avg_loss, 0
            else:
                stale += 1
            if stale >= self.cfg.patience:
                print("  [transfer] 早停触发。")
                break

    def evaluate(self, dataset):
        self.model.eval()
        predictions, labels, user_ids = [], [], []

        with torch.no_grad():
            for item in tqdm(dataset, desc="Ranking评估"):
                su = int(item["source_user_idx"])
                ti = int(item["target_item_idx"])
                source_feat = self._get_source_user_feat(su).unsqueeze(0).to(self.cfg.device)
                target_item = torch.LongTensor([ti]).to(self.cfg.device)
                pred = self.model.predict_cross_domain(source_feat, target_item)

                predictions.append(float(pred.item()))
                labels.append(float(item["label"]))
                user_ids.append(su)

        auc = roc_auc_score(labels, predictions) if len(set(labels)) > 1 else 0.5

        grouped = defaultdict(lambda: {"predictions": [], "labels": []})
        for u, p, y in zip(user_ids, predictions, labels):
            grouped[u]["predictions"].append(float(p))
            grouped[u]["labels"].append(float(y))

        def ndcg(preds, truths, k):
            preds = np.asarray(preds, dtype=float)
            truths = np.asarray(truths, dtype=float)
            kk = min(k, len(preds))
            if kk <= 0:
                return 0.0
            topk = np.argsort(preds)[-kk:][::-1]
            dcg = 0.0
            for i, idx in enumerate(topk):
                dcg += (2 ** truths[idx] - 1) / np.log2(i + 2)
            ideal = np.sort(truths)[::-1]
            ideal_dcg = 0.0
            for i in range(min(kk, len(ideal))):
                ideal_dcg += (2 ** ideal[i] - 1) / np.log2(i + 2)
            return float(dcg / ideal_dcg) if ideal_dcg > 0 else 0.0

        def recall(preds, truths, k):
            preds = np.asarray(preds, dtype=float)
            truths = np.asarray(truths, dtype=float)
            kk = min(k, len(preds))
            if kk <= 0:
                return 0.0
            topk = np.argsort(preds)[-kk:][::-1]
            rel = np.where(truths > 0.5)[0]
            if len(rel) == 0:
                return 0.0
            return float(len(set(topk) & set(rel)) / len(rel))

        def hitrate(preds, truths, k):
            preds = np.asarray(preds, dtype=float)
            truths = np.asarray(truths, dtype=float)
            kk = min(k, len(preds))
            if kk <= 0:
                return 0.0
            topk = np.argsort(preds)[-kk:][::-1]
            rel = np.where(truths > 0.5)[0]
            if len(rel) == 0:
                return 0.0
            return float(len(set(topk) & set(rel)) > 0)

        def precision(preds, truths, k):
            preds = np.asarray(preds, dtype=float)
            truths = np.asarray(truths, dtype=float)
            kk = min(k, len(preds))
            if kk <= 0:
                return 0.0
            topk = np.argsort(preds)[-kk:][::-1]
            rel = sum(truths[i] > 0.5 for i in topk)
            return float(rel / kk)

        def ap(preds, truths, k):
            preds = np.asarray(preds, dtype=float)
            truths = np.asarray(truths, dtype=float)
            kk = min(k, len(preds))
            if kk <= 0:
                return 0.0
            ranked = np.argsort(preds)[-kk:][::-1]
            hit = 0
            precision_sum = 0.0
            for rank, idx in enumerate(ranked, start=1):
                if truths[idx] > 0.5:
                    hit += 1
                    precision_sum += hit / rank
            total_rel_cap = min(int((truths > 0.5).sum()), kk)
            if total_rel_cap == 0:
                return 0.0
            return float(precision_sum / total_rel_cap)

        metrics = {"auc": float(auc), "ndcg": {}, "recall": {}, "hitrate": {}, "precision": {}, "map": {}}
        for k in self.cfg.top_k_list:
            nd_list, re_list, hi_list, pr_list, ap_list = [], [], [], [], []
            for _, data in grouped.items():
                preds, truths = data["predictions"], data["labels"]
                nd_list.append(ndcg(preds, truths, k))
                re_list.append(recall(preds, truths, k))
                hi_list.append(hitrate(preds, truths, k))
                pr_list.append(precision(preds, truths, k))
                ap_list.append(ap(preds, truths, k))
            metrics["ndcg"][k] = float(np.mean(nd_list)) if nd_list else 0.0
            metrics["recall"][k] = float(np.mean(re_list)) if re_list else 0.0
            metrics["hitrate"][k] = float(np.mean(hi_list)) if hi_list else 0.0
            metrics["precision"][k] = float(np.mean(pr_list)) if pr_list else 0.0
            metrics["map"][k] = float(np.mean(ap_list)) if ap_list else 0.0
        return metrics

    def train_cross_domain(self, train_data, val_data):
        print("\n开始训练 NATR 跨域预测头...")
        best_auc, best_state, stale = -1.0, None, 0

        for epoch in range(1, self.cfg.cross_epochs + 1):
            self.model.train()
            random.shuffle(train_data)
            total_loss, steps = 0.0, 0

            for batch in self._iter_batches(train_data, self.cfg.batch_size):
                source_users = [int(x["source_user_idx"]) for x in batch]
                target_items = [int(x["target_item_idx"]) for x in batch]
                labels = torch.FloatTensor([float(x["label"]) for x in batch]).to(self.cfg.device)

                source_feat = torch.stack([self._get_source_user_feat(u) for u in source_users]).to(self.cfg.device)
                target_idx = torch.LongTensor(target_items).to(self.cfg.device)

                preds = self.model.predict_cross_domain(source_feat, target_idx)
                loss = self.bce_loss(preds, labels)

                self.optim_transfer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.user_transfer.parameters()) +
                    list(self.model.item_att.parameters()) +
                    list(self.model.domain_gate.parameters()) +
                    list(self.model.cross_predictor.parameters()), 1.0
                )
                self.optim_transfer.step()

                total_loss += float(loss.item())
                steps += 1

            train_loss = total_loss / max(steps, 1)
            val_metrics = self.evaluate(val_data)
            val_auc = val_metrics["auc"]

            print(
                f"[Epoch {epoch:02d}] train_loss={train_loss:.4f} | "
                f"val_auc={val_auc:.4f} | NDCG@5={val_metrics['ndcg'].get(5, 0):.4f} | "
                f"Precision@5={val_metrics['precision'].get(5, 0):.4f} | MAP@10={val_metrics['map'].get(10, 0):.4f}"
            )

            self.history["cross_epoch"].append(epoch)
            self.history["train_loss"].append(train_loss)
            self.history["val_auc"].append(val_auc)

            epoch_ckpt_dir = self.cfg.output_dir / "epoch_checkpoints"
            epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "history": dict(self.history),
                },
                epoch_ckpt_dir / f"epoch_snapshot_{epoch:03d}.pth",
            )

            if val_auc > best_auc + self.cfg.min_delta:
                best_auc = val_auc
                best_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            if stale >= self.cfg.patience:
                print("早停触发：连续多轮 val auc 未提升。")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        print(f"NATR 训练完成，最佳 val auc={best_auc:.4f}")

    def run(self):
        self.pretrain_single_domain("book")
        self.pretrain_single_domain("movie")
        self.model.refresh_transferred_item_embedding(self.sim_matrix)
        self.train_user_transfer()

        train_data, val_data, test_data = self.data_loader.create_cross_domain_samples(self.aligned_pairs, self.interactions)
        self.train_cross_domain(train_data, val_data)

        # 保存 AUC 训练轨迹与 9 个关键点
        keypoints = save_auc_history_files(self.cfg.output_dir, dict(self.history))
        if keypoints:
            print("\nAUC 关键点（最多9个）:")
            for kp in keypoints:
                print(f"  Point {kp['point_id']}: Epoch {kp['epoch']} -> AUC {kp['auc']:.4f}")

        test_metrics = self.evaluate(test_data)

        torch.save({"model_state_dict": self.model.state_dict()}, self.cfg.output_dir / "natr_model.pth")
        with open(self.cfg.output_dir / "natr_test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({
                "auc": float(test_metrics["auc"]),
                "ndcg": {str(k): float(v) for k, v in test_metrics["ndcg"].items()},
                "recall": {str(k): float(v) for k, v in test_metrics["recall"].items()},
                "hitrate": {str(k): float(v) for k, v in test_metrics["hitrate"].items()},
                "precision": {str(k): float(v) for k, v in test_metrics["precision"].items()},
                "map": {str(k): float(v) for k, v in test_metrics["map"].items()},
            }, f, ensure_ascii=False, indent=2)
        with open(self.cfg.output_dir / "natr_history.pkl", "wb") as f:
            pickle.dump(dict(self.history), f)

        print("\n[TEST]")
        print(f"  AUC: {test_metrics['auc']:.4f}")
        for k in self.cfg.top_k_list:
            print(
                f"  NDCG@{k}: {test_metrics['ndcg'][k]:.4f} | "
                f"Recall@{k}: {test_metrics['recall'][k]:.4f} | "
                f"HitRate@{k}: {test_metrics['hitrate'][k]:.4f} | "
                f"Precision@{k}: {test_metrics['precision'][k]:.4f} | "
                f"MAP@{k}: {test_metrics['map'][k]:.4f}"
            )
        return test_metrics


def main():
    print("=" * 80)
    print("对比试验4：NATR（Transfer-enhanced Item Embedding + Two-level Attention）")
    print("=" * 80)
    print(f"project_root: {config.project_root}")
    print(f"exp_dir:      {config.output_dir}")
    print(f"device:       {config.device}")
    print(f"graph_path:   {config.graph_data_dir / 'semantic_graph.pkl'}")

    data_loader = NATRDataLoader(config)
    interactions = data_loader.extract_interactions()
    aligned_pairs = data_loader.create_aligned_user_pairs()
    sim_matrix = data_loader.build_item_feature_similarity()

    model = NATRCompatModel(
        config,
        num_source_users=len(data_loader.book_user_local),
        num_target_users=len(data_loader.movie_user_local),
        num_source_items=len(data_loader.book_item_local),
        num_target_items=len(data_loader.movie_item_local),
        feature_dim=data_loader.feature_dim,
    )

    trainer = NATRTrainer(config, model, data_loader, interactions, aligned_pairs, sim_matrix)
    trainer.run()

    print("\n结果保存在:", config.output_dir)
    print("详细指标文件:", config.output_dir / "natr_test_metrics.json")
    print("AUC完整轨迹:", config.output_dir / "natr_auc_history.csv")
    print("AUC九个关键点:", config.output_dir / "natr_auc_keypoints_9.txt")


if __name__ == "__main__":
    main()
