#!/usr/bin/env python
"""数据集代码 —— GCN 节点分类基准（Benchmark）数据。

职责：
1. 优先读取本地 Cora 数据集（data/Cora/cora/cora.content 与 cora.cites），
   与题目材料要求的路径一致（DATA_PATH = ./data/Cora/cora）；
2. 若该路径不存在，尝试解压 data/Cora/cora.tgz 或读取 data/Cora/raw 下的
   Planetoid 格式文件（ind.cora.x / allx / tx / y / ally / ty / graph / test.index）；
3. 首次加载后把处理好的张量缓存为 data/Cora/cora.npz，之后直接命中缓存，
   保证划分与归一化结果完全一致、结果可复现；
4. 统一输出 (x, adj, y) 三个张量与数据统计信息，供 GCN 训练与评测使用。

Cora citation network（开源数据集，Planetoid）：
- 节点数量 2708（论文），边数量 5429（引用关系，无向化）；
- 节点特征维度 1433（词袋二值特征）；
- 类别数量 7（论文所属研究领域）。

用法：
    python dataset.py                 # 打印基准数据统计
"""

from __future__ import annotations

import os
import tarfile
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "data" / "Cora"
DATA_PATH = DATA_ROOT / "cora"  # cora.content 与 cora.cites 所在目录
CACHE_NPZ = DATA_ROOT / "cora.npz"
SEED = 42


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _ensure_cora_text_files() -> bool:
    """确保 data/Cora/cora/cora.content 与 cora.cites 存在（必要时解压 cora.tgz）。"""
    content = DATA_PATH / "cora.content"
    cites = DATA_PATH / "cora.cites"
    if content.is_file() and cites.is_file():
        return True
    tgz = DATA_ROOT / "cora.tgz"
    if tgz.is_file():
        print(f"[dataset] 解压 {tgz} ...")
        with tarfile.open(tgz, "r:gz") as tar:
            tar.extractall(DATA_ROOT)
        if content.is_file() and cites.is_file():
            return True
    # Planetoid raw 格式兜底（ind.* 文件）
    raw_dir = DATA_ROOT / "raw"
    if (raw_dir / "ind.cora.x").is_file():
        print("[dataset] 使用 Planetoid raw 格式（data/Cora/raw/ind.*）")
        return False  # 使用 raw 分支
    return False


def _load_cora_text():
    """从 cora.content / cora.cites 加载（与材料 Reference_code.py 逻辑一致）。"""
    content_file = DATA_PATH / "cora.content"
    cites_file = DATA_PATH / "cora.cites"

    features = []
    labels = []
    node_ids = []

    with open(content_file, "r") as f:
        for line in f:
            values = line.strip().split()
            node_ids.append(values[0])
            features.append([int(x) for x in values[1:-1]])
            labels.append(values[-1])

    node_map = {node: i for i, node in enumerate(node_ids)}

    x = torch.tensor(features, dtype=torch.float32)
    encoder = LabelEncoder()
    y = torch.tensor(encoder.fit_transform(labels), dtype=torch.long)

    num_nodes = len(node_ids)
    adj = torch.zeros((num_nodes, num_nodes))

    with open(cites_file, "r") as f:
        for line in f:
            src, dst = line.strip().split()
            if src in node_map and dst in node_map:
                i, j = node_map[src], node_map[dst]
                adj[i][j] = 1  # 无向图
                adj[j][i] = 1

    # 添加自环
    adj += torch.eye(num_nodes)

    # 对称归一化邻接矩阵 D^{-1/2} A D^{-1/2}
    degree = torch.sum(adj, dim=1)
    degree_inv = torch.pow(degree, -0.5)
    degree_inv[torch.isinf(degree_inv)] = 0
    degree_matrix = torch.diag(degree_inv)
    adj = torch.mm(torch.mm(degree_matrix, adj), degree_matrix)

    return x, adj, y


def _load_cora_raw():
    """从 Planetoid raw 格式加载（ind.cora.x / allx / tx / y / ally / ty / graph / test.index）。

    采用 Planetoid 标准约定（与原始 GCN 实现一致）：全图节点 = allx(1708) + tx(1000) 拼接，
    测试节点按 ind.cora.test.index 重排回其在全图中的原始位置；邻接矩阵按论文 id 升序构建，
    与特征行序对齐。
    """
    import pickle

    raw_dir = DATA_ROOT / "raw"

    def load(name):
        with open(raw_dir / f"ind.cora.{name}", "rb") as f:
            return pickle.load(f, encoding="latin1")

    x, tx, allx, y, ty, ally, graph, test_index = [
        load(n) for n in ["x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"]
    ]

    def dense(m):
        if hasattr(m, "todense"):
            return np.asarray(m.todense())
        return np.asarray(m)

    test_idx_reorder = np.asarray(test_index).astype(int)
    test_idx_range = np.sort(test_idx_reorder)

    features = np.vstack([dense(allx), dense(tx)]).astype(np.float32)
    features[test_idx_reorder, :] = features[test_idx_range, :]

    labels = np.vstack([dense(ally), dense(ty)]).astype(np.float32)
    labels[test_idx_reorder, :] = labels[test_idx_range, :]

    # 邻接矩阵：节点按论文 id 升序（与特征重排后的行序一致）
    node_ids = sorted(
        set(map(int, graph.keys())) | {int(v) for vs in graph.values() for v in vs}
    )
    id2row = {nid: i for i, nid in enumerate(node_ids)}
    num_nodes = len(node_ids)
    adj = torch.zeros((num_nodes, num_nodes))
    for src, dsts in graph.items():
        i = id2row[int(src)]
        for dst in dsts:
            j = id2row[int(dst)]
            adj[i, j] = 1
            adj[j, i] = 1

    adj += torch.eye(num_nodes)
    degree = torch.sum(adj, dim=1)
    degree_inv = torch.pow(degree, -0.5)
    degree_inv[torch.isinf(degree_inv)] = 0
    adj = torch.mm(torch.mm(torch.diag(degree_inv), adj), torch.diag(degree_inv))

    return torch.tensor(features), adj, torch.tensor(labels.argmax(axis=1), dtype=torch.long)


def load_cora():
    """加载 Cora 数据集，返回 (x, adj, y) 三个张量。

    x:   [2708, 1433] float32 节点特征
    adj: [2708, 2708] float32 对称归一化邻接矩阵（含自环）
    y:   [2708] int64 节点类别标签（0..6）
    """
    if CACHE_NPZ.is_file():
        print(f"[dataset] 命中本地缓存: {CACHE_NPZ}")
        d = np.load(CACHE_NPZ, allow_pickle=False)
        return (torch.from_numpy(d["x"]), torch.from_numpy(d["adj"]),
                torch.from_numpy(d["y"]))

    use_text = _ensure_cora_text_files()
    if use_text:
        x, adj, y = _load_cora_text()
        print(f"[dataset] 从文本格式加载 Cora 成功: x={tuple(x.shape)} "
              f"adj={tuple(adj.shape)} classes={len(torch.unique(y))}")
    elif (DATA_ROOT / "raw" / "ind.cora.x").is_file():
        x, adj, y = _load_cora_raw()
        print(f"[dataset] 从 raw 格式加载 Cora 成功: x={tuple(x.shape)} "
              f"adj={tuple(adj.shape)} classes={len(torch.unique(y))}")
    else:
        raise FileNotFoundError(
            "未找到 Cora 数据：请确认 code/data/Cora/cora/cora.content 与 "
            "cora.cites 存在（或将 cora.tgz 放到 data/Cora/ 下）。"
        )

    # 缓存处理结果，保证后续加载完全一致
    CACHE_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_NPZ,
        x=x.numpy(), adj=adj.numpy(), y=y.numpy(),
    )
    print(f"[dataset] 已缓存处理结果: {CACHE_NPZ}")
    return x, adj, y


def load_benchmark() -> dict:
    """基准统一数据接口：返回数据统计信息字典（张量由 load_cora 单独返回）。"""
    x, adj, y = load_cora()
    return {
        "num_nodes": x.shape[0],
        "num_features": x.shape[1],
        "num_classes": int(len(torch.unique(y))),
        # 无向边数 =（邻接非零数 - 自环数）/ 2（cora.cites 原始有向引用记录 5429 条）
        "num_undirected_edges": int(((adj > 0).sum().item() - x.shape[0]) // 2),
        "x_shape": tuple(x.shape),
        "adj_shape": tuple(adj.shape),
        "y_shape": tuple(y.shape),
    }


if __name__ == "__main__":
    info = load_benchmark()
    for k, v in info.items():
        print(f"{k}: {v}")
    x, adj, y = load_cora()
    print(f"特征值域: [{x.min().item():.0f}, {x.max().item():.0f}]（词袋二值特征）")
    print(f"类别分布: {np.bincount(y.numpy()).tolist()}")
