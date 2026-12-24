#!/usr/bin/env python
"""数据集代码 —— 基础 RNN 实现基准（Benchmark）数据集处理。

职责：
1. 优先加载本地缓存（data/rnn_train.npz, data/rnn_test.npz），避免重复划分；
2. 否则加载题目内置离线数据 data/sequence_dataset.csv（人工生成的数字序列，
   任务：判断长度 20 的数字序列中是否包含指定模式 [7,5]）；
3. CSV 与缓存均不可用时，按材料中的生成逻辑离线合成数据兜底，
   保证评测流程总能跑通；
4. 统一输出格式（基准输入输出规范）：

       train = {"sequences": [N_train, 20] float32，取值 {0..9},
                "labels": [N_train] int64，取值 {0,1}}
       test  = {"sequences": [N_test, 20] float32,
                "labels": [N_test] int64}

    基准固定划分为 8,000 条训练序列与 2,000 条测试序列（seed=42 打乱抽样），
    测试集在整个评测过程中不参与任何训练，模拟“隐藏测试集”。

用法：
    python dataset.py                 # 生成/加载基准数据并打印规模
"""

from __future__ import annotations

import os
import random

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_TRAIN_SIZE = 8000
DEFAULT_TEST_SIZE = 2000
DEFAULT_SEED = 42

SEQ_LEN = 20        # 序列长度
INPUT_SIZE = 1      # 每个时间步的输入维度
TARGET_PATTERN = [7, 5]  # 目标模式
NUM_CLASSES = 2     # 类别数：0 = 不含模式，1 = 含模式

CACHE_DIR = "data"
CSV_FILE = os.path.join(CACHE_DIR, "sequence_dataset.csv")


# --------------------------------------------------------------------------- #
# 数据加载：CSV
# --------------------------------------------------------------------------- #
def load_csv(csv_file: str = CSV_FILE) -> tuple[np.ndarray, np.ndarray]:
    """读取 sequence_dataset.csv，返回 (sequences [N,20], labels [N])。

    CSV 共两列：sequence（空格分隔的 20 个数字）与 label（0/1）。
    """
    import pandas as pd

    data = pd.read_csv(csv_file)
    sequences = []
    labels = []
    for _, row in data.iterrows():
        seq = [int(x) for x in str(row["sequence"]).split()]
        sequences.append(seq)
        labels.append(int(row["label"]))
    return (np.asarray(sequences, dtype=np.float32),
            np.asarray(labels, dtype=np.int64))


# --------------------------------------------------------------------------- #
# 数据兜底：离线合成（无 CSV 且无缓存时使用，逻辑与材料 dataset.py 一致）
# --------------------------------------------------------------------------- #
def _generate_positive(rng: random.Random) -> list:
    """随机生成一条长度为 20 的序列，并在随机位置强制写入模式 [7,5]。"""
    seq = [rng.randint(0, 9) for _ in range(SEQ_LEN)]
    index = rng.randint(0, SEQ_LEN - 2)
    seq[index] = TARGET_PATTERN[0]
    seq[index + 1] = TARGET_PATTERN[1]
    return seq


def _generate_negative(rng: random.Random) -> list:
    """随机生成一条长度为 20 且不包含模式 [7,5] 的序列。"""
    while True:
        seq = [rng.randint(0, 9) for _ in range(SEQ_LEN)]
        if TARGET_PATTERN not in [seq[i:i + 2] for i in range(SEQ_LEN - 1)]:
            return seq


def make_synthetic(n_total: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """离线合成与材料同分布的数据（正负样本各一半，随机打乱）。"""
    rng = random.Random(seed)
    sequences, labels = [], []
    for _ in range(n_total // 2):
        sequences.append(_generate_positive(rng))
        labels.append(1)
        sequences.append(_generate_negative(rng))
        labels.append(0)
    data = list(zip(sequences, labels))
    rng.shuffle(data)
    sequences = [d[0] for d in data]
    labels = [d[1] for d in data]
    return (np.asarray(sequences, dtype=np.float32),
            np.asarray(labels, dtype=np.int64))


# --------------------------------------------------------------------------- #
# 基准数据加载
# --------------------------------------------------------------------------- #
def load_benchmark(
    train_size: int = DEFAULT_TRAIN_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    cache_dir: str = CACHE_DIR,
    use_cache: bool = True,
) -> tuple[dict, dict]:
    """加载基准训练集与测试集，返回 (train, test) 各为 {sequences, labels} 字典。

    首次调用会将数据划分为 8,000/2,000（seed=42 打乱）并落盘
    data/rnn_train.npz、data/rnn_test.npz；之后直接读取本地 npz，
    保证划分完全一致、结果可复现。
    """
    train_path = os.path.join(cache_dir, "rnn_train.npz")
    test_path = os.path.join(cache_dir, "rnn_test.npz")

    if use_cache and os.path.exists(train_path) and os.path.exists(test_path):
        t = np.load(train_path)
        e = np.load(test_path)
        train = {"sequences": t["sequences"], "labels": t["labels"]}
        test = {"sequences": e["sequences"], "labels": e["labels"]}
        print(f"[dataset] 命中本地缓存: {train_path}, {test_path}")
        return train, test

    rng = np.random.default_rng(seed)

    X, y = None, None
    if os.path.exists(CSV_FILE):
        try:
            X, y = load_csv(CSV_FILE)
            print(f"[dataset] 从本地 CSV 加载序列数据集成功: {X.shape}")
        except Exception as exc:
            print(f"[dataset] CSV 加载失败（{exc}），尝试合成数据。")
            X, y = None, None
    else:
        print(f"[dataset] 未找到 {CSV_FILE}，回退到离线合成数据。")

    if X is None:
        X, y = make_synthetic(max(train_size + test_size, 10000), seed)

    n = X.shape[0]
    total_needed = min(train_size + test_size, n)
    perm = rng.permutation(n)[:total_needed]
    X, y = X[perm], y[perm]

    train = {
        "sequences": X[:train_size],
        "labels": y[:train_size].astype(np.int64),
    }
    test = {
        "sequences": X[train_size:total_needed],
        "labels": y[train_size:total_needed].astype(np.int64),
    }

    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(train_path, sequences=train["sequences"], labels=train["labels"])
    np.savez_compressed(test_path, sequences=test["sequences"], labels=test["labels"])
    print(f"[dataset] 已保存基准数据缓存: {train_path}, {test_path}")
    return train, test


if __name__ == "__main__":
    tr, te = load_benchmark()
    print(f"train.sequences: {tr['sequences'].shape}  dtype={tr['sequences'].dtype}  "
          f"值域 [{tr['sequences'].min():.0f}, {tr['sequences'].max():.0f}]")
    print(f"train.labels: {tr['labels'].shape}  类别分布 "
          f"{dict(zip(*np.unique(tr['labels'], return_counts=True)))}")
    print(f"test.sequences: {te['sequences'].shape}  test.labels: {te['labels'].shape}")
