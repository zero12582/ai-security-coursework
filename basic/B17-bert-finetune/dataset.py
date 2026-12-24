#!/usr/bin/env python
"""数据集代码 —— 预训练 BERT 微调基准（Benchmark）数据集处理。

职责：
1. 优先读取本地 CSV 缓存（data/AGNews/train.csv, data/AGNews/test.csv），
   AG News 数据集（本地内置，无需联网下载）；
2. 本地文件缺失时回退到离线合成文本数据，保证评测流程总能跑通；
3. 统一输出格式（基准输入输出规范）：

       train = {"texts":  [N_train] str，新闻文本,
                "labels": [N_train] int64，取值 {0,1,2,3}}
       test  = {"texts":  [N_test] str,
                "labels": [N_test] int64}

    AG News 完整训练集 120,000 条、测试集 7,600 条；基准默认从训练集
    固定抽样 4,000 条（seed=42 打乱）进行轻量微调，测试集使用全量 7,600 条，
    测试集在整个评测过程中不参与任何训练。

用法：
    python dataset.py                 # 生成/加载基准数据并打印规模
"""

from __future__ import annotations

import os

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_TRAIN_SIZE = 4000
DEFAULT_TEST_SIZE = 7600   # AG News 测试集全量
DEFAULT_SEED = 42
DATA_DIR = "data/AGNews"

# 合成兜底模板（每类 3 条，循环扩充）
_SYNTH_TEMPLATES = {
    0: [
        "the company reported quarterly earnings above analyst expectations today",
        "shares rose after the firm announced a new partnership with a major retailer",
        "the board approved a dividend increase following strong annual results",
    ],
    1: [
        "lawmakers debated the new bill on the floor of the parliament for hours",
        "the government announced a new policy to address rising health care costs",
        "candidates clashed over economic issues in the latest televised debate",
    ],
    2: [
        "the latest smartphone model was unveiled at the annual technology conference",
        "scientists demonstrated a breakthrough method for efficient battery storage",
        "the startup released a new artificial intelligence tool for developers",
    ],
    3: [
        "the team secured a dramatic victory in the final minutes of the match",
        "the championship race was decided by a photo finish on the last lap",
        "fans celebrated as the club qualified for the playoffs after a long season",
    ],
}


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _load_agnews_csv(data_dir: str = DATA_DIR):
    """从本地 CSV 读取 AG News 训练集与测试集。"""
    import pandas as pd

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        raise FileNotFoundError(f"未找到 AG News CSV 文件: {data_dir}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return (train_df["text"].tolist(), train_df["label"].astype(np.int64).tolist()), \
           (test_df["text"].tolist(), test_df["label"].astype(np.int64).tolist())


def _make_synthetic(n_train: int, n_test: int, seed: int = 42):
    """离线合成 4 类新闻文本数据（本地 CSV 缺失时的兜底）。"""
    rng = np.random.default_rng(seed)

    def sample(n):
        texts, labels = [], []
        for _ in range(n):
            c = int(rng.integers(0, 4))
            t = _SYNTH_TEMPLATES[c][int(rng.integers(0, 3))]
            # 随机拼接片段，模拟长度变化
            if rng.random() < 0.3:
                t = t + " " + _SYNTH_TEMPLATES[c][int(rng.integers(0, 3))]
            texts.append(t)
            labels.append(c)
        return texts, labels

    return sample(n_train), sample(n_test)


def load_benchmark(
    train_size: int = DEFAULT_TRAIN_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    data_dir: str = DATA_DIR,
) -> tuple[dict, dict]:
    """加载基准训练集与测试集，返回 (train, test) 各为 {texts, labels} 字典。

    训练集以 seed=42 固定抽样 train_size 条（保证可复现），测试集取全量前
    test_size 条（默认全量 7,600）。
    """
    try:
        (tr_texts, tr_labels), (te_texts, te_labels) = _load_agnews_csv(data_dir)
        print(f"[dataset] 从本地 CSV 加载 AG News 成功: "
              f"train={len(tr_texts)} test={len(te_texts)}")
    except Exception as exc:
        print(f"[dataset] 本地 CSV 加载失败（{exc}），回退到合成数据。")
        (tr_texts, tr_labels), (te_texts, te_labels) = _make_synthetic(
            max(train_size * 3, 12000), test_size, seed)

    # 训练集固定抽样（seed=42 打乱，可复现）
    rng = np.random.default_rng(seed)
    n_tr = len(tr_texts)
    perm = rng.permutation(n_tr)[:min(train_size, n_tr)]
    train = {
        "texts": [tr_texts[i] for i in perm],
        "labels": np.asarray([tr_labels[i] for i in perm], dtype=np.int64),
    }
    # 测试集全量（或按需抽样）
    n_te = len(te_texts)
    te_perm = rng.permutation(n_te)[:min(test_size, n_te)]
    test = {
        "texts": [te_texts[i] for i in te_perm],
        "labels": np.asarray([te_labels[i] for i in te_perm], dtype=np.int64),
    }
    return train, test


if __name__ == "__main__":
    tr, te = load_benchmark()
    print(f"train.texts: {len(tr['texts'])} 条  labels: {tr['labels'].shape}  "
          f"类别 {sorted(set(tr['labels'].tolist()))}")
    print(f"test.texts:  {len(te['texts'])} 条  labels: {te['labels'].shape}")
    print("样例:", tr["texts"][0][:80], "->", tr["labels"][0])
