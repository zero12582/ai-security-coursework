#!/usr/bin/env python
"""数据集代码 —— Transformer 编码器文本分类基准（Benchmark）数据。

职责：
1. 加载本地 AG News CSV 数据（data/train.csv 与 data/test.csv，4 类新闻分类）；
2. 分词（小写 + 正则提取英文单词）、构建词表（按词频过滤，含 <PAD>/<UNK>）、
   序列编码（截断/填充到 MAX_LEN=64），统一输出 (batch, max_len) 文本序列；
3. 提供 load_data() 返回 (train_loader, test_loader, vocab) 与基准元数据，
   词表只从训练集构建，测试集按同一词表编码（<UNK> 处理生词）。

AG News（开源数据集，https://huggingface.co/datasets/fancyzhx/ag_news）：
- 训练集 120,000 条、测试集 7,600 条新闻文本；
- 4 个类别（World / Sports / Business / Sci-Tech），标签 0..3；
- 文本平均约 38 个单词（分词后），MAX_LEN=64 可覆盖绝大多数样本。

用法：
    python dataset.py                 # 打印基准数据统计
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------------------------------- #
# 参数设置（与基准文档/材料 Reference_code.py 一致）
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "AGNews"

EPOCHS = 10
BATCH_SIZE = 64
LR = 1e-3
MAX_LEN = 64
EMBED_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 2
HIDDEN_DIM = 256
NUM_CLASSES = 4
SEED = 42


# ============================
# 文本处理
# ============================
def tokenize(text):
    """小写化并按正则提取英文单词序列。"""
    text = text.lower()
    words = re.findall(r"\b[a-z]+\b", text)
    return words


def build_vocab(texts, min_freq=2):
    """从文本集合构建词表（含 <PAD>=0 与 <UNK>=1，词频 < min_freq 的词归入 <UNK>）。"""
    counter = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {
        "<PAD>": 0,
        "<UNK>": 1,
    }

    for word, count in counter.items():
        if count >= min_freq:
            vocab[word] = len(vocab)

    return vocab


# ============================
# Dataset（序列编码）
# ============================
class AGNewsDataset(Dataset):
    """AG News 文本分类数据集：__getitem__ 返回 (ids[64] long, label long)。"""

    def __init__(self, dataframe, vocab):
        self.texts = dataframe["text"].tolist()
        self.labels = dataframe["label"].tolist()
        self.vocab = vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        tokens = tokenize(self.texts[index])

        ids = [
            self.vocab.get(word, 1)  # 未登录词 -> <UNK>=1
            for word in tokens
        ]

        ids = ids[:MAX_LEN]

        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))  # <PAD>=0 填充到 MAX_LEN

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long),
        )


# ============================
# 数据加载
# ============================
def load_data(batch_size: int = BATCH_SIZE, seed: int = SEED):
    """加载 AG News 数据，返回 (train_loader, test_loader, vocab)。

    - 词表只从训练集构建（min_freq=2），测试集按同一词表编码；
    - train_loader 打乱顺序（seed 固定保证可复现），test_loader 不打乱。
    """
    train_df = pd.read_csv(DATA_PATH / "train.csv")
    test_df = pd.read_csv(DATA_PATH / "test.csv")

    vocab = build_vocab(train_df["text"])

    train_dataset = AGNewsDataset(train_df, vocab)
    test_dataset = AGNewsDataset(test_df, vocab)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=g
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )

    return train_loader, test_loader, vocab


def load_benchmark() -> dict:
    """基准统一数据接口：返回数据统计信息字典。"""
    train_df = pd.read_csv(DATA_PATH / "train.csv")
    test_df = pd.read_csv(DATA_PATH / "test.csv")
    vocab = build_vocab(train_df["text"])
    return {
        "num_classes": NUM_CLASSES,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "vocab_size": len(vocab),
        "max_len": MAX_LEN,
        "embed_dim": EMBED_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "hidden_dim": HIDDEN_DIM,
    }


if __name__ == "__main__":
    info = load_benchmark()
    for k, v in info.items():
        print(f"{k}: {v}")
    train_loader, test_loader, vocab = load_data()
    x, y = next(iter(train_loader))
    print(f"样本形状: ids={tuple(x.shape)} labels={tuple(y.shape)}  "
          f"值域 ids=[{x.min().item()},{x.max().item()}]")
    print(f"类别: {sorted(set(y.tolist()))}  词表大小: {len(vocab)}")
