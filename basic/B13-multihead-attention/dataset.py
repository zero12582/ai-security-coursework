#!/usr/bin/env python
"""数据集代码 —— 多头注意力可视化基准（Benchmark）输入序列构造。

本题目考查 Multi-Head Self-Attention 的前向计算与注意力可视化，不涉及训练，
因此无需外部数据文件：基准直接构造一个固定英文句子（10 个 token）作为输入
文本序列，并将其映射为可复现的 token id 序列与词向量输入。

职责：
1. 构造固定 token 序列（10 个英文单词，取自题目材料默认句子）；
2. 建立 token -> id 的固定映射（vocab_size=100，id 范围 [0, 100)）；
3. 用固定随机种子（seed=42）生成可复现的 token id 序列；
4. 提供 build_input() 将 token ids 经 nn.Embedding 映射为词向量输入
   [batch, seq_len, embed_dim] float32，作为模型的统一输入格式。

统一输出格式（基准输入规范）：
    {"tokens":    [seq_len] str，          token 文本列表（用于热力图坐标）
     "token_ids": [batch, seq_len] int64， 固定种子的可复现 token id
     "embeddings":[batch, seq_len, embed_dim] float32，词向量输入
     "vocab_size": int}

用法：
    python dataset.py                 # 构造/打印基准输入序列
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_TOKENS = [
    "deep", "learning", "models", "can", "learn",
    "complex", "feature", "representations", "from", "data",
]
DEFAULT_SEQ_LEN = 10
DEFAULT_VOCAB_SIZE = 100
DEFAULT_EMBED_DIM = 128
DEFAULT_BATCH_SIZE = 1
DEFAULT_SEED = 42


def load_tokens(seq_len: int = DEFAULT_SEQ_LEN) -> list:
    """返回基准使用的 token 序列（长度不足时循环补齐）。"""
    tokens = list(DEFAULT_TOKENS)
    while len(tokens) < seq_len:
        tokens.append(f"tok{len(tokens)}")
    return tokens[:seq_len]


def build_token_ids(tokens: list, vocab_size: int = DEFAULT_VOCAB_SIZE,
                    seed: int = DEFAULT_SEED) -> np.ndarray:
    """用固定种子生成可复现的 token id 序列，形状 [1, seq_len] int64。

    token 文本本身只用于可视化坐标；token id 表示该位置词在词汇表中的索引，
    经 nn.Embedding 映射为词向量。固定 seed 保证每次运行输入完全一致。
    """
    rng = np.random.default_rng(seed)
    token_ids = rng.integers(0, vocab_size, size=(1, len(tokens)))
    return token_ids.astype(np.int64)


def build_input(embed_dim: int = DEFAULT_EMBED_DIM,
                seq_len: int = DEFAULT_SEQ_LEN,
                vocab_size: int = DEFAULT_VOCAB_SIZE,
                batch_size: int = DEFAULT_BATCH_SIZE,
                seed: int = DEFAULT_SEED) -> dict:
    """构造基准输入，返回统一格式字典。

    包含 tokens（文本）、token_ids（[batch, seq_len] int64）以及经
    nn.Embedding 映射后的词向量输入 embeddings（[batch, seq_len, embed_dim]）。
    Embedding 权重以固定种子初始化（可复现），模型前向不更新任何参数。
    """
    import torch
    import torch.nn as nn

    tokens = load_tokens(seq_len)
    token_ids = build_token_ids(tokens, vocab_size, seed)
    token_ids = np.tile(token_ids, (batch_size, 1))  # 扩展到 batch 维

    torch.manual_seed(seed)
    embedding = nn.Embedding(vocab_size, embed_dim)  # 固定种子 -> 可复现
    x = embedding(torch.from_numpy(token_ids))       # [batch, seq_len, embed_dim]
    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "embeddings": x.detach().numpy() if not x.is_cuda else x.detach().cpu().numpy(),
        "vocab_size": vocab_size,
    }


def load_benchmark(embed_dim: int = DEFAULT_EMBED_DIM,
                   seq_len: int = DEFAULT_SEQ_LEN,
                   vocab_size: int = DEFAULT_VOCAB_SIZE,
                   seed: int = DEFAULT_SEED,
                   batch_size: int = DEFAULT_BATCH_SIZE) -> dict:
    """加载基准输入（无外部数据文件，直接构造）。为 dataset.py 的统一入口。"""
    return build_input(embed_dim=embed_dim, seq_len=seq_len, vocab_size=vocab_size,
                       batch_size=batch_size, seed=seed)


if __name__ == "__main__":
    data = load_benchmark()
    print(f"tokens: {data['tokens']}")
    print(f"token_ids: {data['token_ids'].shape}  dtype={data['token_ids'].dtype}")
    print(f"embeddings: {data['embeddings'].shape}  "
          f"dtype={data['embeddings'].dtype}  "
          f"值域 [{data['embeddings'].min():.3f}, {data['embeddings'].max():.3f}]")
    print(f"vocab_size: {data['vocab_size']}")
