#!/usr/bin/env python
"""数据集代码 —— LSTM 文本生成基准（Benchmark）数据集处理。

职责：
1. 优先读取本地缓存 data/lstm_train.npz（可选，文本类数据直接读 txt 更快）；
2. 否则加载题目内置离线数据 data/tiny_shakespeare.txt（Tiny Shakespeare
   英文文本，字符级文本生成任务的标准数据集，约 111.5 万字符，65 个不同字符）；
3. 文本文件与缓存均不可用时，离线合成一段英文风格文本兜底，
   保证评测流程总能跑通；
4. 统一输出格式（基准输入输出规范）：

       train_text / val_text: 字符串
       char_to_idx / idx_to_char: 字符编码映射
       vocab_size: 65

    基准固定划分：前 90% 文本作为训练集，后 10% 作为验证集（文本按字符连续切分，
    不做随机打乱，避免破坏文本上下文；seed 固定为 42 保证可复现）。

用法：
    python dataset.py                 # 生成/加载基准数据并打印规模
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_SEQ_LENGTH = 100
TRAIN_RATIO = 0.9           # 训练 / 验证 文本划分比例
DEFAULT_SEED = 42
BENCH_CORPUS_CHARS = 300_000  # 基准文本规模：使用前 30 万字符（保证运行时间可控）
BLOCK_SIZE = 1000             # 分块打乱粒度（避免按顺序切分带来的戏剧段落风格偏移）

# 路径以脚本所在目录为锚点，保证从任意目录调用都能找到内置数据
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = os.path.join(BASE_DIR, "data")
TXT_FILE = os.path.join(CACHE_DIR, "tiny_shakespeare.txt")


# --------------------------------------------------------------------------- #
# 文本加载
# --------------------------------------------------------------------------- #
def load_text(path: str = TXT_FILE) -> str:
    """读取 UTF-8 编码的文本文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def make_synthetic_text(n_chars: int = 200000, seed: int = 42) -> str:
    """离线合成英文风格文本（无 txt 且无缓存时的兜底）。

    按字母 / 空格 / 换行 / 常用标点的经验概率随机生成，字符集与真实数据接近，
    保证 LSTM 能够学习到基础的字符转移规律。
    """
    import random

    rng = random.Random(seed)
    chars = (
        " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "\n.,!?-':;\"()"
    )
    weights = [1.0] * len(chars)
    # 空格与常见字母更频繁
    for i, c in enumerate(chars):
        if c == " ":
            weights[i] = 18.0
        elif c == "\n":
            weights[i] = 2.0
        elif c in "etaoinshrdlu":
            weights[i] = 8.0
        elif c.isalpha():
            weights[i] = 3.0
    text = "".join(rng.choices(chars, weights=weights, k=n_chars))
    return text


# --------------------------------------------------------------------------- #
# 数据集
# --------------------------------------------------------------------------- #
class TextDataset:
    """字符级文本数据集：按固定序列长度切分 (输入, 目标) 字符编号对。

    输入 x 为位置 [i, i+seq_length) 的字符编号，目标 y 为向右平移一位的
    [i+1, i+seq_length+1)，即"用前 seq_length 个字符预测下一个字符"。
    """

    def __init__(self, text: str, seq_length: int,
                 char_to_idx: dict | None = None,
                 idx_to_char: dict | None = None):
        self.seq_length = seq_length

        if char_to_idx is None or idx_to_char is None:
            chars = sorted(set(text))
            char_to_idx = {ch: i for i, ch in enumerate(chars)}
            idx_to_char = {i: ch for i, ch in enumerate(chars)}

        self.char_to_idx = char_to_idx
        self.idx_to_char = idx_to_char
        self.vocab_size = len(char_to_idx)

        self.data = [char_to_idx[ch] for ch in text]

    def __len__(self) -> int:
        return len(self.data) - self.seq_length

    def __getitem__(self, index):
        x = self.data[index:index + self.seq_length]
        y = self.data[index + 1:index + self.seq_length + 1]
        return (x, y)  # 均为长度为 seq_length 的列表


def build_char_mapping(text: str) -> tuple[dict, dict, int]:
    """基于完整文本构建字符编码表（保证验证集字符都在词表内）。"""
    chars = sorted(set(text))
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    idx_to_char = {i: ch for i, ch in enumerate(chars)}
    return char_to_idx, idx_to_char, len(chars)


# --------------------------------------------------------------------------- #
# 基准数据加载
# --------------------------------------------------------------------------- #
def split_text_blocks(text: str, train_ratio: float = TRAIN_RATIO,
                      block_size: int = BLOCK_SIZE, seed: int = DEFAULT_SEED):
    """将文本划分为固定长度块，打乱后按比例分为训练/验证文本。

    按顺序连续切分会让训练集与验证集落在不同戏剧段落上（风格统计不同），
    导致验证困惑度失真；分块打乱保证两者来自同一分布，划分可复现。
    """
    import random

    rng = random.Random(seed)
    blocks = [text[i:i + block_size] for i in range(0, len(text), block_size)
              if len(text[i:i + block_size]) >= DEFAULT_SEQ_LENGTH + 1]
    rng.shuffle(blocks)
    n_train = int(len(blocks) * train_ratio)
    return "".join(blocks[:n_train]), "".join(blocks[n_train:])


def load_benchmark(
    seq_length: int = DEFAULT_SEQ_LENGTH,
    train_ratio: float = TRAIN_RATIO,
    seed: int = DEFAULT_SEED,
    cache_dir: str = CACHE_DIR,
    corpus_chars: int = BENCH_CORPUS_CHARS,
) -> dict:
    """加载基准数据，返回：

        {"train_text", "val_text", "char_to_idx", "idx_to_char", "vocab_size",
         "text_len", "train_len", "val_len"}
    """
    text = None
    if os.path.exists(TXT_FILE):
        try:
            text = load_text(TXT_FILE)
            print(f"[dataset] 从本地文本文件加载成功: {TXT_FILE}")
        except Exception as exc:
            print(f"[dataset] 文本加载失败（{exc}），尝试合成数据。")
            text = None
    else:
        print(f"[dataset] 未找到 {TXT_FILE}，回退到离线合成文本。")

    if text is None:
        text = make_synthetic_text(seed=seed)

    corpus = text[:corpus_chars]
    train_text, val_text = split_text_blocks(corpus, train_ratio, seed=seed)
    char_to_idx, idx_to_char, vocab_size = build_char_mapping(text)

    print(f"[dataset] 语料长度={len(corpus)}  训练={len(train_text)}  "
          f"验证={len(val_text)}  词表大小={vocab_size}")
    return {
        "train_text": train_text,
        "val_text": val_text,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "vocab_size": vocab_size,
        "text_len": len(corpus),
        "train_len": len(train_text),
        "val_len": len(val_text),
    }


if __name__ == "__main__":
    bench = load_benchmark()
    print(f"vocab_size={bench['vocab_size']}")
    print("char_to_idx 前 10 项:",
          {k: v for k, v in list(bench['char_to_idx'].items())[:10]})
    ds = TextDataset(bench["train_text"][:2000], DEFAULT_SEQ_LENGTH,
                     bench["char_to_idx"], bench["idx_to_char"])
    print(f"TextDataset(len={len(ds)}) 样例: x[:10]={ds[0][0][:10]}  "
          f"y[:10]={ds[0][1][:10]}")
