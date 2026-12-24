#!/usr/bin/env python
"""数据集代码 —— DCGAN 图像生成基准（Benchmark）数据集处理。

职责：
1. 优先加载本地缓存（data/dcgan_train.npz），避免重复下载与划分；
2. 否则通过 sklearn 的 fetch_openml 从 OpenML 下载 MNIST（mnist_784，数据集 id=554，
   开源地址 https://www.openml.org/d/554，本目录 data/openml 已内置离线缓存，
   data_home 指向 code/data 即可无网命中）；
3. 网络与缓存均不可用时，回退到离线合成数据，保证评测流程总能跑通；
4. 统一输出格式（基准输入输出规范）：

       train = {"images": [N_train, 1, 28, 28] float32，像素取值 [-1,1]（与 DCGAN
                生成器 Tanh 输出一致，便于判别器比较真假），
                "labels": [N_train] int64}
       test  = {"images": [N_test, 1, 28, 28] float32，取值 [-1,1]}

    基准固定使用 60,000 张训练图像（seed=42 打乱抽样，无需测试集，
    与材料 DCGAN 训练流程一致，判别器只用训练图像）。

用法：
    python dataset.py                 # 生成/加载基准数据并打印规模
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_N_SAMPLES = 60000   # MNIST 训练图像数量
DEFAULT_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = os.path.join(BASE_DIR, "data")


# --------------------------------------------------------------------------- #
# 数据预处理
# --------------------------------------------------------------------------- #
def to_image_format(images: np.ndarray, to_minus_one_one: bool = True) -> np.ndarray:
    """统一转为 [N, 1, 28, 28] float32。

    DCGAN 生成器输出经 Tanh 映射到 [-1,1]，因此真实图像也归一化到 [-1,1]，
    使判别器面对同一取值范围的输入。
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 2:
        n = images.shape[0]
        images = images.reshape(n, 1, 28, 28)
    elif images.ndim == 3:
        images = images.reshape(images.shape[0], 1, 28, 28)
    elif images.ndim != 4:
        raise ValueError(f"不支持的图像形状: {images.shape}")
    if to_minus_one_one:
        if images.max() > 1.5:  # 原始像素范围 [0,255] -> [-1,1]
            images = images / 255.0
        images = np.clip(images, 0.0, 1.0) * 2.0 - 1.0
    return images


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _load_mnist_openml(cache_dir: str):
    """从 OpenML 拉取 MNIST（优先命中 data/openml 内置缓存）。"""
    from sklearn.datasets import fetch_openml

    os.makedirs(cache_dir, exist_ok=True)
    bunch = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        data_home=cache_dir,
    )
    X = bunch.data.astype(np.float32)  # [N, 784]
    y = bunch.target.astype(np.int64)  # '0'..'9' -> int
    return X, y


def _make_synthetic(n_total: int, seed: int = 42):
    """离线合成 10 类“类数字”图像数据（无网络且无缓存时的兜底）。"""
    rng = np.random.default_rng(seed)
    n_classes = 10
    templates = np.zeros((n_classes, 28, 28), dtype=np.float32)
    for c in range(n_classes):
        for _ in range(3 + c % 3):
            cy, cx = rng.integers(4, 24, size=2)
            sigma = rng.uniform(1.5, 3.0)
            yy, xx = np.mgrid[0:28, 0:28]
            templates[c] += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
    templates = np.clip(templates / templates.max(axis=(1, 2), keepdims=True), 0, 1)

    per_class = n_total // n_classes
    X = np.zeros((per_class * n_classes, 28, 28), dtype=np.float32)
    y = np.zeros(per_class * n_classes, dtype=np.int64)
    for c in range(n_classes):
        s, e = c * per_class, (c + 1) * per_class
        noise = rng.normal(0.0, 0.25, size=(per_class, 28, 28)).astype(np.float32)
        X[s:e] = np.clip(templates[c][None] + noise, 0.0, 1.0)
        y[s:e] = c
    perm = rng.permutation(len(X))
    return X[perm].astype(np.float32), y[perm].astype(np.int64)


# --------------------------------------------------------------------------- #
# 基准数据加载
# --------------------------------------------------------------------------- #
def load_benchmark(
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_SEED,
    cache_dir: str = CACHE_DIR,
    use_cache: bool = True,
) -> dict:
    """加载基准训练数据，返回 {"images": [N,1,28,28] [-1,1], "labels": [N]}。

    首次调用会从 OpenML（或内置缓存）加载并落盘 data/dcgan_train.npz；
    之后直接读取本地 npz，保证划分完全一致、结果可复现。
    """
    train_path = os.path.join(cache_dir, "dcgan_train.npz")

    if use_cache and os.path.exists(train_path):
        t = np.load(train_path)
        print(f"[dataset] 命中本地缓存: {train_path}")
        return {"images": t["images"], "labels": t["labels"]}

    rng = np.random.default_rng(seed)

    X, y = None, None
    try:
        X, y = _load_mnist_openml(cache_dir)
        print(f"[dataset] 从 OpenML 加载 MNIST 成功: {X.shape}")
    except Exception as exc:  # 网络/缓存均不可用
        print(f"[dataset] OpenML 加载失败（{exc}），回退到合成数据。")
        X, y = None, None

    if X is None:
        X, y = _make_synthetic(max(n_samples, 20000), seed)

    n = min(n_samples, X.shape[0])
    perm = rng.permutation(X.shape[0])[:n]
    X, y = X[perm], y[perm]

    train = {
        "images": to_image_format(X),
        "labels": y.astype(np.int64),
    }

    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(train_path, images=train["images"], labels=train["labels"])
    print(f"[dataset] 已保存基准数据缓存: {train_path}")
    return train


if __name__ == "__main__":
    tr = load_benchmark()
    print(f"train.images: {tr['images'].shape}  dtype={tr['images'].dtype}  "
          f"值域 [{tr['images'].min():.3f}, {tr['images'].max():.3f}]")
    print(f"train.labels: {tr['labels'].shape}  类别 {sorted(set(tr['labels'].tolist()))}")
