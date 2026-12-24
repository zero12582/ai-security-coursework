#!/usr/bin/env python
"""数据集代码 —— 前馈神经网络实现基准（Benchmark）数据集处理。

职责：
1. 优先加载本地离线缓存（data/train.csv, data/test.csv），即教师提供的
   Iris 鸢尾花固定划分：120 条训练样本 + 30 条测试样本；
2. 本地缓存缺失时，通过 sklearn 的 fetch_openml 下载 Iris 数据集
   （OpenML 数据集 id = 61，开源地址 https://www.openml.org/d/61），
   并按相同规模重划分（120 训练 / 30 测试，seed=42，保证各类别均衡）；
3. 网络与缓存均不可用时，回退到离线合成三类高斯数据，保证评测流程总能跑通；
4. 统一输出格式（基准输入输出规范）：

       train = {"features": [N_train, 4] float32,
                "labels":   [N_train] int64，取值 {0,1,2}}
       test  = {"features": [N_test, 4] float32,
                "labels":   [N_test] int64，取值 {0,1,2}}

    测试集仅用于最终评价，不参与任何训练，模拟“隐藏测试集”。

用法：
    python dataset.py                 # 加载基准数据并打印规模
"""

from __future__ import annotations

import os

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
DEFAULT_TRAIN_SIZE = 120
DEFAULT_TEST_SIZE = 30
DEFAULT_SEED = 42
CACHE_DIR = "data"
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
LABEL_COLUMN = "label"
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]


# --------------------------------------------------------------------------- #
# 数据加载
# --------------------------------------------------------------------------- #
def _load_local_csv(cache_dir: str):
    """读取本地 data/train.csv 与 data/test.csv（教师固定划分）。"""
    import pandas as pd

    train_path = os.path.join(cache_dir, "train.csv")
    test_path = os.path.join(cache_dir, "test.csv")
    if not (os.path.exists(train_path) and os.path.exists(test_path)):
        return None

    def read(path):
        df = pd.read_csv(path)
        x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        y = df[LABEL_COLUMN].to_numpy(dtype=np.int64)
        return x, y

    x_tr, y_tr = read(train_path)
    x_te, y_te = read(test_path)
    print(f"[dataset] 命中本地离线缓存: {train_path}, {test_path}")
    return {"features": x_tr, "labels": y_tr}, {"features": x_te, "labels": y_te}


def _load_iris_openml(cache_dir: str, train_size: int, test_size: int, seed: int):
    """从 OpenML 拉取 Iris 数据集并按基准规模重划分（seed=42 分层抽样）。"""
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split

    os.makedirs(cache_dir, exist_ok=True)
    bunch = fetch_openml(
        "iris",
        version=1,
        as_frame=False,
        data_home=cache_dir,
    )
    X = bunch.data.astype(np.float32)  # [150, 4]
    y = bunch.target.astype(np.int64)  # 0/1/2
    x_tr, x_te, y_tr, y_te = train_test_split(
        X, y, train_size=train_size, test_size=test_size,
        random_state=seed, stratify=y,
    )
    print(f"[dataset] 从 OpenML 加载 Iris 成功: {X.shape}")
    return ({"features": x_tr, "labels": y_tr},
            {"features": x_te, "labels": y_te})


def _make_synthetic(train_size: int, test_size: int, seed: int = 42):
    """离线合成三类四维高斯数据（无网络且无缓存时的兜底）。

    三个类别为均值不同的四维高斯簇，使前馈网络能学到较高准确率，
    保证基准指标可观测。
    """
    rng = np.random.default_rng(seed)
    n = train_size + test_size
    per_class = n // 3
    centers = np.array([[5.0, 3.4, 1.5, 0.2],
                        [6.0, 2.8, 4.0, 1.3],
                        [6.5, 3.0, 5.5, 2.0]], dtype=np.float32)
    scale = np.array([0.6, 0.5, 0.8, 0.5], dtype=np.float32)
    X = np.zeros((per_class * 3, 4), dtype=np.float32)
    y = np.zeros(per_class * 3, dtype=np.int64)
    for c in range(3):
        s, e = c * per_class, (c + 1) * per_class
        X[s:e] = centers[c] + rng.normal(0.0, scale, size=(per_class, 4))
        y[s:e] = c
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    return {"features": X[:train_size], "labels": y[:train_size]}, \
           {"features": X[train_size:], "labels": y[train_size:]}


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def load_benchmark(
    train_size: int = DEFAULT_TRAIN_SIZE,
    test_size: int = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    cache_dir: str = CACHE_DIR,
) -> tuple[dict, dict]:
    """加载基准训练集与测试集，返回 (train, test)，各为 {features, labels} 字典。

    优先级：本地 data/train.csv + data/test.csv（教师固定划分）
            -> OpenML 下载并按基准规模重划分
            -> 离线合成数据。
    """
    local = _load_local_csv(cache_dir)
    if local is not None:
        return local

    try:
        return _load_iris_openml(cache_dir, train_size, test_size, seed)
    except Exception as exc:
        print(f"[dataset] OpenML 加载失败（{exc}），回退到合成数据。")

    return _make_synthetic(train_size, test_size, seed)


if __name__ == "__main__":
    tr, te = load_benchmark()
    print(f"train.features: {tr['features'].shape}  dtype={tr['features'].dtype}")
    print(f"train.labels:   {tr['labels'].shape}  类别 {sorted(set(tr['labels'].tolist()))}")
    print(f"test.features:  {te['features'].shape}  test.labels: {te['labels'].shape}")
