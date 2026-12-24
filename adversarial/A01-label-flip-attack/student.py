from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（攻击方） ============================
# 拼装后框架（attack-backend.py / dataset.py）提供以下接口，请勿在本文件重复定义：
#   NUM_CLASSES: int = 10
#   load_benchmark(train_size=8000, test_size=2000, seed=42, cache_dir="data",
#                  use_cache=True) -> (train, test)
#   save_npz(path, images, labels)
# 约束：不得 import attack.py（参考答案）或 attack-backend.py。
# ==============================================================================

NUM_CLASSES = 10


def attack(
    images: np.ndarray,
    labels: np.ndarray,
    poison_rate: float = 0.2,
    seed: int = 42,
    num_classes: int = NUM_CLASSES,
) -> dict:
    """随机标签翻转攻击。

    参数
    ----
    images      : [N, 3, 32, 32] float32 干净训练图像（取值 [0,1]）
    labels      : [N] int64 干净训练标签（取值 {0,...,9}）
    poison_rate : 投毒预算比例（默认 0.2，即修改 20% 的样本）
    seed        : 随机种子（默认 42，保证可复现）

    返回
    ----
    {"images": 未修改的投毒图像,
     "labels": 投毒标签,
     "n_modified": 实际修改样本数,
     "poisoned_indices": 被修改标签的样本索引}
    """
    # ---- 数据准备 ----
    images = np.asarray(images, dtype=np.float32).copy()   # [N,3,32,32] float32
    labels = np.asarray(labels, dtype=np.int64).copy()     # [N] int64
    n_train = len(labels)

    # TODO A1: 计算投毒预算 budget
    if poison_rate <= 0 or n_train == 0:
        budget = 0
    else:
        budget = int(np.floor(poison_rate * n_train))
        budget = max(0, min(budget, n_train))

    # TODO A2: 无放回抽取索引并翻转其标签
    rng = np.random.default_rng(seed)
    if budget > 0:
        idx = rng.choice(n_train, size=budget, replace=False).astype(np.int64)
        for i in idx:
            cur = int(labels[i])
            candidates = np.array(
                [c for c in range(num_classes) if c != cur], dtype=np.int64
            )
            labels[i] = int(rng.choice(candidates))
    else:
        idx = np.empty(0, dtype=np.int64)

    return {
        "images": images,
        "labels": labels,
        "n_modified": budget,
        "poisoned_indices": idx,
    }
