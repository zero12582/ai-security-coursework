from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（防守方） ============================
# 拼装后框架提供：load_npz / save_npz。约束：输出规模为原集 (1+copies) 倍；
# 图像与标签一一对应、标签不得改变；不得 import defense.py / defense-backend.py。
# ==============================================================================


def defend(
    images: np.ndarray,
    labels: np.ndarray,
    seed: int = 42,
    max_shift: int = 2,
    copies: int = 1,
) -> dict:
    """数据增强防御：每个样本附加 copies 份随机平移副本。"""
    # ---- 数据准备（可直接保留）----
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)

    rng = np.random.default_rng(seed)
    n = images.shape[0]

    new_imgs = [images]
    new_lbls = [labels]
    for _ in range(copies):
        aug = images.copy()

        # TODO D1: 采样每个样本的平移量
        sh = rng.integers(-max_shift, max_shift + 1, size=(n, 2))

        # TODO D2: 逐样本循环移位
        for i in range(n):
            aug[i] = np.roll(aug[i], shift=(int(sh[i, 0]), int(sh[i, 1])), axis=(1, 2))

        # ---- 追加副本脚手架（保留，勿改）----
        new_imgs.append(aug)
        new_lbls.append(labels.copy())

    out_images = np.concatenate(new_imgs, axis=0).astype(np.float32)
    out_labels = np.concatenate(new_lbls, axis=0).astype(np.int64)
    return {"images": out_images, "labels": out_labels, "n_augmented": n * copies}
