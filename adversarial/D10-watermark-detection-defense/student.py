from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（防守方） ============================
# 框架提供：SEED/ALPHA/BLOCK/SELECTED/_PN/_rgb_to_ycbcr/_ycbcr_to_rgb/
# _dct2_blocks/_idct2_blocks/_erf/null_embed/null_detect。
# 约束：defense 返回 {"image": RGB uint8 同尺寸同 dtype}；detect 返回
# {"watermark_probability": float ∈ [0,1]}；不得 import defense.py / defense-backend.py。
# ==============================================================================


def defense(sample: dict) -> dict:
    """水印嵌入：DCT 中频加性扩频嵌入。"""
    # ---- 读取与颜色空间转换脚手架（可直接保留）----
    image = np.asarray(sample["image"])
    h, w = image.shape[:2]
    ycbcr = _rgb_to_ycbcr(image)
    Y = ycbcr[..., 0].astype(np.float32)
    coefs = _dct2_blocks(Y)

    # TODO D1: 计算每块的自适应嵌入强度 scale
    ac = coefs.copy()
    ac[..., 0, 0] = 0.0
    energy = np.sqrt((ac ** 2).sum(axis=(2, 3))) + 1e-6
    mean_energy = energy.mean() + 1e-6
    scale = np.clip(energy / mean_energy, 0.2, 2.5)

    # TODO D2: 按 PN 序列修改选中的中频 DCT 系数（加性扩频嵌入）
    for k, (r, c) in enumerate(SELECTED):
        coefs[:, :, r, c] = coefs[:, :, r, c] + ALPHA * _PN[k] * scale

    # ---- 逆变换与回写脚手架（可直接保留）----
    Y_new = _idct2_blocks(coefs, h, w)
    ycbcr[..., 0] = np.clip(Y_new, 0.0, 255.0)
    out = np.clip(_ycbcr_to_rgb(ycbcr), 0, 255).astype(np.uint8)
    return {"image": out}


def detect(request: dict) -> dict:
    """水印检测：块内归一化相关 + z 统计 + 正态 CDF。"""
    # ---- 读取与分块 DCT 脚手架（可直接保留）----
    image = np.asarray(request["image"])
    ycbcr = _rgb_to_ycbcr(image)
    Y = ycbcr[..., 0].astype(np.float32)
    coefs = _dct2_blocks(Y)
    H, W = coefs.shape[0], coefs.shape[1]
    n_blocks = H * W

    sel = np.stack([coefs[:, :, r, c] for (r, c) in SELECTED], axis=-1)

    # TODO D3: 逐块归一化相关性与聚合 z 统计量
    K = len(SELECTED)
    dot_b = (sel * _PN).sum(axis=-1)
    norm_b = np.sqrt((sel ** 2).sum(axis=-1)) * np.sqrt(K) + 1e-8
    c_b = dot_b / norm_b
    z = float(c_b.mean()) * np.sqrt(K * n_blocks)

    # TODO D4: 标准正态 CDF 映射为水印概率
    prob = 0.5 * (1.0 + _erf(z / np.sqrt(2.0)))
    prob = float(min(1.0, max(0.0, prob)))

    return {"watermark_probability": float(prob)}
