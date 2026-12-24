from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（攻击方） ============================
# 本题填 attack-blank.py；defense-blank.py 由防守方填写（互不冲突）。
# 拼装后框架（attack-backend.py / dataset.py）提供以下接口，请勿在本文件重复定义：
#   _jpeg(image: np.ndarray[H,W,3] uint8, quality:int) -> np.ndarray[H,W,3] float32
#   _resize_bilinear(image, new_w:int, new_h:int) -> np.ndarray float32
#   _gaussian_blur(image, sigma:float) -> np.ndarray float32
# 数据shape：sample["image"] 为 RGB uint8 H×W×3（基准 512×512）。
# 约束：attack(sample) 必须返回 {"image": RGB uint8 H×W×3}，与输入同尺寸同 dtype；
#       不得 import attack.py（参考答案）或 attack-backend.py。
# ==============================================================================


def attack(sample: dict) -> dict:
    """组合后处理攻击：JPEG 压缩 -> 缩放 90% -> 双线性还原 -> 高斯模糊。"""
    # ---- 输入读取脚手架（可直接保留）----
    image = np.asarray(sample["image"])
    h, w = image.shape[:2]

    # TODO A1: JPEG 压缩重编码（quality=60，比基线 75 更强地截断中频 DCT 系数）
    out = _jpeg(image, quality=60)

    # TODO A2: 缩放至 90% 再双线性还原（重采样扩散水印能量、破坏 8×8 分块对齐）
    out = _resize_bilinear(out, int(round(w * 0.9)), int(round(h * 0.9)))
    out = _resize_bilinear(out, w, h)

    # TODO A3: 高斯模糊 σ=0.75（低通进一步抑制高频残留水印，通道独立）
    out = _gaussian_blur(out, sigma=0.75)

    # ---- 返回脚手架（契约固定）----
    return {"image": np.clip(out, 0, 255).astype(np.uint8)}
