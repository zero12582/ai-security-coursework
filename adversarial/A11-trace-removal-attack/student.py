from __future__ import annotations

import io

import numpy as np
from PIL import Image

# ============================ 学生填空入口（攻击方） ============================
# 框架提供：to_pil / from_pil / resize_pair / JPEG_QUALITIES。
# 约束：apply(image) 返回同尺寸、同 dtype 的 RGB uint8 (H,W,3)；
#       不得 import attack.py / attack-backend.py。
# ==============================================================================


class JPEGReencodeAttack:
    """痕迹隐匿攻击：JPEG 有损重编码，扰动高频取证特征。"""

    name = "jpeg"

    def __init__(self, quality: int = 85, seed: int = 42) -> None:
        self.quality = quality
        self.seed = seed

    def apply(self, image: np.ndarray) -> np.ndarray:
        """参数: image RGB uint8 H×W×3；返回同尺寸同 dtype RGB uint8。"""
        # ---- 输入转换与内存缓冲脚手架 ----
        img = to_pil(np.asarray(image, dtype=np.uint8))
        buf = io.BytesIO()

        # TODO A1: JPEG 有损编码（写入内存缓冲）
        img.save(buf, format="JPEG", quality=self.quality)
        buf.seek(0)

        # TODO A2: JPEG 解码回 RGB uint8 数组
        out = from_pil(Image.open(buf))

        return np.asarray(out, dtype=np.uint8)


def attack(sample: dict, quality: int = 85, seed: int = 42) -> dict:
    """模块级委托入口（backend 保留接口）。"""
    return {"image": JPEGReencodeAttack(quality=quality, seed=seed).apply(sample["image"])}
