from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

try:
    BaseAttack  # 框架运行时注入
except NameError:
    class BaseAttack:  # 本地自测兜底
        def __init__(self, **params):
            self.params = dict(getattr(self.__class__, "params", {}))
            self.params.update(params)

# ============================ 学生填空入口（攻击方） ============================
# 拼装后框架提供：BaseAttack / _lowpass / _pqmf_quantize / _quantize / SAMPLE_RATE。
# 数据shape：audio 为 float32 mono 一维数组（16 kHz、约 48000 点，取值约 [-1,1]）。
# 约束：name="A_codec" 不可改；process(audio, sample_rate) 返回 float32 mono。
# ==============================================================================


class CodecAttack(BaseAttack):
    """有损编解码隐匿攻击：低通带限 + 子带量化 + 往返重采样。"""

    name = "A_codec"
    params = {
        "codec": "mp3",
        "bitrate_kbps": 64,
        "bits": 8,
        "n_bands": 32,
        "lowpass_hz": 8000,
        "seed": 0,
    }

    def __init__(self, **params):
        super().__init__(**params)

    @staticmethod
    def _bit_penalty(codec: str, bitrate: int) -> int:
        """按码率给出量化位惩罚（码率越低惩罚越大）。"""
        if bitrate <= 32:
            return 3
        if bitrate <= 64:
            return 2
        if bitrate <= 96:
            return 1
        return 0

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """参数: audio float32 mono(16kHz)；返回处理后 float32 mono。"""
        # ---- 参数与低通带限脚手架（可直接保留）----
        codec = self.params["codec"]
        x = audio.astype(np.float64)
        lp = self.params["lowpass_hz"]
        if lp and lp < sample_rate / 2:
            x = _lowpass(x, lp, sample_rate)

        # TODO A1: 计算有效量化位数（应用码率位惩罚）
        bits = max(2, int(self.params["bits"]) - self._bit_penalty(codec, self.params["bitrate_kbps"]))

        # TODO A2: 子带量化（引入带形量化噪声）
        x = _pqmf_quantize(x, self.params["n_bands"], bits)

        # ---- 编码器内部采样率控制流（可直接保留）----
        if codec == "opus":
            internal = 16000
        elif codec == "aac":
            internal = 22050
        else:  # mp3
            internal = 16000 if self.params["bitrate_kbps"] <= 64 else 22050

        # TODO A3: 按内部采样率往返重采样（回到原 sample_rate）
        if internal != sample_rate:
            g = gcd(int(sample_rate), int(internal))
            x = resample_poly(x, int(internal) // g, int(sample_rate) // g)
            g2 = gcd(int(internal), int(sample_rate))
            x = resample_poly(x, int(sample_rate) // g2, int(internal) // g2)

        # ---- 结果返回脚手架（契约固定）----
        return x.astype(np.float32)
