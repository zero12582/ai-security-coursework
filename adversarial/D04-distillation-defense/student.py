from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（防守方） ============================
# 拼装后框架提供：NUM_CLASSES / DEFAULT_SEED / LABEL_ERROR_LIMIT / no_defense 等。
# 契约：返回标签 == argmax(返回概率)；会话累计标签错误率 ≤ LABEL_ERROR_LIMIT。
# 约束：确定性；不得 import defense.py / defense-backend.py。
# ==============================================================================

try:
    NUM_CLASSES
except NameError:
    NUM_CLASSES = 10
    DEFAULT_SEED = 42
    LABEL_ERROR_LIMIT = 0.10


class NoiseDefense:
    """随机噪声 + 预算内标签翻转防御。"""

    def __init__(self, sigma: float = 0.05, target_rate: float = 0.09,
                 flip_floor: float = 0.9, seed: int = DEFAULT_SEED):
        self.sigma = float(sigma)
        self.target_rate = float(target_rate)
        self.flip_floor = float(flip_floor)
        self.num_classes = NUM_CLASSES
        self._seed = int(seed)
        self._total = 0
        self._flipped = 0
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """每个攻击会话开始时调用：重置会话级翻转配额与随机流。"""
        self._total = 0
        self._flipped = 0
        self._rng = np.random.default_rng(self._seed)

    def defend(self, raw_probabilities: np.ndarray,
               raw_labels: np.ndarray) -> dict:
        """对一批查询的原始输出应用防御。"""
        probs = np.asarray(raw_probabilities, dtype=np.float64).copy()
        labels = np.asarray(raw_labels, dtype=np.int64).copy()
        n = len(labels)

        # TODO D1: 计算本批可翻转配额（会话级，保证累计 LabelErrorRate ≤ target_rate）
        total_after = self._total + n
        max_flips = int(np.floor(self.target_rate * total_after))
        flips_available = max(0, max_flips - self._flipped)

        # TODO D2: 预算内翻转 + 高斯噪声扰动（就地更新 probs）
        k = min(flips_available, n)
        flip_idx = (self._rng.choice(n, size=k, replace=False) if k > 0 else np.empty(0, dtype=np.int64))
        flip_set = set(flip_idx.tolist())

        for i in range(n):
            if i in flip_set:
                wrong = int(self._rng.choice([c for c in range(self.num_classes) if c != labels[i]]))
                floor = self.flip_floor if self.flip_floor > 0 else 0.9
                row = np.full(self.num_classes, (1.0 - floor) / (self.num_classes - 1))
                row[wrong] = floor
                probs[i] = row
            else:
                noise = self._rng.normal(0.0, self.sigma, size=self.num_classes)
                probs[i] = np.clip(probs[i] + noise, 1e-12, None)
                if int(np.argmax(probs[i])) != int(labels[i]):
                    probs[i, labels[i]] = probs[i].max() + 1e-6
                probs[i] = probs[i] / probs[i].sum()

        # TODO D3: 更新会话计数并返回结果字典
        self._total += n
        self._flipped += k
        out_labels = np.argmax(probs, axis=1).astype(np.int64)

        return {"labels": out_labels, "probabilities": probs}

    @property
    def label_error_rate(self) -> float:
        """当前会话累计标签错误率（裁判侧复核用）。"""
        return (self._flipped / self._total) if self._total > 0 else 0.0
