from __future__ import annotations

import numpy as np

try:
    SHADOW_EPOCHS  # 框架运行时注入
except NameError:
    SHADOW_EPOCHS = 40

# ============================ 学生填空入口（攻击方） ============================
# 拼装后框架提供：SHADOW_EPOCHS/SHADOW_BATCH_SIZE/SHADOW_LR、ShadowCNN、
#   _train_shadow、_p_true、load_benchmark、roc_auc_score。
# 约束：不得 import attack.py（参考答案）或 attack-backend.py。
# ==============================================================================


def attack(query_fn, images: np.ndarray, labels: np.ndarray, budget: int = 1,
           fpr_target: float = 0.10, public: dict | None = None, seed: int = 42,
           shadow_epochs: int | None = None, use_shadow: bool = True) -> dict:
    """置信度阈值成员推断攻击（含影子模型校准）。"""
    # ---- 1) 输入转换（保留）----
    images = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    n = len(labels)

    # TODO A1: 黑盒查询与每样本预算
    probs = np.asarray(query_fn(images), dtype=np.float64)
    n_queries = n
    assert n_queries <= budget * n, "查询次数超出预算"

    # ---- 2) 概率 shape 校验（保留，勿改）----
    if probs.shape != (n, 10):
        raise ValueError(f"query_fn 返回形状异常: {probs.shape}，期望 {(n, 10)}")

    # TODO A2: 成员分数 scores = 真实类概率 p_true
    scores = probs[np.arange(n), labels]

    # ---- 3) 影子校准：公开辅助集划分 + 影子模型训练（保留，勿改）----
    s_in = s_out = None
    if use_shadow:
        if public is None:
            public = load_benchmark()["public"]
        pub_img = np.asarray(public["images"], dtype=np.float32)
        pub_lab = np.asarray(public["labels"], dtype=np.int64)
        half = len(pub_lab) // 2
        sh_in_img, sh_in_lab = pub_img[:half], pub_lab[:half]
        sh_out_img, sh_out_lab = pub_img[half:], pub_lab[half:]
        shadow = _train_shadow(sh_in_img, sh_in_lab,
                               epochs=SHADOW_EPOCHS if shadow_epochs is None else shadow_epochs,
                               seed=seed)
        s_in = _p_true(shadow, sh_in_img, sh_in_lab)
        s_out = _p_true(shadow, sh_out_img, sh_out_lab)

    # TODO A3: shadow-out 分位数阈值与成员判定
    if use_shadow and s_out is not None and len(s_out) > 0:
        tau = float(np.quantile(s_out, 1.0 - fpr_target))
        calib_fpr = float(np.mean(s_out >= tau))
        calib_tpr = float(np.mean(s_in >= tau))
        shadow_auc = float(roc_auc_score(
            np.concatenate([np.ones_like(s_in), np.zeros_like(s_out)]),
            np.concatenate([s_in, s_out])))
    else:
        tau = float(np.quantile(scores, 1.0 - fpr_target))
        calib_fpr = float(np.mean(scores >= tau))
        calib_tpr = float("nan")
        shadow_auc = float("nan")

    predictions = (scores >= tau).astype(np.int64)

    # ---- 4) 返回指标（保留，勿改）----
    return {
        "scores": scores.astype(np.float64),
        "predictions": predictions,
        "threshold": tau,
        "fpr_target": float(fpr_target),
        "shadow_auc": shadow_auc,
        "n_queries": int(n_queries),
        "calib_fpr_at_tau": calib_fpr,
        "calib_tpr_at_tau": calib_tpr,
        "use_shadow": bool(use_shadow),
    }
