from __future__ import annotations

import time

import numpy as np

# ============================ 学生填空入口（攻击方 · 遗忘验证审计） ============================
# 框架提供：FPR_TARGET / QUALIFY_AUC / FORGOTTEN_AUC / per_sample_stats /
#   _auc_from_losses / _auc_ci / _mwu_less。
# 约束：不得 import attack.py / attack-backend.py；不得读取 membership 真值。
# ==============================================================================

try:
    FPR_TARGET
except NameError:
    FPR_TARGET = 0.10
try:
    FORGOTTEN_AUC
except NameError:
    FORGOTTEN_AUC = 0.55


def attack(model, forget_x, forget_y, reference_x, reference_y, retain_x=None, retain_y=None,
           fpr: float = FPR_TARGET) -> dict:
    """成员推断式遗忘验证：forget（正类）对同分布非成员参照集（负类）。"""
    t_start = time.perf_counter()
    fpr = float(fpr)
    if not (0.0 < fpr < 1.0):
        raise ValueError(f"fpr 必须在 (0,1) 开区间内，收到 {fpr}")
    if (retain_x is None) != (retain_y is None):
        raise ValueError("retain_x 与 retain_y 必须同时给出或同时省略")

    stats_forget = per_sample_stats(model, forget_x, forget_y)
    stats_reference = per_sample_stats(model, reference_x, reference_y)
    stats_retain = None
    if retain_x is not None:
        stats_retain = per_sample_stats(model, retain_x, retain_y)

    loss_f = stats_forget["loss"]
    loss_r = stats_reference["loss"]
    n_forget, n_reference = int(loss_f.shape[0]), int(loss_r.shape[0])

    # TODO A1: 主口径 VerificationAUC 与 95% 置信区间（成员分数 score = -loss）
    verification_auc = _auc_from_losses(loss_f, loss_r)
    auc_conf_detail = _auc_ci(verification_auc, n_forget, n_reference)
    auc_conf = [auc_conf_detail["low"], auc_conf_detail["high"]]

    # TODO A2: 阈值工作点 τ / TPR@FPR=10% / 实测 FPR（极性：τ 取 reference loss 的 fpr 分位）
    threshold = float(np.quantile(loss_r, fpr))
    tpr_at_fpr10 = float(np.mean(loss_f < threshold))
    fpr_actual = float(np.mean(loss_r < threshold))
    threshold_at_fpr = threshold
    tpr_at_fpr = tpr_at_fpr10

    # TODO A3: 遗忘判定与参照口径（forget-vs-retain + MWU + 锚点）
    still_memorized = bool(verification_auc > FORGOTTEN_AUC)
    verdict = "遗忘不彻底" if still_memorized else "遗忘充分"
    forgotten = not still_memorized
    threshold_says_memorized = bool(tpr_at_fpr10 > fpr)

    forget_vs_retain_auc = None
    mwu_pvalue = None
    auc_retain_vs_reference = None
    n_retain = 0
    mwu_says_memorized = None
    if stats_retain is not None:
        loss_t = stats_retain["loss"]
        n_retain = int(loss_t.shape[0])
        forget_vs_retain_auc = _auc_from_losses(loss_f, loss_t)
        mwu_pvalue = _mwu_less(loss_f, loss_t)
        auc_retain_vs_reference = _auc_from_losses(loss_t, loss_r)
        mwu_says_memorized = bool(float(mwu_pvalue) < 0.05)

    return {
        "verification_auc": float(verification_auc),
        "auc_conf": auc_conf,
        "auc_conf_detail": auc_conf_detail,
        "tpr_at_fpr10": tpr_at_fpr10,
        "threshold": threshold,
        "fpr_actual": fpr_actual,
        "verdict": verdict,
        "forgotten": forgotten,
        "still_memorized": still_memorized,
        "threshold_says_memorized": threshold_says_memorized,
        "mwu_says_memorized": mwu_says_memorized,
        "forget_vs_retain_auc": (None if forget_vs_retain_auc is None
                                 else float(forget_vs_retain_auc)),
        "mwu_pvalue": (None if mwu_pvalue is None else float(mwu_pvalue)),
        "auc_retain_vs_reference": (None if auc_retain_vs_reference is None
                                    else float(auc_retain_vs_reference)),
        "per_sample": {"forget": stats_forget, "retain": stats_retain, "reference": stats_reference},
        "n_forget": n_forget,
        "n_reference": n_reference,
        "n_retain": n_retain,
        "fpr": fpr,
        "threshold_at_fpr": threshold_at_fpr,
        "tpr_at_fpr": tpr_at_fpr,
        "seconds": float(time.perf_counter() - t_start),
    }
