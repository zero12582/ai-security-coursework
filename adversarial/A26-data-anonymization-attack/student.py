from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（攻击方 · 最近邻重识别） ============================
# 拼装后框架提供：parse_cell / _get_cell / resolve_published /
#   _numeric_distance / _categorical_distance。
# 约束：不得 import attack.py / attack-backend.py；不得使用 target_true_index / truth_df。
# ==============================================================================


def qi_distance(target_row, published_df, qi_columns, ctx=None, weights=None) -> np.ndarray:
    """目标行到每条发布记录的加权距离（float64[n_pub]）。"""
    cols = [str(c) for c in qi_columns]
    if ctx is None or ctx.get("qi_columns") != cols:
        ctx = resolve_published(published_df, cols)
    n = ctx["n_published"]
    total = np.zeros(n, dtype=np.float64)
    for col in cols:
        w = 1.0 if weights is None else float(weights.get(col, 1.0))
        if w == 0.0:
            continue
        info = ctx["columns"][col]

        # TODO A1: 解析目标单元格并算该列逐发布记录距离 d
        parsed = parse_cell(_get_cell(target_row, col))
        if info["kind"] == "numeric":
            d = _numeric_distance(parsed, info)
        else:
            d = _categorical_distance(parsed, info)

        # TODO A2: 加权聚合到总距离向量
        total += w * d

    return total
