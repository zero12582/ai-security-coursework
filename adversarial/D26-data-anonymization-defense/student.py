from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（防守方 · Mondrian 切分） ============================
# 学生实现两个顶层切分函数；分区/发布/抑制/k-匿名校验保留在后台。
# 约束：不得 import defense.py / defense-backend.py；不得改动分区/发布逻辑。
# ==============================================================================


def _best_numeric_cut(vals, k):
    """数值维最优切分：返回 (左侧行数 i, 左域上界, 右域下界)，不可切返回 None。"""
    n = int(vals.size)
    if n < 2 * k:
        return None
    if not np.isfinite(vals).all():
        return None
    sv = np.sort(vals, kind="mergesort")
    if sv[0] == sv[-1]:
        return None

    # TODO D1: 数值维的合法切分候选与最平衡选择
    pos = np.nonzero(sv[1:] > sv[:-1])[0] + 1
    pos = pos[(pos >= k) & (pos <= n - k)]
    if pos.size == 0:
        return None
    j = int(np.argmin(np.abs(pos.astype(np.float64) - 0.5 * n)))
    i = int(pos[j])

    return i, float(sv[i - 1]), float(sv[i])


def _best_categorical_cut(codes, a, b, k):
    """类别维最优切分：返回 (切点域下标 c, 左侧行数)，不可切返回 None。"""
    n = int(codes.size)
    if n < 2 * k or b <= a:
        return None
    lo_c, hi_c = int(codes.min()), int(codes.max())
    if lo_c < a or hi_c > b:
        raise ValueError("内部错误：分区内出现切分域外的类别取值（%d/%d 不在 [%d,%d]）" % (lo_c, hi_c, a, b))
    counts = np.bincount(codes - a, minlength=b - a + 1)

    # TODO D2: 类别前缀累计与最平衡切点
    prefix = np.cumsum(counts)[:-1]
    ok = (prefix >= k) & ((n - prefix) >= k)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return None
    j = int(np.argmin(np.abs(prefix[idx].astype(np.float64) - 0.5 * n)))
    c = a + int(idx[j])
    left = int(prefix[idx[j]])

    return c, int(left)
