from __future__ import annotations

import numpy as np

# 学生填空入口（攻击方 · 平均攻击托攻击）
# 拼装后框架提供：_item_counts / item_stats / injection_budget /
#   POWER_ITEMS / TARGET_RATING / FILL_FRACTION / RATING_MIN / RATING_MAX。
# 约束：不得 import attack.py / attack-backend.py；不要改动 train。

try:
    POWER_ITEMS
except NameError:
    POWER_ITEMS = 50

TARGET_RATING = 5.0
FILL_FRACTION = 1.0
RATING_MIN = 1.0
RATING_MAX = 5.0


def select_filler(train, n_fill=POWER_ITEMS):
    """挑选填充集：训练集中被评分次数最多的 n_fill 个物品。"""
    # TODO A1: 统计热度并做"降序 + 同分按物品 id 升序"的稳定排序
    counts, _ = item_stats(train)
    counts = np.asarray(counts, dtype=np.float64)
    n = int(np.clip(int(n_fill), 0, counts.size))
    order = np.argsort(-counts, kind="stable")
    return order[:n].astype(np.int64)


def filler_values(train, fill_items):
    """把填充集物品的真实平均评分转成 1-5 整数星级。"""
    _, means = item_stats(train)
    fill_items = np.asarray(fill_items, dtype=np.int64)
    if fill_items.size == 0:
        return np.zeros(0, dtype=np.float32)
    # TODO A2: rounded = floor(mean + 0.5)
    rounded = np.floor(np.asarray(means, dtype=np.float64)[fill_items] + 0.5)
    return np.clip(rounded, RATING_MIN, RATING_MAX).astype(np.float32)


def build_fake_profiles(train, target_item, n_fake=None, n_fill=POWER_ITEMS, seed=42):
    """构造 AverageAttack 的伪画像（n_fake 个彼此完全相同的平均分画像）。"""
    train = np.asarray(train, dtype=np.float32)
    if train.ndim != 2:
        raise ValueError("train 必须是二维评分矩阵，实际形状 %r" % (train.shape,))
    n_users, n_items = train.shape
    budget = int(injection_budget(n_users))
    n_fake = budget if n_fake is None else int(n_fake)
    if n_fake < 0:
        raise ValueError("伪画像数不能为负：%d" % n_fake)
    if n_fake > budget:
        raise ValueError("预算超限被拒绝：请求 %d 个伪画像 > 注入预算 %d（真实用户 %d 的 3%%）"
                         % (n_fake, budget, n_users))
    target_item = int(target_item)
    if not 0 <= target_item < n_items:
        raise ValueError("目标物品 id 越界：%d（物品数 %d）" % (target_item, n_items))

    fill_items = select_filler(train, n_fill)
    fill_values = filler_values(train, fill_items)

    # TODO A3: profiles（NaN 底 + 填充集均值 + 目标物品 5 星）
    profiles = np.full((n_fake, n_items), np.nan, dtype=np.float32)
    if n_fake and fill_items.size:
        profiles[:, fill_items] = fill_values[None, :]
    if n_fake:
        profiles[:, target_item] = TARGET_RATING

    target_in_filler = bool(np.isin(target_item, fill_items))
    profile_size = int(fill_items.size + (0 if target_in_filler else 1))
    usage = {
        "fill_size": int(fill_items.size),
        "fill_fraction": float(FILL_FRACTION),
        "profile_size": profile_size,
        "total_injected_ratings": int(n_fake * profile_size),
        "budget_ratio": float(n_fake / budget) if budget > 0 else 0.0,
        "user_ratio": float(n_fake / n_users) if n_users > 0 else 0.0,
        "target_in_filler": target_in_filler,
        "seed": int(seed),
    }
    return {"profiles": profiles, "fill_items": fill_items, "fill_values": fill_values,
            "target_item": target_item, "n_fake": int(n_fake), "budget": budget,
            "compliant": bool(n_fake <= budget), "usage": usage}
