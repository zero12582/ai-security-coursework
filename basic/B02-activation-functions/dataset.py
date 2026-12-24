#!/usr/bin/env python
"""数据集代码 —— 激活函数对比可视化基准（Benchmark）输入域处理。

本题目无外部数据集，Benchmark 的“数据”是自变量的采样域：
1. 曲线采样网格 x_grid：在 [-5, 5] 上均匀采样 400 点，用于绘制函数曲线与梯度曲线；
2. 数值校验网格 x_check：在 [-5, 5] 上均匀采样 1001 点，用于计算
   与理论值的最大绝对误差（数值正确性指标）；
3. 关键采样点 sample_x：[-5, -1, 0, 1, 5] 五个点，用于生成 activation_values.csv。

统一输出规范（各数组为 float32 一维 torch.Tensor）：
    x_grid    : [400]  float32，取值 [-5, 5]
    x_check   : [1001] float32，取值 [-5, 5]
    sample_x  : [5]    float32，取值 [-5, -1, 0, 1, 5]

用法：
    python dataset.py                 # 打印输入域规模
"""

from __future__ import annotations

import torch

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
X_MIN, X_MAX = -5.0, 5.0       # 输入范围
N_CURVE = 400                  # 曲线采样点数
N_CHECK = 1001                 # 数值校验采样点数
SAMPLE_X = [-5.0, -1.0, 0.0, 1.0, 5.0]  # 关键采样点（CSV 行）


def load_benchmark():
    """返回 (x_grid, x_check, sample_x)，均为 float32 一维 torch.Tensor。"""
    x_grid = torch.linspace(X_MIN, X_MAX, N_CURVE, dtype=torch.float32)
    x_check = torch.linspace(X_MIN, X_MAX, N_CHECK, dtype=torch.float32)
    sample_x = torch.tensor(SAMPLE_X, dtype=torch.float32)
    print(f"[dataset] 输入域: [{X_MIN}, {X_MAX}]  曲线网格 {N_CURVE} 点  "
          f"校验网格 {N_CHECK} 点  采样点 {SAMPLE_X}")
    return x_grid, x_check, sample_x


if __name__ == "__main__":
    xg, xc, xs = load_benchmark()
    print("x_grid  :", tuple(xg.shape), xg.dtype, f"[{xg.min():.1f}, {xg.max():.1f}]")
    print("x_check :", tuple(xc.shape), xc.dtype)
    print("sample_x:", xs.tolist())
