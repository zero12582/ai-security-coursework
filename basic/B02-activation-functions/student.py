"""基础02 激活函数对比可视化（手写 Sigmoid/Tanh/ReLU/LeakyReLU） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块 `activation_functions.py`、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：手写四种激活函数的数学式（不调用对应激活层），用 torch.autograd 求梯度并与解析理论值对比。

输入 / 输出（形状与 dtype）：
  输入 x: [N] float32（x ∈ [-5, 5]；校验网格 1001 点、曲线网格 400 点、采样点 [-5,-1,0,1,5]）；输出激活值 f(x): [N] float32 与梯度 df/dx: [N] float32。

必须保留的顶层符号：
  sigmoid / tanh / relu / leaky_relu（四个激活函数（LeakyReLU 负斜率 alpha=0.01，需手写数学式））; ACTIVATIONS（名称 -> 函数 的映射字典）; compute_gradient（用 torch.autograd.grad 求梯度（已提供，勿改））; main（argparse 入口）
关键属性：（无特殊属性要求）

TODO 清单：
  - TODO S1 @ sigmoid：手写 Sigmoid：1/(1+exp(-x))（不得调用 torch.sigmoid）
  - TODO S2 @ tanh：手写 Tanh：(e^x - e^-x)/(e^x + e^-x)（不得调用 torch.tanh）
  - TODO S3 @ relu：手写 ReLU：max(0,x)，且 x=0 处梯度取 0
  - TODO S4 @ leaky_relu：手写 LeakyReLU：x>0 取 x，否则取 alpha*x（alpha=0.01；x=0 处梯度取 alpha）

依赖：torch, numpy, pandas, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：本题无外部数据；输入域在程序内用 `dataset.load_benchmark()` 生成（[-5,5] 采样）。
CLI 参数：--device
"""

from __future__ import annotations

import torch
import argparse
import json
import time
from pathlib import Path
import numpy as np
import dataset

ALPHA = 0.01

def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid 函数：1 / (1 + exp(-x))，输出范围 (0, 1)。"""
    return 1.0 / (1.0 + torch.exp(-x))

def tanh(x: torch.Tensor) -> torch.Tensor:
    """Tanh 函数：(exp(x) - exp(-x)) / (exp(x) + exp(-x))，输出范围 (-1, 1)。"""
    return (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))

def relu(x: torch.Tensor) -> torch.Tensor:
    """ReLU 函数：max(0, x)，输出范围 [0, +inf)；x=0 处梯度取 0。"""
    return torch.where(x > 0, x, torch.zeros_like(x))

def leaky_relu(x: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    """LeakyReLU 函数：x >= 0 时输出 x，否则输出 alpha * x（负斜率 0.01）。"""
    return torch.where(x > 0, x, alpha * x)

ACTIVATIONS = {
    "Sigmoid": sigmoid,
    "Tanh": tanh,
    "ReLU": relu,
    "LeakyReLU": leaky_relu,
}

def compute_gradient(activation_function, x_values: torch.Tensor) -> torch.Tensor:
    """使用 PyTorch 自动求导计算激活函数在 x_values 处的梯度。"""
    x = x_values.clone().detach().requires_grad_(True)
    y = activation_function(x)
    return torch.autograd.grad(y, x, torch.ones_like(y))[0]

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

ERROR_TOLERANCE = 1e-4          # 数值正确性容差（与理论值最大绝对误差上限）

CSV_COLUMNS = ["x", "sigmoid", "sigmoid_grad", "tanh", "tanh_grad",
               "relu", "relu_grad", "leaky_relu", "leaky_relu_grad"]

COLUMN_BASE = {"Sigmoid": "sigmoid", "Tanh": "tanh",
               "ReLU": "relu", "LeakyReLU": "leaky_relu"}

def theory_value(name: str, x: torch.Tensor) -> torch.Tensor:
    """理论函数值：以 PyTorch 标准库函数为独立参考实现。"""
    from torch.nn import functional as F

    if name == "Sigmoid":
        return torch.sigmoid(x)
    if name == "Tanh":
        return torch.tanh(x)
    if name == "ReLU":
        return F.relu(x)
    if name == "LeakyReLU":
        return F.leaky_relu(x, ALPHA)
    raise ValueError(name)

def theory_gradient(name: str, x: torch.Tensor) -> torch.Tensor:
    """解析导数。x=0 处的约定与 PyTorch 一致：ReLU 取 0、LeakyReLU 取 alpha。"""
    if name == "Sigmoid":
        s = 1.0 / (1.0 + torch.exp(-x))
        return s * (1.0 - s)
    if name == "Tanh":
        t = (torch.exp(x) - torch.exp(-x)) / (torch.exp(x) + torch.exp(-x))
        return 1.0 - t * t
    if name == "ReLU":
        return (x > 0).to(x.dtype)
    if name == "LeakyReLU":
        return torch.where(x > 0, torch.ones_like(x), torch.full_like(x, ALPHA))
    raise ValueError(name)

def main():
    ap = argparse.ArgumentParser(description="激活函数对比可视化基准评测")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"使用设备: {device}")

    x_grid, x_check, sample_x = dataset.load_benchmark()
    x_grid, x_check, sample_x = x_grid.to(device), x_check.to(device), sample_x.to(device)

    start = time.perf_counter()

    # ---------- 1. 数值正确性：函数值与梯度 vs 解析理论值 ----------
    per_activation = {}
    overall_max_f, overall_max_g = 0.0, 0.0
    for name, fn in ACTIVATIONS.items():
        f_comp = fn(x_check)
        g_comp = compute_gradient(fn, x_check)
        f_theory = theory_value(name, x_check)
        g_theory = theory_gradient(name, x_check)
        max_f = float((f_comp - f_theory).abs().max().item())
        max_g = float((g_comp - g_theory).abs().max().item())
        per_activation[name] = {"max_err_f": max_f, "max_err_g": max_g}
        overall_max_f = max(overall_max_f, max_f)
        overall_max_g = max(overall_max_g, max_g)
        print(f"[{name:<10}] 函数值最大绝对误差={max_f:.3e}  "
              f"梯度最大绝对误差={max_g:.3e}")

    runtime = time.perf_counter() - start

    # ---------- 2. 绘制函数曲线与梯度曲线 ----------
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 5))
        for name, fn in ACTIVATIONS.items():
            plt.plot(x_grid.cpu().numpy(), fn(x_grid).detach().cpu().numpy(), label=name)
        plt.axhline(0, linewidth=0.8, color="gray")
        plt.axvline(0, linewidth=0.8, color="gray")
        plt.xlabel("Input x")
        plt.ylabel("Activation f(x)")
        plt.title("Activation Function Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "activation_function_curve.png", dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        for name, fn in ACTIVATIONS.items():
            grad = compute_gradient(fn, x_grid)
            plt.plot(x_grid.cpu().numpy(), grad.detach().cpu().numpy(), label=name)
        plt.axhline(0, linewidth=0.8, color="gray")
        plt.axvline(0, linewidth=0.8, color="gray")
        plt.xlabel("Input x")
        plt.ylabel("Gradient df(x)/dx")
        plt.title("Activation Function Gradient Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "gradient_curve.png", dpi=200)
        plt.close()
    except Exception as exc:
        print(f"[test] 曲线绘制失败（不影响指标计算）: {exc}")

    # ---------- 3. 保存关键采样点数值 CSV ----------
    sample_x_cpu = sample_x.cpu()
    rows = {"x": sample_x_cpu.tolist()}
    for name, fn in ACTIVATIONS.items():
        base = COLUMN_BASE[name]
        rows[base] = fn(sample_x).detach().cpu().tolist()
        rows[base + "_grad"] = compute_gradient(fn, sample_x).detach().cpu().tolist()
    import pandas as pd
    df = pd.DataFrame(rows)[CSV_COLUMNS]
    df.to_csv(RESULT_DIR / "activation_values.csv", index=False)

    # ---------- 4. 汇总结果 ----------
    passed = overall_max_f < ERROR_TOLERANCE and overall_max_g < ERROR_TOLERANCE
    result = {
        "benchmark": "激活函数对比可视化",
        "input_range": [dataset.X_MIN, dataset.X_MAX],
        "leaky_relu_alpha": ALPHA,
        "check_points": dataset.N_CHECK,
        "overall_max_err_f": overall_max_f,
        "overall_max_err_g": overall_max_g,
        "tolerance": ERROR_TOLERANCE,
        "numerical_correct": passed,
        "runtime_seconds": runtime,
        "per_activation": per_activation,
    }

    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(RESULT_DIR / "activation_comparison_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["activation", "max_err_f", "max_err_g", "max_err_f<1e-4", "max_err_g<1e-4"])
        for name, m in per_activation.items():
            writer.writerow([name, f"{m['max_err_f']:.3e}", f"{m['max_err_g']:.3e}",
                             m["max_err_f"] < ERROR_TOLERANCE, m["max_err_g"] < ERROR_TOLERANCE])

    # ---------- 5. 可读报告 ----------
    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    for name, m in per_activation.items():
        print(f"{name:<10} 函数值最大误差={m['max_err_f']:.3e}  梯度最大误差={m['max_err_g']:.3e}")
    print("-" * 68)
    print(f"总体函数值最大绝对误差: {overall_max_f:.3e}")
    print(f"总体梯度最大绝对误差:   {overall_max_g:.3e}")
    print(f"容差阈值: {ERROR_TOLERANCE}  数值正确性: {'通过' if passed else '未通过'}")
    print(f"运行时间: {runtime:.3f} s")
    print("-" * 68)
    print(f"结果已保存: {RESULT_DIR / 'benchmark_results.json'}")
    print(f"          {RESULT_DIR / 'activation_comparison_results.csv'}")
    print(f"          {RESULT_DIR / 'activation_values.csv'}")
    print(f"          {RESULT_DIR / 'activation_function_curve.png'}")
    print(f"          {RESULT_DIR / 'gradient_curve.png'}")

if __name__ == "__main__":
    main()
