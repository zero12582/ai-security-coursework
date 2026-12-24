"""基础01 前馈神经网络实现（FeedForwardNN, Iris 三分类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块 `feedforward_nn.py`、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现 4→16→8→3 前馈网络，并用交叉熵 + Adam 完成 Iris 训练 / 评估。

输入 / 输出（形状与 dtype）：
  输入 features: [B, 4] float32；标签: [B] int64（取值 0/1/2）；输出 logits: [B, 3] float32（**不含 Softmax**，CrossEntropyLoss 内部处理）。

必须保留的顶层符号：
  FeedForwardNN（前馈网络类，属性 `self.network`（nn.Sequential，4→16→8→3））; train_model（训练 + 评估主流程（保留训练循环脚手架））; evaluate（测试集评估（准确率 / 单样本时延 / 各类准确率））; count_parameters（可训练参数量）; main（argparse 入口）
关键属性：FeedForwardNN: network

TODO 清单：
  - TODO S1 @ FeedForwardNN.__init__：构建 `self.network`（4→16→8→3，末层 logits 不加 Softmax）
  - TODO S2 @ train_model 单 batch：训练五步：清梯度 / 前向 / 损失 / 反向 / 更新，得到 output 与 loss

依赖：torch, numpy, pandas, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/train.csv`、`code/data/test.csv` 已内置（Iris 固定划分 120/30），断网可跑。
CLI 参数：--train-size --test-size --seed --epochs --batch-size --lr --device
"""

from __future__ import annotations

import torch.nn as nn
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import dataset

class FeedForwardNN(nn.Module):
    """前馈神经网络：输入层(4) -> 隐藏层(16) -> 隐藏层(8) -> 输出层(3)。"""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_dim1: int = 16,
        hidden_dim2: int = 8,
        output_dim: int = 3,
    ):
        super().__init__()
        # TODO S1: 构建前馈网络层（输入 4 -> 16 -> 8 -> 输出 3）
        #   输入: input_dim=4, hidden_dim1=16, hidden_dim2=8, output_dim=3
        #   任务: 用 nn.Sequential 依序堆叠 Linear(input_dim,hidden_dim1) -> ReLU ->
        #         Linear(hidden_dim1,hidden_dim2) -> ReLU -> Linear(hidden_dim2,output_dim)
        #   必须得到: self.network: nn.Sequential（属性名固定，供 state_dict(strict=True) 加载）
        #   边界: 末层只输出 logits，不要加 Softmax；层顺序 / 维度须与规范一致
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, output_dim),
        )

    def forward(self, x):
        # 前向传播：数据从输入层逐层传播到输出层，输出 3 个类别的 logits
        return self.network(x)

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 100

DEFAULT_BATCH_SIZE = 16

DEFAULT_LR = 0.01

CLASS_NAMES = dataset.CLASS_NAMES

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (测试准确率 %, 单样本推理时延 ms, 各类别准确率 %)。"""
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * 3
    per_class_total = [0] * 3
    start = time.perf_counter()
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        pred = model(features).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        for c in range(3):
            mask = labels == c
            per_class_total[c] += int(mask.sum().item())
            per_class_correct[c] += int((pred[mask] == labels[mask]).sum().item())
    elapsed = time.perf_counter() - start
    class_acc = [100.0 * per_class_correct[c] / per_class_total[c]
                 if per_class_total[c] else 0.0 for c in range(3)]
    return 100.0 * correct / total, elapsed * 1000.0 / total, class_acc

def train_model(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader,
                device: torch.device, epochs: int, lr: float):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_history = []
    acc_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            # TODO S2: 单个 batch 的训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:FeedForwardNN; features:[B,4] float32; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam
            #   任务: 依序执行 optimizer.zero_grad() -> output = model(features) ->
            #         loss = criterion(output, labels) -> loss.backward() -> optimizer.step()
            #   必须得到: output:[B,3] logits（下面 correct 用 output.argmax(1)）;
            #             loss:标量 tensor（下面 total_loss 用 loss.item()）
            #   边界: 五步缺一不可；output 不加 Softmax
            optimizer.zero_grad()
            output = model(features)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (output.argmax(1) == labels).sum().item()
            total += labels.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        loss_history.append(avg_loss)
        acc_history.append(acc)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  TrainAcc={acc:.2f}%")
    test_acc, ms, class_acc = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[FeedForwardNN] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    for name, ca in zip(CLASS_NAMES, class_acc):
        print(f"  类别 {name:<10} 准确率={ca:.2f}%")
    return {"model": "FeedForwardNN", "test_accuracy": test_acc,
            "parameters": params, "ms_per_sample": ms,
            "class_accuracies": {name: ca for name, ca in zip(CLASS_NAMES, class_acc)},
            "losses": loss_history, "train_accuracies": acc_history}

def main():
    ap = argparse.ArgumentParser(description="前馈神经网络实现基准评测（Iris 分类）")
    ap.add_argument("--train-size", type=int, default=dataset.DEFAULT_TRAIN_SIZE)
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: train={args.train_size} test={args.test_size} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr}")
    print(f"使用设备: {device}")

    train, test = dataset.load_benchmark(args.train_size, args.test_size, args.seed)

    x_tr = torch.from_numpy(np.ascontiguousarray(train["features"], dtype=np.float32))
    y_tr = torch.from_numpy(train["labels"].astype(np.int64))
    x_te = torch.from_numpy(np.ascontiguousarray(test["features"], dtype=np.float32))
    y_te = torch.from_numpy(test["labels"].astype(np.int64))

    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=args.batch_size,
                              shuffle=True, generator=g)
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=args.test_size,
                             shuffle=False)

    model = FeedForwardNN()
    result = train_model(model, train_loader, test_loader, device,
                         args.epochs, args.lr)

    # 综合效率指数 EI = Acc(%) / (P_million * L_ms)
    p_million = result["parameters"] / 1e6
    result["efficiency_index"] = result["test_accuracy"] / (p_million * result["ms_per_sample"])

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if k not in ("losses", "train_accuracies")},
                  f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "feedforward_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["model", "parameters",
                                               "test_accuracy", "ms_per_sample",
                                               "efficiency_index"])
        writer.writeheader()
        writer.writerow({k: result[k] for k in writer.fieldnames})

    # 模型与训练记录
    torch.save(model.state_dict(), RESULT_DIR / "model.pth")
    with open(RESULT_DIR / "loss_history.csv", "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "train_accuracy"])
        for i, (loss, acc) in enumerate(zip(result["losses"], result["train_accuracies"]), 1):
            writer.writerow([i, f"{loss:.6f}", f"{acc:.2f}"])

    # 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 4))
        epochs = range(1, args.epochs + 1)
        plt.plot(epochs, result["losses"], marker="o", markersize=2, label="Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("FeedForwardNN Training Loss Curve (Iris)")
        plt.xticks(range(1, args.epochs + 1, max(1, args.epochs // 10)))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 可读报告
    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    r = result
    print(f"模型          : {r['model']}")
    print(f"参数量        : {r['parameters']:,}")
    print(f"测试准确率    : {r['test_accuracy']:.2f}%")
    print(f"单样本推理时延: {r['ms_per_sample']:.4f} ms")
    print(f"综合效率指数  : {r['efficiency_index']:.2f}")
    print("每类准确率    : " + "  ".join(
        f"{name}={r['class_accuracies'][name]:.2f}%" for name in CLASS_NAMES))
    print("-" * 68)
    print(f"结果已保存: {json_path}")
    print(f"          {csv_path}")
    print(f"          {RESULT_DIR / 'model.pth'}")
    print(f"          {RESULT_DIR / 'loss_history.csv'}")
    print(f"          {RESULT_DIR / 'loss_curve.png'}")

if __name__ == "__main__":
    main()
