"""基础16 经典 CNN 架构对比（LeNet / AlexNetMini / VGGNetMini） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（lenet.py、alexnet_mini.py、vggnet_mini.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内合并 LeNet、AlexNetMini、VGGNetMini 三类网络与统一训练 main，控制变量对比结构差异。

输入 / 输出（形状与 dtype）：
  输入 [B,1,28,28] float32（按 (x-0.1307)/0.3081 标准化）；输出 logits:[B,10] float32；三类网络结构不同、训练数据与训练协议一致。

必须保留的顶层符号：
  LeNet（LeNet（**含 TODO S1/S2**））; AlexNetMini（AlexNetMini（**含 TODO S3/S4**））; VGGNetMini（VGGNetMini（**含 TODO S5/S6**））; build_loaders / count_parameters / evaluate（数据 / 参数 / 评估（已提供））; train_one_model（统一训练函数（**含 TODO S7**））; main（argparse 入口（三模型对比））
关键属性：LeNet: features, classifier; AlexNetMini: features, classifier; VGGNetMini: features, classifier

TODO 清单：
  - TODO S1 @ LeNet.__init__：LeNet.features 卷积块（Conv1-6-5-p2 -> ReLU -> Pool -> Conv6-16-5 -> ReLU -> Pool）
  - TODO S2 @ LeNet.__init__：LeNet.classifier（Flatten-400-120-84-10）
  - TODO S3 @ AlexNetMini.__init__：AlexNetMini.features（Conv1-32-5 -> Conv32-64-3 -> Conv64-128-3 -> AdaptivePool3x3）
  - TODO S4 @ AlexNetMini.__init__：AlexNetMini.classifier（Flatten-1152-256-128-10 + Dropout0.5）
  - TODO S5 @ VGGNetMini.__init__：VGGNetMini.features（3x3 卷积块 32/64/128 + MaxPool + AdaptivePool3x3）
  - TODO S6 @ VGGNetMini.__init__：VGGNetMini.classifier（Flatten-1152-256-10 + Dropout0.5）
  - TODO S7 @ train_one_model 单 batch：训练五步（三模型共用，仅结构不同）

依赖：torch, torchvision, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/train.npz`、`test.npz`（或 `data/openml` 缓存）内置，断网可跑。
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
from torchvision import transforms
import dataset

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO S1: 构建 LeNet.features（卷积特征提取，输入 [B,1,28,28]）
        #   任务: self.features = nn.Sequential(
        #             nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),   # 28->14
        #             nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2))            # 14->5
        #   必须得到: self.features:nn.Sequential（属性名固定，供 state_dict(strict=True) 加载）
        #   边界: 卷积/池化超参与题库 LeNet 一致
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2))
        # TODO S2: 构建 LeNet.classifier（全连接分类头）
        #   任务: self.classifier = nn.Sequential(
        #             nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
        #             nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))
        #   必须得到: self.classifier:nn.Sequential（展平 400 -> 120 -> 84 -> 10，末层 logits 不加 Softmax）
        #   边界: 展平维度 16*5*5=400，须与 features 输出一致
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

class AlexNetMini(nn.Module):
    """适配 1x28x28 MNIST 图像的 AlexNet 风格网络。"""

    def __init__(self):
        super().__init__()
        # TODO S3: 构建 AlexNetMini.features（输入 [B,1,28,28]）
        #   任务: nn.Sequential(
        #             nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),   # 28->14
        #             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),  # 14->7
        #             nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        #             nn.AdaptiveAvgPool2d((3, 3)))                                    # 7->3
        #   必须得到: self.features:nn.Sequential（属性名固定，strict=True 加载）
        #   边界: 末段用 AdaptiveAvgPool2d((3,3)) 固定到 3x3
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)))
        # TODO S4: 构建 AlexNetMini.classifier（含 Dropout(0.5) 正则）
        #   任务: nn.Sequential(
        #             nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
        #             nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))
        #   必须得到: self.classifier:nn.Sequential（展平 1152 -> 256 -> 128 -> 10）
        #   边界: 两处 Dropout(0.5)；展平维度 128*3*3=1152
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

class VGGNetMini(nn.Module):
    """适配 1x28x28 MNIST 图像的 VGG 风格网络。"""

    def __init__(self):
        super().__init__()
        # TODO S5: 构建 VGGNetMini.features（多个连续 3x3 卷积块）
        #   任务: nn.Sequential(
        #             nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        #             nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
        #             nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
        #             nn.AdaptiveAvgPool2d((3, 3)))
        #   必须得到: self.features:nn.Sequential（属性名固定，strict=True 加载）
        #   边界: 三个卷积块 32-32 / 64-64 / 128-128，两次 MaxPool2d(2,2)，末端 AdaptiveAvgPool2d((3,3))
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 3)))
        # TODO S6: 构建 VGGNetMini.classifier
        #   任务: nn.Sequential(
        #             nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
        #             nn.Linear(256, 10))
        #   必须得到: self.classifier:nn.Sequential（展平 1152 -> 256 -> 10）
        #   边界: 一处 Dropout(0.5)；展平维度 128*3*3=1152
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 5

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 1e-3

MEAN, STD = 0.1307, 0.3081  # MNIST 全局均值/标准差（与题目材料一致）

def build_loaders(train: dict, test: dict, batch_size: int, seed: int):
    """按基准输入输出规范构造 DataLoader（ToTensor 已在 dataset.py 完成，此处仅归一化）。"""
    transform = transforms.Normalize((MEAN,), (STD,))

    def to_tensor(data: dict):
        x = torch.from_numpy(np.ascontiguousarray(data["images"], dtype=np.float32))
        y = torch.from_numpy(data["labels"].astype(np.int64))
        return transform(x), y

    x_tr, y_tr = to_tensor(train)
    x_te, y_te = to_tensor(test)
    tr_ds = TensorDataset(x_tr, y_tr)
    te_ds = TensorDataset(x_te, y_te)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(te_ds, batch_size=128, shuffle=False)
    return train_loader, test_loader

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (测试准确率 %, 单样本推理时延 ms)。"""
    model.eval()
    correct = 0
    total = 0
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        pred = model(images).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total

def train_one_model(name: str, model: nn.Module, train_loader: DataLoader,
                    test_loader: DataLoader, device: torch.device,
                    epochs: int, lr: float):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # TODO S7: 单个 batch 的训练步骤（三个模型共用同一训练函数）
            #   输入: model:{LeNet,AlexNetMini,VGGNetMini}; images:[B,1,28,28] float32（已标准化）;
            #         labels:[B] int64; criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam
            #   任务: optimizer.zero_grad() -> outputs = model(images) -> loss = criterion(outputs, labels) ->
            #         loss.backward() -> optimizer.step()
            #   必须得到: loss:标量（下面 total_loss 累加）; outputs:[B,10]
            #   边界: 三个模型共用本函数，仅网络结构不同（控制变量）
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    test_acc, ms = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[{name}] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    return {"model": name, "test_accuracy": test_acc, "parameters": params,
            "ms_per_sample": ms, "losses": losses}

def main():
    ap = argparse.ArgumentParser(description="经典 CNN 图像分类架构对比基准评测")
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
    train_loader, test_loader = build_loaders(train, test, args.batch_size, args.seed)

    models = {
        "LeNet": LeNet(),
        "AlexNetMini": AlexNetMini(),
        "VGGNetMini": VGGNetMini(),
    }

    results = []
    histories = {}
    for name, model in models.items():
        r = train_one_model(name, model, train_loader, test_loader, device,
                            args.epochs, args.lr)
        histories[name] = r.pop("losses")
        results.append(r)

    # 综合效率指数 EI = Acc(%) / (P_million * L_ms)
    for r in results:
        p_million = r["parameters"] / 1e6
        r["efficiency_index"] = r["test_accuracy"] / (p_million * r["ms_per_sample"])

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    # v3 本地导出：保存各模型 state_dict（不改变模型 / 训练逻辑，不回填 TODO）
    for _name, _model in models.items():
        torch.save(_model.state_dict(), RESULT_DIR / f"{_name}.pth")
    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "cnn_comparison_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["model", "parameters",
                                               "test_accuracy", "ms_per_sample",
                                               "efficiency_index"])
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    # 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        for name, losses in histories.items():
            plt.plot(range(1, args.epochs + 1), losses, marker="o", label=name)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("CNN Training Loss Comparison")
        plt.xticks(range(1, args.epochs + 1))
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "cnn_loss_comparison.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 可读报告
    print("\n" + "=" * 68)
    print("基准评测报告（Benchmark Results）")
    print("=" * 68)
    header = f"{'模型':<14}{'参数量':>12}{'准确率%':>10}{'时延ms':>12}{'效率指数':>12}"
    print(header)
    print("-" * 68)
    for r in results:
        print(f"{r['model']:<14}{r['parameters']:>12,}{r['test_accuracy']:>10.2f}"
              f"{r['ms_per_sample']:>12.4f}{r['efficiency_index']:>12.2f}")
    print("-" * 68)
    best = max(results, key=lambda r: r["test_accuracy"])
    print(f"最高测试准确率: {best['model']} = {best['test_accuracy']:.2f}%")
    print(f"结果已保存: {json_path}  /  {csv_path}")

if __name__ == "__main__":
    main()
