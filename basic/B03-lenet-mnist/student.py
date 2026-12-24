"""基础03 LeNet 手写数字识别（MNIST 10 分类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块 `lenet.py`、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：按实际层规格实现 LeNet（features/classifier）并完成 MNIST 训练 / 评估。

输入 / 输出（形状与 dtype）：
  输入图像: [B, 1, 28, 28] float32 ∈ [0,1]（送入模型前按 (x-0.1307)/0.3081 标准化）；标签: [B] int64（0..9）；输出 logits: [B, 10] float32（不含 Softmax）。

必须保留的顶层符号：
  LeNet（LeNet 类，属性 `self.features`（卷积块）与 `self.classifier`（全连接））; build_loaders（构造 DataLoader（含标准化，已提供））; evaluate（测试评估（准确率 / 时延 / 各类准确率））; train_one_model（训练主流程（保留循环脚手架））; count_parameters（可训练参数量）; main（argparse 入口）
关键属性：LeNet: features, classifier

TODO 清单：
  - TODO S1 @ LeNet.__init__：构建 `self.features`：Conv2d(1,6,5,pad2)-ReLU-MaxPool2d(2,2)-Conv2d(6,16,5)-ReLU-MaxPool2d(2,2)（按实际规格，勿猜 Tanh）
  - TODO S2 @ LeNet.__init__：构建 `self.classifier`：Flatten-Linear(16*5*5,120)-ReLU-Linear(120,84)-ReLU-Linear(84,10)
  - TODO S3 @ train_one_model 单 batch：训练五步：清梯度 / 前向 / 损失 / 反向 / 更新，得到 outputs 与 loss

依赖：torch, torchvision, numpy, pandas, matplotlib, scikit-learn（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/train.npz`、`code/data/test.npz` 首次生成后即离线可用（或命中 `code/data/openml` 内置缓存）。
CLI 参数：--train-size --test-size --seed --epochs --batch-size --lr --device
"""

from __future__ import annotations

import torch.nn as nn
import argparse
import json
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
        # 卷积特征提取部分
        # TODO S1: 构建卷积特征提取部分 self.features（输入 [B,1,28,28]）
        #   输入通道 1，图像 28x28
        #   任务: nn.Sequential 依次为 Conv2d(1,6,5,padding=2) -> ReLU -> MaxPool2d(2,2) ->
        #         Conv2d(6,16,5) -> ReLU -> MaxPool2d(2,2)
        #   必须得到: self.features:nn.Sequential（28x28->14x14->5x5，属性名固定）
        #   边界: 按本实现规格用 ReLU，勿替换为 Tanh；卷积核 / 池化核按上式
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2, 2))
        # 全连接分类部分
        # TODO S2: 构建全连接分类部分 self.classifier
        #   输入: self.features 展平后维度 16*5*5=400
        #   任务: nn.Sequential 依次为 Flatten -> Linear(16*5*5,120) -> ReLU ->
        #         Linear(120,84) -> ReLU -> Linear(84,10)
        #   必须得到: self.classifier:nn.Sequential（末层输出 10 类 logits，不加 Softmax）
        #   边界: 维度 400->120->84->10 须与规范一致
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 5 * 5, 120), nn.ReLU(),
            nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 10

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
    """返回 (测试准确率 %, 单样本推理时延 ms, 每类准确率 %)。"""
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * 10
    per_class_total = [0] * 10
    start = time.perf_counter()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        pred = model(images).argmax(1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        for c in range(10):
            mask = labels == c
            per_class_total[c] += int(mask.sum().item())
            per_class_correct[c] += int((pred[mask] == labels[mask]).sum().item())
    elapsed = time.perf_counter() - start
    class_acc = [100.0 * per_class_correct[c] / per_class_total[c]
                 if per_class_total[c] else 0.0 for c in range(10)]
    return 100.0 * correct / total, elapsed * 1000.0 / total, class_acc

def train_one_model(model: nn.Module, train_loader: DataLoader,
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
            # TODO S3: 单个 batch 的训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:LeNet; images:[B,1,28,28] float32（已标准化）; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam
            #   任务: optimizer.zero_grad() -> outputs = model(images) ->
            #         loss = criterion(outputs, labels) -> loss.backward() -> optimizer.step()
            #   必须得到: outputs:[B,10] logits（下面 correct 用 outputs.argmax(1)）;
            #             loss:标量 tensor（下面 total_loss 用 loss.item()）
            #   边界: 五步缺一不可；outputs 不加 Softmax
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
        print(f"[LeNet] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    test_acc, ms, class_acc = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[LeNet] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    return ({"model": "LeNet", "test_accuracy": test_acc,
             "parameters": params, "ms_per_sample": ms,
             "class_accuracies": class_acc, "losses": losses},
            model)

def main():
    ap = argparse.ArgumentParser(description="LeNet 手写数字识别基准评测（MNIST）")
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

    result, model = train_one_model(LeNet(), train_loader, test_loader, device,
                                    args.epochs, args.lr)

    # 综合效率指数 EI = Acc(%) / (P_million * L_ms)
    p_million = result["parameters"] / 1e6
    result["efficiency_index"] = result["test_accuracy"] / (p_million * result["ms_per_sample"])

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in result.items() if k != "losses"},
                  f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "lenet_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=["model", "parameters",
                                               "test_accuracy", "ms_per_sample",
                                               "efficiency_index"])
        writer.writeheader()
        writer.writerow({k: result[k] for k in writer.fieldnames})

    # 模型与训练记录（loss_history.csv：epoch + loss 两列共 EPOCHS 行）
    torch.save(model.state_dict(), RESULT_DIR / "model.pth")
    with open(RESULT_DIR / "loss_history.csv", "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])
        for i, loss in enumerate(result["losses"], 1):
            writer.writerow([i, f"{loss:.6f}"])

    # 损失曲线（横坐标固定整数 1..EPOCHS）
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        epochs = range(1, args.epochs + 1)
        plt.plot(epochs, result["losses"], marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Average Training Loss")
        plt.title("LeNet Training Loss on MNIST")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(alpha=0.3)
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
    print("每类准确率(%) : " + " ".join(f"{c}={a:.1f}" for c, a in enumerate(r["class_accuracies"])))
    print("-" * 68)
    print(f"结果已保存: {json_path}")
    print(f"          {csv_path}")
    print(f"          {RESULT_DIR / 'model.pth'}")
    print(f"          {RESULT_DIR / 'loss_history.csv'}")
    print(f"          {RESULT_DIR / 'loss_curve.png'}")

if __name__ == "__main__":
    main()
