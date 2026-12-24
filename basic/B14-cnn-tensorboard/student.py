"""基础14 PyTorch 训练流程与 TensorBoard（MNIST CNN + 日志） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（cnn.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现 CNN 训练五步与 TensorBoard 关键记录（loss / acc / 直方图 / 图片），完成 MNIST 训练流程与日志。

输入 / 输出（形状与 dtype）：
  images:[B,1,28,28] float32（按 (x-0.1307)/0.3081 标准化）；labels:[B] int64；输出 logits:[B,10] float32；TensorBoard 日志写入 runs/mnist_tensorboard/。

必须保留的顶层符号：
  CNN（两层卷积 + 分类头（features/classifier，已提供））; build_loaders / count_parameters / evaluate（数据 / 参数 / 评估（已提供））; main（argparse 入口（**含 TODO S1/S2/S3**：训练五步 + TensorBoard））
关键属性：CNN: features, classifier

TODO 清单：
  - TODO S1 @ main 训练循环：训练五步（清梯度 / 前向 / 损失 / 反向 / 更新）
  - TODO S2 @ main TensorBoard：记录 Train/Loss、Test/Accuracy 标量与参数直方图
  - TODO S3 @ main TensorBoard：记录 MNIST 样本图片（add_images）

依赖：torch, torchvision, tensorboard, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/train.npz`、`test.npz`（或 `data/openml` 缓存）内置；日志写入 `runs/`。
CLI 参数：--train-size --test-size --seed --epochs --batch-size --lr --device
"""

from __future__ import annotations

import torch.nn as nn
import argparse
import glob
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import dataset

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

LOG_DIR = BASE_DIR / "runs" / "mnist_tensorboard"

MODEL_PATH = RESULT_DIR / "mnist_cnn.pth"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 10

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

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
    test_loader = DataLoader(te_ds, batch_size=256, shuffle=False)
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

def main():
    ap = argparse.ArgumentParser(description="PyTorch 训练流程与 TensorBoard 基准评测")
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

    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # TensorBoard Writer
    writer = SummaryWriter(str(LOG_DIR))

    # 模型计算图（Graph）
    dummy_input = torch.randn(1, 1, 28, 28).to(device)
    writer.add_graph(model, dummy_input)

    loss_history = []
    acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            # TODO S1: 单个 batch 的训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:CNN; images:[B,1,28,28] float32（已标准化）; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam
            #   任务: optimizer.zero_grad() -> outputs = model(images) -> loss = criterion(outputs, labels) ->
            #         loss.backward() -> optimizer.step()
            #   必须得到: outputs:[B,10] logits（下面 argmax 统计 correct）; loss:标量（下面 total_loss 累加）
            #   边界: 五步缺一不可；logits 不加 Softmax
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
        avg_loss = total_loss / total
        train_acc = 100.0 * correct / total

        test_acc, _ = evaluate(model, test_loader, device)
        loss_history.append(avg_loss)
        acc_history.append(test_acc)
        print(f"Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={train_acc:.2f}%  TestAcc={test_acc:.2f}%")

        # TODO S2: TensorBoard 记录训练损失 / 测试准确率 / 参数直方图
        #   输入: writer:SummaryWriter; avg_loss:float; test_acc:float; epoch:int; model:CNN
        #   任务: writer.add_scalar("Train/Loss", avg_loss, epoch)
        #         writer.add_scalar("Test/Accuracy", test_acc, epoch)
        #         for name, param in model.named_parameters(): writer.add_histogram(name, param, epoch)
        #   必须得到: 标量与直方图写入 runs/mnist_tensorboard/ 的事件文件
        #   边界: 只在 epoch 级记录；本 TODO 不负责 add_graph / add_images
        writer.add_scalar("Train/Loss", avg_loss, epoch)
        writer.add_scalar("Test/Accuracy", test_acc, epoch)
        for name, param in model.named_parameters():
            writer.add_histogram(name, param, epoch)
        # TODO S3: TensorBoard 记录 MNIST 样本图片
        #   输入: writer:SummaryWriter; train_loader:DataLoader; epoch:int
        #   任务: sample_batch = next(iter(train_loader));
        #         writer.add_images("MNIST/Samples", sample_batch[0][:16], epoch)
        #   必须得到: 前 16 张样本写入 "MNIST/Samples"（形状 [16,1,28,28]）
        #   边界: 只取一批的前 16 张；不要改动训练数据
        sample_batch = next(iter(train_loader))
        writer.add_images("MNIST/Samples", sample_batch[0][:16], epoch)

    # 保存模型
    torch.save(model.state_dict(), MODEL_PATH)
    writer.close()
    print(f"[test] 模型已保存: {MODEL_PATH}")
    print(f"[test] TensorBoard 日志已保存: {LOG_DIR}")

    # 指标计算
    params = count_parameters(model)
    test_acc, ms = evaluate(model, test_loader, device)

    # TensorBoard 日志完整性检查
    event_files = glob.glob(str(LOG_DIR / "events.out.tfevents*"))
    tb_complete = len(event_files) > 0

    results = {
        "model": "CNN",
        "train_size": args.train_size,
        "test_size": args.test_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "test_accuracy": test_acc,
        "parameters": params,
        "ms_per_sample": ms,
        "tensorboard_log_dir": str(LOG_DIR),
        "tensorboard_events_files": len(event_files),
        "tensorboard_log_complete": tb_complete,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }

    json_path = RESULT_DIR / "pytorch_tensorboard_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "pytorch_tensorboard_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer_csv = csv.writer(f)
        writer_csv.writerow(["metric", "value"])
        writer_csv.writerow(["test_accuracy", test_acc])
        writer_csv.writerow(["parameters", params])
        writer_csv.writerow(["ms_per_sample", ms])
        writer_csv.writerow(["tensorboard_log_complete", tb_complete])
        for e, (l, a) in enumerate(zip(loss_history, acc_history), start=1):
            writer_csv.writerow([f"epoch_{e}_loss", l])
            writer_csv.writerow([f"epoch_{e}_test_acc", a])

    # Loss 曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o", label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("MNIST CNN Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 可读报告
    print("\n" + "=" * 60)
    print("PyTorch 训练流程与 TensorBoard 基准评测报告（Benchmark Results）")
    print("=" * 60)
    print(f"测试准确率  : {test_acc:.2f}%   （优秀≥97%，良好 95%~97%）")
    print(f"参数量      : {params:,}")
    print(f"推理时延    : {ms:.4f} ms/样本")
    print(f"TensorBoard : 日志目录 {LOG_DIR}，events 文件 {len(event_files)} 个，"
          f"完整性={tb_complete}")
    print(f"模型文件    : {MODEL_PATH}")
    print(f"结果已保存  : {json_path}  /  {csv_path}")
    print("提示: 运行 `tensorboard --logdir runs` 后浏览器访问 http://localhost:6006 "
          "查看训练过程。")

if __name__ == "__main__":
    main()
