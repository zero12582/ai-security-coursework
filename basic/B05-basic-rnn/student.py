"""基础05 基础 RNN 实现（序列模式 [7,5] 二分类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块 `rnn_classifier.py`、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：实现 nn.RNN(1,64,batch_first=True)+Linear(64,2) 的序列分类，取最终隐藏状态做二分类并训练。

输入 / 输出（形状与 dtype）：
  输入序列: [B, 20, 1] float32（dataset 中为 [B,20] 取值 0..9，送入模型前 unsqueeze(-1)）；标签: [B] int64（0=不含模式，1=含模式 [7,5]）；输出 logits: [B, 2] float32（不含 Softmax）。

必须保留的顶层符号：
  RNNClassifier（序列分类类，属性 `self.rnn`（nn.RNN）与 `self.fc`（nn.Linear））; build_loaders（构造 DataLoader（[N,20]->[N,20,1]，已提供））; evaluate（测试评估（准确率 / 时延））; train_one_model（训练主流程（含 grad_clip 梯度裁剪脚手架））; count_parameters（可训练参数量）; main（argparse 入口）
关键属性：RNNClassifier: rnn, fc

TODO 清单：
  - TODO S1 @ RNNClassifier.__init__：构建 `self.rnn`=nn.RNN(1,64,batch_first=True) 与 `self.fc`=nn.Linear(64,2)
  - TODO S2 @ RNNClassifier.forward：RNN 前向并取最终隐藏状态 hidden[-1] 分类
  - TODO S3 @ train_one_model 单 batch：训练五步 + nn.utils.clip_grad_norm_ 梯度裁剪

依赖：torch, numpy, pandas, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/rnn_train.npz` / `code/data/rnn_test.npz`，或 `code/data/sequence_dataset.csv`（由题目提供）
CLI 参数：--train-size --test-size --seed --epochs --batch-size --lr --grad-clip --device
"""

from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import dataset

SEQ_LEN = 20        # 序列长度

INPUT_SIZE = 1      # 每个时间步的输入维度

HIDDEN_SIZE = 64    # RNN 隐藏状态维度

NUM_CLASSES = 2     # 二分类

class RNNClassifier(nn.Module):
    """基础 RNN 序列分类模型：RNN 层 + 全连接分类层。"""

    def __init__(self):
        super().__init__()

        # TODO S1: 构建 RNN 序列分类层（循环层 + 分类层）
        #   输入: INPUT_SIZE=1, HIDDEN_SIZE=64, NUM_CLASSES=2
        #   任务: self.rnn = nn.RNN(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True)
        #         self.fc  = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)
        #   必须得到: self.rnn:nn.RNN; self.fc:nn.Linear（属性名固定，供 state_dict(strict=True) 加载）
        #   边界: batch_first=True；输入 [B,20,1]，输出 [B,2]
        self.rnn = nn.RNN(input_size=INPUT_SIZE, hidden_size=HIDDEN_SIZE, batch_first=True)
        self.fc = nn.Linear(HIDDEN_SIZE, NUM_CLASSES)

    def forward(self, x):
        # TODO S2: RNN 前向：取最终隐藏状态分类
        #   输入: x:[B,20,1] float32
        #   任务: output, hidden = self.rnn(x)   # output:[B,20,64], hidden:[1,B,64]
        #         取最后时间步隐藏状态 h = hidden[-1]  # [B,64]
        #         返回 self.fc(h)                      # logits:[B,2]
        #   必须得到: 返回 [B,2] 的两类得分（不加 Softmax）
        #   边界: 单层 RNN，hidden[-1] 即该层最终隐藏状态
        output, hidden = self.rnn(x)
        h = hidden[-1]
        return self.fc(h)

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 30

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

DEFAULT_GRAD_CLIP = 1.0  # RNN 梯度裁剪（稳定训练）

SEQ_LEN = dataset.SEQ_LEN

def build_loaders(train: dict, test: dict, batch_size: int, seed: int):
    """按基准输入输出规范构造 DataLoader（序列格式 [B, 20, 1]）。"""
    def to_tensor(data: dict):
        x = torch.from_numpy(np.ascontiguousarray(data["sequences"], dtype=np.float32))
        y = torch.from_numpy(data["labels"].astype(np.int64))
        return x.unsqueeze(-1), y  # [N, 20] -> [N, 20, 1]

    x_tr, y_tr = to_tensor(train)
    x_te, y_te = to_tensor(test)
    tr_ds = TensorDataset(x_tr, y_tr)
    te_ds = TensorDataset(x_te, y_te)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (测试准确率 %, 单样本推理时延 ms)。"""
    model.eval()
    correct = 0
    total = 0
    results = []
    start = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
        for p, t in zip(pred.cpu().tolist(), y.cpu().tolist()):
            results.append({"prediction": int(p), "label": int(t)})
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total, results

def train_one_model(name: str, model: nn.Module, train_loader: DataLoader,
                    test_loader: DataLoader, device: torch.device,
                    epochs: int, lr: float, grad_clip: float = DEFAULT_GRAD_CLIP):
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # TODO S3: 单个 batch 的训练步骤（前向 / 损失 / 反向 / 裁剪 / 更新）
            #   输入: model:RNNClassifier; x:[B,20,1] float32; y:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.Adam; grad_clip:float|None
            #   任务: optimizer.zero_grad() -> outputs = model(x) -> loss = criterion(outputs, y) ->
            #         loss.backward() -> 若 grad_clip 非 None 则 nn.utils.clip_grad_norm_(model.parameters(), grad_clip) ->
            #         optimizer.step()
            #   必须得到: outputs:[B,2] logits（下面 correct 用 outputs.argmax(1)）;
            #             loss:标量 tensor（下面 total_loss 用 loss.item()）
            #   边界: 反向与更新之间插入梯度裁剪（RNN 稳定训练关键）
            optimizer.zero_grad()
            outputs = model(x)
            loss = criterion(outputs, y)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(1) == y).sum().item()
            total += y.size(0)
        avg_loss = total_loss / total
        acc = 100.0 * correct / total
        losses.append(avg_loss)
        print(f"[{name}] Epoch {epoch}/{epochs}  Loss={avg_loss:.4f}  "
              f"TrainAcc={acc:.2f}%")
    test_acc, ms, pred_results = evaluate(model, test_loader, device)
    params = count_parameters(model)
    print(f"[{name}] 测试准确率={test_acc:.2f}%  参数量={params}  "
          f"单样本推理时延={ms:.4f} ms")
    return {"model": name, "test_accuracy": test_acc, "parameters": params,
            "ms_per_sample": ms, "losses": losses, "predictions": pred_results}

def main():
    ap = argparse.ArgumentParser(description="基础 RNN 实现基准评测")
    ap.add_argument("--train-size", type=int, default=dataset.DEFAULT_TRAIN_SIZE)
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--grad-clip", type=float, default=DEFAULT_GRAD_CLIP,
                    help="梯度裁剪范数（None 表示不裁剪）")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: train={args.train_size} test={args.test_size} seed={args.seed} "
          f"epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
          f"grad_clip={args.grad_clip}")
    print(f"使用设备: {device}")

    train, test = dataset.load_benchmark(args.train_size, args.test_size, args.seed)
    train_loader, test_loader = build_loaders(train, test, args.batch_size, args.seed)

    model = RNNClassifier()
    r = train_one_model("RNNClassifier", model, train_loader, test_loader, device,
                        args.epochs, args.lr, args.grad_clip)
    losses = r.pop("losses")
    predictions = r.pop("predictions")

    # 综合效率指数 EI = Acc(%) / (P_million * L_ms)
    p_million = r["parameters"] / 1e6
    r["efficiency_index"] = r["test_accuracy"] / (p_million * r["ms_per_sample"])

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # 模型参数
    torch.save(model.state_dict(), RESULT_DIR / "rnn_model.pth")

    # JSON 结果
    json_path = RESULT_DIR / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)

    # CSV 结果
    csv_path = RESULT_DIR / "rnn_test_results.csv"
    pd.DataFrame(predictions).to_csv(csv_path, index=False, encoding="utf-8-sig")

    # 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("RNN Training Loss")
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "rnn_loss_curve.png", dpi=300)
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
    print(f"{r['model']:<14}{r['parameters']:>12,}{r['test_accuracy']:>10.2f}"
          f"{r['ms_per_sample']:>12.4f}{r['efficiency_index']:>12.2f}")
    print("-" * 68)
    print(f"参考评分线: 优秀>=95%  良好85-95%  合格70-85%")
    print(f"结果已保存: {json_path}  /  {csv_path}  /  rnn_model.pth  /  rnn_loss_curve.png")

if __name__ == "__main__":
    main()
