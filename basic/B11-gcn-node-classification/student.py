"""基础11 GCN 节点分类（双层图卷积，Cora 7 类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（gcn.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现两层 GCN（1433→16→7）的图卷积传播与训练掩码损失，完成 Cora 节点分类。

输入 / 输出（形状与 dtype）：
  x:[2708,1433] float32 节点特征；adj:[2708,2708] float32 归一化邻接 （Â = D^{-1/2}(A+I)D^{-1/2}，含自环）；y:[2708] int64（7 类）；train_mask/val_mask/test_mask:[2708] bool；输出 logits:[2708,7] float32。

必须保留的顶层符号：
  GraphConvolution（图卷积层（weight/bias，**含 TODO S1**））; GCN（两层 GCN（gc1/gc2，**含 TODO S2**））; count_parameters / split_data / test（参数量 / 60-20-20 划分 / 掩码评估（已提供））; main（argparse 入口（**含 TODO S3** 训练掩码损失））
关键属性：GraphConvolution: weight, bias; GCN: gc1, gc2

TODO 清单：
  - TODO S1 @ GraphConvolution.forward：图卷积传播 H' = Â(XW)+b（先线性变换再按归一化邻接聚合）
  - TODO S2 @ GCN.forward：两层前向：gc1 -> ReLU -> Dropout -> gc2
  - TODO S3 @ main 训练循环：训练掩码损失 F.cross_entropy(output[train_mask], y[train_mask])

依赖：torch, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/Cora/`（cora 文本 / cora.npz / raw 兜底）内置，断网可跑；邻接矩阵已归一化。
CLI 参数：--epochs --hidden-dim --lr --weight-decay --seed --device --output-dir
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import dataset

class GraphConvolution(nn.Module):
    """图卷积层：线性变换 + 邻居聚合 + 偏置。"""

    def __init__(self, input_dim, output_dim):
        super().__init__()

        self.weight = nn.Parameter(
            torch.FloatTensor(input_dim, output_dim)
        )
        self.bias = nn.Parameter(
            torch.FloatTensor(output_dim)
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        # TODO S1: 图卷积传播 H' = Â (X W) + b（Â 已由 dataset 归一化 D^{-1/2}(A+I)D^{-1/2}）
        #   输入: x:[N, input_dim] float32 节点特征; adj:[N, N] float32 归一化邻接（含自环）
        #   任务: support = torch.mm(x, self.weight)   # [N, output_dim]
        #         output  = torch.mm(adj, support)     # 邻居聚合
        #         return output + self.bias            # 偏置按行广播
        #   必须得到: 返回 [N, output_dim] float32
        #   边界: adj 为稠密矩阵（本题 dataset 提供稠密归一化邻接，非稀疏）；先线性变换再按 adj 聚合
        support = torch.mm(x, self.weight)
        output = torch.mm(adj, support)
        return output + self.bias

class GCN(nn.Module):
    """两层 GCN：1433 -> 16 -> 7（ReLU + Dropout 在两层之间）。"""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()

        self.gc1 = GraphConvolution(input_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, output_dim)

    def forward(self, x, adj):
        # TODO S2: 两层 GCN 前向（图卷积 -> ReLU -> Dropout -> 图卷积）
        #   输入: x:[N,1433] float32; adj:[N,N] float32 归一化邻接
        #   任务: x = self.gc1(x, adj); x = F.relu(x);
        #         x = F.dropout(x, training=self.training); x = self.gc2(x, adj); return x
        #   必须得到: 返回 [N, 7] logits（7 类新闻主题）
        #   边界: Dropout 仅在 self.training 为 True 时启用；logits 不加 Softmax
        x = self.gc1(x, adj)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        x = self.gc2(x, adj)
        return x

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 200

DEFAULT_HIDDEN_DIM = 16

DEFAULT_LR = 0.01

DEFAULT_WEIGHT_DECAY = 5e-4

TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.6, 0.2, 0.2

PASS_ACC = 0.75   # >=75% 达到实验要求

GOOD_ACC = 0.85   # >=85% 性能优秀

def split_data(num_nodes, seed: int = DEFAULT_SEED):
    """按 60%/20%/20% 划分训练/验证/测试掩码（seed=42，与材料一致）。"""
    torch.manual_seed(seed)

    index = torch.randperm(num_nodes)

    train_size = int(num_nodes * TRAIN_RATIO)
    val_size = int(num_nodes * VAL_RATIO)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[index[:train_size]] = True
    val_mask[index[train_size:train_size + val_size]] = True
    test_mask[index[train_size + val_size:]] = True

    return train_mask, val_mask, test_mask

@torch.no_grad()
def test(model, x, adj, y, mask):
    """在指定掩码节点上计算分类准确率。"""
    model.eval()
    output = model(x, adj)
    pred = torch.argmax(output, dim=1)
    correct = (pred[mask] == y[mask]).sum()
    acc = correct.item() / mask.sum().item()
    return acc

def main():
    ap = argparse.ArgumentParser(description="GCN节点分类基准评测")
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print("=" * 72)
    print("GCN节点分类实验（Benchmark 评测）")
    print("=" * 72)
    print(f"数据集: Cora citation network  节点: 2708  特征: 1433  类别: 7")
    print(f"划分: {int(TRAIN_RATIO * 100)}%/{int(VAL_RATIO * 100)}%/{int(TEST_RATIO * 100)}% "
          f"(seed={args.seed})")
    print(f"Epochs: {args.epochs}  Hidden: {args.hidden_dim}  "
          f"LR: {args.lr}  WeightDecay: {args.weight_decay}")
    print(f"Device: {device}")
    print("=" * 72)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 数据加载（文本格式 / tgz 解压 / raw 兜底，均内置在 data/）
    x, adj, y = dataset.load_cora()
    train_mask, val_mask, test_mask = split_data(x.shape[0], args.seed)
    print(f"数据加载成功: x={tuple(x.shape)} adj={tuple(adj.shape)} "
          f"y={tuple(y.shape)} 类别数={len(torch.unique(y))}")
    print(f"划分数量: train={int(train_mask.sum())} "
          f"val={int(val_mask.sum())} test={int(test_mask.sum())}")

    x, adj, y = x.to(device), adj.to(device), y.to(device)
    train_mask, val_mask, test_mask = (
        train_mask.to(device), val_mask.to(device), test_mask.to(device)
    )

    # 2. 模型构建（两层 GCN：1433 -> 16 -> 7）
    model = GCN(x.shape[1], args.hidden_dim, len(torch.unique(y))).to(device)
    params = count_parameters(model)
    print(f"GCN 参数量: {params}（gc1={count_parameters(model.gc1)}, "
          f"gc2={count_parameters(model.gc2)}）")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # 3. 训练（统一训练协议）
    loss_history = []
    test_acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        # TODO S3: 前向 + 仅训练掩码节点上的交叉熵损失
        #   输入: model:GCN; x:[N,1433]; adj:[N,N]; train_mask:[N] bool; y:[N] int64
        #   任务: output = model(x, adj)   # [N, 7] logits
        #         loss = F.cross_entropy(output[train_mask], y[train_mask])
        #   必须得到: output:[N,7] logits; loss:标量（下面 loss.backward()/step()/loss.item() 使用）
        #   边界: 只对 train_mask 为 True 的节点计算损失，val/test 节点不参与梯度
        output = model(x, adj)
        loss = F.cross_entropy(output[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

        if epoch % 20 == 0 or epoch == args.epochs:
            acc = test(model, x, adj, y, test_mask)
            test_acc_history.append(acc)
            print(f"Epoch {epoch:3d}/{args.epochs} | Loss: {loss.item():.4f} | "
                  f"Test Acc: {acc:.4f}")

    # 4. 保存模型与损失曲线
    torch.save(model.state_dict(), output_dir / "gcn_model.pth")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(9, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, linewidth=1.5)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("GCN Training Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(output_dir / "loss_curve.png", dpi=150)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 5. 指标计算（推理时延：无梯度整图前向，单次前向毫秒）
    model.eval()
    with torch.no_grad():
        warmup = model(x, adj)
        t0 = time.perf_counter()
        for _ in range(10):
            model(x, adj)
        elapsed = (time.perf_counter() - t0) / 10 * 1000.0  # ms/次

    final_test_acc = test(model, x, adj, y, test_mask)
    final_val_acc = test(model, x, adj, y, val_mask)
    final_train_acc = test(model, x, adj, y, train_mask)

    metrics = {
        "test_accuracy": round(final_test_acc, 4),
        "val_accuracy": round(final_val_acc, 4),
        "train_accuracy": round(final_train_acc, 4),
        "parameters": params,
        "inference_ms_per_forward": round(elapsed, 4),
        "final_loss": round(loss_history[-1], 4),
        "min_loss": round(min(loss_history), 4),
        "pass_threshold_75": bool(final_test_acc >= PASS_ACC),
        "good_threshold_85": bool(final_test_acc >= GOOD_ACC),
        "num_nodes": int(x.shape[0]),
        "num_features": int(x.shape[1]),
        "num_classes": int(len(torch.unique(y))),
        "train_nodes": int(train_mask.sum().item()),
        "val_nodes": int(val_mask.sum().item()),
        "test_nodes": int(test_mask.sum().item()),
    }

    # 6. 保存结构化结果
    report = {
        "experiment": "GCN节点分类",
        "config": {
            "dataset": "Cora",
            "epochs": args.epochs,
            "hidden_dim": args.hidden_dim,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "split": [TRAIN_RATIO, VAL_RATIO, TEST_RATIO],
            "seed": args.seed,
            "device": str(device),
        },
        "metrics": metrics,
    }
    json_path = output_dir / "gcn_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    csv_path = output_dir / "gcn_metrics.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            writer.writerow([k, v])

    # 7. 可读报告
    print("\n" + "=" * 72)
    print("基准评测报告（Benchmark Results）")
    print("=" * 72)
    print(f"测试节点分类准确率:      {metrics['test_accuracy']:.4f}"
          f"（>=0.75 达标，>=0.85 优秀）")
    print(f"验证节点分类准确率:      {metrics['val_accuracy']:.4f}")
    print(f"训练节点分类准确率:      {metrics['train_accuracy']:.4f}")
    print(f"GCN 参数量:              {metrics['parameters']}")
    print(f"推理时延:                {metrics['inference_ms_per_forward']:.4f} ms/次(整图前向)")
    print(f"最终 Loss:               {metrics['final_loss']:.4f}（最低 {metrics['min_loss']:.4f}）")
    print(f"是否达到 75% 要求:       {metrics['pass_threshold_75']}")
    print(f"是否达到 85% 优秀:       {metrics['good_threshold_85']}")
    print("-" * 72)
    print(f"结果已保存: {output_dir.resolve()}")
    print(f"  gcn_model.pth / loss_curve.png")
    print(f"  {json_path.name} / {csv_path.name}")
    print("=" * 72)

if __name__ == "__main__":
    main()
