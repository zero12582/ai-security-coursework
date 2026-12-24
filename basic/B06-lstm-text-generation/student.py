"""基础06 LSTM 文本生成（字符级 Tiny Shakespeare） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块 `lstm_generator.py`、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：实现 Embedding+LSTM+Linear 的字符级语言模型，训练后按温度采样逐字符生成文本。

输入 / 输出（形状与 dtype）：
  输入字符编号 x: [B, 100] int64；目标 y: [B, 100] int64（右移一位）；输出每个位置的字符得分 logits: [B, 100, 65] float32；生成时取最后一个位置 logits 除以温度后 softmax 采样。

必须保留的顶层符号：
  LSTMTextGenerator（类，属性 `self.embedding` / `self.lstm` / `self.fc`）; collate_batch（批组装（已提供））; evaluate_ppl（验证集交叉熵与困惑度（已提供））; generate_text（自回归逐字符生成（**含 TODO S3 采样**））; measure_generation_latency（逐字符生成时延（已提供））; count_parameters（可训练参数量）; main（argparse 入口）
关键属性：LSTMTextGenerator: embedding, lstm, fc

TODO 清单：
  - TODO S1 @ LSTMTextGenerator.__init__：构建 self.embedding=Embedding(65,64)、self.lstm=LSTM(64,128,batch_first=True)、self.fc=Linear(128,65)
  - TODO S2 @ LSTMTextGenerator.forward：embedding -> lstm -> fc，返回 [B,100,65] logits
  - TODO S3 @ generate_text 循环：取最后位置 logits/temperature，softmax 后多项式采样 next_id

依赖：torch, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/tiny_shakespeare.txt`（Tiny Shakespeare 前 30 万字符，65 字符表）已内置，断网可跑。
CLI 参数：--seed --epochs --batch-size --lr --gen-length --temperature --device
"""

from __future__ import annotations

import torch
import torch.nn as nn
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
import dataset

EMBED_SIZE = 64     # 字符嵌入维度

HIDDEN_SIZE = 128   # LSTM 隐藏状态维度

class LSTMTextGenerator(nn.Module):
    """字符级 LSTM 文本生成模型：Embedding + LSTM + Linear。"""

    def __init__(self, vocab_size: int, embed_size: int = EMBED_SIZE,
                 hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.vocab_size = vocab_size

        # TODO S1: 构建字符级 LSTM 语言模型的三个层
        #   输入: vocab_size=65, embed_size=64, hidden_size=128
        #   任务: self.embedding = nn.Embedding(vocab_size, embed_size)
        #         self.lstm = nn.LSTM(input_size=embed_size, hidden_size=hidden_size, batch_first=True)
        #         self.fc = nn.Linear(hidden_size, vocab_size)
        #   必须得到: 三个属性（属性名固定，供 state_dict(strict=True) 加载）
        #   边界: batch_first=True；输入 [B,100] int64
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(input_size=embed_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # TODO S2: 字符级 LSTM 前向
        #   输入: x:[B,100] int64（字符编号）
        #   任务: x = self.embedding(x)      # [B,100,64]
        #         output, _ = self.lstm(x)   # [B,100,128]
        #         return self.fc(output)     # [B,100,65] logits
        #   必须得到: 返回 [B,100,65] 的每个位置字符得分（不加 Softmax）
        #   边界: 只用到 lstm 的 output，不需要保存 hidden
        x = self.embedding(x)
        output, _ = self.lstm(x)
        return self.fc(output)

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 15

DEFAULT_BATCH_SIZE = 64

DEFAULT_LR = 0.001

EMBED_SIZE = 64

HIDDEN_SIZE = 128

SEQ_LENGTH = dataset.DEFAULT_SEQ_LENGTH

def collate_batch(batch):
    """将 (x_list, y_list) 样本组装为张量。"""
    xs = [torch.tensor(b[0], dtype=torch.long) for b in batch]
    ys = [torch.tensor(b[1], dtype=torch.long) for b in batch]
    return torch.stack(xs), torch.stack(ys)

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate_ppl(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回验证集 (平均交叉熵, 困惑度)。"""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        total_tokens += y.numel()
    ce = total_loss / total_tokens
    return ce, math.exp(ce)

@torch.no_grad()
def generate_text(model: nn.Module, start_text: str, char_to_idx: dict,
                  idx_to_char: dict, length: int = 200, temperature: float = 0.8,
                  device: torch.device = torch.device("cpu")):
    """基于指定文本片段生成后续文本（自回归逐字符生成）。"""
    model.eval()
    input_ids = [char_to_idx[c] for c in start_text if c in char_to_idx]
    if not input_ids:
        input_ids = [char_to_idx["\n"]]
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    result = start_text

    for _ in range(length):
        # TODO S3: 按温度采样下一个字符（自回归框架已保留拼接与循环）
        #   输入: model:LSTMTextGenerator; input_tensor:[1,cur_len] int64; temperature:float>0
        #   任务: out = model(input_tensor)              # [1,cur_len,65]
        #         logits = out[0, -1] / temperature     # 最后位置 logits 除以温度
        #         prob = torch.softmax(logits, dim=0)
        #         next_id = torch.multinomial(prob, 1).item()
        #   必须得到: next_id:int（下面 result 拼接与 input_tensor 延长用到）
        #   边界: temperature 越高越随机；需在 no_grad 下调用（generate_text 已用装饰器）
        out = model(input_tensor)
        logits = out[0, -1] / temperature
        prob = torch.softmax(logits, dim=0)
        next_id = torch.multinomial(prob, 1).item()
        result += idx_to_char[next_id]
        next_tensor = torch.tensor([[next_id]], dtype=torch.long).to(device)
        input_tensor = torch.cat([input_tensor, next_tensor], dim=1)
    return result

def measure_generation_latency(model: nn.Module, char_to_idx: dict,
                               idx_to_char: dict, device: torch.device,
                               n_chars: int = 100) -> float:
    """测量逐字符生成时延（ms/字符）。"""
    t0 = time.perf_counter()
    generate_text(model, "ROMEO:\n", char_to_idx, idx_to_char,
                  length=n_chars, device=device)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / n_chars

def main():
    ap = argparse.ArgumentParser(description="LSTM 文本生成基准评测")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--gen-length", type=int, default=200,
                    help="生成文本长度（字符数）")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: seed={args.seed} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.lr}")
    print(f"使用设备: {device}")

    bench = dataset.load_benchmark()
    train_text = bench["train_text"]
    val_text = bench["val_text"]
    char_to_idx = bench["char_to_idx"]
    idx_to_char = bench["idx_to_char"]
    vocab_size = bench["vocab_size"]

    train_ds = dataset.TextDataset(train_text, SEQ_LENGTH,
                                   char_to_idx, idx_to_char)
    val_ds = dataset.TextDataset(val_text, SEQ_LENGTH,
                                 char_to_idx, idx_to_char)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, generator=g,
                              collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, collate_fn=collate_batch)

    model = LSTMTextGenerator(vocab_size, EMBED_SIZE, HIDDEN_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    losses = []
    best_ce = 1e9
    best_ppl = 1e9
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        avg_loss = total_loss / total_tokens
        losses.append(avg_loss)

        epoch_ce, epoch_ppl = evaluate_ppl(model, val_loader, device)
        if epoch_ce < best_ce:
            best_ce = epoch_ce
            best_ppl = epoch_ppl
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

        print(f"[LSTMTextGenerator] Epoch {epoch}/{args.epochs}  "
              f"Loss={avg_loss:.4f}  ValCE={epoch_ce:.4f}  "
              f"(per-token 交叉熵)")

    # 指标计算
    val_ce, val_ppl = best_ce, best_ppl
    params = count_parameters(model)
    gen_ms = measure_generation_latency(model, char_to_idx, idx_to_char, device)

    print(f"[LSTMTextGenerator] 验证集交叉熵={val_ce:.4f}  困惑度={val_ppl:.2f}  "
          f"参数量={params}  逐字符生成时延={gen_ms:.3f} ms")

    # 生成文本（默认种子，可复现）
    torch.manual_seed(args.seed)
    start_text = "ROMEO:\n"
    gen_text = generate_text(model, start_text, char_to_idx, idx_to_char,
                             length=args.gen_length,
                             temperature=args.temperature, device=device)

    # 保存结果
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # 模型与字符映射（与材料 Reference_code.py 的保存格式一致）
    saved_state = best_state if best_state is not None else model.state_dict()
    torch.save({
        "model_state_dict": saved_state,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
    }, RESULT_DIR / "lstm_model.pth")

    # 生成文本结果
    with open(RESULT_DIR / "generated_text.txt", "w", encoding="utf-8") as f:
        f.write(gen_text)

    # JSON
    result = {
        "model": "LSTMTextGenerator",
        "vocab_size": vocab_size,
        "train_loss_per_epoch": [round(v, 4) for v in losses],
        "val_cross_entropy": round(val_ce, 4),
        "val_perplexity": round(val_ppl, 2),
        "parameters": params,
        "ms_per_char": round(gen_ms, 4),
        "generation_temperature": args.temperature,
        "generated_text": gen_text,
        "config": {"seed": args.seed, "epochs": args.epochs,
                   "batch_size": args.batch_size, "lr": args.lr,
                   "seq_length": SEQ_LENGTH, "embed_size": EMBED_SIZE,
                   "hidden_size": HIDDEN_SIZE,
                   "corpus_chars": dataset.BENCH_CORPUS_CHARS,
                   "train_ratio": dataset.TRAIN_RATIO},
    }
    with open(RESULT_DIR / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # CSV（逐 epoch 损失）
    csv_path = RESULT_DIR / "lstm_training_loss.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss"])
        for i, v in enumerate(losses, start=1):
            writer.writerow([i, round(v, 6)])

    # 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Loss (per-token CE)")
        plt.title("LSTM Text Generation Training Loss")
        plt.xticks(range(1, args.epochs + 1))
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
    print(f"模型: LSTMTextGenerator (Embedding 65->64, LSTM 64->128, Linear 128->65)")
    print(f"参数量: {params:,}")
    print(f"训练损失（最后 epoch）: {losses[-1]:.4f}")
    print(f"验证集交叉熵: {val_ce:.4f}")
    print(f"验证集困惑度 (PPL): {val_ppl:.2f}")
    print(f"逐字符生成时延: {gen_ms:.3f} ms/字符")
    print("-" * 68)
    print("生成文本样例（温度 0.8，起始片段 \"ROMEO:\"）:")
    print(gen_text[:300] + " ...")
    print("-" * 68)
    print(f"结果已保存: {RESULT_DIR}")

    return 0

if __name__ == "__main__":
    main()
