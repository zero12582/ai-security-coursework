"""基础13 多头注意力可视化（MultiHeadAttention，4 头热力图） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（multihead_attention.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现多头自注意力（QKV 分头 / 缩放点积 / 合头输出），前向计算并可视化各 Head 注意力热力图。

输入 / 输出（形状与 dtype）：
  输入 x:[batch,10,128] float32；输出 output:[batch,10,128] float32；attention_weights（返回接口）:[batch,4,10,10] float32（每个 Query 行和为 1）。

必须保留的顶层符号：
  MultiHeadAttention（多头自注意力（**含 TODO S1/S2/S3**））; visualize_attention（各 Head 热力图可视化（已提供，接口 attention_weights））; row_sum_error / head_difference / top_attention_positions / measure_latency（基准指标（已提供））; main（argparse 入口）
关键属性：MultiHeadAttention: q_linear, k_linear, v_linear, out_linear

TODO 清单：
  - TODO S1 @ MultiHeadAttention.forward：Q/K/V 多头拆分：[B,L,E] -> [B,H,L,D_head]
  - TODO S2 @ MultiHeadAttention.forward：缩放点积注意力 + Softmax：scores=QK^T/sqrt(d_head)
  - TODO S3 @ MultiHeadAttention.forward：多头合并 + 输出映射 -> [B,L,E]（保留 return output, attention）

依赖：torch, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：无外部数据；输入由 `dataset.load_benchmark()` 生成（10 个 token、embed_dim=128）。
CLI 参数：--embed-dim --num-heads --seq-len --seed --repeats --device
"""

from __future__ import annotations

import math
import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import json
import time
from pathlib import Path
import numpy as np
import dataset

EMBED_DIM = 128

NUM_HEADS = 4

SEQ_LEN = 10

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

RESULT_DIR = "results"

class MultiHeadAttention(nn.Module):
    """多头自注意力模块（无训练，仅前向计算）。

    结构（embed_dim=128, num_heads=4, head_dim=32）：
        q_linear: Linear(128, 128)
        k_linear: Linear(128, 128)
        v_linear: Linear(128, 128)
        out_linear: Linear(128, 128)
    """

    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim 必须能被 num_heads 整除"

        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch_size = x.size(0)

        # 1) Q / K / V 线性映射
        Q = self.q_linear(x)  # [batch, seq_len, embed_dim]
        K = self.k_linear(x)
        V = self.v_linear(x)

        # TODO S1: Q/K/V 多头拆分（[B,L,E] -> [B,H,L,D_head]）
        #   输入: Q,K,V:[B, L, embed_dim]（各经一个 Linear(128,128)）; num_heads=4, head_dim=32
        #   任务: Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        #         K、V 同理
        #   必须得到: Q,K,V:[B, H, L, D_head] = [B, 4, L, 32]
        #   边界: view 后必须 transpose(1,2) 把 head 维换到序列维前；head_dim = embed_dim/num_heads
        Q = Q.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # TODO S2: 缩放点积注意力 + Softmax
        #   输入: Q,K,V:[B, H, L, D_head] = [B,4,L,32]
        #   任务: scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        #         attention = F.softmax(scores, dim=-1)
        #         output = torch.matmul(attention, V)
        #   必须得到: scores/attention:[B, H, L, L] = [B,4,L,L]（每个 Query 行和为 1）;
        #             output（上下文）:[B, H, L, D_head]
        #   边界: 必须除以 sqrt(head_dim) 缩放；softmax 沿最后一维（Key 维）
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention = F.softmax(scores, dim=-1)
        output = torch.matmul(attention, V)

        # TODO S3: 多头合并 + 输出映射
        #   输入: output:[B, H, L, D_head] = [B,4,L,32]
        #   任务: output = output.transpose(1, 2)                                  # [B, L, H, D_head]
        #         output = output.contiguous().view(batch_size, -1, self.embed_dim)  # [B, L, 128]
        #         output = self.out_linear(output)                                # [B, L, 128]
        #   必须得到: output:[B, L, embed_dim] = [B,L,128]（下面 return output, attention）
        #   边界: 拼接前需 transpose+contiguous 再 view；attention 返回接口保持不变用于可视化
        output = output.transpose(1, 2)
        output = output.contiguous().view(batch_size, -1, self.embed_dim)
        output = self.out_linear(output)

        return output, attention

def visualize_attention(attention, tokens, save_dir: str = RESULT_DIR):
    """将每个 Head 的注意力矩阵绘制为热力图。

    attention: [batch, heads, seq, seq] —— 取 batch=0 的样本；
    tokens:    [seq] str，作为热力图横轴（Key）与纵轴（Query）坐标。
    保存 results/attention_head_1.png ~ attention_head_{heads}.png。
    """
    os.makedirs(save_dir, exist_ok=True)
    attention = attention[0]  # [heads, seq, seq]

    for head in range(attention.size(0)):
        matrix = attention[head].detach().cpu()

        plt.figure(figsize=(8, 6))
        plt.imshow(matrix, cmap="viridis")
        plt.xticks(range(len(tokens)), tokens, rotation=45)
        plt.yticks(range(len(tokens)), tokens)
        plt.xlabel("Key Tokens")
        plt.ylabel("Query Tokens")
        plt.title(f"Attention Head {head + 1}")
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"attention_head_{head + 1}.png"))
        plt.close()
    print(f"[visualize] 已保存 {attention.size(0)} 张注意力热力图到 {save_dir}/")

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

DEFAULT_SEED = 42

def row_sum_error(attention: torch.Tensor) -> dict:
    """计算注意力矩阵每个 Query 行和与 1 的偏差（数值误差指标）。"""
    row_sum = attention.sum(dim=-1)  # [batch, heads, seq_len]
    err = (row_sum - 1.0).abs()
    return {
        "max_abs_error": float(err.max()),
        "mean_abs_error": float(err.mean()),
        "row_sums_close_to_1": bool(torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5)),
    }

def head_difference(attention: torch.Tensor) -> dict:
    """量化不同 Head 注意力矩阵的差异（用于定性分析各 Head 关注区域差异）。"""
    a = attention[0]  # [heads, seq, seq]
    n_heads = a.size(0)
    mean_abs_diff = []
    for i in range(n_heads):
        for j in range(i + 1, n_heads):
            mean_abs_diff.append(float((a[i] - a[j]).abs().mean()))
    return {
        "n_pairs": n_heads * (n_heads - 1) // 2,
        "mean_abs_diff_min": float(np.min(mean_abs_diff)) if mean_abs_diff else 0.0,
        "mean_abs_diff_max": float(np.max(mean_abs_diff)) if mean_abs_diff else 0.0,
        "mean_abs_diff_avg": float(np.mean(mean_abs_diff)) if mean_abs_diff else 0.0,
        "pairs": mean_abs_diff,
    }

def top_attention_positions(attention: torch.Tensor, tokens: list) -> list:
    """返回每个 Head 注意力权重最高的 (query, key) 位置与权重，供定性分析。"""
    a = attention[0]  # [heads, seq, seq]
    out = []
    for h in range(a.size(0)):
        flat_idx = int(a[h].argmax())
        q_idx, k_idx = divmod(flat_idx, a.size(1))
        out.append({
            "head": h + 1,
            "query": tokens[q_idx],
            "key": tokens[k_idx],
            "weight": float(a[h][q_idx, k_idx]),
        })
    return out

@torch.no_grad()
def measure_latency(model: "torch.nn.Module", x: torch.Tensor, repeats: int = 100) -> float:
    """多次前向平均推理时延（ms/样本，不计算梯度）。"""
    for _ in range(3):  # 预热
        model(x)
    start = time.perf_counter()
    for _ in range(repeats):
        model(x)
    elapsed = (time.perf_counter() - start) * 1000.0
    return elapsed / repeats

def main():
    ap = argparse.ArgumentParser(description="多头注意力可视化基准评测")
    ap.add_argument("--embed-dim", type=int, default=EMBED_DIM)
    ap.add_argument("--num-heads", type=int, default=NUM_HEADS)
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--repeats", type=int, default=100, help="时延测量重复次数")
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: embed_dim={args.embed_dim} num_heads={args.num_heads} "
          f"seq_len={args.seq_len} seed={args.seed} 设备={device}")

    # 1) 构造输入
    data = dataset.load_benchmark(embed_dim=args.embed_dim, seq_len=args.seq_len,
                                  vocab_size=100, seed=args.seed)
    tokens = data["tokens"]
    x = torch.from_numpy(data["embeddings"]).to(device)
    print(f"输入序列: {tokens}")
    print(f"输入形状: {tuple(x.shape)}")

    # 2) 模型前向
    model = MultiHeadAttention(args.embed_dim, args.num_heads).to(device)
    model.eval()
    with torch.no_grad():
        output, attention = model(x)

    print(f"Output 形状: {tuple(output.shape)}")
    print(f"Attention 形状: {tuple(attention.shape)}")

    # 3) 指标计算
    results = {"input": {"tokens": tokens, "shape": list(x.shape)},
               "model": "MultiHeadAttention",
               "embed_dim": args.embed_dim, "num_heads": args.num_heads,
               "head_dim": args.embed_dim // args.num_heads}

    results["output_shape_correct"] = (
        list(output.shape) == [x.size(0), args.seq_len, args.embed_dim])
    results["attention_shape_correct"] = (
        list(attention.shape) == [x.size(0), args.num_heads, args.seq_len, args.seq_len])
    results["row_sum_error"] = row_sum_error(attention)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results["parameters"] = int(params)
    results["ms_per_sample"] = measure_latency(model, x, args.repeats)
    results["head_difference"] = head_difference(attention)
    results["top_attention_positions"] = top_attention_positions(attention, tokens)

    # 4) 可视化（4 张热力图）
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    visualize_attention(attention, tokens, save_dir=str(RESULT_DIR))

    # 5) 保存 JSON / CSV
    json_path = RESULT_DIR / "attention_benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "attention_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["output_shape_correct", results["output_shape_correct"]])
        writer.writerow(["attention_shape_correct", results["attention_shape_correct"]])
        writer.writerow(["row_sum_max_abs_error", results["row_sum_error"]["max_abs_error"]])
        writer.writerow(["row_sum_mean_abs_error", results["row_sum_error"]["mean_abs_error"]])
        writer.writerow(["row_sums_close_to_1", results["row_sum_error"]["row_sums_close_to_1"]])
        writer.writerow(["parameters", results["parameters"]])
        writer.writerow(["ms_per_sample", results["ms_per_sample"]])
        for i, d in enumerate(results["head_difference"]["pairs"]):
            writer.writerow([f"head_pair_mean_abs_diff_{i + 1}", d])

    # 6) 可读报告
    print("\n" + "=" * 66)
    print("多头注意力可视化基准评测报告（Benchmark Results）")
    print("=" * 66)
    print(f"模型结构   : MultiHeadAttention(embed_dim={args.embed_dim}, "
          f"num_heads={args.num_heads}, head_dim={results['head_dim']})")
    print(f"Output 形状: {tuple(output.shape)}  正确: {results['output_shape_correct']}")
    print(f"Attention  : {tuple(attention.shape)}  正确: {results['attention_shape_correct']}")
    rs = results["row_sum_error"]
    print(f"行和误差   : 最大={rs['max_abs_error']:.2e}  平均={rs['mean_abs_error']:.2e}  "
          f"行和=1: {rs['row_sums_close_to_1']}")
    print(f"参数量     : {results['parameters']:,}  (4 个 Linear(128,128)，每个 "
          f"{128 * 128 + 128:,})")
    print(f"推理时延   : {results['ms_per_sample']:.4f} ms/样本 (avg of {args.repeats} runs)")
    hd = results["head_difference"]
    print(f"Head 差异度: 两两平均绝对差 min={hd['mean_abs_diff_min']:.4f} "
          f"max={hd['mean_abs_diff_max']:.4f} avg={hd['mean_abs_diff_avg']:.4f}")
    print("各 Head 最高关注位置:")
    for t in results["top_attention_positions"]:
        print(f"  Head {t['head']}: Query='{t['query']}' -> Key='{t['key']}' "
              f"(weight={t['weight']:.3f})")
    print("-" * 66)
    print(f"热力图已保存: {RESULT_DIR / 'attention_head_1.png'} ~ "
          f"attention_head_{args.num_heads}.png")
    print(f"结果已保存: {json_path}  /  {csv_path}")

if __name__ == "__main__":
    main()
