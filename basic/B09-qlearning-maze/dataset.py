#!/usr/bin/env python
"""数据集代码 —— Q-Learning 走迷宫基准（Benchmark）数据。

职责：
1. 提供 12×12 二维网格迷宫（基准数据）。编码规则：0=可通行区域、1=障碍物、
   2=起点、3=终点（与题目材料一致）；
2. 优先读取本地缓存 data/maze.txt（每行 12 个字符 0/1/2/3），无缓存时回退到
   代码内置的 DEFAULT_MAZE（与材料 Reference_code.py 完全一致），保证无网可跑；
3. 统一输出迷宫网格 [12, 12] int64，供 MazeEnv 使用。

迷宫特点：
- 尺寸 12×12，状态数量 12×12 = 144；
- 起点 (0,0)（状态 0），终点 (11,11)（状态 143）；
- 状态编号 s = row * cols + col，动作 4 个（上/右/下/左）。

用法：
    python dataset.py                 # 打印基准迷宫信息
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# 常量（与基准文档一致）
# --------------------------------------------------------------------------- #
ROWS = 12
COLS = 12
CACHE_DIR = "data"

# 0：可通行区域；1：障碍物；2：起点；3：终点
DEFAULT_MAZE = np.array(
    [
        [2, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
        [1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        [0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0],
        [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
        [1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 3],
    ],
    dtype=np.int64,
)


# --------------------------------------------------------------------------- #
# 迷宫数据加载
# --------------------------------------------------------------------------- #
def _parse_maze_text(path: str) -> np.ndarray:
    """从文本文件解析迷宫（每行 12 个字符 0/1/2/3，允许空格分隔）。"""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = [t for t in line.replace(" ", "") if t in "0123"]
            if not tokens:
                continue
            rows.append([int(t) for t in tokens])
    maze = np.asarray(rows, dtype=np.int64)
    if maze.shape != (ROWS, COLS):
        raise ValueError(f"迷宫尺寸应为 ({ROWS}, {COLS})，实际为 {maze.shape}")
    if np.sum(maze == 2) != 1 or np.sum(maze == 3) != 1:
        raise ValueError("迷宫中必须且只能有一个起点(2)和一个终点(3)。")
    return maze


def load_maze(cache_dir: str = CACHE_DIR) -> np.ndarray:
    """加载基准迷宫（优先本地 data/maze.txt 缓存，回退到内置 DEFAULT_MAZE）。"""
    txt_path = os.path.join(cache_dir, "maze.txt")
    if os.path.isfile(txt_path):
        try:
            maze = _parse_maze_text(txt_path)
            print(f"[dataset] 命中本地缓存: {txt_path}")
            return maze
        except Exception as exc:  # 缓存损坏时回退内置迷宫
            print(f"[dataset] 本地迷宫解析失败（{exc}），回退到内置 DEFAULT_MAZE。")
    print("[dataset] 使用内置 DEFAULT_MAZE（与题目材料一致）。")
    return DEFAULT_MAZE.copy()


def load_benchmark(cache_dir: str = CACHE_DIR) -> np.ndarray:
    """基准统一数据接口：返回 12×12 迷宫网格 [12,12] int64。"""
    return load_maze(cache_dir)


def save_maze(maze: np.ndarray, path: str) -> None:
    """将迷宫保存为文本文件（每行 12 个字符，供 data/maze.txt 使用）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["".join(str(int(v)) for v in row) for row in maze]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"[dataset] 已保存迷宫: {path}")


if __name__ == "__main__":
    maze = load_benchmark()
    start = np.argwhere(maze == 2)[0]
    goal = np.argwhere(maze == 3)[0]
    print(f"迷宫尺寸: {maze.shape}  状态数: {maze.shape[0] * maze.shape[1]}")
    print(f"起点: {tuple(start)}  终点: {tuple(goal)}")
    print(f"障碍数量: {int((maze == 1).sum())}  可通行数量: {int((maze == 0).sum())}")
