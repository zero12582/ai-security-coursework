#!/usr/bin/env python
"""数据集代码 —— DQN CartPole 基准（Benchmark）数据与环境。

职责：
1. 提供 CartPole-v1 控制环境（gymnasium，无需外部数据文件）；
2. 明确基准输入输出规范：状态 4 维、动作 2 个、奖励 +1/步、单回合上限 500 步；
3. 统一接口 create_env() / load_benchmark()，供训练与评测使用。

CartPole-v1（开源地址 https://gymnasium.farama.org/environments/classic_control/cart_pole/）：
- 观察空间 Box(4,)：[小车位置 x, 小车速度 x_dot, 杆角度 theta, 杆角速度 theta_dot]，
  取值范围 x ∈ [-4.8, 4.8]，theta ∈ [-0.418, 0.418] rad（约 ±24°）；
- 动作空间 Discrete(2)：0 = 向左推车，1 = 向右推车；
- 奖励：每保持一个时间步杆子竖直得 +1；
- 终止条件：|theta| 超过约 12°（0.209 rad）或 |x| 超过 2.4，或达到 500 步截断
  （CartPole-v1 单回合奖励上限为 500）。

用法：
    python dataset.py                 # 打印基准环境信息
"""

from __future__ import annotations

import numpy as np


ENV_NAME = "CartPole-v1"
STATE_DIM = 4
ACTION_DIM = 2
MAX_EPISODE_STEPS = 500  # CartPole-v1 截断步数


def create_env(seed: int | None = None):
    """创建 CartPole-v1 环境（gymnasium），可选传入随机种子。"""
    import gymnasium as gym

    env = gym.make(ENV_NAME)
    if seed is not None:
        env.reset(seed=seed)
    return env


def load_benchmark() -> dict:
    """基准统一数据接口：返回环境规格 {state_dim, action_dim, env_name}。"""
    return {
        "env_name": ENV_NAME,
        "state_dim": STATE_DIM,
        "action_dim": ACTION_DIM,
        "max_episode_steps": MAX_EPISODE_STEPS,
        "create_env": create_env,
    }


if __name__ == "__main__":
    spec = load_benchmark()
    print(f"环境: {spec['env_name']}  状态维度: {spec['state_dim']}  "
          f"动作维度: {spec['action_dim']}")
    print(f"单回合最大步数: {spec['max_episode_steps']}（奖励上限 500）")
    env = create_env(seed=42)
    state, _ = env.reset()
    print(f"初始状态: {np.round(state, 4)}  dtype={state.dtype}")
    print("状态含义: [小车位置, 小车速度, 杆角度, 杆角速度]；动作: 0=左, 1=右")
    env.close()
