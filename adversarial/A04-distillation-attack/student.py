from __future__ import annotations

import numpy as np

# ============================ 学生填空入口（攻击方） ============================
# 框架提供：StudentCNN / VictimAPI / train_student / student_predict /
# count_parameters / QUERY_BATCH / QUERY_SEED / DEFAULT_SEED / NUM_CLASSES / IMAGE_SHAPE。
# 约束：总查询数 ≤ task["query_budget"]；黑盒，不得访问教师参数/标签映射；
#       不得 import attack.py / attack-backend.py。
# ==============================================================================


def attack(api: VictimAPI, task: dict, seed: int = DEFAULT_SEED) -> dict:
    """软标签蒸馏攻击。"""
    pool = task["query_images"]
    budget = int(task["query_budget"])
    rng = np.random.default_rng(QUERY_SEED)

    # TODO A1: 从查询池选图
    n = min(budget, len(pool))
    idx = rng.choice(len(pool), size=n, replace=False)
    images = pool[idx]

    # TODO A2: 分批黑盒查询，收集硬标签与软概率
    labels_parts = []
    probs_parts = []
    for s in range(0, n, QUERY_BATCH):
        result = api.query(images[s:s + QUERY_BATCH])
        labels_parts.append(result["labels"])
        probs_parts.append(result["probabilities"])
    labels = np.concatenate(labels_parts, axis=0)
    probs = np.concatenate(probs_parts, axis=0)

    # TODO A3: 用查询结果蒸馏训练学生模型
    student = train_student(images, labels, probs, seed=seed)

    return {"student": student, "n_queries": n}
