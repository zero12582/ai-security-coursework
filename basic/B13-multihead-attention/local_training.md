# 本地说明（B13）

> v3 评测平台**不训练、也不需要学生权重**。本题**不需要也不接受 `model.pt`**：评测方只
> 运行你提交的 `student.py`，与题目自带的参考实现 / 教师资产做**数值对照**。

## 1. 题目性质
本题是**多头注意力算法题**：实现 MultiHeadAttention 的前向（输出 + 注意力权重），评测与参考实现 / 手算 attention 数值对照（无模型权重、无训练）。

## 2. 目录
- `student/student.py`：你的单文件实现（含待填 TODO），可在本目录直接 `python student.py` 自测。
- `student/dataset.py`、`student/data/`：随包提供的本地数据接口与数据（如需）。

## 3. 你要交的内容
只需把实现好的 **`student.py`** 放到 `submission/`：
- `submission/student.py`（保留既有符号 / 接口，不得 import 参考实现）

**无需本地训练，无需上传 `model.pt`。**

## 4. 评测说明
- 平台**纯推理 / 纯数值对照**，不训练、不下载。
- 输出形状 / 数值不符 → 对应检查项不通过；严重错误才判 `invalid_submission`。
