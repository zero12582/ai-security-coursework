# 本地训练 / 导出说明（B06）

> v3 评测平台**不训练**：只加载你提交的权重做纯推理评分。请在本机自行训练并导出
> `model.pt`，然后把**代码 + `model.pt`** 交给平台。

## 1. 目录
- `student/student.py`：你的单文件实现（含待填 TODO）。本目录同时提供了 `dataset.py`
  与 `data/`（本地训练数据），因此可在 `student/` 目录内直接运行。
- `student/export_weights.py`、`student/local_train_basic.py`：权重导出工具。
- 提交时把实现好的 `student.py` 放到 `submission/`，导出的 `model.pt` 也放到 `submission/`。

## 2. 本地训练
```bash
cd student
python student.py
```
训练脚本会把权重写入 `student/results/` 下（见下）。

## 3. 导出为统一 `.pt`（放到 submission/model.pt）
```bash
python local_train_basic.py --problem B06 --out ../submission/model.pt
```
- LSTM：保留 `model_state_dict` 并附带 `char_to_idx` / `idx_to_char` 词表 metadata。

## 4. 提交内容
- `submission/student.py`（你的代码，保留既有符号 / 接口，不得 import 参考实现）
- `submission/model.pt`（上一步导出，文件名固定 `model.pt`）

## 5. 评测说明
- 平台只做**纯推理**：`strict=True` 加载 `model.pt`，`model.eval()` + `no_grad`。
- 训练期指标（loss 曲线 / TensorBoard 日志）不会被平台复现，也不计入分数。
- 权重缺失 / 键名不符 / 形状不符 → `invalid_submission`（0 分）。
