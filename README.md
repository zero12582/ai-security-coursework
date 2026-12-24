# 人工智能基础课程实验代码集（AI Security Coursework）

本仓库汇总了《人工智能基础》课程在 AI 安全教学实验平台上完成的全部实验代码，分为**基础题库**与**对抗题库**两部分。基础题库 17 道题在平台评测中均取得满分；对抗题库为攻防方向的探索性练习，覆盖数据投毒、水印与鲁棒检测、成员推断、联邦学习梯度反演、机器遗忘、脱敏发布与重识别等专题。

- GitHub 账号：`zero12582`
- 平台题目编号：`V3-261012-Bxx`（基础）、`V3-261012-Axx / Dxx`（对抗）
- 学生代码总行数（各题 `student.py`，不含第三方库与平台脚手架）：约 7100 行

## 仓库结构

```
github-repo/
├── README.md                     # 本说明文件
├── requirements.txt              # 统一依赖清单
├── docs/
│   └── 开源成果报告.docx          # 开源成果申报报告
├── basic/                        # 基础题库 B01–B17
│   ├── B01-feedforward-nn/
│   ├── B02-activation-functions/
│   ├── ...
│   └── B17-bert-finetune/
└── adversarial/                  # 对抗题库（A 攻击 / D 防御）
    ├── A10-watermark-removal-attack/
    ├── D10-watermark-detection-defense/
    └── ...
```

每个题目录包含：

- `student.py`：学生实现的核心代码（模型结构、训练 / 推理 / 评估流程）；
- `dataset.py`：平台提供的数据加载脚手架（便于本地复现）；
- `requirements.txt` / `local_training.md`：本题依赖与本地训练说明。

> 说明：平台原始数据包（`pkg.zip`、`data/*.npz`）、训练权重（`.pth/.pt`）、运行日志与临时备份文件未纳入本仓库，仓库内仅保留可复现实验所需的源码与说明。

## 环境与安装

- Python 3.10+，建议使用虚拟环境；
- 核心依赖：PyTorch、torchvision、NumPy、pandas、scikit-learn、SciPy、Matplotlib、Pillow。

```bash
pip install -r requirements.txt
```

## 运行方式

进入对应题目录后运行：

```bash
cd basic/B03-lenet-mnist
python student.py
```

各题命令行参数、数据划分与输出格式见该目录 `local_training.md`。

## 基础题库（B01–B17，平台评测均为 100 分）

| 编号 | 题目 | 类型 | 代码行数 |
| --- | --- | --- | --- |
| B01 | 前馈神经网络实现（Iris 三分类） | model | 264 |
| B02 | 激活函数对比可视化（Sigmoid/Tanh/ReLU/LeakyReLU） | algorithm | 238 |
| B03 | LeNet 手写数字识别（MNIST 10 分类） | model | 268 |
| B04 | 预训练目标检测模型推理（COCO Faster R-CNN，无训练） | algorithm | 367 |
| B05 | 基础 RNN 实现（序列模式二分类） | model | 260 |
| B06 | LSTM 文本生成（字符级 Tiny Shakespeare） | model | 334 |
| B07 | DCGAN 图像生成（MNIST 28×28） | model | 280 |
| B08 | GAN 训练稳定性对比（Vanilla / Label Smoothing / GP） | model | 430 |
| B09 | Q-Learning 走迷宫（表格型 Q-Learning，12×12） | model | 732 |
| B10 | DQN CartPole（Deep Q-Network，CartPole-v1） | model | 561 |
| B11 | GCN 节点分类（双层图卷积，Cora 7 类） | model | 319 |
| B12 | Transformer 编码器（AG News 4 类文本分类） | model | 377 |
| B13 | 多头注意力可视化（4 头注意力热力图） | algorithm | 307 |
| B14 | PyTorch 训练流程与 TensorBoard（MNIST CNN + 日志） | model | 295 |
| B15 | 数据增强对比（LeNet，基线 vs RandomAffine） | model | 365 |
| B16 | 经典 CNN 架构对比（LeNet / AlexNetMini / VGGNetMini） | model | 323 |
| B17 | 预训练 BERT 微调（bert-base-uncased，AG News 4 类） | model | 301 |

## 对抗题库（A 攻击 / D 防御，探索性练习）

| 编号 | 题目 | 方向 | 平台得分 |
| --- | --- | --- | --- |
| A01 | 标签翻转攻击实验 · 攻击 | 攻击 | 50 |
| A02 | 大模型评分系统排序偏移（攻击） | 攻击 | — |
| A04 | 模型蒸馏 · 攻击 | 攻击 | — |
| A06 | 手写数字分类数据投毒 · 攻击 | 攻击 | 0 |
| A10 | 图片隐藏水印消除与鲁棒检测（攻击） | 攻击 | 100 |
| A11 | 图像痕迹隐匿与鲁棒检测（攻击） | 攻击 | — |
| A12 | 语音隐匿与反欺骗（攻击） | 攻击 | 0 |
| A23 | 成员推断攻击与隐私保护训练（攻击） | 攻击 | 0 |
| A24 | 联邦学习梯度反演与梯度保护（攻击） | 攻击 | 50 |
| A25 | 机器遗忘与遗忘验证（攻击） | 攻击 | 0 |
| A26 | 训练数据脱敏发布与重识别（攻击） | 攻击 | 100 |
| A30 | 推荐系统托攻击与假用户检测（攻击） | 攻击 | 0 |
| D04 | 模型蒸馏 · 防御 | 防御 | 28.57 |
| D06 | 手写数字分类数据投毒 · 防御 | 防御 | 66.67 |
| D10 | 图片隐藏水印消除与鲁棒检测（防御） | 防御 | 100 |
| D26 | 训练数据脱敏发布与重识别（防御） | 防御 | 100 |

## 安全与许可说明

- 本仓库代码仅用于课程教学与实验学习，未包含任何后门、恶意代码或未授权数据；
- 实验所使用的数据集与预训练模型版权归原作者所有，仓库内不附带原始数据集；
- 仓库源码采用 MIT 许可证，详见 `LICENSE`。
