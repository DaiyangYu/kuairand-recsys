# kuairand-recsys

基于快手公开数据集 **KuaiRand-1K** 的推荐系统实验仓库，涵盖精排基线（LR / FM / DeepFM）、用户行为序列建模（DIN）、多目标学习（MMoE）以及双塔召回（DSSM + In-Batch Softmax + logQ 纠偏）。核心模型与评估指标（AUC / GAUC / Recall@K）均为 PyTorch / NumPy 手写实现。

## 目录结构

```text
kuairand-recsys/
├── configs/                # 训练与模型配置
├── data/                   # 原始与预处理数据（不入库）
├── docs/
│   └── experiments.md      # 实验记录表
├── scripts/                # 数据处理、训练与评估脚本
├── src/kuairand_recsys/    # 核心包源码
│   ├── data/               # 数据集与特征处理
│   ├── models/             # 模型实现（LR/FM/DeepFM/DIN/MMoE/DSSM）
│   ├── training/           # 训练循环与损失函数
│   └── eval/               # 评估指标（AUC/GAUC/Top-K）
└── tests/                  # 单元测试（含与 sklearn 的核对）
```

## 环境管理

本项目使用 `uv` 管理 Python 环境与依赖：

```bash
uv sync
```

## 进度与实验记录

详细实验配置、指标与分析见 [docs/experiments.md](docs/experiments.md)。
