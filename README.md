# kuairand-recsys

基于快手公开数据集 **KuaiRand-1K**（1,171 万条标准推荐流曝光日志）的短视频推荐全链路实验项目，涵盖**双塔召回（DSSM / In-Batch Softmax / logQ 纠偏）**与**单/多目标精排（LR → FM → DeepFM → DeepFM+DIN → Shared-Bottom / MMoE / PLE）**。所有核心模型结构、对比损失与评估指标（AUC / GAUC / LogLoss / Recall@K / NDCG@K）均基于 PyTorch / NumPy 从零实现并与标准参考实现完成数值一致性校验。

---

## 核心工程特性

- **严格防数据穿越（Zero Leakage）**
  - 按日期严格划分：`Train <= 20220502`（928 万）、`Val 20220503–20220505`（123 万）、`Test >= 20220506`（120 万），测试集新视频占比 `74.2%`。
  - 仅使用标准推荐流日志 `log_standard_*`，严格剔除全局统计泄漏表（`video_features_statistic_1k.csv`）及一切事后行为字段。
  - 高基数类别频次截断词表与连续特征分位数分桶边界仅在 `Train` 上拟合，`Val`/`Test` 未见值统一映射为 `<UNK>`。
  - 用户历史点击序列严格满足因果约束 `click_time_ms < sample_time_ms`。
- **低内存高效数据管道**
  - 采用紧凑表 `click_history.parquet` + 样本因果指针 `hist_end_idx` + 纯 NumPy 广播向量化切片，避免千万级样本展开历史序列导致的内存膨胀，在 8 GB 内存 + 8 GB 显存环境下可流畅全量训练。
- **统计严谨性**
  - 所有超参选择严格基于验证集，核心结论（DeepFM 基准、最优 DIN、最优 MMoE）均完成 **3 随机种子复验（`42 / 2024 / 3407`）** 并报告均值 ± 标准差。

---

## 核心实验结果

### 1. 单目标点击精排演进（`is_click`）

| 模型 | 关键配置 | Seed | Test AUC | Test GAUC | 相对上一阶段 |
| --- | --- | :---: | :---: | :---: | --- |
| LR | 47 特征, `lr=1e-2` | 42 | `0.77380` | `0.65302` | — |
| FM | `d=16, lr=1e-3` | 42 | `0.78388` | `0.67327` | AUC `+0.01008` / GAUC **`+0.02025`** |
| **DeepFM (3 种子基准)** | `d=32, mlp=(256,128,64), do=0.3, lr=5e-4` | 3 种子 | `0.78647 ± 0.00038` | `0.67693 ± 0.00044` | AUC `+0.00259` / GAUC `+0.00366` |
| DeepFM + DIN (`mean, seq=50`) | `primary_tag` 平均池化 | 42 | `0.78801` | `0.67951` | 证明历史标签本身即强信号 |
| **DeepFM + DIN (`att, seq=20`, 3 种子)** | `primary_tag` 局部注意力, `seq_len=20` | 3 种子 | **`0.78866 ± 0.00064`** | **`0.68099 ± 0.00033`** | 相对 DeepFM **AUC `+0.00219` / GAUC `+0.00406` (~9.2σ)**，零种子重叠 |

### 2. 多目标联合精排（`is_click` / `long_view` / `is_like`）

在统一底模（`DeepFM + DIN, d=32, seq=20, primary_tag, do=0.3, lr=5e-4`）下，对比单任务标尺、硬参数共享与多门控专家网络：

| 结构 | 关键配置 | 点击 AUC / GAUC | 长播 AUC / GAUC | 点赞 AUC / GAUC | 三目标均分 AUC / GAUC |
| --- | --- | :---: | :---: | :---: | :---: |
| 单任务标尺（3 个独立模型） | 各训 1 个 DeepFM+DIN (`seed=42`) | `0.78883 / 0.68136` | `0.80294 / 0.71146` | `0.93481 / 0.68596` | `0.84219 / 0.69293` |
| Shared-Bottom | `w=1:1:1` (`seed=42`) | `0.78861 / 0.68091` | `0.80306 / 0.71165` | `0.92986 / 0.66115` | `0.84051 / 0.68457` |
| MMoE (`E=4, w=1:1:1`) | 等权多专家 (`seed=42`) | `0.78873 / 0.68173` | `0.80322 / 0.71208` | `0.93291 / 0.66839` | `0.84162 / 0.68740` |
| **MMoE (`E=4, w=1:1:5`)** | 权重甜点 (`seed=42`) | **`0.78878 / 0.68152`** | **`0.80304 / 0.71192`** | **`0.93408 / 0.68326`** | **`0.84196 / 0.69223`** |
| **MMoE (`E=4, w=1:1:5`, 3 种子)** | 3 种子均值 ± 标准差（单模型 `1.10×` 参数） | `0.78807 / 0.68064` | `0.80254 / 0.71126` | **`0.93361 / 0.68135`** | **`0.84141 ± 0.00056 / 0.69109 ± 0.00105`** |
| **单层 PLE (`Es=1, Esh=1, w=1:1:5`, 3 种子)** | 等参数量 CGC 物理隔离对照（4 专家） | **`0.78830 / 0.68048`** | **`0.80258 / 0.71086`** | **`0.93390 / 0.68332`** | **`0.84159 ± 0.00043 / 0.69156 ± 0.00156`** |
| MMoE (`E=4, w=1:1:10`) | 过加权对照 (`seed=42`) | `0.78795 / 0.67925` | `0.80228 / 0.71015` | `0.93296 / 0.68174` | `0.84107 / 0.69038` |
| MMoE (`E=3 / E=6, w=1:1:5`) | 专家数消融 (`seed=42`) | `0.78863` / `0.78849` | `0.80304` / `0.80287` | `0.93252` / `0.93247` | `0.84139` / `0.84128`（均逊于 `E=4`） |

### 3. 双塔召回对比（64.2 万全量池 / 19.2 万老视频子池）

在严格零穿越协议下（用户向量仅使用测试期最早曝光前的因果历史序列），统一 `DSSM` 架构（`d=32, output_dim=64, seq=20, bs=2048, 2047 负样本, tau=0.07`）对比不同负采样策略与 `logQ` 纠偏强度：

| 方法 | 全量池 R@20 / R@50 / R@100 | 全量 NDCG@50 | 老视频子池 R@50 / R@100 | 覆盖数@50 | 新视频占比@50 | 平均训练热度@50 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 热门视频基线（R01） | `0.00025 / 0.00055 / 0.00108` | `0.00395` | `0.00153 / 0.00307` | `50` | `0.0%` | `178.36` |
| DSSM + 随机负采样（R02，修复 BN 泄密） | `0.00331 / 0.00657 / 0.01076` | `0.05143` | `0.00619 / 0.01127` | `22,505` | `13.0%` | `22.52` |
| **DSSM + In-Batch（R03，`α=0`）** | **`0.00681 / 0.01209 / 0.01870`** | **`0.10486`** | `0.00879 / 0.01571` | **`42,266`** | **`68.2%`** | **`1.27`** |
| **DSSM + In-Batch + 阻尼 logQ（R04a，`α=0.25`）** | `0.00627 / 0.01200 / 0.01869` | `0.10023` | **`0.00944 / 0.01660`** | `41,476` | `55.4%` | `3.86` |
| DSSM + In-Batch + 标准 logQ（R04b，`α=1.0`） | `0.00329 / 0.00675 / 0.01150` | `0.05003` | `0.00725 / 0.01283` | `21,085` | `17.2%` | `34.14` |

---

## 关键建模与诊断发现

1. **短视频高基数 ID 序列的 Session 指纹过拟合与修复**
   - 直接将高基数 `video_id`/`author_id` 放入 DIN 序列导致反掉 `-0.00413 AUC`：一方面测试集历史 `video_id` `<UNK>` 漂移至 `85.1%`；另一方面相邻曝光存在 `86.85%` 共享历史窗口与 2× Session 点击聚集，全局 shuffle 下高基数历史序列沦为 Session 时间指纹引发 Epoch 1 过拟合，且 `softmax` + L2 衰减导致注意力层权重坍缩。
   - 切换为跨时间稳定的低基数 `primary_tag` 并关闭 `softmax` 后，DIN 注意力有效激活（同标签平均注意力分高出异标签 `+13.3%`），实现 `+0.00406` Test GAUC 跃升，且新视频冷启动同步涨点 `+0.00201`。
2. **短视频序列长度消融与即时兴趣漂移**
   - 固定 `primary_tag` 与注意力加权，序列长度从 `20 → 50 → 100` 时 Val/Test 所有指标单调下降且单轮耗时翻倍，确立 `seq=20` 为性价比与效果双优配置。
3. **多目标跷跷板拆解、门控分化与分桶正向迁移**
   - `is_like` 正样本率仅 `1.56%`（LogLoss 约为点击的 1/10），导致 `Shared-Bottom` 将点赞 GAUC 拖垮 `-0.02481`。MMoE（`E=4, w=1:1:5`）在测试集门控上涌现出清晰分工（`is_like` 偏好 E3 `0.277`，`long_view` 回避 E3 `0.182`，`is_click` 偏好 E1 `0.309`），3 种子均值较 Shared-Bottom 挽回 **`+0.02020` 点赞 GAUC**。
   - 全测试集分桶误差分析（`scripts/analyze_subgroups.py`）进一步揭示：在**全部老视频桶**（长尾/中腰部/头部）与占测试集 **34.0% 的低频点赞用户桶**上，MMoE 的 `is_like` GAUC **全面反超单任务模型**（最高超出 `+0.02265`），证实高频点击/长播表征对稀疏目标的显著正向迁移；同时在 `0 hits` 标签探索桶上，DIN 将 DeepFM 的系统性高估（`PCOC=1.045`）精准校准至 `1.016`，贡献了全场最大的 `+0.00413` GAUC 涨幅。
4. **双塔召回中的 BatchNorm 信息泄密定位与非平稳短视频 `logQ` 纠偏边界**
   - 随机负采样初版将正负样本分两次通过含 `BatchNorm1d` 的视频塔，触发典型的对比学习 BN 统计量泄密（`train_loss=0.00004` 而推理坍塌至 `R@50=0.00009`）；改为拼接后单次过塔共享 BN 统计量，`Full R@50` 立即恢复至 `0.00657`（提升 **76×**）。
   - `In-Batch Softmax` 天然按热度抽难负样本并打压老热门（`avg_train_clicks@50=1.27`，新视频占比 `68.2%`），全量 `R@50` 达 **`0.01209`**（为热门基线 **22.2×**、随机负采样 **1.84×**）；标准 `1.0 * logQ` 在实验上精准收敛回均匀采样分布（`R@50=0.00675` vs `0.00657`，热度抬升 27× 至 `34.14`），但在快手短视频热度高速衰减（测试集 72% 新视频）的非平稳场景下过度“平反”过气老热门；引入**阻尼 `logQ`（`α=0.25`）**后，全量池几乎无损（`0.01200`）且**老视频子池 `Warm R@50` 创全场新高（`0.00944`，相对未纠偏 `+7.3%`）**。

完整实验配置、调参过程与分桶诊断细节见 [docs/experiments.md](docs/experiments.md)。

---

## 目录结构

```text
kuairand-recsys/
├── data/                       # 原始数据（raw）与预处理产物（processed，不入库）
├── docs/
│   └── experiments.md          # 完整实验配置、多种子记录与分桶诊断报告
├── scripts/
│   ├── eda.py                  # 数据分布、缺失率与正样本率探查
│   ├── preprocess.py           # 零穿越特征编码、分桶与因果点击序列构建
│   ├── train.py                # 单目标精排训练入口（LR / FM / DeepFM / DIN）
│   ├── train_mtl.py            # 多目标精排训练入口（Shared-Bottom / MMoE / PLE）
│   ├── train_retrieval.py      # 双塔召回训练入口（随机负采样 / In-Batch / 阻尼 logQ）
│   ├── eval_retrieval.py       # 全库分块精确 Top-K 召回与热门基线评估
│   └── analyze_subgroups.py    # 全测试集多维度分桶误差与校准度分析
└── src/kuairand_recsys/
    ├── data.py                 # 精排 Dataset、ClickHistoryStore 与向量化 BatchDataLoader
    ├── retrieval_data.py       # 召回正样本集、候选视频池与训练集 logQ 频次表
    ├── retrieval_eval.py       # 双塔全库分批编码与分块精确 Top-K 检索工具
    ├── models/                 # LR / FM / DeepFM / DIN / MMoE / PLE / DSSM 与对比损失
    ├── metrics.py              # AUC / GAUC / LogLoss / Recall@K / NDCG@K
    └── trainer.py              # 单目标与多目标训练/早停/门控统计评估闭环
```

---

## 快速开始

### 1. 环境安装

```bash
uv sync
```

### 2. 数据探查与零穿越预处理

将 KuaiRand-1K 原始 CSV 置于 `data/raw/` 后运行：

```bash
uv run python scripts/eda.py
uv run python scripts/preprocess.py
```

### 3. 模型训练与分桶分析

```bash
# 最优单目标精排（DeepFM + DIN, seq=20, primary_tag）
uv run python scripts/train.py --model din --target is_click \
  --embed-dim 32 --mlp-dims 256,128,64 --att-dims 80,40 \
  --seq-len 20 --seq-fields primary_tag --dropout 0.3 \
  --lr 5e-4 --weight-decay 1e-5 --batch-size 4096 --epochs 5 --seeds 42,2024,3407

# 最优多目标精排（MMoE, E=4, w=1:1:5）
uv run python scripts/train_mtl.py --arch mmoe --num-experts 4 \
  --targets is_click,long_view,is_like --task-weights 1.0,1.0,5.0 \
  --embed-dim 32 --expert-dims 256,128 --tower-dims 64 \
  --seq-len 20 --seq-fields primary_tag --dropout 0.3 \
  --lr 5e-4 --weight-decay 1e-5 --batch-size 4096 --epochs 5 --seeds 42,2024,3407

# 全测试集分桶误差与校准分析
uv run python scripts/analyze_subgroups.py --save-json outputs/subgroup_analysis.json

# 双塔召回训练（In-Batch Softmax / 阻尼 logQ）与全库 Top-K 评估
uv run python scripts/train_retrieval.py --loss inbatch_logq --logq-alpha 0.25 \
  --batch-size 2048 --epochs 5 --lr 1e-3 --temperature 0.07 --seed 42
uv run python scripts/eval_retrieval.py --include-popular --split test \
  --checkpoints checkpoints/retrieval/dssm_inbatch_logq_seed42.pt
```
