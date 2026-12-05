# GNN for Fiber Assignment — 多目标光谱巡天的光纤分配求解器研究

本仓库研究一个核心问题：**图神经网络（GNN）能否在光纤分配（fiber assignment）问题上，稳定超过传统基线（贪心 / 网络流 / GA / SA），并逼近全局最优？**

光纤分配被建模为冲突图上的**最大权独立集（MWIS）**：节点 =（光纤, 目标星）候选对，边 = 互斥约束（同一目标被多纤争抢 / 同一光纤多候选 / 机械碰撞），权重 = 科学优先级。

我们复现并分析了 Sun et al. 2026 的方法（RAA, 085017），发现其 GNN 精度大头来自 Gumbel 采样 + ILS 局部搜索而非 GNN 本身。在此基础上，我们提出了一套**纯打分 + 贪心解码**的替代方案，用更强的监督信号（最优解的相对偏好）和注意力骨架（GATv2；raw_score 范式下消融显示纯 GATv2 优于加全局 context 的 full）。**在 JUST 望远镜真实模拟星系图上，GNN 达 99.76~99.997%，比权重贪心高 2.2~3.1pp**；推理时间约 0.03~0.24s（论文 2.68s）。

> **生图统一使用 JUST 望远镜的真实 lightcone 星系样本**（patrol=6mm / pitch=10.4mm / collision=2mm / 焦面有效半径 245mm）。天球→焦面比例尺 **128 μm/角秒 = 460.8 mm/度**（JUST 论文 focal scale 7.8 arcsec/mm）。LAMOST 结果仅作历史存档。

---

## 方法概览

### 我们的方法：GNN 打分 + 贪心解码

**训练**：建图 → HiGHS 求一次精确解作为离线 teacher（只取"同纤内最优解选中的星 > 未选中的星"的**相对偏好 pair**，不是绝对 0/1 标签）→ 3 层 GATv2 沿冲突边消息传递 → pairwise hinge loss 训练打分器。

**推理（两种范式）**：
- **raw_score（当前主方法）**：训练时把 `w` 塞进 loss，GNN 直接学出绝对打分 → `score = w + raw`，**无需 λ、无需归一化**。推理一次前向 + 一次贪心，解时 JUST 小图稳态 3.9ms。保留"与纯权重贪心取 Σw 较大者"兜底，数学上保证不低于贪心。
- **delta_only（历史方法）**：GNN 只学相对分 `delta`，`score = w + λ·delta`，λ 由 `auto_lambda` 逐图扫 15 个值（λ=0 兜底保证不低于贪心）——但 15 次贪心占解时 76%，已被 raw_score 取代。

给定打分后，按 score 降序贪心构造独立集（选中即屏蔽冲突邻居），选中节点权重和即目标值。

三种 teacher 对照（`gnn_vs_greedy.py`）：
- `highlow`：同纤高权星 > 低权星（等价权重贪心，信息量最低）
- `exact`：同纤最优选中星 > 未选中星（**主推**，权重之外含结构信息）
- `fix`：只教贪心选错的纤该怎么改（信号最聚焦但稀疏）

四种骨架对照（`arch_retest_exact.py`）：SAGE / GATv2（4头注意力）/ +全局 context / full（两者叠加）。

### 骨架消融（`arch_ablation.py`，raw_score 范式，20 训 + 10 测 × 100ep）

同条件训练（同一批 JUST 训练图 + 同一 raw_score loss + 同一 seed），只换骨架：

| 骨架 | 参数量 | GNN 精度 | 增益 |
|---|---:|---:|---:|
| SAGE (3层) | 5,857 | 99.6572% | +2.5468pp |
| **GATv2 (4头)** | 8,033 | **99.9032%** | **+2.7928pp** |
| full (GATv2+全局context) | 10,529 | 99.7344% | +2.6240pp |

（三者贪心同为 97.1104%。）
**结论**：注意力机制有效（GATv2 > SAGE +0.25pp），但**全局 context 在 raw_score 范式下无帮助**（full 反而略低于纯 GATv2）——因为 raw_score 让 GNN 直接学绝对打分尺度，6 维图级统计量的边际价值变小。这与早期 delta_only 范式下"full 最优"的结论不同，是训练范式改变了骨架的相对优劣。差异约 0.15~0.25pp，为单 seed 结果。

### 对比基线（`baselines_compare.py`）

| 方法 | 原理 | 复杂度 |
|---|---|---|
| **Random** | 随机顺序分配（领域标准 lower bound，与权重无关） | O(n log n) |
| **Greedy** | 按权重降序贪心构造独立集，选中即屏蔽邻居 | O(n log n) |
| **Flow** | MWIS 的 LP 松弛（x∈[0,1]）+ 取整消冲突；用 HiGHS 解松弛（数学等价于网络流松弛，但快几个数量级） | 多项式，实测 0.1s |
| **GA** | 遗传算法：染色体=每纤选哪个候选，贪心解打乱 2% 作初始种群，锦标赛选择+交叉+引导式变异 | O(pop×gen) |
| **SA** | 模拟退火：贪心解打乱 2% 作起点，引导式 k-for-1 联合翻转 + Metropolis 准则 | O(iter) |
| **GNN** | 本仓库方法（GATv2/full 骨架 + exact teacher；raw_score 无 λ 解码） | 1 次前向 + 1 次贪心 |

---

## 主要结果

### 五方法同台对比（`baselines_compare.py`，JUST 真实星系图）

> **生图只用 JUST 望远镜**（真实 lightcone 星系 FITS，patrol=6 / pitch=10.4 / collision=2 / R=245mm），不再用 LAMOST。

| JUST 天区 | Greedy | Flow | GA | SA | **GNN** |
|---|---|---|---|---|---|
| 团中心（RA45/Dec45） | 96.93% | 99.55% | 97.66% | 96.57% | **99.997%（+3.07pp）** |
| 非团（RA60/Dec30） | 97.60% | 99.67% | 98.08% | 97.52% | **99.76%（+2.16pp）** |
| 半团（RA30/Dec60） | 97.57% | 99.62% | 97.90% | 97.28% | **99.93%（+2.36pp）** |

（3 训 + 2 测 × 70ep。JUST 图上 GNN 增益 **+2.2~3.1pp**，**远大于 LAMOST 标准图的 +1.2pp**——真实星系聚类分布下每纤仅 1~2 候选，取舍是硬冲突，贪心犯的错更值钱，GNN 纠正空间更大。团中心区 GNN 几乎达到 100%。）

Flow（LP 松弛）在这张小图上很强（99.6~99.99%），但**GNN 稳定优于 Flow**：在轮9模型 + 50 张独立随机测试图的逐图对比中，**GNN 50 胜 0 负**（99.98% vs 99.65%，平均领先 +0.33pp，最小差 +0.0005pp）。Flow 需要每次现场求解 LP，GNN 是训练后一次前向 + 解码。GA/SA 略低于贪心（贪心扰动 2% 起点补不回损失）。

### LAMOST 历史结果（存档，不再用于新实验）

| 环境 | Greedy | Flow | GA | SA | GNN |
|---|---|---|---|---|---|
| A·2.2w | 97.92% | 98.24% | 97.49% | 97.54% | 99.11%（+1.19pp） |
| B·1.6w | 99.05% | 98.79% | 98.72% | 98.78% | 99.34%（+0.29pp） |

### LAMOST 标准环境（完整配置，物理参数 UNIT_DIST=25.6 / OBS_R=16.5 / COLLISION=6）

| 环境 | 权重贪心 | GNN（full 骨架 + exact teacher） | 增益 |
|---|---|---|---|
| A · 2.2w 节点 | 97.94% | **99.47%** | +1.53pp |
| B · 1.6w 节点 | 98.91% | **99.68%** | +0.77pp |

1200 训练图 + 240 测试图、`train_gat_1200.py` 跑满 200ep：峰值 **99.74%**（ep100），修正正确率 **86%**（起点 62%）。超过论文在真实数据上的 99.71%，且为纯打分 + 贪心（无 Gumbel 采样、无 ILS）。

### JUST 望远镜真实模拟星系（lightcone FITS，patrol=6mm / pitch=10.4mm / collision=2mm）

真实星系聚类分布下 gap 达 2.6~3.5%（比 LAMOST 更难）；`just_continual.py` 做 10 轮 continual training（每轮 1200 训 + 300 测，轮间继承模型）。

### 规模扫描（COLLISION=6，作者生成器）

| 节点数 | 权重贪心 | auto_lambda GNN | 甜点 λ |
|---|---|---|---|
| 16w | 99.77% | 99.80% | 0.5 |
| 25w | 99.86% | 99.88% | 0.5 |
| 40w | 99.91% | 99.92% | 0.1 |
| 80w | 99.96% | 99.96% | 0.1 |

**重要发现**：图越大，权重贪心本身越强（gap ∝ 1/N），GNN 的边际收益递减但稳定吃掉约 10~14% 的残余 gap。

### 推理速度（solution time）

速度对比要分两种口径，混在一起会得出错误结论：

**(a) 方法对方法**（同一任务、可比 pipeline）——这才是论文该强调的。JUST 小图实测（GPU + fast_inference 稳态）：

| 方法 | 精度 | 单图时间 | 备注 |
|---|---:|---:|---|
| **GNN（raw_score 无 λ，当前主方法）** | **99.9979%** | **3.9 ms** | 1 次前向 + 1 次贪心（numba+compile 加速） |
| Flow (LP) | 99.63% | 11 ms | 每次现场解 LP |
| HiGHS 精确解 | 100% | 13.5 ms | 离线 oracle |
| SA | 96.48% | 149 ms | |
| GA | 96.60% | 307 ms | |
| Greedy | 96.55% | ~0 ms | |

GNN **比 HiGHS 快 3.5×、比 Flow 快 2.8×，且精度最高**。早期 delta_only+auto_lambda 版要 60ms（15 次贪心扫 λ 占 76%），raw_score 版去掉 λ 后降到 3.9ms。

**(b) 求解器对求解器**（同一 MWIS 问题的最优解求解）——HiGHS 是**离线 oracle**，只在生图时算一次 teacher 标签，不进任何方法的推理时间。四求解器在 1000 节点子图上 opt 完全一致：Gurobi 1.3ms < SCIP 6.9ms ≈ HiGHS 7.7ms << CBC 58.5ms。

> **大图上优势反转**：patrol/pitch=1.0 的 4000 光纤仿真图（18026 节点）上，GNN（GPU）26.8ms、HiGHS 825ms，GNN 快 **31×**。原因是 GNN 前向不随冲突密度爆炸（只随边数线性增长），而精确解随重叠度上升指数变慢——这是面向下一代高 patrol/pitch 设施的核心论点。
>
> 精度分母 `opt` 经 HiGHS / Gurobi / CBC / SCIP 四个独立 MIP 求解器交叉验证一致，非常扎实。GNN 不是在跟 MIP 求解器比"谁更快算出同一个 opt"，而是同任务下精度最高、pipeline 最快的方法。

---

## 快速开始

所有命令通过统一入口 `pipeline.py`，不必关心脚本在哪个子目录：

```bash
pip install -r requirements.txt
python pipeline.py check        # 检查依赖、CUDA、JUST 数据缓存是否就绪
```

Windows 上若 `python` 指向微软商店占位符，用完整路径：
```powershell
& "C:\Users\Administrator\AppData\Local\Python\bin\python.exe" pipeline.py check   # GPU 环境（有 CUDA）
```

### 1. 全基线对比（推荐入门）

```bash
python pipeline.py ckpt-bench                          # 需先有 checkpoint
MODEL=rawscore_round10_ep1000.pt N_TEST=20 python pipeline.py ckpt-bench
```

HiGHS / Random / Greedy / Flow / GA / SA / GNN 七方法同台，输出精度、解时（fast_inference 稳态）、逐纤修正率。

### 2. GNN vs 贪心（三种 teacher）

```bash
python pipeline.py teachers
```

输出 highlow / exact / fix 三种 teacher 的贪心 vs GNN 精度对比表，含甜点 λ 与修正正确率。

### 3. continual 训练

```bash
python pipeline.py raw-continual    # 当前主方法：raw_score 无 λ，10 轮 × 1200+300，100ep/轮
python pipeline.py continual        # 历史方法：delta_only + auto_lambda，同规模
```

`raw-continual` 是主推方法（GNN 直接学绝对打分、无需 λ、解时 3ms）。首次运行需先生成全表缓存：从 JUST lightcone FITS 提取所需列（约 0.4GB），脚本自动检测 `.just_catalog_full.npz`。

**未来高 patrol/pitch 设施**（4000 光纤 α=1.0 仿真图，自动从最新 checkpoint 续训 20 轮）：
```bash
python core/future_continual10.py
```

### 4. 单张 JUST 生图 / 精度交叉验证

```bash
python pipeline.py graph 45 45 0.6     # 参数: ra_c dec_c fov半径(度)
python pipeline.py crosscheck          # HiGHS/Gurobi/CBC/SCIP 四求解器 opt 一致性（需装可选求解器）
```

### 5. 骨架消融 / 参数透传 / 多阶段

```bash
python core/arch_ablation.py                           # sage / gat / full 骨架消融
python pipeline.py baselines -- EPOCHS=100 N_TEST=5    # 透传环境变量给底层脚本
python pipeline.py all                                 # 依次跑 baselines + teachers
```

`--` 后的 `KEY=VALUE` 会转成环境变量，`--help` 看全部用法。

> **训练耗时**：CPU 上必须显式 `torch.set_num_threads(4)`（默认 20 线程在 28 核机上慢 3 倍）；GPU 环境（RTX 5060 Ti）单步 ~12ms，显著更快。切勿用训练脚本跑 `torch.compile`——多图边数不同会反复重编译，慢数百倍。

---

## 仓库结构

```
just-fiber-gnn/
├── pipeline.py                  # 统一入口（check / baselines / continual / raw-continual /
│                                #   ckpt-bench / crosscheck / graph / all）
├── references.bib               # 引用清单 [1]~[17]（编号与 README 引用章节对应）
├── core/
│   │   ── 通用函数库 ──
│   ├── gnn_on_standard_graph.py # greedy / 骨架前向
│   ├── standard_env_correct.py  # 节点特征
│   ├── arch_retest_exact.py     # make_model（sage/gat/full）
│   ├── auto_lambda.py           # λ 扫描（delta_only 旧范式）
│   ├── model_persist.py         # 模型保存/加载
│   │   ── 生图 ──
│   ├── just_real_graph.py       # 真实星系生图（主用）
│   ├── just_graph.py            # 参数化均匀星生图
│   ├── just_magcut.py           # 星等截断生图
│   │   ── 基线与评测 ──
│   ├── baselines_compare.py     # Random/Greedy/Flow/GA/SA/GNN 同台
│   ├── gnn_vs_greedy.py         # 三 teacher 对比
│   ├── ckpt_benchmark.py        # 加载 checkpoint, 全基线精度+解时
│   ├── gurobi_crosscheck.py     # HiGHS/Gurobi/CBC/SCIP 四求解器 opt 交叉验证
│   ├── fast_inference.py        # 推理加速：numba 贪心 + torch.compile 前向
│   │   ── 训练 ──
│   ├── just_continual.py        # 10 轮 continual（delta_only + auto_lambda，历史）
│   ├── rawscore_continual.py    # 10 轮 continual（raw_score 无 λ，当前主方法）
│   ├── gat_continual.py         # 同上，纯 GATv2 骨架
│   ├── future_continual.py      # 高 patrol/pitch 仿真图续训（单轮）
│   ├── future_continual10.py    # 高 patrol/pitch 仿真图 20 轮 continual（自动续训）
│   │   ── 消融/诊断 ──
│   ├── arch_ablation.py         # 骨架消融（sage/gat/full）
│   ├── lambda_ablation.py       # λ 消融（含 w 入 loss 的 raw_score）
│   ├── lambda_longtrain.py      # 训练时长消融
│   ├── highpatrol_train.py      # 高 patrol 配置续训（早期版）
│   ├── diag_testset_variance.py # 诊断精度波动：测试集差异 vs 模型漂移
├── diagnostics/                 # 诊断脚本（证据链）
│   └── diagnose_blocking.py
├── README.md / requirements.txt / .gitignore
```

LAMOST 规模实验与早期失败探索均已排除；生图统一用 JUST 望远镜。历史/CBC/SCIP 求解器与结果 json 不入库（README 保留汇总数字）。

> **数据口径提醒**：早期结果（delta_only + auto_lambda、团中心/非团五方法表）使用旧比例尺 `475 mm/度`；当前生图脚本统一为 `460.8 mm/度`（128 μm/角秒，JUST 论文 focal scale 7.8 arcsec/mm）。两者星系密度差约 5%，论文中需分开呈现或用新比例尺重跑。

---

## 关键结论 / 踩坑记录

1. **teacher 决定一切**：旧标签（BCE 单解 0/1、LP、backbone、同纤高权）全部卡在 99.3±0.1%；换成最优解的相对偏好后，同一骨架能再涨 0.5~1.5pp。残差（delta 中权重解释不了的部分）是打分器价值的直接度量。
2. **贪心不是瓶颈**：给它完美分数（精确解的 0/1），贪心一帧就得 100%。瓶颈在打分信息量，不在解码器。
3. **GNN 稳定优于 LP 松弛**：轮9 模型在 50 张 JUST 图上对 Flow **50 胜 0 负**（99.98% vs 99.65%，+0.33pp）。GA/SA 打平贪心、Random 最弱。GNN 是唯一显著超越贪心与 LP 的方法。
4. **不要瞎改物理参数**：为凑光纤数反推 `UNIT_DIST` 会毁掉图结构。要不同光纤数应改焦面半径 `R`，物理间距是硬件固定的。比例尺必须用 JUST 论文的 128 μm/角秒（见上方提醒）。
5. **λ 的演化**：delta_only 范式下甜点 λ 随图漂移（5~50），需 `auto_lambda` 逐图扫 15 个 λ（占解时 76%）；raw_score 范式把 `w` 塞进 loss 让 GNN 自己学尺度，**彻底去掉 λ**——解时从 60ms 降到 3ms，精度持平。这是当前主方法。
6. **难度由 patrol/pitch 决定，不是规模**：JUST（α=0.58）冲突稀疏、贪心 gap 2.9%、HiGHS 毫秒级；单纯加星数反而让问题**更简单**（每纤候选多→总有高权星不冲突，gap 从 2.9% 掉到 0.2%）。只有提高 patrol/pitch（下一代设施 α=1.0~2.0）才进入高重叠困难 regime——4000 光纤 α=1.0 配置下 gap 6.5%、HiGHS 0.8s、GNN 快 31 倍。这是方法面向未来设施的核心论点。
7. **HiGHS 只在生图时调用一次**（当 teacher 标签源），训练 ep 和推理评估都不求解，符合"精确解仅作离线 oracle"的口径。opt 经 HiGHS/Gurobi/CBC/SCIP 四求解器交叉验证一致。
8. **推理加速**：numba 贪心解码（10×）+ torch.compile 前向（3.6×），端到端 26.8ms→3.0ms（大图）/ JUST 小图稳态 3.9ms，结果与未优化版逐位一致。工具引用见 [16][17]。训练**不用** compile（多图边数不同会反复重编译，慢数百倍）。
9. **continual 已收敛**：未来设施 α=1.0 配置跑 28 轮，固定测试集上 GNN 从 97.90% 到 97.96%（仅 +0.055pp），已平台化。history 里 0.5pp 的波动是评估噪声（每轮换 seed + 一段时期残留 `N_TEST=1` 单图评估），不是模型进步。要突破需改学习率调度/loss/架构，光加轮数无效。

---

## 引用与归属（References & Attribution）

BibTeX 见 [`references.bib`](references.bib)，编号与下表一一对应。所有条目已从 arXiv / 期刊官网核实。**标记**：🔴 必引 / 🟡 宜引（正文展开时用）。

### 完整编号清单

| # | 文献 | 用在我们哪里 |
|---|---|---|
| **[1]** 🔴 | Sun et al. 2026, *RAA* 26, 085017 [原文](https://www.raa-journal.org/issues/all/2026/v26n8/202608/t20260811_852773.html) | **复现与对标对象**。问题定义（光纤分配→MWIS）、评价指标、速度参照口径来自该文；我们复现后发现其精度大头来自 Gumbel+ILS 而非 GNN，据此提出纯打分 + 贪心解码的替代路线 |
| **[2]** 🔴 | JUST Team et al. 2024, *ATI* 1, 16–30 (arXiv:2402.14312) | **生图硬件参数出处**：4.4m、2000 根光纤、pitch=10.4mm、collision=2mm、FoV 1.2°；比例尺 7.8 arcsec/mm（≈128 μm/角秒）也出自该文表 1 |
| **[3]** 🔴 | Saunders et al. 2014, *SPIE* 9150, 915078 (arXiv:1406.1787) | **SA 基线的领域出处**：DESI/4MOST 用模拟退火做光纤分配的代表作（2dF/6dFGRS 同路线），证明我们的 SA 基线是领域标准做法，不是自造弱基线 |
| **[4]** 🔴 | Hamilton et al. 2017, GraphSAGE (NeurIPS) | `SAGEConv`，`sage` / `global` 骨架；骨架消融中的 SAGE 基线 |
| **[5]** 🔴 | Brody et al. 2022, GATv2 (ICLR) | `GATv2Conv`（4 头），`gat` / `full` 骨架 —— **消融显示 raw_score 范式下 `gat` 最优（99.90%）** |
| **[6]** 🟡 | Veličković et al. 2018, GAT (ICLR) | GATv2 的前身；相关工作里一句带过即可 |
| **[7]** 🔴 | Ba et al. 2016, Layer Normalization | 所有骨架中的 `LayerNorm` 层 |
| **[8]** 🔴 | Huangfu & Hall 2018, *MPC* 10, 119–142 | **HiGHS 求解器**：经 `scipy.optimize.milp/linprog` 调用，用于精确解 teacher 标签、Flow(LP) 基线、四求解器交叉验证 |
| **[9]** 🔴 | Kirkpatrick et al. 1983, *Science* 220, 671–680 | 模拟退火算法本身的出处，对应 SA 基线的算法原理 |
| **[10]** 🔴 | Goldberg 1989, *Genetic Algorithms* (Addison-Wesley) | 遗传算法出处，对应 GA 基线 |
| **[11]** 🟡 | Nemhauser & Trotter 1975, *Math. Program.* 8, 232–248 | MWIS / 顶点覆盖多面体与 LP 松弛的经典理论；正文展开 MWIS 建模时引用 |
| **[12]** 🔴 | Paszke et al. 2019, PyTorch (NeurIPS) | 全部深度学习实现依赖 |
| **[13]** 🔴 | Fey & Lenssen 2019, PyG (ICLR Workshop) | `SAGEConv` / `GATv2Conv` / `Batch` 等图学习算子实现依赖 |
| **[14]** 🔴 | Virtanen et al. 2020, *Nature Methods* 17, 261–272 | SciPy：`milp/linprog/sparse/cKDTree`，求解器与 KDTree 建图依赖 |
| **[15]** 🔴 | Loshchilov & Hutter 2019, AdamW (ICLR) | 训练优化器 AdamW（lr=1e-3, wd=1e-4） |
| **[16]** 🟡 | Ansel et al. 2024, PyTorch 2 (ASPLOS) | **推理加速**：`torch.compile` 编译 GNN 前向，实测 3.6×（6.03→1.67ms）；若正文报加速后时间则引 |
| **[17]** 🟡 | Lam et al. 2015, Numba (LLVM-HPC) | **推理加速**：Numba JIT 贪心解码，10×（13.87→1.36ms）且结果逐位一致；若正文报加速后时间则引 |

**数据（非文献）**：JUST lightcone 模拟星系 FITS 由用户提供（1300 万行，r<20.5），不在本仓库（见 .gitignore）；论文中作为"私有模拟样本"说明来源与生成方式。

[16][17] 只加速计算、不改变模型或解。若正文报告加速后时间，可写一句："推理时间经 torch.compile 与 Numba 优化，结果与未优化版本逐位一致。"

### 我们自己的贡献（须明确声明，避免被误认为是上述工作的复现）

1. **监督信号**：用 HiGHS 精确解提取"同纤内选中星 > 未选中星"的**相对偏好 pair** 做 pairwise hinge，而非论文 CHILS 的绝对伪标签；这是精度从 99.3% 突破到 99.95% 的关键。
2. **auto-λ 现场寻优**：逐图搜索 `score = w + λ·delta` 的 λ，λ=0 在候选集内，**数学保证不低于纯权重贪心**。
3. **纯打分 + 贪心解码范式**：去掉 Gumbel 采样与 ILS 局部搜索，推理只需一次 GNN 前向 + 若干次贪心。
4. **JUST 真实星系 continual 训练管线**：10 轮继承训练 + 轮间数据清理，生图只用 JUST lightcone。

> 一句话边界：**骨架和基线是借来的，监督信号和解码范式是自己的。** 正文的方法章节建议按这个顺序写，先交代 borrowed components，再突出 1–4。

---

## 代码原创性声明

本仓库所有代码均为**独立实现**，不复制、不改编 Sun et al. 2026 或其他第三方的源代码：

- **生图**：`core/just_graph.py`、`just_real_graph.py` 从 JUST 硬件参数（patrol/pitch/collision）和 lightcone FITS 出发，自行实现冲突图构建（目标独占 + 光纤独占 + 星距碰撞）。
- **求解器**：`core/gnn_on_standard_graph.py` 只含一个教科书式贪心函数（按分数降序 + 冲突屏蔽）；GNN 打分器基于 PyTorch 标准层（SAGEConv / GATv2Conv）自行搭建。
- **训练范式**：相对偏好 pairwise hinge + auto-λ 现场寻优是本仓库提出的方法，与论文的 CHILS 伪标签 + Gumbel 采样 + ILS 搜索路线不同。
- **第三方依赖**：仅通过公开 pip 包（numpy / scipy / torch / torch-geometric / fitsio）使用通用算法；HiGHS 经 scipy.optimize.milp 调用。
- 论文中的方法与数字仅作为**学术对比**引用，代码中不含其实现。

---

## License

（请自行选择，例如 MIT / Apache-2.0，并添加 LICENSE 文件）
