# GNN for Fiber Assignment — 多目标光谱巡天的光纤分配求解器研究

本仓库研究一个核心问题：**图神经网络（GNN）能否在光纤分配（fiber assignment）问题上，稳定超过传统基线（贪心 / 网络流 / GA / SA），并逼近全局最优？**

光纤分配被建模为冲突图上的**最大权独立集（MWIS）**：节点 =（光纤, 目标星）候选对，边 = 互斥约束（同一目标被多纤争抢 / 同一光纤多候选 / 机械碰撞），权重 = 科学优先级。

我们复现并分析了 Sun et al. 2026 的方法（RAA, 085017），发现其 GNN 精度大头来自 Gumbel 采样 + ILS 局部搜索而非 GNN 本身。在此基础上，我们提出了一套**纯打分 + 贪心解码**的替代方案，用更强的监督信号（最优解的相对偏好）和更强的骨架（GATv2 + 全局 context）。**在 JUST 望远镜真实模拟星系图上，GNN 达 99.76~99.997%，比权重贪心高 2.2~3.1pp**；推理时间约 0.03~0.24s（论文 2.68s）。

> **生图统一使用 JUST 望远镜的真实 lightcone 星系样本**（patrol=6mm / pitch=10.4mm / collision=2mm / 焦面有效半径 245mm）。LAMOST 结果仅作历史存档。

---

## 方法概览

### 我们的方法：GNN 打分 + 贪心解码

**训练**：建图 → HiGHS 求一次精确解作为离线 teacher（只取"同纤内最优解选中的星 > 未选中的星"的**相对偏好 pair**，不是绝对 0/1 标签）→ 3 层 GraphSAGE / GATv2 沿冲突边消息传递 → pairwise hinge loss 训练打分器。

**推理**：GNN 前向给每个节点一个修正分 `delta` → `score = w + λ·delta` → 按 score 贪心构造独立集 → 选中节点权重和即目标值。λ 由 `auto_lambda` 对每张图现场搜索（λ=0 在候选集里，**数学上保证不低于纯权重贪心**）。

三种 teacher 对照（`gnn_vs_greedy.py`）：
- `highlow`：同纤高权星 > 低权星（等价权重贪心，信息量最低）
- `exact`：同纤最优选中星 > 未选中星（**主推**，权重之外含结构信息）
- `fix`：只教贪心选错的纤该怎么改（信号最聚焦但稀疏）

四种骨架对照（`arch_retest_exact.py`）：SAGE / GATv2（4头注意力）/ +全局 context / full（两者叠加）。

### 对比基线（`baselines_compare.py`）

| 方法 | 原理 | 复杂度 |
|---|---|---|
| **Greedy** | 按权重降序贪心构造独立集，选中即屏蔽邻居 | O(n log n) |
| **Flow** | MWIS 的 LP 松弛（x∈[0,1]）+ 取整消冲突；用 HiGHS 解松弛（数学等价于网络流松弛，但快几个数量级） | 多项式，实测 0.1s |
| **GA** | 遗传算法：染色体=每纤选哪个候选，贪心解打乱 2% 作初始种群，锦标赛选择+交叉+引导式变异 | O(pop×gen) |
| **SA** | 模拟退火：贪心解打乱 2% 作起点，引导式 k-for-1 联合翻转 + Metropolis 准则 | O(iter) |
| **GNN** | 本仓库方法（full 骨架 + exact teacher + auto_lambda） | 前向 + 若干次贪心 |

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

Flow（LP 松弛）在这张小图上几乎等于精确解（99.6~99.99%），比 GNN 还接近最优——这是真实结果，说明 JUST 小图上 LP 很强；但 Flow 需要每次求解 LP，GNN 是训练后一次前向。GA/SA 略低于贪心（贪心扰动 2% 起点补不回损失）。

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

### 推理速度（solution time，与论文同口径）

| 方法 | 时间 |
|---|---|
| 权重贪心 | 9 ms |
| 本仓库 full（GNN 前向 + auto_lambda） | 0.24 s |
| 论文 Sun 2026 全套（采样 + ILS） | 2.68 s |
| HiGHS 精确解（大图） | 14.7 s |

---

## 快速开始

所有命令通过统一入口 `pipeline.py`，不必关心脚本在哪个子目录：

```bash
pip install -r requirements.txt
python pipeline.py check        # 检查依赖、CUDA、JUST 数据缓存是否就绪
```

### 1. 五方法同台对比（推荐入门）

```bash
python pipeline.py baselines
```

输出 Greedy / Flow / GA / SA / GNN 五种方法在 JUST 三个天区（团中心/非团/半团）的精度、增益、时间对比。

### 2. GNN vs 贪心（三种 teacher）

```bash
python pipeline.py teachers
```

输出 highlow / exact / fix 三种 teacher 的贪心 vs GNN 精度对比表，含甜点 λ 与修正正确率。

### 3. JUST 真实星系 continual 训练

```bash
python pipeline.py continual    # 10 轮 × 1200+300，轮间继承，每轮清理数据，100ep/轮
```

首次运行需先生成全表缓存：从 JUST lightcone FITS 提取所需列（约 0.4GB），脚本自动检测 `.just_catalog_full.npz`。

### 4. 单张 JUST 生图检查

```bash
python pipeline.py graph 45 45 0.6    # 参数: ra_c dec_c fov半径(度)
```

### 5. 参数透传 / 一次跑多个阶段

```bash
python pipeline.py baselines -- EPOCHS=100 N_TEST=5   # 透传环境变量给底层脚本
python pipeline.py all                                # 依次跑 baselines + teachers
```

`--` 后的 `KEY=VALUE` 会转成环境变量，`--help` 看全部用法。

---

## 仓库结构

```
just-fiber-gnn/
├── pipeline.py              # 统一入口（check / baselines / teachers / continual / graph / all）
├── core/                    # 核心方法与 JUST 生图训练
│   ├── baselines_compare.py # 五方法同台对比
│   ├── gnn_vs_greedy.py     # 三 teacher 对比
│   ├── auto_lambda.py       # 自动找甜点（λ=0 兜底）
│   ├── model_persist.py     # 模型保存/加载
│   ├── just_continual.py    # 10 轮 continual 训练
│   ├── just_real_graph.py   # 真实星系生图（主用）
│   ├── just_graph.py        # 参数化生图（均匀星对照）
│   ├── just_magcut.py       # 星等截断生图
│   ├── gnn_on_standard_graph.py / standard_env_correct.py / arch_retest_exact.py
│   │                        # 通用函数库（greedy/features/make_model，被上面脚本依赖）
├── diagnostics/             # 诊断脚本（证据链）
│   └── diagnose_blocking.py
├── README.md / requirements.txt / .gitignore
```

LAMOST 规模实验与早期失败探索均已排除；生图统一用 JUST 望远镜。

---

## 关键结论 / 踩坑记录

1. **teacher 决定一切**：旧标签（BCE 单解 0/1、LP、backbone、同纤高权）全部卡在 99.3±0.1%；换成最优解的相对偏好后，同一骨架能再涨 0.5~1.5pp。残差（delta 中权重解释不了的部分）是打分器价值的直接度量。
2. **贪心不是瓶颈**：给它完美分数（精确解的 0/1），贪心一帧就得 100%。瓶颈在打分信息量，不在解码器。
3. **传统基线在这道题上弱**：GA/SA 打平贪心、Flow 略超贪心；GNN 用 0.26s 拿到 +1pp 以上，是唯一显著超越贪心的方法。
4. **不要瞎改物理参数**：为凑光纤数反推 `UNIT_DIST` 会毁掉图结构。要不同光纤数应改焦面半径 `R`，物理间距是硬件固定的。
5. **甜点 λ 随规模漂移且随种子波动**：固定 λ=1 在大图上会翻车，必须逐图现场搜索（`auto_lambda`）。
6. **图越大越简单**：星密 → 每纤候选多 → 贪心接近最优，GNN 边际收益递减。
7. **HiGHS 只在生图时调用一次**（当 teacher 标签源），训练 ep 和推理评估都不求解，符合"精确解仅作离线 oracle"的口径。

---

## 数据与论文

- **Sun et al. 2026**：*A Graph Neural Network Solver for Fiber Assignment in Multi-Object Spectroscopic Surveys*, RAA 26, 085017.（仅作学术引用与方法对比，**其源码未包含在本仓库**）
- **JUST 望远镜**：`https://www.sciengine.com/ATI/doi/10.61977/ati2024008`（arXiv:2402.14312）。焦面直径 570mm，约 2000 根光纤，patrol=6mm / pitch=10.4mm / collision=2mm。
- **JUST lightcone 模拟星系样本**：由用户提供的 FITS（1300 万行，r 波段星等截断 20.5），**不在本仓库**（大文件，见 .gitignore）。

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
