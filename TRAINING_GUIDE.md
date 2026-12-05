# 训练手册（无需 AI 协助）

本手册说明如何在本仓库训练 GNN 光纤分配求解器（**主方法：raw_score，无 λ**），
包括从零训练、读取已有 checkpoint 续训、以及切换不同望远镜参数。
所有命令均可直接复制执行，不依赖任何 AI 工具。

---

## 0. 先读懂三件事（避免踩坑）

1. **本仓库有两种训练范式**：
   - `raw_score`（**主方法，推荐**）：GNN 直接学绝对打分 `score = w + raw`，**没有 λ**，推理 3.9ms。
   - `delta_only`（历史方法）：`score = w + λ·delta`，需要逐图扫 15 个 λ，推理 60ms，已被取代。
   本手册只讲主方法；历史脚本保留作对照，不建议新实验使用。

2. **有两种生图来源，别混淆**：
   - **JUST 真实星系图**：从 lightcone FITS 星表投影到焦面。**需要外部数据文件**。
   - **仿真泊松星场图**：按望远镜参数（光纤数/pitch/patrol）随机撒星。**不需要外部数据**，可直接跑。

3. **数据不在仓库里**：JUST lightcone FITS（1.25GB）和由它生成的全表缓存 `.just_catalog_full.npz`（0.4GB）都未上传 GitHub。
   - 想跑 JUST 真实星系图 → 必须先拿到数据（见 §1.2）。
   - 只想复现训练流程 / 换望远镜参数 → 用仿真图（§3），开箱即用。

---

## 1. 环境准备

### 1.1 安装依赖

```bash
pip install -r requirements.txt
```

核心依赖：Python 3.11、numpy、scipy、torch（GPU 版更好）、torch-geometric、fitsio。
可选：GPU 上加速推理需 `numba` 与 `triton-windows`（Windows）/ `triton`（Linux）；交叉验证需 `gurobipy`/`pulp`/`pyscipopt`。

检查环境：

```bash
python pipeline.py check
```

输出会显示各依赖是否 OK、CUDA 是否可用、数据缓存是否存在、核心脚本是否齐全。

### 1.1.1 Windows：让 `python` 指向真正的 Python（重要）

Windows 上 `python` 常指向微软商店的**占位符**（`AppData\Local\Microsoft\WindowsApps\python.exe`），
执行会报"系统找不到指定的路径"。先确认：

```powershell
where.exe python
```

若第一行是 `...\WindowsApps\python.exe` 就是占位符。三种解法任选：

- **临时**：用完整路径 `& "C:\Users\Administrator\AppData\Local\Python\bin\python.exe" ...`
- **永久（推荐）**：把 `C:\Users\Administrator\AppData\Local\Microsoft\WindowsApps` 从用户 PATH 移除，
  保留 `C:\Users\Administrator\AppData\Local\Python\bin`（真 Python 3.11，有 GPU）。改完**重开 PowerShell 才生效**。
- **PyCharm 里**：不依赖 PATH，直接在解释器下拉框选真 Python（见下）。

### 1.1.2 PyCharm：选对解释器（决定 GPU 还是 CPU）

PyCharm 本身不决定 GPU/CPU，**取决于 Project Interpreter 指向哪个 Python**。脚本内部都是
`dev = 'cuda' if torch.cuda.is_available() else 'cpu'` 自动检测——解释器有 CUDA 就用 GPU。

1. 右下角状态栏看当前解释器，或 `File → Settings → Project → Python Interpreter`。
2. 选带 CUDA 的解释器（本机为 `~\AppData\Local\Python\bin\python.exe`，3.11 + cu128 + RTX 5060 Ti）。
   `D:\anaconda\envs\pytorch_env` 也有 CUDA 但缺 fitsio；其余解释器无 torch 或纯 CPU。
3. 验证：Python Console 里执行
   ```python
   import torch
   print(torch.cuda.is_available(), torch.cuda.get_device_name(0))
   ```
   输出 `True` + 显卡型号即确认 GPU。

**运行配置**（`Run → Edit Configurations → + → Python`）：
- **Script path**：项目目录下的 `core\future_continual10.py`（或其他训练脚本）
- **Working directory**：**必须填项目根目录**——checkpoint 用相对路径读写，目录不对会找不到文件
- **Python interpreter**：选上面确认过的 GPU 解释器

训练日志开头会打印 `dev=cuda` 或 `dev=cpu`，可第一时间确认设备。

### 1.2 拿到 JUST 数据（仅 JUST 真实星系训练需要）

脚本 `just_continual.py` / `rawscore_continual.py` 需要全表缓存 `.just_catalog_full.npz`，放在项目根目录。
该缓存由 JUST lightcone FITS 生成，**FITS 由数据提供方单独提供，不在仓库中**。

- 若你已有 FITS：按数据提供方的说明生成缓存（脚本 `load_catalog()` 只读取 `.just_catalog_full.npz` 里的 `ra/dec/mr/z/cluster_mask` 列）。
- 若没有 FITS：**跳过本节，直接用 §3 的仿真图训练**——流程、模型、评估完全一致，只是星场是泊松随机而非真实星系分布。

> 判断依据：`python pipeline.py check` 若显示"JUST 全表缓存: 存在"则可跑真实图；否则用仿真图。

---

## 2. 训练 JUST 真实星系图（主方法，从零开始）

前置：§1.2 的缓存已就位。

```bash
python core/rawscore_continual.py
```

默认配置（写死在脚本里，可用环境变量覆盖）：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `N_ROUNDS` | 10 | 训练轮数 |
| `N_TRAIN` | 1200 | 每轮训练图数 |
| `N_TEST` | 300 | 每轮测试图数 |
| `EPOCHS_PER_ROUND` | 100 | 每轮 epoch 数 |
| `MARGIN` | 50 | hinge loss 的 margin（按权重尺度设） |
| `SEED` | 20261203 | 随机种子 |
| `MODEL_PREFIX` | rawscore | checkpoint 文件名前缀 |

物理参数（JUST 硬件，**固定**，脚本里写死）：
`patrol=6mm / pitch=10.4mm / collision=2mm / 焦面有效半径 R=245mm / 比例尺 128μm/角秒`。

轮间自动继承模型与优化器状态，每轮结束打印贪心%/GNN%/增益/逐纤修正率并存 checkpoint：

```
rawscore_round1_ep100.pt ... rawscore_round10_ep1000.pt
rawscore_continual_history.json      # 每轮指标汇总
```

自定义规模示例：

```bash
N_ROUNDS=3 N_TRAIN=600 N_TEST=150 EPOCHS_PER_ROUND=50 python core/rawscore_continual.py
```

> **自动续训**：`rawscore_continual.py` 会扫描 `rawscore_round*_ep*.pt`，默认从最新 checkpoint 续训
> （轮号接着编号、epoch 递增、history 从已有 checkpoint 重建）。无 checkpoint 时才从头训。
> 显式指定起点用 `MODEL=rawscore_round10_ep1000.pt START_ROUND=11 python core/rawscore_continual.py`。

---

## 3. 按不同望远镜参数训练（仿真图，开箱即用）

脚本 `future_continual.py`（单轮）和 `future_continual10.py`（多轮）用泊松星场仿真，
按望远镜参数生成图，无需外部数据。三类冲突组（目标独占/光纤独占/机械碰撞）的建图逻辑与真实图完全一致。

### 3.1 可调参数

| 环境变量 | 默认值 | 含义 |
|---|---|---|
| `PITCH` | 10.4 | 光纤底座间距（mm），六角网格 |
| `PATROL` | 10.4 | 光纤巡逻半径（mm） |
| `N_FIBER` | 4000 | 光纤根数 |
| `R_FP` | 350 | 焦面半径（mm） |
| `MARGIN` | 50 | hinge loss margin |
| `SEED` | 20261203 | 随机种子 |

**关键比值是 `α = PATROL / PITCH`**：
- JUST 当前配置 `α = 6 / 10.4 ≈ 0.58`：冲突稀疏，贪心已达 97%，难度低。
- 下一代设施（WST/FLEX 设计）`α ≈ 1.0~2.0`：多纤争抢同一目标成为常态，冲突密集，GNN 价值更大。

固定焦面半径时，光纤数由 `PITCH` 决定（六角网格密度 ∝ 1/pitch²）；`N_FIBER` 会从生成的光纤里取前 N 根。
星密度固定为 JUST 实测值 `0.0134 星/mm²`（脚本内常量 `SIGMA`），碰撞阈值固定 `2mm`。

### 3.2 单轮训练（快速试参数）

从 JUST 训练好的模型出发，在新望远镜配置上续训一轮：

```bash
MODEL=rawscore_round10_ep1000.pt N_TRAIN=300 N_TEST=100 EPOCHS=50 \
  PITCH=10.4 PATROL=10.4 N_FIBER=4000 R_FP=350 \
  python core/future_continual.py
```

输出 `future_a100_ep50.pt`（checkpoint）和 `future_continual_history.json`。

### 3.3 多轮训练（正式实验）

```bash
MODEL_PREFIX=future_a100 PATROL=10.4 PITCH=10.4 N_FIBER=4000 \
  python core/future_continual10.py
```

默认再跑 20 轮，每轮 1000 训 + 200 测 + 100epoch，自动从最新 checkpoint 续训（见 §4.2）。

换一组望远镜参数时**务必改 `MODEL_PREFIX`**，否则不同配置的 checkpoint 混在一起：

```bash
# α=1.4 的未来设施配置（patrol=14.56mm, pitch=10.4mm）
MODEL_PREFIX=future_a14 PATROL=14.56 PITCH=10.4 N_FIBER=4000 \
  python core/future_continual10.py
```

输出 `future_a14_r{N}_ep*.pt`、`future_a14_continual_history.json`（文件名随 `MODEL_PREFIX` 变）。

### 3.4 望远镜参数从哪来

参数取自各设施的公开设计值，论文中应引用：
- JUST Team et al. 2024（arXiv:2402.14312）：pitch 10.4mm、patrol 6mm、焦面 570mm。
- MegaMapper / WST / FLEX 等下一代设施：pitch 更小（~6.2mm）、patrol/pitch 更大（1.4~2.0）。

见 `references.bib` 与 README 的"引用与归属"章节。

---

## 4. 读取已有参数（续训 / 加载）

### 4.1 checkpoint 里存了什么

每个 `.pt` 文件是一个字典：

```python
{
  'state_dict': ...,   # GNN 全部权重
  'optimizer':  ...,   # AdamW 状态（动量等）
  'epoch':      1450,  # 训练到的总 epoch
  'round':      19,    # 轮号
  'config':     {...}, # 生图配置（pitch/patrol/alpha/n_fiber/loss_mode/margin）
  'metrics':    {...}, # 该轮评估指标
}
```

加载方式（Python 交互验证用）：

```python
import torch
ck = torch.load("future_a100_r19_ep2500.pt", map_location="cpu", weights_only=False)
print(ck['epoch'], ck['config'], ck['metrics'])
```

> PyTorch 2.6+ 必须加 `weights_only=False`（checkpoint 里有 numpy 标量）。脚本里已处理。

### 4.2 多轮训练自动续训（推荐）

`future_continual10.py` **自动扫描** `MODEL_PREFIX_r*_ep*.pt`，取轮号最大的作为起点，
新轮次接着编号（如已有 r19 → 本次跑 r20~r39），epoch 递增，history 从已有 checkpoint 重建。
无需手动指定 MODEL：

```bash
MODEL_PREFIX=future_a100 python core/future_continual10.py
```

要显式指定起点时用：

```bash
MODEL=future_a100_r19_ep2500.pt START_ROUND=20 N_ROUNDS=10 \
  MODEL_PREFIX=future_a100 python core/future_continual10.py
```

| 环境变量 | 含义 |
|---|---|
| `MODEL` | 指定 checkpoint（不设则自动取最新） |
| `START_ROUND` | 起始轮号（不设则自动 = 最新轮号+1） |
| `N_ROUNDS` | 本次要跑的轮数（默认 20） |
| `N_WORKERS` | 并行生图进程数（默认 4；内存不足设 2 或 1） |

**内存提醒**：每轮生图 1000+200 张，每张含 HiGHS 求解。8 进程曾在 32GB 机器上触发 `std::bad_alloc`，
默认降到 4，并分批提交。若仍崩，设 `N_WORKERS=2` 或 `1`。

### 4.3 单轮脚本指定起点

```bash
MODEL=future_a100_r19_ep2500.pt python core/future_continual.py
```

`future_continual.py` 默认 `MODEL=rawscore_round10_ep1000.pt`，必须从 JUST 模型换到新配置时显式指定。

### 4.4 加载 checkpoint 做评测（不训练）

```bash
MODEL=future_a100_r19_ep2500.pt N_TEST=20 python core/ckpt_benchmark.py
```

输出 7 个方法的精度、解时（numba + torch.compile 加速的稳态值）、逐纤修正率。
`ckpt_benchmark.py` 会按 checkpoint 的 `arch` 字段选骨架（full/gat）、按 `loss_mode` 选解码（raw_score 直接 `w+raw`，delta_only 才扫 λ），无需手动指定。

---

## 5. 常见问题

**Q：精度在 97.7~98.2 之间跳，是不是没收敛？**
A：不是。已验证固定测试集上所有 checkpoint 都在 97.9~98.0%，从 r1 到 r28 只涨 0.055pp——**已收敛到平台**。
history 里的波动来自每轮换测试集 seed，以及一段时期误设了 `N_TEST=1`（单图评估）。要严谨比较请固定同一批测试图（见 `core/diag_testset_variance.py`）。单纯加轮数不会再提升。

**Q：为什么我的 Windows PowerShell 报"找不到路径"？**
A：`python` 可能指向微软商店占位符。用完整路径：
```powershell
& "C:\Users\Administrator\AppData\Local\Python\bin\python.exe" core\future_continual10.py
```
且必须先 `Set-Location` 到项目目录（checkpoint 用相对路径读写）。

**Q：CPU 上训练很慢？**
A：脚本已设 `torch.set_num_threads(4)`。默认 20 线程在 28 核机上反而慢 3 倍。GPU 环境快得多。

**Q：能不能用 torch.compile 加速训练？**
A：不能。多图边数不同会反复重编译，慢数百倍。加速只用于推理评测（`ckpt_benchmark.py`），脚本已默认开启。

**Q：想复现推理速度对比？**
A：`python core/ckpt_benchmark.py`，先预热再计时，报的是稳态值。首次运行的编译开销不计入。

---

## 6. 命令速查

```bash
# 环境检查
python pipeline.py check

# JUST 真实图，主方法从零训练（需数据缓存）
python core/rawscore_continual.py

# 仿真图，按望远镜参数单轮续训（无需数据）
MODEL=rawscore_round10_ep1000.pt PATROL=10.4 PITCH=10.4 N_FIBER=4000 python core/future_continual.py

# 仿真图，多轮 continual（自动续训，推荐）
MODEL_PREFIX=future_a100 python core/future_continual10.py

# 换一组望远镜参数（务必改 MODEL_PREFIX）
MODEL_PREFIX=future_a14 PATROL=14.56 PITCH=10.4 python core/future_continual10.py

# 加载 checkpoint 评测
MODEL=future_a100_r19_ep2500.pt N_TEST=20 python core/ckpt_benchmark.py

# 骨架消融 / 四求解器交叉验证
python core/arch_ablation.py
python pipeline.py crosscheck
```

更多背景、结果与引用见 `README.md`。
