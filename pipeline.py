#!/usr/bin/env python
"""JUST 光纤分配 GNN —— 统一流水线入口。

所有生图只用 JUST 望远镜真实 lightcone 星系 (patrol=6 / pitch=10.4 / collision=2 / R=245mm)。

用法:
    python pipeline.py check                  # 环境与数据检查
    python pipeline.py baselines              # 五方法同台对比 (Greedy/Flow/GA/SA/GNN)
    python pipeline.py teachers               # 三种 teacher 对比 (highlow/exact/fix)
    python pipeline.py continual              # 10 轮 continual 训练 (delta_only + auto_lambda)
    python pipeline.py raw-continual          # 10 轮 continual (raw_score, 无 lambda)
    python pipeline.py ckpt-bench             # 加载 checkpoint, 全基线对比(精度+解时间)
    python pipeline.py crosscheck             # Gurobi vs HiGHS 精确解交叉验证
    python pipeline.py graph [ra] [dec] [fov] # 单张 JUST 生图检查
    python pipeline.py all                    # baselines + teachers 依次跑

任何子命令后加 -- <参数> 可透传给底层脚本, 例如:
    python pipeline.py baselines -- EPOCHS=100 N_TEST=5
    python pipeline.py continual -- N_ROUNDS=5 EPOCHS_PER_ROUND=50

底层脚本都在 core/ 下; 本文件只负责统一入口与参数透传。
"""
import os, sys, subprocess, shlex
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORE = ROOT / "core"
PY = sys.executable

SCRIPTS = {
    "baselines": CORE / "baselines_compare.py",
    "teachers":  CORE / "gnn_vs_greedy.py",
    "continual": CORE / "just_continual.py",
    "raw-continual": CORE / "rawscore_continual.py",
    "ckpt-bench": CORE / "ckpt_benchmark.py",
    "crosscheck": CORE / "gurobi_crosscheck.py",
    "graph":     CORE / "just_real_graph.py",
}

CATALOG = ROOT / ".just_catalog_full.npz"
REQUIRED_PKGS = ["numpy", "scipy", "torch", "torch_geometric", "fitsio"]


def check():
    print("=" * 74)
    print("  环境检查")
    print("=" * 74)
    # Python / 依赖
    print(f"  Python: {sys.version.split()[0]}  ({PY})")
    for pkg in REQUIRED_PKGS:
        try:
            mod = __import__(pkg)
            print(f"  {pkg:<18} OK  {getattr(mod, '__version__', '')}")
        except ImportError:
            print(f"  {pkg:<18} 缺失! 请 pip install -r requirements.txt")
    # CUDA
    try:
        import torch
        print(f"  CUDA: {torch.cuda.is_available()}  "
              f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'})")
    except ImportError:
        pass
    # 数据缓存
    if CATALOG.exists():
        print(f"  JUST 全表缓存: 存在 ({CATALOG.stat().st_size/1024**3:.2f} GB)  {CATALOG}")
    else:
        print(f"  JUST 全表缓存: 不存在! 需要先从 FITS 生成 {CATALOG}")
        print("    FITS 路径见 core/just_real_graph.py 顶部 FITS 常量")
    # 脚本
    print("  核心脚本:")
    for name, p in SCRIPTS.items():
        print(f"    {name:<10} {'OK' if p.exists() else '缺失'}  {p.relative_to(ROOT)}")
    print("=" * 74)


def run(name, passthrough):
    if name not in SCRIPTS:
        print(f"未知阶段: {name}")
        print(f"可选: {', '.join(SCRIPTS)}  check  all")
        return 1
    script = SCRIPTS[name]
    if not script.exists():
        print(f"脚本不存在: {script}")
        return 1
    if name in ("baselines", "teachers", "continual", "raw-continual", "ckpt-bench", "crosscheck") and not CATALOG.exists():
        print(f"警告: JUST 全表缓存不存在 ({CATALOG})，脚本可能因缺数据失败。")
        print("先运行: python pipeline.py check")
    # 透传参数: 形如 EPOCHS=100 转成环境变量; 其它原样传给脚本
    env = os.environ.copy()
    args = []
    for tok in passthrough:
        if "=" in tok and not tok.startswith("-"):
            k, v = tok.split("=", 1)
            env[k] = v
        else:
            args.append(tok)
    cmd = [PY, str(script)] + args
    print(f"\n>>> 运行 {name}: {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    if env != os.environ:
        overrides = {k: v for k, v in env.items() if os.environ.get(k) != v}
        print(f"    参数覆盖: {overrides}", flush=True)
    return subprocess.call(cmd, cwd=str(ROOT), env=env)


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    if cmd == "check":
        check(); return 0
    if cmd == "all":
        rc = 0
        for name in ("baselines", "teachers"):
            rc |= run(name, [])
        return rc
    # 找 "--" 分隔透传参数
    if "--" in argv:
        i = argv.index("--")
        stage, passthrough = argv[0], argv[i+1:]
    else:
        stage, passthrough = argv[0], argv[1:]
    return run(stage, passthrough)


if __name__ == "__main__":
    sys.exit(main())
