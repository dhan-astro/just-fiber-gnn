#!/usr/bin/env python
"""JUST 望远镜光纤分配图生成器 —— 按 JUST 真实硬件参数生图。

来源: Sun et al. 2026 (ati2024008 / arXiv 2402.14312) JUST 项目论文 + 用户提供参数:
  - 焦面物理直径 570 mm (半径285mm), 论文§光学系统
  - 光纤有效排布半径 245 mm -> 约2017根光纤 (pitch=10.4mm六角排布, 与论文"约2000根"吻合)
  - fiber patrol radius  = 6.0 mm   (每纤可达的巡逻半径)
  - pitch distance       = 10.4 mm  (相邻光纤单元间距, 六角蜂窝)
  - fiber collision dist = 2.0 mm   (机械碰撞最小间距)

与 LAMOST 的区别: JUST光纤更密(间距2.46倍)、巡逻半径更小(2.75倍)、碰撞更严(3倍)。
图结构: 节点=(光纤,星)候选, 边=目标独占+光纤独占+机械碰撞(collision距离内),
        权重=科学优先级。与现有流水线完全兼容(features/GATv2/exact teacher/auto_lambda)。

用法: python just_graph.py [n_stars]   # 默认生成一张图并打印统计 + 权重贪心精度(需HiGHS)
环境变量: R_EFF=245 PATROL=6.0 PITCH=10.4 COLLISION=2.0
"""
import os, sys, math, random, numpy as np, time
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import gnn_on_standard_graph as G

R_EFF = float(os.environ.get("R_EFF", 245.0))
PATROL = float(os.environ.get("PATROL", 6.0))
PITCH = float(os.environ.get("PITCH", 10.4))
COLLISION = float(os.environ.get("COLLISION", 2.0))
SEED = int(os.environ.get("SEED", 20261203))


def gen_fibers(R, pitch):
    """六角蜂窝排布, 半径R内。"""
    dy = pitch * math.sqrt(3) / 2
    fibers = []
    fid = 0
    nrow = int(2 * R / dy) + 2
    ncol = int(2 * R / pitch) + 2
    sy, sx = -nrow * dy / 2, -ncol * pitch / 2
    for r in range(nrow):
        y = sy + r * dy
        off = pitch / 2 if r % 2 else 0
        for c in range(ncol):
            x = sx + c * pitch + off
            if x * x + y * y <= R * R:
                fibers.append((x, y, fid)); fid += 1
    return fibers


def gen_graph(seed, n_stars, R=R_EFF):
    """按 JUST 参数生成 MWIS 冲突图。返回 dict 兼容现有流水线。"""
    random.seed(seed); np.random.seed(seed)
    fibers = gen_fibers(R, PITCH)
    # 星: 焦面内均匀分布, 权重为科学优先级(2k~5k, 与现有流水线一致)
    stars = []
    while len(stars) < n_stars:
        x, y = random.uniform(-R, R), random.uniform(-R, R)
        if x * x + y * y <= R * R:
            stars.append((x, y, random.uniform(2000.0, 5000.0), len(stars)))
    stars = np.array(stars)
    # 候选: 每纤 patrol 半径内的星
    tree = KDTree(stars[:, :2])
    fc = np.array([[f[0], f[1]] for f in fibers])
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=PATROL)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s), float(stars[s, 2])))
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    w = np.array([c[2] for c in cand], np.float32)
    key = {(int(f), int(s)): i for i, (f, s, _) in enumerate(cand)}
    # 冲突组: 目标独占(一星多纤) + 光纤独占(一纤多星) + 机械碰撞(两纤距离<COLLISION)
    from collections import defaultdict
    by_s, by_f = defaultdict(list), defaultdict(list)
    for idx, (f, s, _) in enumerate(cand):
        by_s[s].append(idx); by_f[f].append(idx)
    groups = []
    seen_frozen = set()                      # 用 frozenset 判重(无需排序)
    def register(gidx):
        fs = frozenset(gidx)
        if len(fs) > 1 and fs not in seen_frozen:
            seen_frozen.add(fs)
            groups.append(list(fs))
    for s, items in by_s.items(): register(items)
    for f, items in by_f.items(): register(items)
    # 机械碰撞: 两根光纤【指向的目标星】距离 < COLLISION 时互斥
    # 机械碰撞按两纤指向的星距计算(query_pairs), 不是光纤底座距离
    # 候选节点i对应星cids[i]; 不同光纤(fi!=fj)指向的两颗星若在COLLISION内 -> 冲突
    star_pairs = tree.query_pairs(r=COLLISION)
    for s1, s2 in star_pairs:
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]:   # 不同光纤
                    register([i1, i2])
    rr, cc = [], []
    for r, gp in enumerate(groups):
        for u in gp:
            rr.append(r); cc.append(u)
    A = coo_matrix((np.ones(len(rr)), (np.asarray(rr), np.asarray(cc))),
                   shape=(len(groups), len(cand))).tocsr()
    M = (A.T @ A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    _, cnts = np.unique(fids, return_counts=True)
    return dict(w=w, fid=fids, cids=cids, A=A, M=M, n=len(cand),
                n_fiber=len(fibers), cand_per_fiber=float(cnts.mean()),
                fibers=fc, stars=stars, R=R)


def exact(w, A, tl=180):
    res = milp(c=-w.astype(np.float64), integrality=np.ones(len(w)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": tl})
    if res.x is None: return None, None
    y = (res.x > 0.5)
    return float(w @ y), y


def main():
    n_stars = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
    print("=" * 72, flush=True)
    print(f"  JUST 生图测试: patrol={PATROL}mm pitch={PITCH}mm collision={COLLISION}mm", flush=True)
    print(f"  有效半径 R={R_EFF}mm, 星数={n_stars:,}", flush=True)
    print("=" * 72, flush=True)
    t0 = time.time()
    g = gen_graph(SEED, n_stars)
    print(f"  光纤数={g['n_fiber']}  候选节点={g['n']:,}  "
          f"每纤候选={g['cand_per_fiber']:.1f}  冲突边={g['M'].nnz//2:,}  "
          f"建图用时={time.time()-t0:.1f}s", flush=True)
    # 权重贪心 + HiGHS 精确解对照
    sel0 = G.greedy(g["w"], g["M"])
    gw = float(g["w"][sel0].sum())
    print(f"  权重贪心 Σw={gw:,.0f} ({time.time()-t0:.1f}s)", flush=True)
    t1 = time.time()
    opt, y = exact(g["w"], g["A"])
    if opt:
        print(f"  HiGHS精确 opt={opt:,.0f} 用时{time.time()-t1:.1f}s", flush=True)
        print(f"  >>> 权重贪心精度 = {100*gw/opt:.4f}%  (gap={100*(1-gw/opt):.4f}%)", flush=True)
    else:
        print("  HiGHS超时, 精度不可报", flush=True)


if __name__ == "__main__":
    main()
