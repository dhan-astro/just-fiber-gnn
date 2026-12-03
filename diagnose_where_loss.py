#!/usr/bin/env python
"""诊断：精度具体丢在哪些节点 / 光纤 / 区域。

对固定 70000 星图（缓存），对比贪心解 S0 与精确解 S*：
  A. 光纤级对齐：每个光纤贪心选的星 vs 最优选的星，看有多少"换星"、权重差多少
  B. 权重分段：丢分集中在哪个权重区间
  C. 空间分布：换星的光纤在焦面上是否成簇（KDTree 邻域统计）
  D. 连锁结构：漏选点的邻居里有多少是错选点（替换团）

用法: python diagnose_where_loss.py [图编号]
"""
import sys, random
import numpy as np
sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
from graph_cache import get_graph, N_STARS, SEED0
import gnn_on_standard_graph as G
from scipy.spatial import cKDTree

dg = G.dg


def get_xy(seed):
    """重建 seed 对应的候选节点星坐标 / 光纤坐标（不求解，仅建图）。"""
    random.seed(seed); np.random.seed(seed)
    fibers = dg.generate_lamost_fibers()
    stars = dg.generate_random_stars(N_STARS)
    cand, _ = dg.build_candidates_and_conflicts(fibers, stars)
    sid = np.array([c[1] for c in cand], np.int64)
    fid = np.array([c[0] for c in cand], np.int64)
    star_xy = {int(s[3]): (float(s[0]), float(s[1])) for s in stars}
    xy = np.array([star_xy[int(s)] for s in sid], np.float32)
    fpos = {int(f[2]): (float(f[0]), float(f[1])) for f in fibers}
    return xy, fid, fpos


def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cg = get_graph(idx)
    w, M, y, fid = cg["w"], cg["M"], cg["y"], cg["fid"]
    opt = cg["opt"]
    seed = SEED0 + 1000 + idx * 37
    xy, fid2, fpos = get_xy(seed)
    assert np.array_equal(fid, fid2), "fid 顺序不一致"
    sel0 = G.greedy(w, M)
    gval = w[sel0].sum()
    print(f"图{idx}: n={len(w)} 贪心={gval:.1f} 最优={opt:.1f} 缺口={opt-gval:.1f} ({100*(1-gval/opt):.4f}%)", flush=True)

    missed = np.where((y > 0.5) & (sel0 == 0))[0]
    extra = np.where((y < 0.5) & (sel0 > 0))[0]
    print(f"漏选={len(missed)} 错选={len(extra)} 净节点差={len(missed)-len(extra)}", flush=True)

    # ---- A. 光纤级对齐 ----
    print("\n=== A. 光纤级对齐（每个光纤贪心选的星 vs 最优选的星）===", flush=True)
    uniq_f = np.unique(fid)
    same = swap = g_only = o_only = none = 0
    swap_dw = []
    swap_fids = []
    for f in uniq_f:
        mask = (fid == f)
        gi = np.where(mask & (sel0 > 0))[0]
        oi = np.where(mask & (y > 0.5))[0]
        if len(gi) and len(oi):
            if gi[0] == oi[0]: same += 1
            else:
                swap += 1; swap_dw.append(w[oi[0]] - w[gi[0]]); swap_fids.append(f)
        elif len(gi) and not len(oi): g_only += 1
        elif not len(gi) and len(oi): o_only += 1
        else: none += 1
    print(f"  光纤总数={len(uniq_f)}: 选同一星={same} 换星={swap} "
          f"贪心选/最优不选={g_only} 贪心不选/最优选={o_only} 都不选={none}", flush=True)
    if swap_dw:
        sdw = np.array(swap_dw)
        print(f"  换星的权重差(最优-贪心): 均值={sdw.mean():.1f} 总={sdw.sum():.1f} "
              f"正={int((sdw>0).sum())} 负={int((sdw<0).sum())}", flush=True)

    # ---- B. 权重分段 ----
    print("\n=== B. 权重分段（漏选/错选落在哪个权重区间）===", flush=True)
    bins = [2000, 3000, 4000, 4500, 4800, 5001]
    for a, b in zip(bins[:-1], bins[1:]):
        nm = int(((w[missed] >= a) & (w[missed] < b)).sum())
        ne = int(((w[extra] >= a) & (w[extra] < b)).sum())
        if nm or ne:
            print(f"  [{a},{b}): 漏选={nm} 错选={ne} 净={nm-ne}", flush=True)

    # ---- C. 空间分布（换星光纤在焦面上是否成簇）----
    if swap_fids:
        print("\n=== C. 空间分布（换星光纤是否成簇）===", flush=True)
        sxy = np.array([fpos[int(f)] for f in swap_fids])
        allxy = np.array(list(fpos.values()))
        tree = cKDTree(allxy)
        # 随机同样数量的光纤作对照
        rng = np.random.RandomState(0)
        ridx = rng.choice(len(allxy), size=len(sxy), replace=False)
        rxy = allxy[ridx]
        def near_count(pts, r=60.0):
            pairs = tree.query_ball_point(pts, r=r)
            return np.array([len(p) - 1 for p in pairs])
        sc = near_count(sxy); rc = near_count(rxy)
        print(f"  换星光纤 60mm 邻域内其它光纤数: 均值={sc.mean():.1f}", flush=True)
        print(f"  随机光纤对照: 均值={rc.mean():.1f}", flush=True)
        print(f"  -> {'成簇' if sc.mean() > rc.mean()*1.3 else '不成簇（散布）'}", flush=True)

    # ---- D. 连锁结构 ----
    print("\n=== D. 连锁结构（漏选点的邻居里有多少是错选点）===", flush=True)
    ind, ptr = M.indices, M.indptr
    extra_set = set(extra.tolist())
    chain = []
    for u in missed:
        nb = ind[ptr[u]:ptr[u+1]]
        chain.append(sum(1 for v in nb if int(v) in extra_set))
    chain = np.array(chain)
    print(f"  漏选点的邻居中错选点数: 0={int((chain==0).sum())} "
          f"1={int((chain==1).sum())} >=2={int((chain>=2).sum())}", flush=True)
    print(f"  均值={chain.mean():.2f} -> "
          f"{'存在局部替换团' if chain.mean()>0.5 else '漏选/错选在图上不相邻'}", flush=True)


if __name__ == "__main__":
    main()
