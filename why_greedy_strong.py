#!/usr/bin/env python
"""诊断: 为什么大图上权重贪心这么强? (gap∝1/N)

已有规律(COLLISION=6): 16w gap0.23% -> 80w gap0.043%, 节点5倍gap缩5倍。
验证三个机制假设:
  H1 候选池变大: 每光纤候选数随密度增加 -> 每纤能挑到更高权的星
  H2 组内在位: 贪心选中点的权重 / 该纤候选最大权重 -> 越接近1越好
  H3 残余洗牌变小: 精确解vs贪心的差集(漏选/错选)权重差随规模缩小
     (10w时差70≈0.08σ; 若16w/25w更小, 解释gap缩小)

规模: 10w(缓存) / 16w / 25w, 作者生成器 COLLISION=6。
精确解只用于诊断(不当训练标签), 1.2~10s/图。

环境变量: SCALES=100000,160000,250000
命令给用户本地跑。
"""
import os, sys, time, random
import numpy as np
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

AUTHOR = r"C:/Users/Administrator/Desktop/handong/fiberassign/A-Graph-Neural-Network-Solver-for-Fiber-Assignment-in-Multi-Object-Spectroscopic-Surveys-main"
sys.path.insert(0, AUTHOR)
import data_generator as dg
sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import gnn_on_standard_graph as G
dg.COLLISION_THRESHOLD = 6.0

SCALES = [int(x) for x in os.environ.get("SCALES", "100000,160000,250000").split(",")]
SEED = 20261126


def gen(seed, n_stars):
    random.seed(seed); np.random.seed(seed)
    fibers = dg.generate_lamost_fibers()
    stars = dg.generate_random_stars(n_stars)
    cand, grp = dg.build_candidates_and_conflicts(fibers, stars)
    n = len(cand); w = np.array([c[2] for c in cand]); fid = np.array([c[0] for c in cand])
    key = {(int(f),int(s)):i for i,(f,s,_) in enumerate(cand)}
    rr, cc = [], []
    for r,gp in enumerate(grp):
        gi = [key[(int(f),int(s))] for f,s in gp if (int(f),int(s)) in key]
        if len(gi)>1:
            for u in gi: rr.append(r); cc.append(u)
    A = coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(max(rr)+1,n)).tocsr()
    M = (A.T@A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    return w, fid, A, M


def exact(w, A):
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0,1),
               constraints=LinearConstraint(A,-np.inf,1),
               options={"mip_rel_gap":0.0,"time_limit":180})
    return (res.x>0.5).astype(np.float32) if res.x is not None else None


def diagnose(target_nodes):
    t0=time.time(); n_stars=int(round(target_nodes/1.5))
    print(f"\n{'='*66}\n规模 {target_nodes} 节点 (≈{n_stars}星)", flush=True)
    w, fid, A, M = gen(SEED+1000, n_stars)
    sel0 = G.greedy(w, M)
    opt_x = exact(w, A)
    if opt_x is None: print("  精确解超时, 跳过"); return
    opt_x = opt_x > 0.5
    opt = w[opt_x].sum(); gacc = 100*w[sel0].sum()/opt

    # H1 每纤候选数
    fids, counts = np.unique(fid, return_counts=True)
    print(f"  贪心={gacc:.4f}%  gap={100-gacc:.4f}%", flush=True)
    print(f"  H1 每纤候选数: 均值={counts.mean():.1f} 中位={np.median(counts):.0f} "
          f"范围=[{counts.min()},{counts.max()}]", flush=True)

    # H2 贪心选中点在其光纤候选里的权重分位(0~1, 1=该纤最高权)
    frac = []
    for f in fids:
        idx = np.where(fid==f)[0]
        chosen = idx[sel0[idx]]
        if len(chosen)==0: continue
        wm = w[idx].max()
        frac.append(w[chosen].sum()/len(chosen)/wm if wm>0 else 0)
    print(f"  H2 贪心选中点/该纤最高权: 均值={np.mean(frac):.4f} "
          f"(越接近1=组内挑得越好)", flush=True)

    # H3 差集结构
    extra = np.where((sel0>0)&(opt_x<0.5))[0]
    missed = np.where((sel0==0)&(opt_x>0.5))[0]
    if len(missed) and len(extra):
        gap_abs = opt - w[sel0].sum()
        print(f"  H3 差集: 错选{len(extra)} 漏选{len(missed)} "
              f"漏选均权={w[missed].mean():.0f} 错选均权={w[extra].mean():.0f} "
              f"差={w[missed].mean()-w[extra].mean():.0f} ({abs(w[missed].mean()-w[extra].mean())/w.std():.3f}σ)", flush=True)
        print(f"     绝对缺口ΣΔ={gap_abs:.0f} 分摊到{len(missed)}点=每点{gap_abs/len(missed):.1f} "
              f"(权重std={w.std():.0f})", flush=True)
    print(f"  用时{time.time()-t0:.0f}s", flush=True)


def main():
    print(f"为什么大图权重贪心强? COLLISION=6, {SCALES}", flush=True)
    for s in SCALES:
        try: diagnose(s)
        except Exception as e: print(f"  规模{s}失败 {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
