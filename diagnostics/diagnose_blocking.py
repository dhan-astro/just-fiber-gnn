#!/usr/bin/env python
"""诊断：为什么联合翻转翻不动？看贪心漏选点在精确解里的阻塞结构。

对固定 70000 星图：
  1) 贪心解 S0、精确解 S*，统计 S*\S0（该补入但被漏掉）的点
  2) 对每个漏选点 u，数它在 S0 里有多少个已选邻居 = 阻塞数
     阻塞数=1 -> 1-for-k 联合翻转能救；>=2 -> 必须同时撤销多个已选点(k-for-m)，
     当前 joint_flip（只撤1个v）结构上够不到
  3) 统计这些漏选点的权重，看残余0.9%是"少数大陷阱"还是"海量微交换"
"""
import sys, time
import numpy as np
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "core"))
import gnn_on_standard_graph as G

N_STARS = 70000
COLLISION = 12.0
SEED = 20261126
G.N_STARS = N_STARS
G.COLLISION = COLLISION
G.dg.COLLISION_THRESHOLD = COLLISION


def main():
    t0 = time.time()
    sd = SEED + 1000 + 12 * 37        # 测试图13（用户结果第一张）
    g = G.gen_graph(sd)
    w, M = g["w"], g["M"]
    ind, ptr = M.indices, M.indptr
    print(f"图: n={g['n']} 边={M.nnz//2}", flush=True)
    opt, y = G.exact(w, g["A"])
    sel0 = G.greedy(w, M)
    gval = w[sel0].sum()
    print(f"贪心={gval:.1f} 最优={opt:.1f} 缺口={opt-gval:.1f} ({100*(1-gval/opt):.4f}%)", flush=True)

    missed = np.where((y > 0.5) & (sel0 == 0))[0]     # 该选但贪心漏了
    extra = np.where((y < 0.5) & (sel0 > 0))[0]        # 贪心选了但最优没有
    print(f"漏选点={len(missed)} 错选点={len(extra)} 净节点差={len(missed)-len(extra)}", flush=True)

    # 每个漏选点在贪心解里的已选邻居数 = 阻塞数
    block = np.zeros(len(missed), np.int32)
    for j, u in enumerate(missed):
        nb = ind[ptr[u]:ptr[u + 1]]
        block[j] = int(sel0[nb].sum())
    for b in range(0, 6):
        cnt = int((block == b).sum())
        if cnt:
            print(f"  阻塞数={b}: {cnt} 个漏选点 ({100*cnt/len(missed):.1f}%)", flush=True)
    print(f"  阻塞数>=2: {int((block>=2).sum())} ({100*(block>=2).mean():.1f}%) "
          f"<- 1-for-k够不到", flush=True)

    # 残余权重缺口分布：是少数大陷阱还是海量微交换
    print(f"\n漏选权重: 均值={w[missed].mean():.1f} 最大={w[missed].max():.1f} 最小={w[missed].min():.1f}", flush=True)
    print(f"错选权重: 均值={w[extra].mean():.1f} 最大={w[extra].max():.1f}", flush=True)
    print(f"总缺口{opt-gval:.1f} 分摊到{len(missed)}个漏选点 = 平均{(opt-gval)/len(missed):.1f}/点", flush=True)
    print(f"  漏选总权重={w[missed].sum():.1f} 错选总权重={w[extra].sum():.1f} "
          f"差={w[missed].sum()-w[extra].sum():.1f}", flush=True)
    print(f"结论提示: 若阻塞数>=2占比高 -> 需要k-for-m多节点协同; 若平均缺口极小 -> 海量微交换", flush=True)
    print(f"用时 {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
