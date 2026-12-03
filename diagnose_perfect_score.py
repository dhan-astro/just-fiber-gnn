#!/usr/bin/env python
"""验证"完美分数+贪心=100%"，并量化分数要多完美才能到99.8%。

用户观点: 换贪心没必要, 问题在GNN打分不完美; 完美分数+贪心就能选完美节点集。
本脚本验证并诊断:
  1) score=y_exact(完美标签) -> 贪心 = 100%? (证明贪心不是瓶颈)
  2) score=w(权重) -> 贪心 = 99.08%
  3) score=y 加不同强度噪声 -> 贪心精度曲线 (分数要多准才到99.8%)
  4) 关键可分性: 高权区(top4%)里 y=1 vs y=0 的权重分布重叠多少 -> 特征能否分辨
  5) 标签退化: 同一张图的多个近优解之间差多少 -> "完美分数"是否唯一

固定 70000 星 / COLLISION=12 / 图走缓存, 不改图。
"""
import os, sys, time
import numpy as np

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import gnn_on_standard_graph as G
from graph_cache import get_graph

N_TEST = int(os.environ.get("N_TEST", 3))


def main():
    t0 = time.time()
    print("验证: 完美分数 + 贪心", flush=True)
    print(f"{'#':>3} {'score=y':>9} {'score=w':>9} {'y+σ0.1':>9} {'y+σ0.3':>9} {'y+σ0.5':>9}", flush=True)
    rows = []
    for i in range(N_TEST):
        cg = get_graph(i)
        w, M, opt, y = cg["w"], cg["M"], cg["opt"], cg["y"]
        rng = np.random.default_rng(i)
        accs = []
        for sc in [y.astype(float), w,
                   y + rng.normal(0, 0.1, len(y)),
                   y + rng.normal(0, 0.3, len(y)),
                   y + rng.normal(0, 0.5, len(y))]:
            sel = G.greedy(sc, M)
            accs.append(100 * w[sel].sum() / opt)
        print(f"{i+1:>3} " + " ".join(f"{a:>9.4f}" for a in accs), flush=True)
        rows.append(accs)

        # 可分性: 高权区(top4%) y=1 vs y=0 的权重分布
        k = int(0.04 * len(w))
        top = np.argsort(-w)[:k]
        w1 = w[top][y[top] > 0.5]; w0 = w[top][y[top] < 0.5]
        print(f"    高权top4%区: y=1有{len(w1)}个(均权{w1.mean():.0f})  "
              f"y=0有{len(w0)}个(均权{w0.mean():.0f})  重叠区间≈[{max(w0.min(),w1.min()):.0f},"
              f"{min(w0.max(),w1.max()):.0f}]", flush=True)
    r = np.array(rows)
    print("\n汇总:", flush=True)
    print(f"  score=y(完美)={r[:,0].mean():.4f}%   score=w(权重)={r[:,1].mean():.4f}%", flush=True)
    for j, s in enumerate([0.1, 0.3, 0.5], start=2):
        print(f"  y+噪声σ={s}: {r[:,j].mean():.4f}%", flush=True)
    print(f"\n结论: {'贪心不是瓶颈(完美分数达100%)' if r[:,0].mean()>99.99 else '需检查'}", flush=True)
    print(f"总用时 {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
