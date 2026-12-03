#!/usr/bin/env python
"""特征可分性诊断：哪些特征能把"该选(y=1)"和"该弃(y=0)"的点分开？

用户质疑: GNN训练是单图的, 标签一次性的, 更多图没用(信息论层面正确)。
=> 唯一杠杆是更强的输入特征。本脚本用 y 当标签, 测单特征 AUC:
   在决定精度的 top4% 高权区, 哪些特征有区分度?

测的特征族:
  现有5维: w, log1p(deg), sqrt(deg), log1p(nbr_wsum), log1p(nbr_wmax)
  构型特征(新增候选):
    nbr_wmean/w      : 邻居平均权重/自己权重
    nbr_wmin         : 邻居最小权重
    nbr_wstd         : 邻居权重标准差
    nbr_deg_mean     : 邻居的平均度(二跳结构)
    nbr_deg_max      : 邻居最大度
    nbr_conflict_dense: 邻居之间互相冲突的比例(局部簇紧密度)
    w_gap_to_topnbr  : 自己与最高权邻居的权重差
    rank_in_fiber    : 在自己光纤候选里的权重排名
    fiber_size       : 该点所在光纤的候选数
    group_size       : 该点所在碰撞组的规模

AUC=0.5 表示完全无区分度(随机), 越接近1或0越有区分度。
固定 70000 星 / COLLISION=12 / 图走缓存, 不改图。
"""
import os, sys
import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
from graph_cache import get_graph


def auc(y, s):
    """单特征 AUC (带 ties 的 rank 法)。"""
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def features(g, i):
    w, M, fid = g["w"], g["M"], g["fid"]
    n = len(w)
    ind, ptr = M.indices, M.indptr
    deg = np.diff(ptr).astype(float)

    def nbr_agg(fn):
        return np.array([fn(w[ind[ptr[u]:ptr[u+1]]]) if deg[u] else 0 for u in range(n)])

    nbr_sum = nbr_agg(np.sum)
    nbr_max = nbr_agg(np.max)
    nbr_min = nbr_agg(np.min)
    nbr_std = nbr_agg(np.std)
    nbr_deg_mean = np.array([deg[ind[ptr[u]:ptr[u+1]]].mean() if deg[u] else 0 for u in range(n)])
    nbr_deg_max = np.array([deg[ind[ptr[u]:ptr[u+1]]].max() if deg[u] else 0 for u in range(n)])

    # 光纤内排名 / 大小
    rank_in_fiber = np.zeros(n); fiber_size = np.zeros(n)
    for f in np.unique(fid):
        idx = np.where(fid == f)[0]
        order = np.argsort(-w[idx])
        rank_in_fiber[idx[order]] = np.arange(len(idx))
        fiber_size[idx] = len(idx)

    # 邻居之间互相冲突比例(局部簇紧密度): 对每个 u, 它的邻居里有多少对彼此也冲突
    # 用 A 的行(碰撞组)更直接: 组越大簇越紧
    A = g["A"]
    group_size = np.zeros(n)
    rr = A.indices  # 每个约束组包含的候选
    # 近似: 用 A.T@A 的对角=该点所在组数, M 的度已含; 这里用候选所在光纤大小代替
    group_size = fiber_size

    F = {
        "w": w,
        "log1p(deg)": np.log1p(deg),
        "nbr_wsum": np.log1p(nbr_sum),
        "nbr_wmax": np.log1p(nbr_max),
        "nbr_wmean/w": nbr_sum / np.maximum(deg, 1) / np.maximum(w, 1),
        "nbr_wmin": nbr_min,
        "nbr_wstd": nbr_std,
        "nbr_deg_mean": nbr_deg_mean,
        "nbr_deg_max": nbr_deg_max,
        "w_gap_topnbr": w - nbr_max,
        "rank_in_fiber": rank_in_fiber,
        "fiber_size": fiber_size,
    }
    return F


def main():
    print("特征可分性诊断: top4%高权区, y=1 vs y=0 的单特征AUC", flush=True)
    print("AUC=0.5 无区分度; 越偏离0.5越有区分度\n", flush=True)
    all_auc = {}
    for i in range(3):
        g = get_graph(i)
        w, y = g["w"], g["y"]
        k = int(0.04 * len(w))
        top = np.argsort(-w)[:k]
        yy = (y[top] > 0.5).astype(int)
        F = features(g, i)
        print(f"--- 图{i+1}: top{k}点中 y=1有{yy.sum()}个 ---", flush=True)
        for name, vals in F.items():
            a = auc(yy, vals[top])
            all_auc.setdefault(name, []).append(a)
            print(f"  {name:<18} AUC={a:.4f}  |偏离0.5|={abs(a-0.5):.4f}", flush=True)
    print("\n=== 平均AUC (按区分度排序) ===", flush=True)
    for name, a in sorted(all_auc.items(), key=lambda kv: -abs(np.mean(kv[1]) - 0.5)):
        m = np.mean(a)
        print(f"  {name:<18} AUC={m:.4f}  偏离={abs(m-0.5):.4f}", flush=True)


if __name__ == "__main__":
    main()
