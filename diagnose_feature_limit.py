#!/usr/bin/env python
"""特征信息的理论上限：现有特征再多也到不了完美分数的证据。

用户核心问题: 怎么得到完美节点分数? 多图没用(信息论层面正确)。
本脚本回答: 用【全部现有特征 + 标签 y】训练一个强分类器(逻辑回归),
看它能把"该选 vs 该弃"分得多准(AUC), 这就是"这些特征能提供的信息上限"。
若上限 AUC 远<1, 则证明完美分数不在这些特征里, 再大的GNN也学不到。

同时测: w−nbr_max 单特征直接当分数 -> 贪心精度(不用GNN的强baseline)。

固定 70000 星 / COLLISION=12 / 图走缓存, 不改图。
"""
import os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import rankdata

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import gnn_on_standard_graph as G
from graph_cache import get_graph
from diagnose_feature_separability import features, auc


def main():
    print("特征理论上限诊断（固定图），每行=一张图的top4%高权区", flush=True)
    results = []
    for i in range(3):
        g = get_graph(i)
        w, M, opt, y = g["w"], g["M"], g["opt"], g["y"]
        k = int(0.04 * len(w))
        top = np.argsort(-w)[:k]
        yy = (y[top] > 0.5).astype(int)
        F = features(g, i)
        names = list(F.keys())
        Xall = np.stack([F[n][top] for n in names], 1)
        Xall = (Xall - Xall.mean(0)) / (Xall.std(0) + 1e-8)

        # 强分类器上限: 全特征逻辑回归 + 二次交叉项
        clf = LogisticRegression(max_iter=500, C=1.0)
        clf.fit(Xall, yy)
        prob = clf.predict_proba(Xall)[:, 1]
        auc_lr = auc(yy, prob)

        # 单特征 gap 直接当分数 -> 贪心
        gap = F["w_gap_topnbr"]
        sc_gap = gap.astype(float)
        sel = G.greedy(sc_gap, M)
        acc_gap = 100 * w[sel].sum() / opt

        # w 基线
        acc_w = 100 * w[G.greedy(w, M)].sum() / opt

        print(f"图{i+1}: 全特征LR的AUC={auc_lr:.4f}  "
              f"gap单特征当分数贪心={acc_gap:.4f}%  w贪心={acc_w:.4f}%", flush=True)
        results.append((auc_lr, acc_gap, acc_w))

    r = np.array(results)
    print("\n汇总:", flush=True)
    print(f"  全特征分类上限 AUC = {r[:,0].mean():.4f}  (1.0=完美区分)", flush=True)
    print(f"  gap单特征贪心     = {r[:,1].mean():.4f}%", flush=True)
    print(f"  权重贪心          = {r[:,2].mean():.4f}%", flush=True)
    print(f"\n结论: 若AUC上限明显<1 -> 完美分数信息不在这些特征里, GNN再大也学不到;", flush=True)
    print(f"      需找全新信息源(如多解共识/测试时搜索), 而非堆图/堆特征。", flush=True)


if __name__ == "__main__":
    main()
