#!/usr/bin/env python
"""诊断: 纯GNN打分贪心为何输给权重贪心。固定70000星/COLLISION=12, 图走缓存。

拆开看四件事:
  1) 分类任务本身: 三分类准确率(类别极度不平衡, '全判必不选'就有94%)
  2) 打分与权重的相关性(Spearman): 整体 vs 高权关键区
  3) 打分的区分度: 三类各自score分布, '不确定区'是否坍缩成一团
  4) 解码后果: GNN选中点 vs 权重选中点的权重, top-K重叠率, pairwise排序准确率

用法: python diagnose_score_vs_weight.py
"""
import os, sys, time
import numpy as np
import torch
import torch.nn.functional as FN
from scipy.stats import spearmanr

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import gnn_on_standard_graph as G
import backbone_gnn_greedy as BB
from graph_cache import get_graph

SEED = 20261126
N_TRAIN, N_TEST, EPOCHS = 3, 3, 50


def build_graphs():
    graphs = []
    for i in range(N_TRAIN + N_TEST):
        cg = get_graph(i)
        g = dict(w=cg["w"], A=cg["A"], M=cg["M"], n=cg["n"])
        opt = cg["opt"]
        sel0 = G.greedy(g["w"], g["M"])
        gacc = 100 * g["w"][sel0].sum() / opt
        sd = SEED + 1000 + i * 37
        label, x = BB.backbone_labels(g["w"], g["A"], g["M"], sd)
        F = G.features(g["w"], g["M"])
        wn = ((g["w"] - g["w"].mean()) / (g["w"].std() + 1e-8)).astype(np.float32)
        ei = BB.to_edge_index(g["M"])
        graphs.append(dict(g=g, opt=opt, F=F, wn=wn, ei=ei, label=label, gacc=gacc))
    return graphs


def analyze(gd, m, tag):
    w = gd["g"]["w"]; M = gd["g"]["M"]; lab = gd["label"]
    with torch.no_grad():
        logits = m(torch.tensor(gd["F"]), torch.tensor(gd["ei"], dtype=torch.int64))
    p = FN.softmax(logits, 1).numpy()
    score = p[:, 2] - p[:, 0]

    print(f"\n===== {tag} (贪心基准 {gd['gacc']:.4f}%) =====", flush=True)

    # 1) 分类任务本身
    pred = logits.argmax(1).numpy()
    acc = (pred == lab).mean()
    maj = max((lab == c).mean() for c in [0, 1, 2])
    print(f"[1] 三分类准确率={acc*100:.2f}%  多数类基线={maj*100:.2f}%  "
          f"(全判一类就有的分)", flush=True)
    print(f"    标签分布: 必不选={(lab==0).mean()*100:.1f}% 不确定={(lab==1).mean()*100:.1f}% "
          f"必选={(lab==2).mean()*100:.1f}%", flush=True)

    # 2) 相关性
    rho_all = spearmanr(score, w).statistic
    nk = int(0.05 * len(w))
    idx_top = np.argsort(-w)[:nk]
    rho_top = spearmanr(score[idx_top], w[idx_top]).statistic
    print(f"[2] Spearman(score, w): 整体={rho_all:.4f}  权重top5%区={rho_top:.4f}", flush=True)

    # 3) 三类score分布 + 不确定区坍缩
    for c, name in [(2, "必选"), (1, "不确定"), (0, "必不选")]:
        s = score[lab == c]
        print(f"[3] {name:<4} n={len(s):>6} score均值={s.mean():+.4f} 标准差={s.std():.4f} "
              f"分位10/50/90=[{np.percentile(s,10):+.4f},{np.percentile(s,50):+.4f},"
              f"{np.percentile(s,90):+.4f}]", flush=True)
    unc = np.sort(score[lab == 1])[::-1]
    if len(unc) > 1:
        d = np.diff(unc)
        print(f"    不确定区相邻排序分数差: 中位数={np.median(d):.6f} "
              f"90分位={np.percentile(d,90):.6f} -> 越小越无法区分先后", flush=True)

    # 4) 解码后果
    sel_g = G.greedy(score, M)
    sel_w = G.greedy(w, M)
    acc_g = 100 * w[sel_g].sum() / gd["opt"]
    acc_w = 100 * w[sel_w].sum() / gd["opt"]
    print(f"[4] 精度: 权重贪心={acc_w:.4f}%  纯GNN打分={acc_g:.4f}%", flush=True)
    print(f"    选中点权重均值: 权重贪心={w[sel_w].mean():.1f}  GNN打分={w[sel_g].mean():.1f}", flush=True)
    K = int(sel_w.sum())
    top_s = set(np.argsort(-score)[:K].tolist())
    top_w = set(np.argsort(-w)[:K].tolist())
    print(f"    top-{K} 节点重叠率={len(top_s & top_w)/K*100:.2f}%", flush=True)

    # pairwise: 高权10% vs 低权10%, score能否排对
    rng = np.random.default_rng(0)
    hi = np.argsort(-w)[:int(0.1*len(w))]
    lo = np.argsort(-w)[int(0.9*len(w)):]
    a = rng.choice(hi, 3000); b = rng.choice(lo, 3000)
    pw = (score[a] > score[b]).mean()
    print(f"    高权 vs 低权 pairwise排序正确率={pw*100:.2f}% (50%=随机)", flush=True)


def main():
    t0 = time.time()
    graphs = build_graphs()
    train = graphs[:N_TRAIN]; test = graphs[N_TRAIN:]
    print(f"训练 {N_TRAIN} 图 / 测试 {N_TEST} 图 / {EPOCHS} ep ...", flush=True)
    m = BB.train_model(train, EPOCHS)
    for k, gd in enumerate(test):
        analyze(gd, m, f"测试图{k+1}")
    print(f"\n总用时 {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
