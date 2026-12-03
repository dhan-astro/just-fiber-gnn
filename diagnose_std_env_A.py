#!/usr/bin/env python
"""诊断: 环境A(4000纤5候选)上GNN为何零提升? auto_lambda全选λ=0?

可能原因:
  1) GNN打分delta方向错/太弱 -> 任何λ都不如纯权重 (看Spearman(delta,w)和各λ的Σw)
  2) 该图陷阱结构与大图不同 -> fiber teacher(同纤高权>低权)不适用
  3) delta幅度经过缩放后, 有效修正太小

诊断: 环境A上训练后, 扫λ看Σw曲线 + Spearman(delta,w) + delta统计。
固定参数同standard_env_test.py。
"""
import os, sys, time, random
import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import standard_env_test as S
from auto_lambda import find_best_lambda, DEFAULT_LAMS

SEEDS = [0, 1, 2]


def main():
    t0 = time.time()
    name, tf, tc, _, ud, ns = S.ENVS[0]   # 环境A
    print(f"诊断环境A(4000纤5候选): GNN零提升原因", flush=True)
    graphs = []
    for i in range(S.N_TRAIN + S.N_TEST):
        g = S.gen_graph(S.SEED + 1000 + i*37, ud, ns)
        opt = S.exact(g["w"], g["A"])
        F = S.features(g["w"], g["M"])
        ei = np.vstack([g["M"].tocoo().row, g["M"].tocoo().col]).astype(np.int64)
        pairs = []
        rng = np.random.default_rng(S.SEED + i)
        for f in np.unique(g["fid"]):
            idx = np.where(g["fid"] == f)[0]
            if len(idx) < 2: continue
            hi = idx[np.argsort(-g["w"][idx])[:max(1,len(idx)//2)]]
            lo = idx[np.argsort(g["w"][idx])[:max(1,len(idx)//2)]]
            pairs.append((rng.choice(hi), rng.choice(lo)))
        graphs.append(dict(g=g, opt=opt, F=F, ei=ei, pairs=np.array(pairs,dtype=np.int64)))
    train = graphs[:S.N_TRAIN]; test = graphs[S.N_TEST-1:S.N_TEST]

    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        m = S.train_model(train, S.EPOCHS)
        with torch.no_grad():
            delta = m(torch.tensor(test[0]["F"]), torch.tensor(test[0]["ei"], dtype=torch.int64)).numpy()
        w, M = test[0]["g"]["w"], test[0]["g"]["M"]
        dr = delta/(delta.std()+1e-8)*w.std()
        rho = spearmanr(delta, w).statistic
        print(f"\nseed={sd}: Spearman(delta,w)={rho:.4f}  "
              f"delta std(缩放后)={dr.std():.1f} vs w std={w.std():.1f}", flush=True)
        # 扫λ明细
        for l in [0,0.05,0.1,0.2,0.5,1,2,5]:
            sc = w + l*dr
            sel = S.G.greedy(sc, M)
            print(f"  λ={l:>5}: Σw={w[sel].sum():.0f} ({100*(w[sel].sum()/w[S.G.greedy(w,M)].sum()-1):+.4f}%)", flush=True)
    print(f"\n总用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
