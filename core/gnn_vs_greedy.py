#!/usr/bin/env python
"""GNN vs 权重贪心 —— 一个命令出直观精度对比表（三种 teacher 全跑）。

teacher:
  highlow : 同纤 高权星 > 低权星 (当前旧配方, 权重翻版)
  exact   : 同纤 精确解选中的星 > 未选中的星
  fix     : 同纤 贪心错选星 -> 精确解选中的星 (只教该改的纤)
图来源: JUST lightcone FITS 真实星系 (patrol=6/pitch=10.4/collision=2/R=245mm)
输出: 每种teacher逐图 贪心%/GNN%/增益/甜点λ/修正正确率 + 汇总

本地跑: python gnn_vs_greedy.py
环境变量(可选): EPOCHS=70 N_TRAIN=3 N_TEST=3 N_SEEDS=3
生图统一用 JUST, 不再用 LAMOST。
"""
import os, sys, time, numpy as np, torch
import torch.nn.functional as FN
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import arch_retest_exact as A
import just_continual as JC
import gnn_on_standard_graph as G
from auto_lambda import find_best_lambda

EPOCHS  = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
N_TEST  = int(os.environ.get("N_TEST", 3))
N_SEEDS = int(os.environ.get("N_SEEDS", 3))
TRAIN_SEEDS = [int(x) for x in os.environ.get("TRAIN_SEEDS", "0,1,2").split(",")]
TEACHERS = ["highlow", "exact", "fix"]
SEED = JC.SEED
LAMS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 8, 12, 20, 35, 50]
ENVS = [
    ("JUST_团中心", 45.0, 45.0, "星系团密集区 RA45/Dec45"),
    ("JUST_非团", 60.0, 30.0, "非星系团区 RA60/Dec30"),
    ("JUST_半团", 30.0, 60.0, "半星系团区 RA30/Dec60"),
]


def exact_vec(w, A, tl=180):
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": tl})
    if res.x is None:
        return None, None
    y = (res.x > 0.5)
    return float(w @ y), y


def fiber_stars(sel, fid):
    idx = np.where(sel)[0]
    out = np.full(int(fid.max()) + 1, -1, dtype=np.int64)
    out[fid[idx]] = idx
    return out


def make_pairs(teacher, g, y, sel0, seed):
    """同纤内的相对偏好pair。"""
    rng = np.random.default_rng(seed)
    fid, w = g["fid"], g["w"]
    pairs = []
    for f in np.unique(fid):
        idx = np.where(fid == f)[0]
        if len(idx) < 2:
            continue
        if teacher == "highlow":
            hi = idx[np.argsort(-w[idx])[:max(1, len(idx)//2)]]
            lo = idx[np.argsort(w[idx])[:max(1, len(idx)//2)]]
            pairs.append((rng.choice(hi), rng.choice(lo)))
        elif teacher == "exact":
            pos, neg = idx[y[idx]], idx[~y[idx]]
            if len(pos) and len(neg):
                pairs.append((rng.choice(pos), rng.choice(neg)))
        elif teacher == "fix":
            s0, ys = idx[sel0[idx]], idx[y[idx]]
            if len(s0) and len(ys) and s0[0] != ys[0]:
                pairs.append((ys[0], s0[0]))
    return np.array(pairs, dtype=np.int64)


def build(name, cat, ra_c, dec_c):
    """用 JUST 真实星系图: 随机 pointing 切 N_TRAIN+N_TEST 张。"""
    data = []
    rng = np.random.default_rng(SEED + int(ra_c*100+dec_c))
    print(f"\n  构建 {name} 图（{N_TRAIN}训练 + {N_TEST}测试）...", flush=True)
    for i in range(N_TRAIN + N_TEST):
        ra, dec, r_app, cm = JC.pick_pointing(cat, ra_c, dec_c)
        g = JC.build_graph(ra, dec, r_app, cm, ra_c, dec_c)
        if g is None:
            continue
        w, y, sel0 = g["w"], g["y"], g["sel0"]
        psets = {t: make_pairs(t, g, y, sel0, SEED + i) for t in TEACHERS}
        data.append(dict(g=g, opt=g["opt"], y=y, sel0=sel0, X=g["X"], ei=g["ei"],
                         gl=g["gl"], pairs=psets))
        print(f"    图{i+1}: n={g['n']} opt={g['opt']:.0f} "
              f"pair数=" + "/".join(str(len(psets[t])) for t in TEACHERS), flush=True)
    return data


def train_one(teacher, train, tseed):
    torch.manual_seed(tseed); np.random.seed(tseed)
    m = A.make_model("full", train[0]["X"].shape[1])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        for gd in train:
            op.zero_grad()
            sc = m(gd["X"], gd["ei"], gd["gl"])
            pr = gd["pairs"][teacher]
            if len(pr) == 0:
                continue
            u, v = torch.tensor(pr[:, 0]), torch.tensor(pr[:, 1])
            loss = FN.softplus(0.5 - (sc[u] - sc[v])).mean()
            loss.backward(); op.step()
    m.eval()
    return m


def run_env(name, ra_c, dec_c, desc, cat):
    t0 = time.time()
    data = build(name, cat, ra_c, dec_c)
    if len(data) < N_TRAIN + 1:
        print(f"  {name} 图不足，跳过", flush=True)
        return {}
    train, test = data[:N_TRAIN], data[N_TRAIN:]
    acc = {t: [] for t in TEACHERS}
    for tseed in TRAIN_SEEDS[:N_SEEDS]:
        models = {t: train_one(t, train, tseed) for t in TEACHERS}
        with torch.no_grad():
            for gd in test:
                w, M, y, fid = gd["g"]["w"], gd["g"]["M"], gd["y"], gd["g"]["fid"]
                base_sum = float(w[gd["sel0"]].sum())
                ga = 100 * base_sum / gd["opt"]
                s0s = fiber_stars(gd["sel0"], fid)
                ys = fiber_stars(y, fid)
                for t in TEACHERS:
                    d = models[t](gd["X"], gd["ei"], gd["gl"]).numpy()
                    d = d / (d.std() + 1e-8) * w.std()
                    lam, sel, total, _ = find_best_lambda(w, d, M, LAMS)
                    assert total >= base_sum - 1e-6
                    aa = 100 * total / gd["opt"]
                    sa = fiber_stars(sel, fid)
                    changed = s0s != sa
                    fixed = changed & (s0s != ys) & (sa == ys)
                    rate = 100 * fixed.sum() / max(changed.sum(), 1)
                    acc[t].append([ga, aa, aa - ga, lam, rate])
    print(f"\n  {'='*88}", flush=True)
    print(f"  环境 {name}：{desc}　（权重贪心 = {np.mean([r[0] for t in TEACHERS for r in acc[t]]):.4f}%）", flush=True)
    for t in TEACHERS:
        r = np.array(acc[t])
        print(f"  [{t:<8}] {'#':>3} {'权重贪心':>10} {'GNN打分':>10} {'增益':>11} {'甜点λ':>7} {'修正正确率':>10}", flush=True)
        for k in range(len(r)):
            print(f"  {'':<11}{k+1:>3} {r[k,0]:>9.4f}% {r[k,1]:>9.4f}% "
                  f"{r[k,2]:>+10.4f}pp {r[k,3]:>7.2f} {r[k,4]:>9.1f}%", flush=True)
        print(f"  {'':<11}均值 {r[:,0].mean():>9.4f}% {r[:,1].mean():>9.4f}% "
              f"{r[:,2].mean():>+10.4f}pp {r[:,3].mean():>7.2f} {r[:,4].mean():>9.1f}% "
              f" 胜/负={(r[:,2]>0).sum()}/{(r[:,2]<0).sum()}", flush=True)
    print(f"  用时 {time.time()-t0:.0f}s", flush=True)
    return {t: np.array(acc[t]) for t in TEACHERS}


def main():
    print("=" * 92, flush=True)
    print("  GNN vs 权重贪心 —— 三种 teacher 直观精度对比", flush=True)
    print(f"  highlow / exact / fix | {EPOCHS}ep × {N_SEEDS}种子 × {N_TEST}测图", flush=True)
    print("  图来源: JUST lightcone FITS 真实星系 (COLLISION=2, 不再用 LAMOST)", flush=True)
    print("=" * 92, flush=True)
    cat = JC.load_catalog()
    results = {}
    for name, ra_c, dec_c, desc in ENVS:
        results[name] = run_env(name, ra_c, dec_c, desc, cat)
    print("\n" + "=" * 92, flush=True)
    print("  总览", flush=True)
    for name, res in results.items():
        if not res:
            continue
        for t in TEACHERS:
            r = res[t]
            print(f"  {name} [{t:<8}]: 贪心 {r[:,0].mean():.4f}% → GNN {r[:,1].mean():.4f}%  "
                  f"增益 {r[:,2].mean():+.4f}pp  胜率 {(r[:,2]>0).sum()}/{len(r)}  "
                  f"正确率 {r[:,4].mean():.1f}%", flush=True)
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
