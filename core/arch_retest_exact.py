#!/usr/bin/env python
"""在 exact teacher 配方下重测网络骨架: SAGE(当前) / GATv2(注意力) / SAGE+全局context。

之前注意力/全局层的实验用的是旧配方(BCE标签/highlow teacher), 这次统一用
当前最优的 exact teacher + pairwise hinge + auto_lambda, 只换网络层, 控制变量。

模型:
  sage  : 3层SAGEConv + LayerNorm + 残差          (当前基线)
  gat   : 3层GATv2Conv(4头) + LayerNorm + 残差     (注意力层)
  global: 3层SAGEConv + 图级context广播(6维)        (全局层)
  full  : GATv2 + 全局context                      (注意力+全局)

物理: UNIT_DIST=25.6/OBS_R=16.5固定, COLLISION=6
环境变量: EPOCHS=70 N_TRAIN=3 N_TEST=3 N_SEEDS=3
"""
import os, sys, time, numpy as np, torch
import torch.nn as nn
import torch.nn.functional as FN
from torch_geometric.nn import SAGEConv, GATv2Conv, LayerNorm
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import standard_env_correct as S
import gnn_on_standard_graph as G
from auto_lambda import find_best_lambda

EPOCHS  = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
N_TEST  = int(os.environ.get("N_TEST", 3))
N_SEEDS = int(os.environ.get("N_SEEDS", 3))
TRAIN_SEEDS = [int(x) for x in os.environ.get("TRAIN_SEEDS", "0,1,2").split(",")]
MODELS = ["sage", "gat", "global", "full"]
H = 32
HEADS = 4
SEED = S.SEED


def exact_vec(w, A, tl=180):
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": tl})
    if res.x is None: return None, None
    y = (res.x > 0.5)
    return float(w @ y), y


def fiber_stars(sel, fid):
    idx = np.where(sel)[0]
    out = np.full(int(fid.max()) + 1, -1, dtype=np.int64)
    out[fid[idx]] = idx
    return out


def exact_pairs(g, y, seed):
    rng = np.random.default_rng(seed)
    fid = g["fid"]
    pairs = []
    for f in np.unique(fid):
        idx = np.where(fid == f)[0]
        if len(idx) < 2: continue
        pos, neg = idx[y[idx]], idx[~y[idx]]
        if len(pos) and len(neg):
            pairs.append((rng.choice(pos), rng.choice(neg)))
    return np.array(pairs, dtype=np.int64)


def global_feat(g):
    w, M, fid = g["w"], g["M"], g["fid"]
    n, ne = len(w), M.nnz // 2
    deg = np.diff(M.indptr).astype(np.float64)
    return np.array([np.log(n)/12, np.log(ne+1)/12, w.mean()/(w.max()+1e-8),
                     len(np.unique(fid))/n*20, deg.mean()/10, np.log1p(deg.std())/3], np.float32)


class SageNet(nn.Module):
    def __init__(self, d, use_global=False, use_gat=False):
        super().__init__()
        self.use_global = use_global
        if use_global:
            self.g_proj = nn.Linear(6, H)
            self.in_proj = nn.Linear(d + H, H)
            d = d + H
        if use_gat:
            self.proj = nn.Linear(d, H)
            self.convs = nn.ModuleList([GATv2Conv(H, H//HEADS, heads=HEADS, dropout=0.0)
                                        for _ in range(3)])
            self.act = FN.elu
        else:
            self.convs = nn.ModuleList([SAGEConv(d, H)] + [SAGEConv(H, H) for _ in range(2)])
            self.act = FN.relu
        self.norms = nn.ModuleList([LayerNorm(H) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, x, ei, gl):
        if self.use_global:
            gx = self.g_proj(gl).unsqueeze(0).expand(x.size(0), -1)
            h0 = torch.cat([x, gx], 1)
            x = h0
        if hasattr(self, "proj"):
            h = self.proj(x)
        else:
            h = x
        for i, (c, no) in enumerate(zip(self.convs, self.norms)):
            h2 = self.act(no(c(h, ei)))
            if self.use_global and i == 0:
                h2 = h2 + self.in_proj(h0)
            h = h + h2 if i > 0 else h2
        return self.head(h).squeeze(-1)


def make_model(kind, d):
    return SageNet(d, use_global=(kind in ("global", "full")),
                   use_gat=(kind in ("gat", "full")))


def build(R, n_stars):
    data = []
    for i in range(N_TRAIN + N_TEST):
        g = S.gen_graph(SEED + 1000 + i * 37, R, n_stars)
        opt, y = exact_vec(g["w"], g["A"])
        if opt is None: continue
        sel0 = G.greedy(g["w"], g["M"])
        X = torch.tensor(S.features(g["w"], g["M"]), dtype=torch.float32)
        coo = g["M"].tocoo()
        ei = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64)
        gl = torch.tensor(global_feat(g), dtype=torch.float32)
        data.append(dict(g=g, opt=opt, y=y, sel0=sel0, X=X, ei=ei, gl=gl,
                         pairs=exact_pairs(g, y, SEED + i)))
        print(f"    [{'train' if i<N_TRAIN else 'test'}] 图{i+1}: n={g['n']} opt={opt:.0f}", flush=True)
    return data


def train_one(kind, train, tseed):
    torch.manual_seed(tseed); np.random.seed(tseed)
    m = make_model(kind, train[0]["X"].shape[1])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        for gd in train:
            op.zero_grad()
            sc = m(gd["X"], gd["ei"], gd["gl"])
            pr = gd["pairs"]
            u, v = torch.tensor(pr[:, 0]), torch.tensor(pr[:, 1])
            loss = FN.softplus(0.5 - (sc[u] - sc[v])).mean()
            loss.backward(); op.step()
    m.eval(); return m


def run_env(name, R, n_stars, desc):
    t0 = time.time()
    print(f"\n  环境 {name}: {desc}", flush=True)
    data = build(R, n_stars)
    if len(data) < N_TRAIN + 1: return {}
    train, test = data[:N_TRAIN], data[N_TRAIN:]
    acc = {k: [] for k in MODELS}
    for tseed in TRAIN_SEEDS[:N_SEEDS]:
        models = {k: train_one(k, train, tseed) for k in MODELS}
        with torch.no_grad():
            for gd in test:
                w, M, y, fid = gd["g"]["w"], gd["g"]["M"], gd["y"], gd["g"]["fid"]
                base_sum = float(w[gd["sel0"]].sum())
                ga = 100 * base_sum / gd["opt"]
                s0s = fiber_stars(gd["sel0"], fid); ys = fiber_stars(y, fid)
                for k in MODELS:
                    d = models[k](gd["X"], gd["ei"], gd["gl"]).numpy()
                    d = d / (d.std() + 1e-8) * w.std()
                    lam, sel, total, _ = find_best_lambda(w, d, M, S.LAMS)
                    assert total >= base_sum - 1e-6
                    aa = 100 * total / gd["opt"]
                    sa = fiber_stars(sel, fid)
                    changed = s0s != sa
                    fixed = changed & (s0s != ys) & (sa == ys)
                    rate = 100 * fixed.sum() / max(changed.sum(), 1)
                    acc[k].append([ga, aa, aa - ga, lam, rate])
    print(f"\n  {'='*84}", flush=True)
    print(f"  环境 {name}（权重贪心 = {np.mean([r[0] for k in MODELS for r in acc[k]]):.4f}%）", flush=True)
    for k in MODELS:
        r = np.array(acc[k])
        print(f"  [{k:<7}] GNN={r[:,1].mean():.4f}%  增益={r[:,2].mean():+.4f}pp  "
              f"λ≈{r[:,3].mean():.1f}  正确率={r[:,4].mean():.1f}%  胜/负={(r[:,2]>0).sum()}/{(r[:,2]<0).sum()}", flush=True)
    print(f"  用时 {time.time()-t0:.0f}s", flush=True)
    return {k: np.array(acc[k]) for k in MODELS}


def main():
    print("=" * 88, flush=True)
    print("  exact teacher 配方下重测网络骨架: sage / gat / global / full", flush=True)
    print(f"  {EPOCHS}ep × {N_SEEDS}种子 × {N_TEST}测图 | UNIT_DIST=25.6/OBS_R=16.5固定", flush=True)
    print("=" * 88, flush=True)
    results = {}
    for name, R, ns, desc in S.ENVS:
        results[name] = run_env(name, R, ns, desc)
    print("\n" + "=" * 88, flush=True)
    print("  总览（增益）", flush=True)
    for name, res in results.items():
        if not res: continue
        for k in MODELS:
            r = res[k]
            print(f"  {name} [{k:<7}]: {r[:,2].mean():+.4f}pp  胜率 {(r[:,2]>0).sum()}/{len(r)}", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
