#!/usr/bin/env python
"""高 patrol/pitch 望远镜仿真图: 加载已有 checkpoint 继续训练 + 评测。

配置: 4000光纤, pitch=10.4mm, patrol=10.4mm (α=1.0), collision=2mm, R=350mm,
      星密度=JUST实测0.0134/mm², 均匀泊松星场。
与 just_continual 完全相同的图结构/特征/骨架/评估, 只把生图换成上述配置。

用法:
  python highpatrol_train.py
  N_TRAIN=300 N_TEST=100 EPOCHS=50 python highpatrol_train.py
环境变量: MODEL N_TRAIN N_TEST EPOCHS TEST_SEED MARGIN
"""
import os, sys, time, math, json, numpy as np, torch
import torch.nn.functional as FN
from collections import defaultdict
from pathlib import Path as _Path
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

sys.path.insert(0, str(_Path(__file__).resolve().parent))
import just_graph as JG
import gnn_on_standard_graph as G
import standard_env_correct as S
import arch_retest_exact as A
import baselines_compare as BC
from auto_lambda import find_best_lambda

torch.set_num_threads(4)

MODEL = os.environ.get("MODEL", "rawscore_round10_ep1000.pt")
N_TRAIN = int(os.environ.get("N_TRAIN", 300))
N_TEST = int(os.environ.get("N_TEST", 100))
EPOCHS = int(os.environ.get("EPOCHS", 50))
TEST_SEED = int(os.environ.get("TEST_SEED", 7000))
MARGIN = float(os.environ.get("MARGIN", 50.0))

P, R_PATROL, COLLISION, R_FP = 10.4, 10.4, 2.0, 350.0
N_FIBER = 4000
SIGMA = 2527 / 188574          # JUST 实测星密度 (星/mm²)


def gen_graph(seed):
    """生成一张 α=1.0 的 MWIS 图, 结构兼容 just_continual。"""
    rng = np.random.default_rng(seed)
    fibers = JG.gen_fibers(R_FP, P)[:N_FIBER]
    fc = np.array([[f[0], f[1]] for f in fibers])
    nstar = int(math.pi * R_FP**2 * SIGMA)
    ang = rng.uniform(0, 2*math.pi, nstar)
    rad = R_FP * np.sqrt(rng.random(nstar))
    xy = np.column_stack([rad*np.cos(ang), rad*np.sin(ang)])
    tree = KDTree(xy)
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=R_PATROL)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s)))
    if len(cand) < 10:
        return None
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    w = (2000 + 3000*rng.random(len(cand))).astype(np.float32)
    by_s, by_f = defaultdict(list), defaultdict(list)
    for idx, (f, s) in enumerate(cand):
        by_s[s].append(idx); by_f[f].append(idx)
    groups = []
    seen = set()
    def reg(gidx):
        fs = frozenset(gidx)
        if len(fs) > 1 and fs not in seen:
            seen.add(fs); groups.append(list(gidx))
    for s, it in by_s.items(): reg(it)
    for f, it in by_f.items(): reg(it)
    for s1, s2 in tree.query_pairs(r=COLLISION):
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]: reg([i1, i2])
    rr, cc = [], []
    for r, gp in enumerate(groups):
        for u in gp: rr.append(r); cc.append(u)
    Am = coo_matrix((np.ones(len(rr)), (rr, cc)),
                    shape=(len(groups), len(cand))).tocsr()
    M = (Am.T @ Am).tocsr(); M.setdiag(0); M.eliminate_zeros()
    # 精确解当 teacher
    res = milp(c=-w.astype(float), integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(Am, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 60})
    if res.x is None:
        return None
    y = res.x > 0.5
    opt = float(w @ y)
    sel0 = G.greedy(w, M)
    # pairs: 同纤 最优选中>未选
    pairs = []
    for f in np.unique(fids):
        idx = np.where(fids == f)[0]
        pos, neg = idx[y[idx]], idx[~y[idx]]
        if len(pos) and len(neg):
            pairs.append((rng.choice(pos), rng.choice(neg)))
    if not pairs:
        return None
    X = torch.tensor(S.features(w, M), dtype=torch.float32)
    ei = torch.tensor(np.vstack(M.tocoo().row, M.tocoo().col) if False else
                      np.vstack([M.tocoo().row, M.tocoo().col]), dtype=torch.int64)
    gl = torch.tensor(A.global_feat(dict(w=w, M=M, fid=fids)), dtype=torch.float32)
    return dict(w=w, wt=torch.tensor(w, dtype=torch.float32), fid=fids, M=M, A=Am,
                y=y, opt=opt, sel0=sel0, X=X, ei=ei, gl=gl,
                pairs=np.array(pairs, np.int64), n=len(w))


def evaluate(m, test):
    """无λ解码 + 基线对比。"""
    rows = []
    with torch.no_grad():
        for gd in test:
            w, M, opt, sel0 = gd['w'], gd['M'], gd['opt'], gd['sel0']
            base = float(w[sel0].sum())
            raw = m(gd['X'], gd['ei'], gd['gl']).numpy()
            sc = w + raw                       # raw_score: 无 λ
            sel = G.greedy(sc, M)
            total = float(w[sel].sum())
            if total < base: sel, total = sel0, base
            sel_f = BC.solve_flow(w, M, gd['A'], sel0)
            rows.append([100*base/opt, 100*total/opt,
                         100*float(w[sel_f].sum())/opt])
    return np.array(rows).mean(axis=0)


def main():
    print("=" * 84)
    print(f"  高 patrol/pitch 仿真: 4000光纤 α=1.0  N_TRAIN={N_TRAIN} N_TEST={N_TEST}")
    print(f"  加载 checkpoint: {MODEL} (继续训练, 非从头)")
    print("=" * 84, flush=True)
    if not os.path.exists(MODEL):
        raise FileNotFoundError(MODEL)
    ck = torch.load(MODEL, map_location='cpu')
    m = A.make_model('full', 6)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    op.load_state_dict(ck['optimizer'])
    print(f"  加载 {MODEL}: epoch={ck['epoch']} round={ck.get('round')} "
          f"loss_mode={ck.get('loss_mode')}", flush=True)

    t0 = time.time()
    print(f"\n[生图] 训练{N_TRAIN}张...", flush=True)
    train = []
    for i in range(N_TRAIN):
        g = gen_graph(TEST_SEED + i)
        if g is not None: train.append(g)
        if (i+1) % 100 == 0:
            print(f"  训练图 {i+1}/{N_TRAIN} 用时{(time.time()-t0)/60:.1f}min", flush=True)
    print(f"[生图] 测试{N_TEST}张...", flush=True)
    test = []
    for i in range(N_TEST):
        g = gen_graph(TEST_SEED + 10000 + i)
        if g is not None: test.append(g)
    print(f"  图生成完毕: {len(train)}训+{len(test)}测, 用时{(time.time()-t0)/60:.1f}min", flush=True)
    nmean = np.mean([g['n'] for g in train])
    gmean = np.mean([100*g['sel0'].astype(float) @ g['w'] / g['opt'] for g in train[:5]])
    print(f"  平均候选节点={nmean:.0f}  贪心精度≈{gmean:.2f}%", flush=True)

    print(f"\n[训练] {EPOCHS} epochs (raw_score loss, 无λ)...", flush=True)
    t1 = time.time()
    m.train()
    for ep in range(1, EPOCHS+1):
        for gd in train:
            op.zero_grad()
            raw = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            wt = gd['wt']
            loss = FN.softplus(MARGIN - ((wt[u]+raw[u]) - (wt[v]+raw[v]))).mean()
            loss.backward(); op.step()
        if ep % 10 == 0 or ep == EPOCHS:
            print(f"  ep{ep}/{EPOCHS} loss={loss.item():.4f} 用时{(time.time()-t1)/60:.1f}min", flush=True)
    m.eval()

    print(f"\n[评测] {len(test)}张测试图...", flush=True)
    stats = evaluate(m, test)
    print(f"  Greedy={stats[0]:.4f}%  GNN(无λ)={stats[1]:.4f}%  Flow={stats[2]:.4f}%")
    print(f"  GNN增益={stats[1]-stats[0]:+.4f}pp")
    out = "highpatrol_result.json"
    json.dump(dict(config=dict(fibers=N_FIBER, patrol_pitch=1.0, n_train=len(train),
                               n_test=len(test), epochs=EPOCHS, model=MODEL),
                   greedy=float(stats[0]), gnn=float(stats[1]), flow=float(stats[2])),
              open(out, 'w'), indent=2)
    print(f"  结果已存 {out}", flush=True)


if __name__ == '__main__':
    main()
