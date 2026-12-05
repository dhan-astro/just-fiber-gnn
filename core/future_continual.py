#!/usr/bin/env python
"""下一代设施仿真图上的续训: 加载已有 checkpoint 继续训练 (raw_score, 无λ)。

配置 (用户指定): 4000光纤, pitch=10.4mm, patrol=10.4mm (α=patrol/pitch=1.0),
                 collision=2mm, 星密度=JUST实测0.0134星/mm² (泊松均匀星场)。
生图与之前 just_graph 完全一致的三类冲突组 (目标独占+光纤独占+机械碰撞)。

续训: 从 MODEL 指定的 checkpoint 加载 state_dict + optimizer, 不从头开始。
      loss = softplus(MARGIN - (w+raw 的 pair 差)), 解码 score=w+raw 无λ。

用法:
  python future_continual.py                                   # 默认 300训+100测, 50ep
  N_TRAIN=300 N_TEST=100 EPOCHS=50 python future_continual.py
环境变量: MODEL N_TRAIN N_TEST EPOCHS MARGIN SEED PITCH PATROL N_FIBER R_FP
"""
import os, sys, time, math, json, numpy as np, torch, torch.nn.functional as FN
from collections import defaultdict
from pathlib import Path as _Path
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

sys.path.insert(0, str(_Path(__file__).resolve().parent))
import just_graph as JG
import arch_retest_exact as AM
import standard_env_correct as S
import gnn_on_standard_graph as G

torch.set_num_threads(4)

MODEL = os.environ.get("MODEL", "rawscore_round10_ep1000.pt")
N_TRAIN = int(os.environ.get("N_TRAIN", 300))
N_TEST = int(os.environ.get("N_TEST", 100))
EPOCHS = int(os.environ.get("EPOCHS", 50))
MARGIN = float(os.environ.get("MARGIN", 50.0))
SEED = int(os.environ.get("SEED", 20261203))
PITCH = float(os.environ.get("PITCH", 10.4))
PATROL = float(os.environ.get("PATROL", 10.4))
N_FIBER = int(os.environ.get("N_FIBER", 4000))
R_FP = float(os.environ.get("R_FP", 350.0))
SIGMA = 2527 / 188574          # JUST 实测星密度, 星/mm²
COLLISION = 2.0
HISTORY = os.environ.get("HISTORY", "future_continual_history.json")


def make_graph(seed):
    """生成一张 α=PATROL/PITCH 的仿真图, 返回训练兼容的 dict。"""
    rng = np.random.default_rng(seed)
    fibers = JG.gen_fibers(R_FP, PITCH)[:N_FIBER]
    fc = np.array([[f[0], f[1]] for f in fibers])
    nstar = int(math.pi * R_FP * R_FP * SIGMA)
    ang = rng.uniform(0, 2 * math.pi, nstar)
    rad = R_FP * np.sqrt(rng.random(nstar))
    xy = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    tree = KDTree(xy)
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=PATROL)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s)))
    if len(cand) < 10:
        return None
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    by_s, by_f = defaultdict(list), defaultdict(list)
    for idx, (f, s) in enumerate(cand):
        by_s[s].append(idx); by_f[f].append(idx)
    groups = []
    seen = set()
    def reg(g):
        fs = frozenset(g)
        if len(fs) > 1 and fs not in seen:
            seen.add(fs); groups.append(list(g))
    for s, it in by_s.items(): reg(it)
    for f, it in by_f.items(): reg(it)
    for s1, s2 in tree.query_pairs(r=COLLISION):
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]:
                    reg([i1, i2])
    rr, cc = [], []
    for gi, gp in enumerate(groups):
        for u in gp: rr.append(gi); cc.append(u)
    A = coo_matrix((np.ones(len(rr)), (rr, cc)),
                   shape=(len(groups), len(cand))).tocsr()
    M = (A.T @ A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    w = (2000 + 3000 * rng.random(len(cand))).astype(np.float32)
    # exact teacher: 同纤 最优选中>未选
    res = milp(c=-w.astype(float), integrality=np.ones(len(w)),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 30})
    if res.x is None:
        return None
    y = res.x > 0.5
    sel0 = G.greedy(w, M)
    pairs = []
    for f in np.unique(fids):
        idx = np.where(fids == f)[0]
        pos, neg = idx[y[idx]], idx[~y[idx]]
        if len(pos) and len(neg):
            pairs.append((rng.choice(pos), rng.choice(neg)))
    if not pairs:
        return None
    coo = M.tocoo()
    return dict(w=w, fid=fids, y=y, sel0=sel0, opt=float(w @ y), M=M, A=A,
                X=torch.tensor(S.features(w, M), dtype=torch.float32),
                ei=torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64),
                gl=torch.tensor(AM.global_feat(dict(w=w, M=M, fid=fids)), dtype=torch.float32),
                pairs=torch.tensor(np.array(pairs, np.int64), dtype=torch.int64))


def to_dev(gd, dev):
    return dict(w=torch.tensor(gd['w'], dtype=torch.float32),
                wt=torch.tensor(gd['w'], dtype=torch.float32, device=dev),
                y=gd['y'], sel0=gd['sel0'], fid=gd['fid'],
                opt=gd['opt'], M=gd['M'], A=gd['A'],
                X=gd['X'].to(dev), ei=gd['ei'].to(dev), gl=gd['gl'].to(dev),
                pairs=gd['pairs'].to(dev))


def evaluate(m, test, dev):
    rows = []
    with torch.no_grad():
        for gd in test:
            w, sel0, opt = gd['w'], gd['sel0'], gd['opt']
            base = float(w[sel0].sum())
            raw = m(gd['X'], gd['ei'], gd['gl']).detach().cpu().numpy()
            sc = w + raw
            sel = G.greedy(sc, gd['M'])
            total = float(w[sel].sum())
            if total < base - 1e-6: sel, total = sel0, base
            rows.append([100 * base / opt, 100 * total / opt])
    r = np.array(rows).mean(axis=0)
    return r[0], r[1], r[1] - r[0]


def main():
    print("=" * 88, flush=True)
    print(f"  下一代设施仿真续训 | {N_FIBER}光纤 pitch={PITCH} patrol={PATROL} "
          f"(α={PATROL/PITCH:.2f})", flush=True)
    print(f"  从 {MODEL} 加载参数继续训练 | {N_TRAIN}训+{N_TEST}测, {EPOCHS}ep", flush=True)
    print("=" * 88, flush=True)
    ck = torch.load(MODEL, map_location='cpu')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = AM.make_model('full', 6).to(dev)
    m.load_state_dict(ck['state_dict'])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    op.load_state_dict(ck['optimizer'])
    m.eval()
    print(f"  [加载] epoch={ck.get('epoch')} round={ck.get('round')} "
          f"loss_mode={ck.get('loss_mode')} -> dev={dev}", flush=True)

    t0 = time.time()
    data = []
    for i in range(N_TRAIN + N_TEST):
        g = make_graph(SEED + 7919 + i * 37)
        if g is not None: data.append(g)
        if (i + 1) % 50 == 0:
            print(f"    生图 {i+1}/{N_TRAIN+N_TEST} 用时{(time.time()-t0)/60:.1f}min", flush=True)
    print(f"  生成 {len(data)}/{N_TRAIN+N_TEST} 张图 用时{(time.time()-t0)/60:.1f}min", flush=True)
    if len(data) < N_TRAIN + 1:
        raise RuntimeError("图不足")
    train = [to_dev(g, dev) for g in data[:N_TRAIN]]
    test = [to_dev(g, dev) for g in data[N_TRAIN:N_TRAIN + N_TEST]]

    t1 = time.time()
    m.train()
    for ep in range(1, EPOCHS + 1):
        for gd in train:
            op.zero_grad()
            raw = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            wt = gd['wt']
            loss = FN.softplus(MARGIN - ((wt[u] + raw[u]) - (wt[v] + raw[v]))).mean()
            loss.backward(); op.step()
        if ep % 10 == 0 or ep == 1:
            m.eval()
            g_acc, nn_acc, gain = evaluate(m, test, dev)
            m.train()
            print(f"    ep{ep:>3}: 贪心={g_acc:.4f}% GNN={nn_acc:.4f}% "
                  f"增益={gain:+.4f}pp loss={loss.item():.4f} "
                  f"[{time.time()-t1:.0f}s]", flush=True)

    m.eval()
    g_acc, nn_acc, gain = evaluate(m, test, dev)
    ckpt = f"future_a{int(PATROL/PITCH*100)}_ep{EPOCHS}.pt"
    torch.save(dict(state_dict=m.state_dict(), optimizer=op.state_dict(),
                    epoch=ck.get('epoch', 0) + EPOCHS,
                    config=dict(pitch=PITCH, patrol=PATROL, n_fiber=N_FIBER,
                                alpha=PATROL/PITCH, loss_mode='raw_score', margin=MARGIN),
                    metrics=dict(greedy=g_acc, gnn=nn_acc, gain=gain)),
               ckpt)
    print(f"  [保存] {ckpt} 贪心={g_acc:.4f}% GNN={nn_acc:.4f}% "
          f"增益={gain:+.4f}pp 总用时{(time.time()-t0)/60:.1f}min", flush=True)
    json.dump(dict(greedy=g_acc, gnn=nn_acc, gain=gain, epochs=EPOCHS,
                   alpha=PATROL/PITCH, n_fiber=N_FIBER), open(HISTORY, 'w'), indent=2)


if __name__ == '__main__':
    main()
