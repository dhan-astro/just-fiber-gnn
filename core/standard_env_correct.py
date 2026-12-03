#!/usr/bin/env python
"""标准小规模观测环境测试 —— 物理参数正确版。

修正: 之前版本瞎改了 UNIT_DIST(25.6->26.4/37.34), 那是错的。
正确做法(物理): UNIT_DIST=25.6 固定(硬件决定), OBS_R=16.5 固定, 只改:
  - 焦面半径 R (观测视场大小)
  - 星数 N_STARS (决定每纤候选数)

环境 A (标准2.2w, 项目多处验证): R=875, UNIT_DIST=25.6, 14600星
  -> 4255光纤, 每纤≈5.2候选, ≈2.2w节点
环境 B (1.6w/2000纤8候选): R=600, UNIT_DIST=25.6, 10579星
  -> 1993光纤, 每纤≈8.0候选, ≈1.6w节点

配方: 作者生成器逻辑(COLLISION=6), GNN打分(fiber非精确标签,70ep),
      auto_lambda自动寻优(底线≥权重贪心), opt只当分母。

环境变量: EPOCHS=70 N_TRAIN=3 N_TEST=3 OPT_TL=180
命令给用户本地跑。
"""
import os, sys, time, random, math
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import gnn_on_standard_graph as G
from auto_lambda import find_best_lambda, DEFAULT_LAMS

EPOCHS = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
N_TEST = int(os.environ.get("N_TEST", 3))
OPT_TL = float(os.environ.get("OPT_TL", 180))
N_SEEDS = int(os.environ.get("N_SEEDS", 3))       # 多种子平均, 消除训练随机性
TRAIN_SEEDS = [int(x) for x in os.environ.get("TRAIN_SEEDS", "0,1,2").split(",")]
# 扩展λ候选: 甜点可能很大(到50)
LAMS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 8, 12, 20, 35, 50]
SEED = 20261126
COLLISION = 6.0
UNIT_DIST = 25.6       # 固定, 硬件参数, 不改!
OBS_R = 16.5           # 固定
HIDDEN = 32

# (名称, 焦面半径R, 星数, 说明)
ENVS = [
    ("A_2.2w", 875.0, 14600, "标准2.2w: 4255纤×5候选"),
    ("B_1.6w", 600.0, 10579, "1.6w: 1993纤×8候选"),
]


def gen_graph(seed, R, n_stars):
    random.seed(seed); np.random.seed(seed)
    # 光纤: 六边形蜂窝, UNIT_DIST固定
    dy = UNIT_DIST * math.sqrt(3) / 2
    fibers = []
    nrow = int(2*R/dy)+2; ncol = int(2*R/UNIT_DIST)+2
    sy, sx = -nrow*dy/2, -ncol*UNIT_DIST/2
    fid = 0
    for r in range(nrow):
        y = sy + r*dy
        off = UNIT_DIST/2 if r % 2 else 0
        for c in range(ncol):
            x = sx + c*UNIT_DIST + off
            if x*x + y*y <= R*R:
                fibers.append((x, y, fid)); fid += 1
    # 星
    stars = []
    while len(stars) < n_stars:
        x, y = random.uniform(-R, R), random.uniform(-R, R)
        if x*x + y*y <= R*R:
            stars.append((x, y, random.uniform(2000.0, 5000.0), len(stars)))
    stars = np.array(stars)
    # KDTree候选 + 冲突(照作者逻辑)
    from scipy.spatial import KDTree
    tree = KDTree(stars[:, :2]); fc = np.array([[f[0], f[1]] for f in fibers])
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=OBS_R)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s), float(stars[s, 2])))
    fids = np.array([c[0] for c in cand]); cids = np.array([c[1] for c in cand])
    w = np.array([c[2] for c in cand], np.float64)
    key = {(int(f), int(s)): i for i, (f, s, _) in enumerate(cand)}
    # 冲突组: 一星一纤 + 一纤一星 + 机械碰撞(COLLISION)
    # 关键: 组内存【候选索引】, 不是(f,s)元组
    groups = []
    seen_frozen = set()                      # 用 frozenset 判重(无需排序)
    def register(gidx):
        fs = frozenset(gidx)
        if len(fs) > 1 and fs not in seen_frozen:
            seen_frozen.add(fs)
            groups.append(list(fs))
    from collections import defaultdict
    by_s, by_f = defaultdict(list), defaultdict(list)
    for idx, (f, s, _) in enumerate(cand):
        by_s[s].append(idx); by_f[f].append(idx)
    for s, items in by_s.items(): register(items)
    for f, items in by_f.items(): register(items)
    for s1, s2 in tree.query_pairs(r=COLLISION):
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]: register([i1, i2])
    rr, cc = [], []
    for r, gp in enumerate(groups):
        for u in gp: rr.append(r); cc.append(u)
    rrv = np.asarray(rr).ravel(); ccv = np.asarray(cc).ravel()
    A = coo_matrix((np.ones(len(rrv)), (rrv, ccv)),
                   shape=(len(groups), len(cand))).tocsr()
    M = (A.T @ A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    _, cnts = np.unique(fids, return_counts=True)
    return dict(w=w, fid=fids, A=A, M=M, n=len(cand), n_fiber=len(cnts), cand_per_fiber=cnts.mean())


def exact(w, A):
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": OPT_TL})
    return float(w @ (res.x > 0.5)) if res.x is not None else None


def features(w, M):
    n = len(w); deg = np.diff(M.indptr).astype(np.float32)
    ind, ptr = M.indices, M.indptr
    nbr_sum = np.array([w[ind[ptr[u]:ptr[u+1]]].sum() for u in range(n)])
    nbr_max = np.array([w[ind[ptr[u]:ptr[u+1]]].max() if deg[u] else 0 for u in range(n)])
    gap = (w - nbr_max) / (w.std() + 1e-8)
    wf = (w - w.mean()) / (w.std() + 1e-8)
    F = np.stack([wf, np.log1p(deg), np.sqrt(deg), np.log1p(nbr_sum),
                  np.log1p(nbr_max), gap], 1)
    return ((F - F.mean(0)) / (F.std(0) + 1e-8)).astype(np.float32)


import torch.nn as nn
import torch.nn.functional as FN
from torch_geometric.nn import SAGEConv, LayerNorm
class ScoreNet(nn.Module):
    def __init__(self, d, h=HIDDEN):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv(d, h)] + [SAGEConv(h, h) for _ in range(2)])
        self.norms = nn.ModuleList([LayerNorm(h) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x, ei):
        h = x
        for i, (c, no) in enumerate(zip(self.convs, self.norms)):
            h2 = FN.relu(no(c(h, ei))); h = h + h2 if i > 0 else h2
        return self.head(h).squeeze(-1)


def train_model(graphs, epochs, tseed=0):
    torch.manual_seed(tseed); np.random.seed(tseed)
    xs = [torch.tensor(gd["F"]) for gd in graphs]
    eis = [torch.tensor(gd["ei"], dtype=torch.int64) for gd in graphs]
    ps = [(torch.tensor(gd["pairs"][:, 0]), torch.tensor(gd["pairs"][:, 1])) for gd in graphs]
    m = ScoreNet(xs[0].shape[1])
    optm = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        for i in range(len(xs)):
            optm.zero_grad(); sc = m(xs[i], eis[i]); u, v = ps[i]
            loss = FN.softplus(0.5 - (sc[u] - sc[v])).mean()
            loss.backward(); optm.step()
        if (ep + 1) % 10 == 0:
            print(f"    epoch {ep+1}/{epochs} loss={loss.item():.4f}", flush=True)
    m.eval()
    return m


def run_env(name, R, n_stars, desc):
    t0 = time.time()
    print(f"\n{'='*66}\n环境 {name}: {desc}", flush=True)
    print(f"  物理参数: R={R} UNIT_DIST={UNIT_DIST}(固定) OBS_R={OBS_R}(固定) COLLISION={COLLISION} 星={n_stars}", flush=True)
    print(f"  多种子平均: {TRAIN_SEEDS} ({N_SEEDS}次独立训练)", flush=True)
    all_seed_rows = []
    for tseed in TRAIN_SEEDS[:N_SEEDS]:
        rows = run_env_seed(name, R, n_stars, tseed)
        all_seed_rows.append(rows)
    # 跨种子汇总: all_seed_rows 是 (n_seed, n_test, 4)
    per_seed = np.array([np.mean(r, axis=0) for r in all_seed_rows])   # (n_seed, 4)
    A = per_seed
    print(f"\n  === {name} 跨种子汇总 ({len(all_seed_rows)}次) ===", flush=True)
    print(f"  权重贪心={A[:,0].mean():.4f}%   GNN自动={A[:,1].mean():.4f}%   "
          f"提升={A[:,2].mean():+.4f}pp (标准差{A[:,2].std():.4f})", flush=True)
    print(f"  每次提升={[round(x,4) for x in A[:,2].tolist()]}  "
          f"胜/负={np.sum(A[:,2]>0)}/{np.sum(A[:,2]<0)}", flush=True)
    print(f"  甜点λ: 均值={A[:,3].mean():.2f} 范围=[{A[:,3].min():.2f},{A[:,3].max():.2f}]  "
          f"全部={A[:,3].tolist()}", flush=True)
    print(f"  总用时{time.time()-t0:.0f}s", flush=True)


def run_env_seed(name, R, n_stars, tseed):
    """单次训练(固定tseed), 返回测试图结果 [gacc,aacc,gain,lam]。"""
    graphs = []
    for i in range(N_TRAIN + N_TEST):
        g = gen_graph(SEED + 1000 + i*37, R, n_stars)
        opt = exact(g["w"], g["A"])
        print(f"  [{'train' if i<N_TRAIN else 'test'}] 图{i+1}: n={g['n']} "
              f"光纤={g['n_fiber']} 每纤候选={g['cand_per_fiber']:.1f} 边={g['M'].nnz//2} "
              f"opt={'超时' if opt is None else f'{opt:.0f}'}", flush=True)
        F = features(g["w"], g["M"])
        ei = np.vstack([g["M"].tocoo().row, g["M"].tocoo().col]).astype(np.int64)
        pairs = []
        rng = np.random.default_rng(SEED + i)
        for f in np.unique(g["fid"]):
            idx = np.where(g["fid"] == f)[0]
            if len(idx) < 2: continue
            hi = idx[np.argsort(-g["w"][idx])[:max(1, len(idx)//2)]]
            lo = idx[np.argsort(g["w"][idx])[:max(1, len(idx)//2)]]
            pairs.append((rng.choice(hi), rng.choice(lo)))
        graphs.append(dict(g=g, opt=opt, F=F, ei=ei, pairs=np.array(pairs, dtype=np.int64)))
    train = graphs[:N_TRAIN]; test = graphs[N_TRAIN:]
    print(f"  --- 种子{tseed}: 训练 ({N_TRAIN}图 {EPOCHS}ep)...", flush=True)
    m = train_model(train, EPOCHS, tseed)
    rows = []
    with torch.no_grad():
        for k, gd in enumerate(test):
            delta = m(torch.tensor(gd["F"]), torch.tensor(gd["ei"], dtype=torch.int64)).numpy()
            delta = delta / (delta.std() + 1e-8) * gd["g"]["w"].std()
            w, M, opt = gd["g"]["w"], gd["g"]["M"], gd["opt"]
            base_sum = float(w[G.greedy(w, M)].sum())
            lam, sel, total, _ = find_best_lambda(w, delta, M, LAMS)
            assert total >= base_sum - 1e-6, "自动寻优违反底线!"
            ga = 100 * base_sum / opt if opt else float("nan")
            aa = 100 * total / opt if opt else float("nan")
            rows.append([ga, aa, 100*(total/base_sum-1), lam])
    return rows


def main():
    print(f"标准环境(物理参数正确版): {EPOCHS}ep, {N_TRAIN}训{N_TEST}测", flush=True)
    print("UNIT_DIST=25.6/OBS_R=16.5 固定; 只改焦面半径R和星数", flush=True)
    for name, R, ns, desc in ENVS:
        try: run_env(name, R, ns, desc)
        except Exception as e:
            print(f"  环境{name}失败 {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
