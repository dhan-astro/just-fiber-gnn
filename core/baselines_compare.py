#!/usr/bin/env python
"""统一基线对比: Random / Greedy / Flow / GA / SA / GNN 在 JUST 真实星系图上同台竞技。

图来源: JUST lightcone FITS 模拟星系样本(不再用 LAMOST)。
物理参数固定: patrol=6mm pitch=10.4mm collision=2mm 焦面R=245mm FoV=0.6度。
六种方法:
  0. Random   随机分配(领域标准 lower bound, 与权重无关)
  1. Greedy   按权重降序贪心 (O(n log n))
  2. Flow     MWIS 的 LP/网络流松弛 (scipy.linprog + 取整)
  3. GA       遗传算法: 染色体=每纤选哪个候选, 贪心扰动2%起点
  4. SA       模拟退火: 引导式 k-for-1 联合翻转 + Metropolis
  5. GNN      本仓库方法: exact teacher + full骨架 + auto_lambda

精度分母 = HiGHS 精确解 opt (离线算一次, 只作评估, 不进任何方法)。
用法: python baselines_compare.py
环境变量: N_TEST=3 EPOCHS=70 N_TRAIN=3 GA_POP=40 GA_GEN=60 SA_ITER=8000
"""
import os, sys, time, math, random, numpy as np, torch
from collections import defaultdict

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import gnn_on_standard_graph as G
import arch_retest_exact as A          # 仅用 make_model / global_feat (网络结构)
import just_continual as JC            # JUST 生图 + 特征 + pairs
from auto_lambda import find_best_lambda

N_TEST = int(os.environ.get("N_TEST", 3))
EPOCHS = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
GA_POP = int(os.environ.get("GA_POP", 40))
GA_GEN = int(os.environ.get("GA_GEN", 60))
SA_ITER = int(os.environ.get("SA_ITER", 8000))
SEED = JC.SEED
LAMS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 3, 5, 8, 12, 20, 35, 50]

# JUST 的三个天区(不同密度: 星系团/非团/半团), 都用同一套硬件参数
ENVS = [
    ("JUST_团中心", 45.0, 45.0, "星系团密集区 RA45/Dec45"),
    ("JUST_非团",   60.0, 30.0, "非星系团区 RA60/Dec30"),
    ("JUST_半团",   30.0, 60.0, "半星系团区 RA30/Dec60"),
]


# ============ 通用: 从染色体(每纤选中的候选索引 or -1)构造合法解并算权重 ============
def chromo_to_sel(choice, fid, M, w):
    """染色体解码: choice[f] = 该纤选中的候选索引, -1=不选。
    按染色体指定的选择逐个放入, 冲突时保留先放的(按染色体顺序, 而非按权重重排)。
    —— 关键: 不按权重重排, 否则染色体失效、结果恒等于贪心。
    """
    sel = np.zeros(len(w), dtype=bool)
    for ci in choice:
        if ci < 0 or sel[ci]:
            continue
        nb = M.indices[M.indptr[ci]:M.indptr[ci+1]]
        if not sel[nb].any():
            sel[ci] = True
    return sel


def fiber_choices(fid):
    """返回 {fiber_id: [候选节点索引]}。"""
    by_f = defaultdict(list)
    for i, f in enumerate(fid):
        by_f[int(f)].append(i)
    return by_f


# ============ 基线 0: Random (随机分配, 领域论文的标准 lower bound) ============
def solve_random(w, M, fid, seed=0):
    """随机分配: 打乱全部候选顺序, 不冲突则选。与权重无关, 作为最基础的 lower bound。

    领域对照: DESI fiberassign 用"随机子优先级"贪心(Saunders 2014 等),
    这里的纯随机是其进一步退化版, 只用于展示"完全不用信息"时的表现。
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(w))
    sel = np.zeros(len(w), dtype=bool)
    for u in order:
        nb = M.indices[M.indptr[u]:M.indptr[u+1]]
        if not sel[nb].any():
            sel[u] = True
    return sel


# ============ 基线 1: Greedy ============
def solve_greedy(w, M, sel0=None):
    return G.greedy(w, M) if sel0 is None else sel0, 0.0


# ============ 基线 2: Network-flow / LP relaxation ============
def solve_flow(w, M, A, sel0):
    """MWIS 的 LP 松弛(network-flow relaxation): 解 x∈[0,1] 后按 x 排序取整。

    x 是 LP 给出的"进入最优解的可能性", 含全局竞争信息, 与纯权重 w 不同。
    按 x 降序做优先级贪心消冲突 —— 这是 LP rounding 的标准做法, 不再混权重,
    也不再"退回贪心"(否则基线退化为贪心, 失去对比意义)。
    """
    from scipy.optimize import linprog
    from scipy.sparse import csc_matrix
    res = linprog(c=-w.astype(np.float64), A_ub=csc_matrix(A),
                  b_ub=np.ones(A.shape[0]), bounds=(0, 1), method='highs')
    if res.x is None:
        return sel0
    x = res.x
    order = np.argsort(-x)                 # 按 LP 分数, 不是 x*w
    keep = np.zeros(len(w), dtype=bool)
    for i in order:
        if x[i] < 1e-6:
            break
        nb = M.indices[M.indptr[i]:M.indptr[i+1]]
        if not keep[nb].any():
            keep[i] = True
    return keep


# ============ 基线 3: 遗传算法 GA ============
def solve_ga(w, M, fid, sel0, pop=GA_POP, gen=GA_GEN, seed=0):
    """遗传算法: 染色体=每纤选哪个候选; 贪心解作精英种子 + 引导式变异。

    关键: 变异时对该纤的候选按 (候选权重 - 它阻塞的已选点权重) 排序,
    优先选能"净赚"的候选 —— 这才是针对 MWIS 的有效变异算子。
    """
    rng = np.random.default_rng(seed)
    by_f = fiber_choices(fid)
    fibers = sorted(by_f.keys())
    n_f = len(fibers)

    def fitness(chromo):
        sel = chromo_to_sel(chromo, fid, M, w)
        return float(w[sel].sum()), sel

    def guided_mutate(chromo, fi):
        """引导式变异: 对该纤候选按净收益排序, 概率选更优的。"""
        cand = by_f[fibers[fi]]
        if len(cand) < 2:
            return chromo[fi]
        scores = []
        for ci in cand:
            nb = M.indices[M.indptr[ci]:M.indptr[ci+1]]
            net = w[ci] - w[nb].sum() * 0.3    # 轻惩罚阻塞
            scores.append(float(net))
        scores = np.array(scores)
        prob = np.exp((scores - scores.max()) / max(w.std(), 1e-6))
        prob /= prob.sum()
        return cand[rng.choice(len(cand), p=prob)]

    # 起点=贪心解打乱15%纤的标准元启发式初始化(既非纯贪心锁死, 也非纯随机爬不上来)
    chromo_g = np.full(n_f, -1, dtype=np.int32)
    for fi, f in enumerate(fibers):
        cand = by_f[f]
        picked = np.where(sel0[cand])[0]
        if len(picked): chromo_g[fi] = cand[picked[0]]
    pop_c = []
    for k in range(pop):
        c = chromo_g.copy()
        mut = rng.random(n_f) < 0.02
        for fi in np.where(mut)[0]:
            cand = by_f[fibers[fi]]
            c[fi] = cand[rng.integers(len(cand))]
        pop_c.append(c)
    fit = [fitness(c)[0] for c in pop_c]
    fit = np.array(fit)
    best, best_sel = fit.max(), fitness(pop_c[int(fit.argmax())])[1]

    for g in range(gen):
        idx = rng.integers(0, pop, (2, 2*pop))
        parents = [pop_c[i] if fit[i] >= fit[j] else pop_c[j] for i, j in idx.T]
        nxt = [pop_c[int(fit.argmax())].copy()]   # 精英保留
        for k in range(pop - 1):
            a, b = parents[2*k], parents[2*k+1]
            c = a.copy()
            mask = rng.random(n_f) < 0.4
            c[mask] = b[mask]
            mut = rng.random(n_f) < 0.04
            for fi in np.where(mut)[0]:
                c[fi] = guided_mutate(c, fi)
            nxt.append(c)
        pop_c = nxt
        fit = np.array([fitness(c)[0] for c in pop_c])
        gi = int(fit.argmax())
        if fit[gi] > best:
            best = fit[gi]
            best_sel = fitness(pop_c[gi])[1]
    return best_sel, best

# ============ 基线 4: 模拟退火 SA ============
def solve_sa(w, M, fid, sel0, n_iter=SA_ITER, seed=0, T0=None, T1=1.0):
    """模拟退火: 从贪心解出发, 引导式 k-for-1 联合翻转 + Metropolis 接受。

    邻域设计: 随机挑一个"被已选点阻塞的高权未选候选 u", 撤销与 u 冲突的
    已选点(1~k个), 补入 u。这个联合动作能跨过单步亏损的壁垒(贪心已是1-swap
    局部最优, 单纯换点永远不赚)。温度从高到低退火, 允许暂时接受劣解。
    """
    rng = np.random.default_rng(seed)
    # 起点=贪心解打乱15%纤(标准元启发式: 强初始化+扰动跳出局部最优)
    sel = sel0.copy()
    by_f = fiber_choices(fid)
    fibers = sorted(by_f.keys())
    for f in fibers:
        if rng.random() < 0.02:
            cand = by_f[f]
            for ci in np.where(sel[cand])[0]: sel[cand[ci]] = False
            pick = cand[rng.integers(len(cand))]
            nb = M.indices[M.indptr[pick]:M.indptr[pick+1]]
            if not sel[nb].any(): sel[pick] = True
    cur = float(w[sel].sum())
    best, best_sel = cur, sel.copy()
    if T0 is None:
        T0 = float(w.max()) * 0.15
    n = len(w)
    for it in range(n_iter):
        T = T0 * (T1 / T0) ** (it / max(n_iter - 1, 1))
        # 找被阻塞的未选候选: 邻居中有已选点、且权重较高
        blocked = []
        sample = rng.choice(n, size=min(n, 512), replace=False)   # 采样加速
        for u in sample:
            if sel[u]:
                continue
            nb = M.indices[M.indptr[u]:M.indptr[u+1]]
            occupied = [j for j in nb if sel[j]]
            if occupied:
                blocked.append((u, occupied))
        if not blocked:
            break
        # 优先选权重高的被阻塞点(引导式)
        blocked.sort(key=lambda t: -w[t[0]])
        pick_pool = blocked[:min(len(blocked), 32)]
        u, occupied = pick_pool[rng.integers(len(pick_pool))]
        removed_w = sum(float(w[j]) for j in occupied)
        for j in occupied:
            sel[j] = False
        sel[u] = True
        new = float(w[sel].sum())
        delta = new - cur
        if delta >= 0 or rng.random() < math.exp(delta / max(T, 1e-9)):
            cur = new
            if cur > best:
                best, best_sel = cur, sel.copy()
        else:
            for j in occupied:
                sel[j] = True
            sel[u] = False
    return best_sel, best

# ============ JUST 数据构建 ============
def build_just_data(cat, seed):
    """从 JUST 全表切 N_TRAIN+N_TEST 个随机 pointing, 建图+特征+pairs。"""
    rng = np.random.default_rng(seed)
    data = []
    for i in range(N_TRAIN + N_TEST):
        ra_c = rng.uniform(5, 85); dec_c = rng.uniform(5, 85)
        ra, dec, r_app, cm = JC.pick_pointing(cat, ra_c, dec_c)
        g = JC.build_graph(ra, dec, r_app, cm, ra_c, dec_c)
        if g is not None:
            data.append(g)
    return data


def train_gnn(train, tseed):
    """训练 full 骨架 GNN(exact teacher pairwise hinge), 复用 arch_retest_exact 的网络结构。"""
    torch.manual_seed(tseed); np.random.seed(tseed)
    m = A.make_model('full', train[0]['X'].shape[1])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = m.to(dev)
    D = [dict(X=gd['X'].to(dev), ei=gd['ei'].to(dev), gl=gd['gl'].to(dev),
              pairs=torch.tensor(gd['pairs'], dtype=torch.int64, device=dev)) for gd in train]
    m.train()
    for ep in range(EPOCHS):
        for gd in D:
            op.zero_grad()
            sc = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            loss = torch.nn.functional.softplus(0.5 - (sc[u] - sc[v])).mean()
            loss.backward(); op.step()
    m.eval()
    return m, dev


# ============ 主流程 ============
def run_env(name, ra_c, dec_c, desc, cat):
    t0 = time.time()
    print(f"\n  环境 {name}: {desc}", flush=True)
    data = build_just_data(cat, SEED + int(ra_c*100 + dec_c))
    if len(data) < N_TRAIN + 1:
        print(f"  图不足({len(data)}), 跳过", flush=True); return
    train, test = data[:N_TRAIN], data[N_TRAIN:]
    n_mean = np.mean([gd['n'] for gd in data])
    print(f"  生成{len(data)}图, 平均候选节点={n_mean:.0f}, 训练{N_TRAIN}测{len(test)}", flush=True)
    m, dev = train_gnn(train, SEED)
    rows = []
    with torch.no_grad():
        for gd in test:
            w, M, opt = gd['w'], gd['M'], gd['opt']
            fid, A_mat, sel0 = gd['fid'], gd['A'], gd['sel0']
            gacc = 100 * float(w[sel0].sum()) / opt
            rec = {'greedy': gacc}

            t = time.time()
            sel_r = solve_random(w, M, fid, seed=SEED+len(rows))
            rec['random'] = 100 * float(w[sel_r].sum()) / opt; rec['t_random'] = time.time()-t

            t = time.time()
            sel_f = solve_flow(w, M, A_mat, sel0)
            rec['flow'] = 100 * float(w[sel_f].sum()) / opt; rec['t_flow'] = time.time()-t

            t = time.time()
            sel_ga, _ = solve_ga(w, M, fid, sel0)
            rec['ga'] = 100 * float(w[sel_ga].sum()) / opt; rec['t_ga'] = time.time()-t

            t = time.time()
            sel_sa, _ = solve_sa(w, M, fid, sel0)
            rec['sa'] = 100 * float(w[sel_sa].sum()) / opt; rec['t_sa'] = time.time()-t

            t = time.time()
            d = m(gd['X'].to(dev), gd['ei'].to(dev), gd['gl'].to(dev)).cpu().numpy()
            d = d / (d.std() + 1e-8) * w.std()
            lam, sel_gnn, total, _ = find_best_lambda(w, d, M, LAMS)
            rec['gnn'] = 100 * total / opt; rec['t_gnn'] = time.time()-t
            rec['lam'] = lam
            rows.append(rec)
            print(f"    图: random={rec['random']:.4f}% greedy={gacc:.4f}% flow={rec['flow']:.4f}% "
                  f"GA={rec['ga']:.4f}% SA={rec['sa']:.4f}% GNN={rec['gnn']:.4f}%", flush=True)

    print(f"\n  {'='*80}")
    print(f"  环境 {name} 汇总 ({len(rows)}张测试图):")
    print(f"  {'方法':<12}{'精度%':>12}{'增益pp':>12}{'时间s':>12}")
    base = np.mean([r['greedy'] for r in rows])
    for k, nm in [('random','Random'),('greedy','Greedy'),('flow','Flow'),('ga','GA'),('sa','SA'),('gnn','GNN')]:
        vals = np.array([r[k] for r in rows])
        tkey = {'random':'t_random','greedy':None,'flow':'t_flow','ga':'t_ga','sa':'t_sa','gnn':'t_gnn'}[k]
        tm = np.mean([r[tkey] for r in rows]) if tkey else 0.0
        print(f"  {nm:<12}{vals.mean():>12.4f}{vals.mean()-base:>+12.4f}{tm:>12.3f}")
    lam = np.mean([r['lam'] for r in rows])
    print(f"  GNN甜点λ≈{lam:.2f}  用时{time.time()-t0:.0f}s", flush=True)


def main():
    print("=" * 88)
    print("  统一基线对比 (JUST 真实星系图): Greedy / Flow / GA / SA / GNN")
    print(f"  测试图={N_TEST}  GNN={EPOCHS}ep(full骨架,exact teacher)  GA={GA_POP}x{GA_GEN}  SA={SA_ITER}步")
    print("  硬件: patrol=6mm pitch=10.4mm collision=2mm R=245mm (JUST固定)")
    print("=" * 88)
    cat = JC.load_catalog()
    for name, ra_c, dec_c, desc in ENVS:
        run_env(name, ra_c, dec_c, desc, cat)


if __name__ == "__main__":
    main()
