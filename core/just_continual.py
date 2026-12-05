#!/usr/bin/env python
"""JUST 真实星系 10 轮 continual training: 每轮 1200训+300测, 轮间继承模型, 每轮清理数据。

设计:
  - 每轮生成新的 1200 训练图 + 300 测试图(不同 pointing 中心, 从全表切片)
  - 每轮训练 EPOCHS_PER_ROUND ep(默认100, 对齐GATv2甜点100~120ep), 轮间继承模型参数+优化器状态
  - 每轮结束存 checkpoint(just_round{round}_ep{N}.pt), 评估并记录精度
  - 每轮训完删除该轮图缓存(全表缓存 .just_catalog_full.npz 保留)
  - 总进度 10轮×100ep=1000ep, 每100ep(=每轮)存一次, 与之前"每1/10进度存"一致
物理: patrol=6mm pitch=10.4mm collision=2mm R=245mm 固定
配方: exact teacher + GATv2 full骨架 + auto_lambda

用法: python just_continual.py
环境变量: N_ROUNDS=10 N_TRAIN=1200 N_TEST=300 EPOCHS_PER_ROUND=100
          R_CUT=99(默认不筛星等,和just_real_graph一致; 设具体值才筛) CACHE_DIR=.just_round_data

修复记录(2026-12-03):
  BUG: 原pick_pointing按 r_app<20.5 筛(我用mr+z反推的视星等, 与文件原始口径不一致),
       只留30%星系 -> 候选节点687(应为~2900), 73%光纤无候选 -> "只改85根"是假象。
  修复: 默认不筛星等(R_CUT=99), 用FITS全部星系, 与just_real_graph.py完全一致。
        取星视场0.6度、建图裁R_FP=245mm 保持不变(与just_real_graph一致, 非bug)。
  修复后候选数应回到~2900, 每纤1.2~1.5, 需改光纤数不再是假象。
"""
import os, sys, time, json, glob, shutil, math, numpy as np, torch
import torch.nn.functional as FN
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import gnn_on_standard_graph as G
import standard_env_correct as S
import arch_retest_exact as A
from auto_lambda import find_best_lambda

N_ROUNDS = int(os.environ.get("N_ROUNDS", 10))
N_TRAIN = int(os.environ.get("N_TRAIN", 1200))
N_TEST = int(os.environ.get("N_TEST", 300))
EPOCHS_PER_ROUND = int(os.environ.get("EPOCHS_PER_ROUND", 100))
R_CUT = float(os.environ.get("R_CUT", 99.0))   # 默认99=不筛星等,用FITS全部星系(对齐just_real_graph)
CACHE_DIR = os.environ.get("CACHE_DIR", ".just_round_data")
CATALOG = ".just_catalog_full.npz"
HISTORY = "just_continual_history.json"
SEED = int(os.environ.get("SEED", 20261203))
# JUST硬件固定
PATROL, PITCH, COLLISION, R_FP = 6.0, 10.4, 2.0, 245.0
MM_PER_DEG = 128e-3 * 3600   # 128 um/角秒 = 460.8 mm/度 (JUST focal scale 7.8 arcsec/mm)
# 注: 旧值285/0.6=475mm/度(=131.9um/角秒)偏高3%, 2026-12-04 按用户给的128um/角秒修正
H0, OM = 67.7, 0.31
C = 299792.458


def lum_dist(z):
    z = np.asarray(z, np.float64)
    zmax = max(float(z.max()), 0.01)
    grid = np.linspace(0, zmax, 2000)
    integ = 1 / np.sqrt(OM*(1+grid)**3 + (1-OM))
    cum = np.zeros_like(grid)
    cum[1:] = np.cumsum((integ[1:]+integ[:-1])/2*np.diff(grid))
    return (1+z)*np.interp(z, grid, C/H0*cum)


def load_catalog():
    if not os.path.exists(CATALOG):
        raise FileNotFoundError(f"全表缓存不存在: {CATALOG}, 请先生成")
    d = np.load(CATALOG)
    print(f"  加载全表 {CATALOG}: {len(d['ra']):,}星系", flush=True)
    # 反推视星等(一次)
    r_app = d['mr'] + 5*np.log10(np.maximum(lum_dist(d['z']), 1e-6)) + 25
    return dict(ra=d['ra'], dec=d['dec'], r_app=r_app, cm=d['cluster_mask'])


def pick_pointing(cat, ra_c, dec_c, r_deg=0.6):
    """从全表取一个pointing内的星系。

    默认不按视星等筛(R_CUT=99), 用FITS全部星系, 与just_real_graph.py完全一致。
    诊断: 原按 r_app<20.5 筛(反推视星等口径与文件原始筛选不一致)只留30%星系,
    导致候选节点从~2900掉到687, 73%光纤无候选, "只改85根"是残缺图的假象。
    仅当用户显式设 R_CUT<99 时才按视星等筛(保留该选项做对照实验)。
    """
    cd = np.cos(np.deg2rad(dec_c))
    dra = (cat['ra']-ra_c)*cd
    ddec = cat['dec']-dec_c
    m = (dra**2+ddec**2 <= r_deg**2)
    if R_CUT < 99:                      # 显式设了才筛, 默认全要
        m = m & (cat['r_app'] < R_CUT)
    return cat['ra'][m], cat['dec'][m], cat['r_app'][m], cat['cm'][m]


def build_graph(ra, dec, r_app, cm, ra_c, dec_c):
    """JUST参数建MWIS图。"""
    cd = np.cos(np.deg2rad(dec_c))
    x = (ra-ra_c)*cd*MM_PER_DEG; y = (dec-dec_c)*MM_PER_DEG
    m = x*x+y*y <= R_FP*R_FP
    xy = np.column_stack([x[m], y[m]]); r_app = r_app[m]; cm = cm[m]
    if len(xy) < 10:
        return None
    flux = 10**(-0.4*(r_app-r_app.min()))
    w_star = 2000 + 3000*(flux/flux.max())
    import just_graph as JG
    fibers = JG.gen_fibers(R_FP, PITCH)
    fc = np.array([[f[0], f[1]] for f in fibers])
    tree = KDTree(xy)
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=PATROL)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s), float(w_star[s])))
    if len(cand) < 10:
        return None
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    w = np.array([c[2] for c in cand], np.float32)
    from collections import defaultdict
    by_s, by_f = defaultdict(list), defaultdict(list)
    for idx, (f, s, _) in enumerate(cand):
        by_s[s].append(idx); by_f[f].append(idx)
    groups = []
    seen_frozen = set()                      # 用 frozenset 判重(无需排序)
    def register(gidx):
        fs = frozenset(gidx)
        if len(fs) > 1 and fs not in seen_frozen:
            seen_frozen.add(fs)
            groups.append(list(fs))
    for s, items in by_s.items(): register(items)
    for f, items in by_f.items(): register(items)
    for s1, s2 in tree.query_pairs(r=COLLISION):
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]: register([i1, i2])
    rr, cc = [], []
    for r, gp in enumerate(groups):
        for u in gp: rr.append(r); cc.append(u)
    Am = coo_matrix((np.ones(len(rr)), (np.asarray(rr), np.asarray(cc))),
                    shape=(len(groups), len(cand))).tocsr()
    M = (Am.T @ Am).tocsr(); M.setdiag(0); M.eliminate_zeros()
    # 精确解当teacher(只取相对pair)
    res = milp(c=-w.astype(np.float64), integrality=np.ones(len(w)),
               bounds=Bounds(0,1), constraints=LinearConstraint(Am,-np.inf,1),
               options={"mip_rel_gap":0.0,"time_limit":30})
    if res.x is None: return None
    y = res.x > 0.5
    sel0 = G.greedy(w, M)
    # pairs: 同纤 最优选中>未选
    rng = np.random.default_rng(int(ra_c*100+dec_c))
    pairs = []
    for f in np.unique(fids):
        idx = np.where(fids == f)[0]
        if len(idx) < 2: continue
        pos, neg = idx[y[idx]], idx[~y[idx]]
        if len(pos) and len(neg):
            pairs.append((rng.choice(pos), rng.choice(neg)))
    if not pairs: return None
    X = torch.tensor(S.features(w, M), dtype=torch.float32)
    coo = M.tocoo()
    ei = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64)
    gl = torch.tensor(A.global_feat(dict(w=w, M=M, fid=fids)), dtype=torch.float32)
    return dict(w=w, fid=fids, sel0=sel0, y=y, opt=float(w@y), X=X, ei=ei, gl=gl,
                pairs=np.array(pairs, np.int64), n=len(w), M=M, A=Am)


def gen_round_data(cat, rnd):
    """生成一轮数据: 每轮用不同seed的pointing中心。不落盘, 训练完直接del释放。"""
    rng = np.random.default_rng(SEED + rnd*7919)
    data = []; t0 = time.time()
    total = N_TRAIN + N_TEST
    for i in range(total):
        # 随机pointing中心: RA在[5,85], Dec在[5,85], 避开边界
        ra_c = rng.uniform(5, 85); dec_c = rng.uniform(5, 85)
        ra, dec, r_app, cm = pick_pointing(cat, ra_c, dec_c)
        g = build_graph(ra, dec, r_app, cm, ra_c, dec_c)
        if g is None: continue
        data.append(g)
        if (i+1) % 200 == 0:
            print(f"    图{i+1}/{total} 用时{(time.time()-t0)/60:.1f}min", flush=True)
    print(f"    轮{rnd}数据 {len(data)}图 (内存) 用时{(time.time()-t0)/60:.1f}min", flush=True)
    return data


def fiber_stars(sel, fid):
    """每根光纤选中的候选索引, 没选为-1。"""
    idx = np.where(sel)[0]
    out = np.full(int(fid.max())+1, -1, dtype=np.int64)
    out[fid[idx]] = idx
    return out


def evaluate(m, test):
    """返回 [贪心%, GNN%, 增益pp, 修正正确率%, 改动数, 改对数]。"""
    rows = []
    with torch.no_grad():
        for gd in test:
            w, y, sel0, fid = gd['w'], gd['y'], gd['sel0'], gd['fid']
            base = float(w[sel0].sum())
            d = m(gd['X'], gd['ei'], gd['gl']).detach().cpu().numpy()
            d = d/(d.std()+1e-8)*w.std()
            Mx = gd['M'] if 'M' in gd else _greedy_M(gd)
            lam, sel, total, _ = find_best_lambda(w, d, Mx, S.LAMS)
            assert total >= base - 1e-6
            # 逐纤修正正确率
            s0s = fiber_stars(sel0, fid)
            sa = fiber_stars(sel, fid)
            ys = fiber_stars(y, fid)
            changed = s0s != sa
            fixed = changed & (s0s != ys) & (sa == ys)
            rate = 100*fixed.sum()/max(changed.sum(), 1)
            rows.append([100*base/gd['opt'], 100*total/gd['opt'],
                         100*(total/base-1), rate, changed.sum(), fixed.sum()])
    return np.array(rows).mean(axis=0)


def _greedy_M(gd):
    from scipy.sparse import coo_matrix
    e = gd['ei'].numpy()
    return coo_matrix((np.ones(e.shape[1],np.float32),(e[0],e[1])),
                      shape=(len(gd['w']),len(gd['w']))).tocsr()


def main():
    # CPU 上 torch 默认线程数=物理核数(本机28核->20线程), 实测比4线程慢3倍
    # (29.6ms/step vs 9.6ms/step), 超线程争抢。4~8线程是小图最优。GPU 不受影响。
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    print("=" * 84, flush=True)
    print(f"  JUST 10轮 continual: 每轮{N_TRAIN}训+{N_TEST}测, {EPOCHS_PER_ROUND}ep/轮", flush=True)
    print(f"  总进度 {N_ROUNDS*EPOCHS_PER_ROUND}ep, 每轮存参+评估+清理数据", flush=True)
    print(f"  硬件固定: patrol={PATROL} pitch={PITCH} collision={COLLISION} R={R_FP}", flush=True)
    print("=" * 84, flush=True)
    cat = load_catalog()
    os.makedirs(CACHE_DIR, exist_ok=True)
    m = A.make_model('full', 6).cuda() if torch.cuda.is_available() else A.make_model('full', 6)
    dev = next(m.parameters()).device
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    t_all = time.time()
    for rnd in range(1, N_ROUNDS+1):
        print(f"\n{'='*84}\n轮 {rnd}/{N_ROUNDS}", flush=True)
        data = gen_round_data(cat, rnd)
        if len(data) < N_TRAIN + N_TEST:
            print(f"  图不足({len(data)}/{N_TRAIN+N_TEST}), 跳过该轮", flush=True); continue
        train, test = data[:N_TRAIN], data[N_TRAIN:]
        # 移到device
        def todev(gd):
            return dict(w=gd['w'], y=gd['y'], sel0=gd['sel0'], fid=gd['fid'],
                        opt=gd['opt'], M=gd['M'],
                        X=gd['X'].to(dev), ei=gd['ei'].to(dev),
                        gl=gd['gl'].to(dev),
                        pairs=torch.tensor(gd['pairs'], dtype=torch.int64, device=dev))
        train = [todev(g) for g in train]; test = [todev(g) for g in test]
        t0 = time.time()
        m.train()
        for ep in range(1, EPOCHS_PER_ROUND+1):
            for gd in train:
                op.zero_grad()
                sc = m(gd['X'], gd['ei'], gd['gl'])
                u, v = gd['pairs'][:,0], gd['pairs'][:,1]
                loss = FN.softplus(0.5-(sc[u]-sc[v])).mean()
                loss.backward(); op.step()
        m.eval()
        stats = evaluate(m, test)
        global_ep = rnd * EPOCHS_PER_ROUND
        ckpt = f"just_round{rnd}_ep{global_ep}.pt"
        torch.save(dict(state_dict=m.state_dict(), optimizer=op.state_dict(),
                        epoch=global_ep, round=rnd,
                        metrics=dict(greedy=float(stats[0]), gnn=float(stats[1]),
                                     gain=float(stats[2]), correct_rate=float(stats[3]),
                                     changed=float(stats[4]), fixed=float(stats[5]),
                                     loss=float(loss.item()))), ckpt)
        history.append(dict(round=rnd, epoch=global_ep, greedy=float(stats[0]),
                            gnn=float(stats[1]), gain=float(stats[2]),
                            correct_rate=float(stats[3]), changed=float(stats[4]),
                            fixed=float(stats[5]),
                            loss=float(loss.item()), n_train=len(train), n_test=len(test)))
        json.dump(history, open(HISTORY,'w'), indent=2)
        print(f"  [保存] {ckpt} 贪心={stats[0]:.4f}% GNN={stats[1]:.4f}% 增益={stats[2]:+.4f}pp "
              f"正确率={stats[3]:.1f}% (改{stats[4]:.0f}/对{stats[5]:.0f}) "
              f"loss={loss.item():.4f} 用时{(time.time()-t0)/60:.1f}min", flush=True)
        # 清理该轮图数据(内存释放)
        n_del = len(train) + len(test)
        del data, train, test
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        import gc; gc.collect()
        print(f"  [清理] 释放本轮{n_del}张图(内存), 保留模型{ckpt}", flush=True)
    print("\n" + "="*84, flush=True)
    print(f"  {'轮':>4} {'ep':>6} {'贪心%':>11} {'GNN%':>11} {'增益':>11} "
          f"{'正确率':>9} {'改动':>7} {'改对':>7} {'loss':>9}", flush=True)
    for h in history:
        print(f"  {h['round']:>4} {h['epoch']:>6} {h['greedy']:>10.4f}% {h['gnn']:>10.4f}% "
              f"{h['gain']:>+10.4f}pp {h['correct_rate']:>8.1f}% {h['changed']:>7.0f} "
              f"{h['fixed']:>7.0f} {h['loss']:>9.4f}", flush=True)
    print(f"  总用时 {(time.time()-t_all)/3600:.1f}小时 | 历史 {HISTORY}", flush=True)
    print("="*84, flush=True)


if __name__ == "__main__":
    import math
    main()
