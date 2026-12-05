#!/usr/bin/env python
"""JUST 真实星系生图 —— 支持指定视星等截断 r<21.8。

关键: FITS 文件虽名为 rmagcut20.5, 但实际1300万行里由 mr+z 反推的视星等
      分布到 r_app=22.5, r>20.5 的占70% -> 可以按更深截断重新筛。
      反推公式: m_app = M_abs + 5*log10(d_L[Mpc]) + 25 (Planck H0=67.7, Om=0.31)

用法: python just_magcut.py [ra_c dec_c fov_deg r_cut]
      python just_magcut.py 45 45 0.6 21.8
环境变量: H0=67.7 OM=0.31 CACHE=1
"""
import os, sys, math, time, numpy as np
from scipy.spatial import KDTree
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import gnn_on_standard_graph as G
import just_graph as J

FITS = r"D:\BaiduNetdiskDownload\lightcone_ra_0_90_dec_0_90_rmagcut20.5_cluster_mask(1).fits"
MM_PER_DEG = 128e-3 * 3600   # 128 um/角秒 = 460.8 mm/度 (JUST focal scale 7.8 arcsec/mm)
# 注: 旧值285/0.6=475mm/度(=131.9um/角秒)偏高3%, 2026-12-04 按用户给的128um/角秒修正
H0 = float(os.environ.get("H0", 67.7))
OM = float(os.environ.get("OM", 0.31))
OL = 1.0 - OM
C = 299792.458


def luminosity_distance(z):
    """光度距离(Mpc), 梯形积分。z数组向量化按行积分。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty(len(z))
    # 用统一的z网格做累积积分, 再插值到各星系的z
    zmax = max(z.max(), 0.01)
    grid = np.linspace(0, zmax, 2000)
    integ = 1.0 / np.sqrt(OM * (1 + grid)**3 + OL)
    cum = np.zeros_like(grid)
    cum[1:] = np.cumsum((integ[1:] + integ[:-1]) / 2 * np.diff(grid))
    DC_grid = C / H0 * cum
    DC = np.interp(z, grid, DC_grid)
    return (1 + z) * DC


def load_pointing(ra_c, dec_c, r_deg, r_cut, cache=True):
    """从FITS取pointing内星系, 反推视星等并按r<r_cut筛选。"""
    tag = f".just_mag_{ra_c}_{dec_c}_{r_deg}_{r_cut}.npz"
    if cache and os.path.exists(tag):
        d = np.load(tag)
        print(f"  加载缓存 {tag}: {len(d['ra']):,}星系 (r<{r_cut})", flush=True)
        return d['ra'], d['dec'], d['r_app'], d['mr'], d['cm']
    import fitsio
    t0 = time.time()
    f = fitsio.FITS(FITS); h = f[1]
    ra = h.read_column('ra'); dec = h.read_column('dec')
    mr = h.read_column('mr'); z = h.read_column('z')
    cm = h.read_column('cluster_mask')
    f.close()
    print(f"  FITS读取1300万行用时{time.time()-t0:.1f}s", flush=True)
    # 视星等反推
    t0 = time.time()
    dl = luminosity_distance(z)
    r_app = mr + 5 * np.log10(np.maximum(dl, 1e-6)) + 25
    print(f"  视星等反推用时{time.time()-t0:.1f}s, r_app范围[{r_app.min():.1f},{r_app.max():.1f}]", flush=True)
    # 视场筛选
    cd = math.cos(math.radians(dec_c))
    dra = (ra - ra_c) * cd
    ddec = dec - dec_c
    rad = np.sqrt(dra**2 + ddec**2)
    m = (rad <= r_deg) & (r_app < r_cut)
    print(f"  视场r<{r_deg}° 且 r_app<{r_cut}: {m.sum():,}星系", flush=True)
    out = (ra[m], dec[m], r_app[m], mr[m], cm[m].astype(np.int8))
    if cache:
        np.savez_compressed(tag, ra=out[0], dec=out[1], r_app=out[2], mr=out[3], cm=out[4])
        print(f"  缓存写入 {tag}", flush=True)
    return out


def build_graph(ra, dec, r_app, mr, cm, ra_c, dec_c,
                patrol=6.0, pitch=10.4, collision=2.0, R=245.0):
    """按JUST硬件建MWIS图。权重由视星等决定(越亮权重越高)。"""
    t0 = time.time()
    cd = math.cos(math.radians(dec_c))
    x = (ra - ra_c) * cd * MM_PER_DEG
    y = (dec - dec_c) * MM_PER_DEG
    in_fp = x*x + y*y <= R*R
    xy = np.column_stack([x[in_fp], y[in_fp]])
    r_app = r_app[in_fp]; cm = cm[in_fp]
    print(f"  焦面内星系 {len(xy):,}", flush=True)
    # 权重: 星等越亮(数值越小)权重越高, 用流量 10^(-0.4*r) 归一化到2000~5000
    flux = 10 ** (-0.4 * (r_app - r_app.min()))
    w_star = 2000 + 3000 * (flux / flux.max())
    fibers = J.gen_fibers(R, pitch)
    fc = np.array([[f[0], f[1]] for f in fibers])
    tree = KDTree(xy)
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=patrol)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s), float(w_star[s])))
    if not cand:
        raise ValueError("无候选!")
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    w = np.array([c[2] for c in cand], np.float32)
    print(f"  光纤={len(fibers)} 候选节点={len(cand):,} 每纤候选={len(cand)/len(fibers):.1f}", flush=True)
    # 冲突组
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
    for s1, s2 in tree.query_pairs(r=collision):
        for i1 in by_s.get(int(s1), []):
            for i2 in by_s.get(int(s2), []):
                if cand[i1][0] != cand[i2][0]:
                    register([i1, i2])
    rr, cc = [], []
    for r, gp in enumerate(groups):
        for u in gp:
            rr.append(r); cc.append(u)
    A = coo_matrix((np.ones(len(rr)), (np.asarray(rr), np.asarray(cc))),
                   shape=(len(groups), len(cand))).tocsr()
    M = (A.T @ A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    print(f"  冲突边={M.nnz//2:,} 建图用时{time.time()-t0:.1f}s", flush=True)
    return dict(w=w, fid=fids, cids=cids, A=A, M=M, n=len(cand),
                n_fiber=len(fibers), xy=xy, r_app=r_app, cm=cm)


def main():
    ra_c = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
    dec_c = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
    r_deg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
    r_cut = float(sys.argv[4]) if len(sys.argv) > 4 else 21.8
    print("=" * 76, flush=True)
    print(f"  JUST真实生图: pointing=({ra_c},{dec_c}) FoV半径={r_deg}° 星等截断 r<{r_cut}", flush=True)
    print(f"  硬件: patrol=6mm pitch=10.4mm collision=2mm 焦面R=245mm", flush=True)
    print("=" * 76, flush=True)
    ra, dec, r_app, mr, cm = load_pointing(ra_c, dec_c, r_deg, r_cut)
    g = build_graph(ra, dec, r_app, mr, cm, ra_c, dec_c)
    sel0 = G.greedy(g["w"], g["M"])
    gw = float(g["w"][sel0].sum())
    t1 = time.time()
    res = milp(c=-g["w"].astype(np.float64), integrality=np.ones(len(g["w"])),
               bounds=Bounds(0, 1), constraints=LinearConstraint(g["A"], -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 180})
    if res.x is not None:
        opt = float(g["w"] @ (res.x > 0.5))
        print(f"  权重贪心={gw:,.0f} HiGHS={opt:,.0f} ({time.time()-t1:.1f}s)", flush=True)
        print(f"  >>> 贪心精度={100*gw/opt:.4f}%  gap={100*(1-gw/opt):.4f}%", flush=True)
    else:
        print("  HiGHS超时", flush=True)


if __name__ == "__main__":
    main()
