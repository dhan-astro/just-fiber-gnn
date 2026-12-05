#!/usr/bin/env python
"""JUST 真实模拟星系样本生图 —— 从 lightcone FITS 取一个 pointing 建 MWIS 图。

数据: lightcone_ra_0_90_dec_0_90_rmagcut20.5_cluster_mask(1).fits (1300万星系)
  ra/dec(度), mr(绝对r星等), gr(颜色), z(红移), type, cluster_mask
JUST硬件(用户参数+论文): patrol=6mm, pitch=10.4mm, collision=2mm, 焦面有效半径245mm,
  FoV=1.2度, 比例尺7.8 arcsec/mm

流程:
  1. 选一个指向中心(ra_c,dec_c), 取视场半径内的星系(小角度近似 gnomonic)
  2. 天球偏移(度) -> 焦面坐标(mm): 比例尺 128 um/角秒 = 460.8 mm/度
     (论文 focal scale 7.8 arcsec/mm 的精确值 1/0.128=7.8125 arcsec/mm)
     即 x_mm = (ra-ra_c)*cos(dec_c)*460.8, y_mm=(dec-dec_c)*460.8
  3. 星等->权重: 越亮权重越高. w = 10^(-0.4*mr) 归一化, 或按星等排名
  4. 建MWIS图: 候选=每纤patrol6mm内星系; 冲突=目标独占+光纤独占+机械碰撞(星距<2mm)
  5. 权重贪心 + HiGHS 精确解对照

用法: python just_real_graph.py [ra_c] [dec_c] [fov_radius_deg]
      python just_real_graph.py 45 45 0.6
环境变量: CACHE=1(缓存该pointing的星系到.npz)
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


def load_pointing(ra_c, dec_c, r_deg, cache=True):
    """从FITS取一个pointing内的星系, 返回(ra,dec,mr,gr,z,cm)数组。"""
    tag = f".just_pointing_{ra_c}_{dec_c}_{r_deg}.npz"
    if cache and os.path.exists(tag):
        d = np.load(tag)
        print(f"  加载缓存 {tag}: {len(d['ra']):,}星系", flush=True)
        return d['ra'], d['dec'], d['mr'], d['gr'], d['z'], d['cm']
    import fitsio
    t0 = time.time()
    f = fitsio.FITS(FITS); h = f[1]
    ra = h.read_column('ra'); dec = h.read_column('dec')
    mr = h.read_column('mr'); gr = h.read_column('gr')
    z = h.read_column('z'); cm = h.read_column('cluster_mask')
    f.close()
    print(f"  FITS读取1300万行用时{time.time()-t0:.1f}s", flush=True)
    # 小角度近似: dRA*cos(dec) 和 dDec 构成切平面
    cd = math.cos(math.radians(dec_c))
    dra = (ra - ra_c) * cd
    ddec = dec - dec_c
    rad = np.sqrt(dra**2 + ddec**2)
    m = rad <= r_deg
    out = (ra[m], dec[m], mr[m], gr[m], z[m], cm[m].astype(np.int8))
    print(f"  视场(RA={ra_c},Dec={dec_c},r={r_deg}°)内 {m.sum():,} 星系", flush=True)
    if cache:
        np.savez_compressed(tag, ra=out[0], dec=out[1], mr=out[2],
                            gr=out[3], z=out[4], cm=out[5])
        print(f"  缓存写入 {tag}", flush=True)
    return out


def build_graph(ra, dec, mr, gr, z, cm, ra_c, dec_c,
                patrol=6.0, pitch=10.4, collision=2.0, R=245.0):
    """真实星系 -> JUST MWIS 图。"""
    t0 = time.time()
    cd = math.cos(math.radians(dec_c))
    x = (ra - ra_c) * cd * MM_PER_DEG
    y = (dec - dec_c) * MM_PER_DEG
    xy = np.column_stack([x, y])
    # 只保留焦面内的星
    in_fp = x*x + y*y <= R*R
    xy = xy[in_fp]; mr = mr[in_fp]; gr = gr[in_fp]; z = z[in_fp]; cm = cm[in_fp]
    print(f"  焦面内星系 {len(xy):,}  投影用时{time.time()-t0:.1f}s", flush=True)
    # 权重: 星等越亮(数值越小)权重越高. 用 10^(-0.4*mr) 相对亮度, 缩放到2000~5000量级
    flux = 10 ** (-0.4 * (mr - mr.min()))
    w_star = 2000 + 3000 * (flux / flux.max())
    # 光纤: 六角排布
    fibers = J.gen_fibers(R, pitch)
    fc = np.array([[f[0], f[1]] for f in fibers])
    print(f"  光纤数={len(fibers)}", flush=True)
    # 候选: 每纤patrol内星
    tree = KDTree(xy)
    cand = []
    for i, nbrs in enumerate(tree.query_ball_point(fc, r=patrol)):
        for s in nbrs:
            cand.append((fibers[i][2], int(s), float(w_star[s])))
    if not cand:
        raise ValueError("无候选! patrol太小或星太少")
    fids = np.array([c[0] for c in cand], np.int32)
    cids = np.array([c[1] for c in cand], np.int32)
    w = np.array([c[2] for c in cand], np.float32)
    print(f"  候选节点={len(cand):,}  每纤候选={len(cand)/len(fibers):.1f}", flush=True)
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
    for s, items in by_s.items(): register(items)       # 目标独占
    for f, items in by_f.items(): register(items)       # 光纤独占
    # 机械碰撞: 两纤指向的星距<collision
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
    print(f"  冲突边={M.nnz//2:,}  建图用时{time.time()-t0:.1f}s", flush=True)
    return dict(w=w, fid=fids, cids=cids, A=A, M=M, n=len(cand),
                n_fiber=len(fibers), xy=xy, mr=mr, cm=cm)


def main():
    ra_c = float(sys.argv[1]) if len(sys.argv) > 1 else 45.0
    dec_c = float(sys.argv[2]) if len(sys.argv) > 2 else 45.0
    r_deg = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
    print("=" * 76, flush=True)
    print(f"  JUST 真实星系生图: pointing=(RA{ra_c}, Dec{dec_c}), FoV半径={r_deg}°", flush=True)
    print(f"  硬件: patrol=6mm pitch=10.4mm collision=2mm 焦面R=245mm", flush=True)
    print("=" * 76, flush=True)
    ra, dec, mr, gr, z, cm = load_pointing(ra_c, dec_c, r_deg)
    g = build_graph(ra, dec, mr, gr, z, cm, ra_c, dec_c)
    sel0 = G.greedy(g["w"], g["M"])
    gw = float(g["w"][sel0].sum())
    print(f"  权重贪心 Σw={gw:,.0f}", flush=True)
    t1 = time.time()
    res = milp(c=-g["w"].astype(np.float64), integrality=np.ones(len(g["w"])),
               bounds=Bounds(0, 1), constraints=LinearConstraint(g["A"], -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": 180})
    if res.x is not None:
        y = res.x > 0.5
        opt = float(g["w"] @ y)
        print(f"  HiGHS opt={opt:,.0f} 用时{time.time()-t1:.1f}s", flush=True)
        print(f"  >>> 权重贪心精度 = {100*gw/opt:.4f}%  (gap={100*(1-gw/opt):.4f}%)", flush=True)
        print(f"      最优解选中 {y.sum()} 根光纤 / 共 {g['n_fiber']}", flush=True)
    else:
        print("  HiGHS超时", flush=True)


if __name__ == "__main__":
    main()
