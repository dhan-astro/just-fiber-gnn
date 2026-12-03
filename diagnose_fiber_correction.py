#!/usr/bin/env python
"""诊断: 4000光纤环境A上, GNN打分后有多少光纤被"修正成最优解"。

对同一张图算三个解:
  S0 = 权重贪心
  SA = GNN打分 + auto_lambda自动寻优
  S* = HiGHS精确最优解 (只作评估参照, 不训练)
逐纤对比 (每纤最多选1星):
  - 改变(changed): S0 != SA
  - 纠错(fixed):   S0选错且SA选中了S*在该纤的星  <- 用户问的"修正成最优"
  - 改坏(broken):  S0选中了S*的星, SA把它换掉了
  - 仍错(still):   改了但SA仍不等于S*
  - 一直对/一直错: 没改的那些

物理参数严格按 standard_env_correct.py: UNIT_DIST=25.6/OBS_R=16.5固定, R=875, 14600星。
环境变量: EPOCHS=70 N_TRAIN=3 N_TEST=3 TSEED=0
"""
import os, sys, numpy as np, torch
from scipy.optimize import milp, Bounds, LinearConstraint

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import standard_env_correct as S
import gnn_on_standard_graph as G
from auto_lambda import find_best_lambda

EPOCHS  = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
N_TEST  = int(os.environ.get("N_TEST", 3))
TSEED   = int(os.environ.get("TSEED", 0))


def exact_vec(w, A, tl=180):
    """返回 (目标值, 0/1解向量); 超时返回 (None,None)。"""
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A, -np.inf, 1),
               options={"mip_rel_gap": 0.0, "time_limit": tl})
    if res.x is None:
        return None, None
    y = (res.x > 0.5)
    return float(w @ y), y


def fiber_stars(sel, fid):
    """每根光纤选中的候选索引; 没选为 -1。"""
    nf = int(fid.max()) + 1
    out = np.full(nf, -1, dtype=np.int64)
    idx = np.where(sel)[0]
    out[fid[idx]] = idx
    return out


def build_graphs(R, n_stars):
    graphs = []
    for i in range(N_TRAIN + N_TEST):
        g = S.gen_graph(S.SEED + 1000 + i * 37, R, n_stars)
        opt, y = exact_vec(g["w"], g["A"])
        F = S.features(g["w"], g["M"])
        coo = g["M"].tocoo()
        ei = np.vstack([coo.row, coo.col]).astype(np.int64)
        pairs = []
        rng = np.random.default_rng(S.SEED + i)
        for f in np.unique(g["fid"]):
            idx = np.where(g["fid"] == f)[0]
            if len(idx) < 2:
                continue
            hi = idx[np.argsort(-g["w"][idx])[:max(1, len(idx) // 2)]]
            lo = idx[np.argsort(g["w"][idx])[:max(1, len(idx) // 2)]]
            pairs.append((rng.choice(hi), rng.choice(lo)))
        graphs.append(dict(g=g, opt=opt, y=y, F=F, ei=ei,
                           pairs=np.array(pairs, dtype=np.int64)))
        tag = "train" if i < N_TRAIN else "test"
        print(f"  [{tag}] 图{i+1}: n={g['n']} 光纤={g['n_fiber']} "
              f"每纤候选={g['cand_per_fiber']:.1f} opt={'超时' if opt is None else f'{opt:.0f}'}",
              flush=True)
    return graphs


def main():
    name, R, n_stars, desc = S.ENVS[0]   # 环境A: 4000光纤
    print("=" * 70, flush=True)
    print(f"环境 {name}: {desc}", flush=True)
    print(f"物理: R={R} UNIT_DIST=25.6(固定) OBS_R=16.5(固定) COLLISION=6 星={n_stars}", flush=True)
    print(f"配置: {EPOCHS}ep {N_TRAIN}训{N_TEST}测 tseed={TSEED}  λ候选到50", flush=True)
    graphs = build_graphs(R, n_stars)

    m = S.train_model(graphs[:N_TRAIN], EPOCHS, TSEED)
    tot = np.zeros(6)
    tot_w = 0.0
    tot_fiber = 0
    n_test = 0
    with torch.no_grad():
        for k, gd in enumerate(graphs[N_TRAIN:]):
            delta = m(torch.tensor(gd["F"]), torch.tensor(gd["ei"], dtype=torch.int64)).numpy()
            delta = delta / (delta.std() + 1e-8) * gd["g"]["w"].std()
            w, M, y, fid = gd["g"]["w"], gd["g"]["M"], gd["y"], gd["g"]["fid"]
            if y is None:
                print(f"  测试图{k+1} 精确解超时, 跳过", flush=True)
                continue
            sel0 = G.greedy(w, M)
            lam, selA, total, _ = find_best_lambda(w, delta, M, S.LAMS)
            s0 = fiber_stars(sel0, fid)
            sa = fiber_stars(selA, fid)
            ys = fiber_stars(y, fid)
            nf = len(s0)

            changed = s0 != sa
            s0_ok = (s0 == ys)
            sa_ok = (sa == ys)
            fixed  = (~s0_ok) & sa_ok        # S0错 -> SA对
            broken = s0_ok & (~sa_ok)        # S0对 -> SA错
            still  = changed & (~s0_ok) & (~sa_ok)
            stay_ok  = (~changed) & s0_ok
            stay_bad = (~changed) & (~s0_ok)

            cnt = np.array([changed.sum(), fixed.sum(), broken.sum(),
                            still.sum(), stay_ok.sum(), stay_bad.sum()])
            tot += cnt
            tot_fiber += nf
            n_test += 1
            # 被改光纤的权重变化(只统计两边都选了星)
            both = changed & (s0 >= 0) & (sa >= 0)
            dw = (w[sa[both]] - w[s0[both]]).sum()
            tot_w += dw

            gacc = 100 * w[sel0].sum() / gd["opt"]
            aacc = 100 * total / gd["opt"]
            print(f"\n  测试图{k+1}: 光纤={nf} λ={lam} "
                  f"贪心={gacc:.4f}% GNN={aacc:.4f}%", flush=True)
            print(f"    改变={changed.sum():4d}  其中: 纠错(改成最优)={fixed.sum():4d} "
                  f"改坏={broken.sum():3d} 仍错={still.sum():4d}", flush=True)
            print(f"    未改: 一直对={stay_ok.sum():4d} 一直错={stay_bad.sum():4d}  "
                  f"(S0对={s0_ok.sum():4d} SA对={sa_ok.sum():4d})", flush=True)
            print(f"    改动的权重净变化(两边都选)={dw:+.0f}  改动纤权重差均值="
                  f"{(w[sa[both]]-w[s0[both]]).mean() if both.sum() else 0:+.1f}", flush=True)

    if n_test == 0:
        print("所有测试图精确解超时, 无法诊断", flush=True)
        return
    print("\n" + "=" * 70, flush=True)
    print(f"汇总 ({n_test}张测试图, 每图约{tot_fiber/n_test:.0f}光纤):", flush=True)
    lbl = ["改变", "纠错(改成最优)", "改坏", "仍错", "一直对(未改)", "一直错(未改)"]
    for l, v in zip(lbl, tot):
        print(f"  {l:<16} = {v/n_test:8.1f} 根/图", flush=True)
    ch = tot[0]
    print(f"\n  纠错率 = {tot[1]/ch*100 if ch else 0:.1f}% 的改动是改对(改成S*的星)", flush=True)
    print(f"  改坏率 = {tot[2]/ch*100 if ch else 0:.1f}%", flush=True)
    s0_total = tot[2] + tot[4]   # 被改坏 + 一直对
    sa_total = tot[1] + tot[4]   # 被纠错 + 一直对
    print(f"  S0对的光纤: {s0_total:.0f} -> SA对: {sa_total:.0f} "
          f"(净增 {sa_total-s0_total:+.0f})", flush=True)
    print(f"  改动权重净变化/图 = {tot_w/n_test:+.0f}", flush=True)


if __name__ == "__main__":
    main()
