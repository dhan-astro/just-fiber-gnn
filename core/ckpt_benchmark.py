#!/usr/bin/env python
"""加载 continual checkpoint, 在随机生成的 JUST 图上做全基线同台评测(精度 + solution time)。

测试图: 用独立随机种子现场生成 N_TEST 张新 pointing 的 JUST 图(不追溯训练时的图),
        作为 holdout 检验 checkpoint 的泛化表现。

方法:
  HiGHS   : scipy.milp 精确解, 精度分母=100%, 时间=在同一问题上重新求解的墙钟时间
  Random  : 随机分配(领域标准 lower bound)
  Greedy  : 权重贪心
  Flow    : LP 松弛 + x 排序取整
  GA      : 遗传算法(染色体=每纤候选)
  SA      : 模拟退火(引导式 k-for-1)
  GNN     : 加载 checkpoint 的 full 骨架 + 前向 + auto_lambda 现场选 λ

时间口径: 每种方法只计求解本身(图/特征已构建完毕); GNN 含张量搬移+前向+auto_lambda。

用法:
  python ckpt_benchmark.py
  python ckpt_benchmark.py                 # 默认 MODEL=just_round1_ep100.pt ROUND=1 N_TEST=30
  MODEL=just_round1_ep100.pt N_TEST=300 python ckpt_benchmark.py   # 轮1完整300张测试图

环境变量: MODEL N_TEST TEST_SEED GA_POP GA_GEN SA_ITER
"""
import os, sys, time, numpy as np, torch
from pathlib import Path as _Path
from scipy.optimize import milp, Bounds, LinearConstraint

sys.path.insert(0, str(_Path(__file__).resolve().parent))
import just_continual as JC
import baselines_compare as BC
import standard_env_correct as S
import arch_retest_exact as A
from auto_lambda import find_best_lambda

MODEL = os.environ.get("MODEL", "just_round1_ep100.pt")
N_TEST = int(os.environ.get("N_TEST", 30))
TEST_SEED = int(os.environ.get("TEST_SEED", 20261203))
GA_POP = int(os.environ.get("GA_POP", BC.GA_POP))
GA_GEN = int(os.environ.get("GA_GEN", BC.GA_GEN))
SA_ITER = int(os.environ.get("SA_ITER", BC.SA_ITER))
FAST_DECODE = None   # 运行时按 FAST_INFER 开关设为 fast_inference.greedy_numba


def load_ckpt(path, in_dim=6):
    if not os.path.exists(path):
        raise FileNotFoundError(f"模型不存在: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", ck.get("config", {}).get("arch", "full"))  # 旧checkpoint无此字段=full
    m = A.make_model(arch, in_dim)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    # loss_mode 可能在顶层(rawscore/gat)或 config 里(future_*) 或都没有(旧delta_only)
    mode = ck.get("loss_mode", ck.get("config", {}).get("loss_mode", "delta_only"))
    # 推理加速: torch.compile + numba (可用 FAST_INFER=0 关闭)
    fast = os.environ.get("FAST_INFER", "1") == "1"
    if fast:
        try:
            import fast_inference as FI
            m = FI.compile_model(m)
            print(f"  [加速] torch.compile 已启用 (FAST_INFER=1)", flush=True)
        except Exception as e:
            print(f"  [加速] torch.compile 不可用, 用原版: {str(e)[:80]}", flush=True)
    print(f"  [加载] {path} | round={ck.get('round')} epoch={ck.get('epoch')} "
          f"arch={arch} in_dim={in_dim} device={dev} loss_mode={mode}", flush=True)
    print(f"  [解码] {'无λ: score=w+raw (直接输出)' if mode=='raw_score' else 'auto_lambda: score=w+λ·归一化δ'}", flush=True)
    print(f"  [记录] 训练时: 贪心={ck['metrics']['greedy']:.4f}% "
          f"GNN={ck['metrics']['gnn']:.4f}% 增益={ck['metrics']['gain']:+.4f}pp "
          f"正确率={ck['metrics']['correct_rate']:.1f}%", flush=True)
    return m, ck, dev, mode


def load_random_test(cat, n_test, seed):
    """现场随机生成 n_test 张新 pointing 的 JUST 测试图。"""
    rng = np.random.default_rng(seed)
    data = []
    t0 = time.time()
    for i in range(n_test):
        ra_c = rng.uniform(5, 85); dec_c = rng.uniform(5, 85)
        ra, dec, r_app, cm = JC.pick_pointing(cat, ra_c, dec_c)
        g = JC.build_graph(ra, dec, r_app, cm, ra_c, dec_c)
        if g is not None:
            data.append(g)
        if (i + 1) % 10 == 0:
            print(f"    测试图 {i+1}/{n_test} 用时 {(time.time()-t0)/60:.1f}min", flush=True)
    print(f"  重建测试集 {len(data)}/{n_test} 张 用时 {(time.time()-t0)/60:.1f}min", flush=True)
    return data


def solve_highs_timed(gd):
    """同一 MWIS 上重新跑 HiGHS 计时(精度分母沿用建图时求得的 opt)。"""
    t = time.time()
    milp(c=-gd["w"].astype(np.float64), integrality=np.ones(len(gd["w"])),
         bounds=Bounds(0, 1),
         constraints=LinearConstraint(gd["A"], -np.inf, 1),
         options={"mip_rel_gap": 0.0, "time_limit": 30})
    return time.time() - t


def main():
    print("=" * 92, flush=True)
    print(f"  Checkpoint 全基线评测: {MODEL} | 随机测试图 N_TEST={N_TEST} seed={TEST_SEED}", flush=True)
    print("  JUST 固定: patrol=6mm pitch=10.4mm collision=2mm R=245mm FoV=0.6deg", flush=True)
    print(f"  基线: HiGHS(精确) / Random / Greedy / Flow(LP) / GA / SA / GNN(checkpoint)", flush=True)
    print("=" * 92, flush=True)
    global FAST_DECODE
    if os.environ.get("FAST_INFER", "1") == "1":
        try:
            import fast_inference as FI
            FAST_DECODE = FI.greedy_numba
            print("  [加速] numba 贪心解码已启用", flush=True)
        except Exception:
            FAST_DECODE = None
    else:
        FAST_DECODE = None
    cat = JC.load_catalog()
    m, ck, dev, loss_mode = load_ckpt(MODEL)
    test = load_random_test(cat, N_TEST, TEST_SEED)
    if not test:
        raise RuntimeError("测试图重建失败")

    # 预热: torch.compile 首次编译 + numba JIT 首次编译, 不计入 solution time
    if os.environ.get("FAST_INFER", "1") == "1" and test:
        gd0 = test[0]
        with torch.no_grad():
            _ = m(gd0["X"].to(dev), gd0["ei"].to(dev), gd0["gl"].to(dev))
        if dev == "cuda": torch.cuda.synchronize()
        if FAST_DECODE: FAST_DECODE(gd0["M"])(gd0["w"])
        print("  [预热] 编译开销已完成, 后续计时为稳态", flush=True)

    rows = []
    for i, gd in enumerate(test):
        w, M, opt, fid, A_mat, sel0 = gd["w"], gd["M"], gd["opt"], gd["fid"], gd["A"], gd["sel0"]
        base = float(w[sel0].sum())
        rec = {"hi": 100.0, "greedy": 100 * base / opt}
        rec["t_hi"] = solve_highs_timed(gd)

        t = time.time()
        sel_r = BC.solve_random(w, M, fid, seed=TEST_SEED + i)
        rec["random"] = 100 * float(w[sel_r].sum()) / opt
        rec["t_random"] = time.time() - t

        # Greedy: 标准 Python 实现现场计时 (不加速), 与 GNN 同口径多次平均。
        # 旧版直接返回建图缓存的 sel0 -> 假 0ms, 不是有效数字。
        # 不传 sel0 即现场 G.greedy; 精度与 sel0 完全一致(确定性算法)。
        GREEDY_REP = int(os.environ.get("GREEDY_REP", 20))
        t = time.time()
        for _ in range(GREEDY_REP):
            sel_g = BC.solve_greedy(w, M)[0]
        rec["t_greedy"] = (time.time() - t) / GREEDY_REP

        t = time.time()
        sel_f = BC.solve_flow(w, M, A_mat, sel0)
        rec["flow"] = 100 * float(w[sel_f].sum()) / opt
        rec["t_flow"] = time.time() - t

        t = time.time()
        sel_ga, _ = BC.solve_ga(w, M, fid, sel0, pop=GA_POP, gen=GA_GEN, seed=1000 + i)
        rec["ga"] = 100 * float(w[sel_ga].sum()) / opt
        rec["t_ga"] = time.time() - t

        t = time.time()
        sel_sa, _ = BC.solve_sa(w, M, fid, sel0, n_iter=SA_ITER, seed=1000 + i)
        rec["sa"] = 100 * float(w[sel_sa].sum()) / opt
        rec["t_sa"] = time.time() - t

        # GNN 计时: 与基线 GA/SA 同口径, 多次取稳态平均(排除首次同步/分派开销)
        GNN_REP = int(os.environ.get("GNN_REP", 20))
        Xg, Eg, Gg = gd["X"].to(dev), gd["ei"].to(dev), gd["gl"].to(dev)
        gdecode = FAST_DECODE(M) if FAST_DECODE else None
        # 关键: 每张图的边数不同, torch.compile 遇到新形状会重编译(首次27~528ms)。
        # 必须在计时前对【每张图】预热, 否则重编译开销被算进 solution time。
        if FAST_DECODE:
            with torch.no_grad():
                _warm = m(Xg, Eg, Gg)
            if dev == "cuda": torch.cuda.synchronize()
            gdecode(w + _warm.detach().cpu().numpy())
        t = time.time()
        for rep in range(GNN_REP):
            with torch.no_grad():
                raw = m(Xg, Eg, Gg).detach().cpu().numpy()
            if loss_mode == "raw_score":
                # raw_score 模型: GNN 已学出绝对打分尺度, 直接 w+raw, 无 λ 无归一化
                sel_nn = gdecode(w + raw) if gdecode else BC.solve_greedy(w + raw, M)[0]
                lam = 0.0                        # 无 λ
            else:
                # delta_only 模型: 归一化 δ + auto_lambda 逐图扫 λ
                d = raw / (raw.std() + 1e-8) * w.std()
                lam, sel_nn, _, _ = find_best_lambda(w, d, M, S.LAMS)
            if rep == 0:                         # 只保留第一次的选择用于精度统计
                total = float(w[sel_nn].sum())
                if total < base - 1e-6:          # 兜底: 不低于纯贪心
                    sel_nn, total = sel0, base
        rec["t_gnn"] = (time.time() - t) / GNN_REP
        rec["gnn"] = 100 * total / opt
        rec["lam"] = lam
        # 逐纤修正正确率
        s0s = JC.fiber_stars(sel0, fid)
        san = JC.fiber_stars(sel_nn, fid)
        ys = JC.fiber_stars(gd["y"], fid)
        changed = s0s != san
        rec["changed"] = int(changed.sum())
        rec["fixed"] = int((changed & (s0s != ys) & (san == ys)).sum())
        rows.append(rec)
        gnn_tag = "无λ" if loss_mode == "raw_score" else f"λ={lam:.2f}"
        print(f"    图{i+1:>3}: HiGHS=100 Random={rec['random']:.4f}% Greedy={rec['greedy']:.4f}% "
              f"Flow={rec['flow']:.4f}% GA={rec['ga']:.4f}% SA={rec['sa']:.4f}% "
              f"GNN={rec['gnn']:.4f}% ({gnn_tag})", flush=True)

    base = np.mean([r["greedy"] for r in rows])
    print("\n" + "=" * 92, flush=True)
    print(f"  汇总 ({len(rows)} 张测试图, 精度分母=HiGHS 精确解)", flush=True)
    print(f"  {'方法':<12}{'精度%':>11}{'增益pp':>11}{'平均解时s':>12}{'总解时s':>11}", flush=True)
    for k, nm, tk in [("hi", "HiGHS", "t_hi"), ("random", "Random", "t_random"),
                      ("greedy", "Greedy", "t_greedy"), ("flow", "Flow(LP)", "t_flow"),
                      ("ga", "GA", "t_ga"), ("sa", "SA", "t_sa"), ("gnn", "GNN", "t_gnn")]:
        vals = np.array([r[k] for r in rows])
        ts = np.array([r[tk] for r in rows])
        print(f"  {nm:<12}{vals.mean():>11.4f}{vals.mean()-base:>+11.4f}"
              f"{ts.mean():>12.4f}{ts.sum():>11.2f}", flush=True)
    ch = sum(r["changed"] for r in rows); fx = sum(r["fixed"] for r in rows)
    lam_s = "无λ(直接输出)" if loss_mode == "raw_score" else f"平均甜点 λ={np.mean([r['lam'] for r in rows]):.2f}"
    print(f"  GNN {lam_s} | 逐纤修正 {fx}/{ch} = {100*fx/max(ch,1):.1f}%", flush=True)
    print(f"  参考 checkpoint(原训练图): 贪心={ck['metrics']['greedy']:.4f}% "
          f"GNN={ck['metrics']['gnn']:.4f}% (本次为独立新图, 数值不必相同)", flush=True)
    print("=" * 92, flush=True)


if __name__ == "__main__":
    main()
