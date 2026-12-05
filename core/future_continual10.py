#!/usr/bin/env python
"""下一代设施仿真图 continual 续训 (高patrol/pitch, α=1.0), 输出逐纤修正率。

从 MODEL(checkpoint) 加载参数+优化器继续训练, 轮间继承。每轮重新生成
1000训+200测图 (seed = SEED + rnd*7919 + i*37), 训完清理数据释放内存。

续训机制(自动):
  - 扫描目录下 MODEL_PREFIX_r*_ep*.pt, 取轮号最大的 checkpoint 自动续训;
  - 新轮号从 last_round+1 连续编号 (如已有 r1~r4 -> 本次跑 r5~r24), 不覆盖旧文件;
  - history 从已有 checkpoint 的 metrics 重建, 汇总表显示完整轮次曲线;
  - epoch 从 checkpoint 的 epoch 递增, global_ep = 载入ep + 本次第k轮*100。

与 just_continual.py 完全相同的评估口径:
  贪心% / GNN% / 增益pp / 逐纤修正正确率 / 改动光纤数 / 改对光纤数 / loss

配置: 4000光纤, pitch=10.4mm, patrol=10.4mm (α=1.0), collision=2mm, R=350mm,
      星密度=JUST实测0.0134/mm² (泊松均匀星场)。loss=raw_score, 解码无λ。

用法:
  python future_continual10.py                      # 自动从最新r续训, 再跑20轮
  N_ROUNDS=20 python future_continual10.py          # 明确指定本次轮数
  MODEL=future_a100_r4_ep1450.pt START_ROUND=5 N_WORKERS=4 python future_continual10.py
环境变量: MODEL START_ROUND N_ROUNDS N_TRAIN N_TEST EPOCHS_PER_ROUND MARGIN SEED
          PITCH PATROL N_FIBER R_FP N_WORKERS HISTORY MODEL_PREFIX
          (N_WORKERS>1 用多进程并行生图+HiGHS, 加速生图阶段; 0=串行)
"""
import os, sys, time, json, glob, re, numpy as np, torch, torch.nn.functional as FN
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import future_continual as FC
import arch_retest_exact as AM

torch.set_num_threads(4)

MODEL_PREFIX = os.environ.get("MODEL_PREFIX", "future_a100")


def detect_latest():
    """扫描 MODEL_PREFIX_r{N}_ep*.pt, 返回 (最大轮号, 对应checkpoint, 该ckpt的epoch)。无则(0,None,0)。"""
    best_r, best_p, best_ep = 0, None, 0
    for p in glob.glob(f"{MODEL_PREFIX}_r*_ep*.pt"):
        m = re.search(rf"{re.escape(MODEL_PREFIX)}_r(\d+)_ep(\d+)\.pt$", p)
        if m:
            r, ep = int(m.group(1)), int(m.group(2))
            if r > best_r: best_r, best_p, best_ep = r, p, ep
    return best_r, best_p, best_ep


_LAST_R, _LAST_CKPT, _LAST_EP = detect_latest()
# 默认续训: 从未显式指定 MODEL 时自动接最新轮号(如已有r4 -> MODEL=r4, START_ROUND=5)
MODEL = os.environ.get("MODEL") or (_LAST_CKPT if _LAST_CKPT else "future_a100_ep50.pt")
START_ROUND = int(os.environ.get("START_ROUND", _LAST_R + 1 if _LAST_CKPT else 1))
N_ROUNDS = int(os.environ.get("N_ROUNDS", 20))   # 本次要跑的轮数(默认20)
N_TRAIN = int(os.environ.get("N_TRAIN", 1000))
N_TEST = int(os.environ.get("N_TEST", 200))
EPOCHS_PER_ROUND = int(os.environ.get("EPOCHS_PER_ROUND", 100))
MARGIN = float(os.environ.get("MARGIN", 50.0))
SEED = int(os.environ.get("SEED", 20261203))
# 内存保护: 8进程曾触发 HiGHS std::bad_alloc (32GB机器, 第5轮崩)。
# 每worker的HiGHS C++内部工作内存tracemalloc测不到, 8个同时跑峰值超32GB。
# 默认降到4进程; 若仍不够用 N_WORKERS=2 或 1(串行, 最安全)。
N_WORKERS = int(os.environ.get("N_WORKERS", 4))
HISTORY = os.environ.get("HISTORY", "future_continual10_history.json")


def load_history():
    """从已有 checkpoint 的 metrics 重建 history, 保证续训汇总表曲线完整。"""
    rows = []
    for r in range(1, START_ROUND):
        cands = glob.glob(f"{MODEL_PREFIX}_r{r}_ep*.pt")
        if not cands: continue
        p = sorted(cands)[-1]
        try:
            ck = torch.load(p, map_location='cpu', weights_only=False)
            met = ck.get('metrics', {})
            if not met: continue
            rows.append(dict(round=r, epoch=ck.get('epoch', 0),
                             greedy=met.get('greedy', 0), gnn=met.get('gnn', 0),
                             gain=met.get('gain', 0), correct_rate=met.get('correct_rate', 0),
                             changed=met.get('changed', 0), fixed=met.get('fixed', 0),
                             loss=met.get('loss', 0)))
        except Exception:
            pass
    return rows


def ck_load_epoch(path):
    """只读 checkpoint 的 epoch 字段, 用于续训 ep 递推。"""
    try:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        return int(ck.get('epoch', 0))
    except Exception:
        return 0


def fiber_stars(sel, fid):
    """每根光纤选中的候选索引, 没选为-1。"""
    idx = np.where(sel)[0]
    out = np.full(int(fid.max()) + 1, -1, dtype=np.int64)
    out[fid[idx]] = idx
    return out


def evaluate(m, test, dev):
    """返回 [贪心%, GNN%, 增益pp, 修正正确率%, 改动数, 改对数]。"""
    rows = []
    with torch.no_grad():
        for gd in test:
            w, sel0, fid, M, opt = gd['w'], gd['sel0'], gd['fid'], gd['M'], gd['opt']
            base = float(w[sel0].sum())
            raw = m(gd['X'], gd['ei'], gd['gl']).detach().cpu().numpy()
            sc = w + raw
            sel = FC.G.greedy(sc, M)
            total = float(w[sel].sum())
            if total < base - 1e-6:
                sel, total = sel0, base
            # 逐纤修正率
            y = gd['y']
            s0s = fiber_stars(sel0, fid)
            sa = fiber_stars(sel, fid)
            ys = fiber_stars(y, fid)
            changed = s0s != sa
            fixed = changed & (s0s != ys) & (sa == ys)
            rate = 100 * fixed.sum() / max(changed.sum(), 1)
            rows.append([100 * base / opt, 100 * total / opt,
                         100 * (total / base - 1), rate, changed.sum(), fixed.sum()])
    return np.array(rows).mean(axis=0)


def gen_one(seed):
    """进程池 worker: 生成一张图。"""
    return FC.make_graph(seed)


def gen_round(rnd):
    """生成一轮 1000+200 张图。rnd 从 1 开始。"""
    seeds = [SEED + rnd * 7919 + i * 37 for i in range(N_TRAIN + N_TEST)]
    data = []
    t0 = time.time()
    if N_WORKERS > 1:
        # 分批提交: 每批 N_WORKERS*4 张, 批内结果立即回收, 避免进程池预取缓冲堆积。
        # chunksize=1 让任务逐个分发, 完成时结果立刻传入 data, 不在队列里囤积。
        batch = N_WORKERS * 4
        for start in range(0, len(seeds), batch):
            chunk = seeds[start:start + batch]
            with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
                try:
                    for g in ex.map(gen_one, chunk, chunksize=1):
                        if g is not None: data.append(g)
                except Exception as e:
                    # HiGHS 偶发内存失败: 该批跳过, 不中断整轮训练
                    print(f"    [警告] 生图批 {start}-{start+len(chunk)} 失败: {str(e)[:100]}, 跳过该批", flush=True)
            i = min(start + len(chunk), len(seeds))
            if i % 200 < batch or i >= len(seeds):
                print(f"    生图 {i}/{len(seeds)} 用时{(time.time()-t0)/60:.1f}min", flush=True)
    else:
        for i, s in enumerate(seeds):
            g = gen_one(s)
            if g is not None: data.append(g)
            if (i + 1) % 200 == 0:
                print(f"    生图 {i+1}/{len(seeds)} 用时{(time.time()-t0)/60:.1f}min", flush=True)
    print(f"    轮{rnd}数据 {len(data)}图 用时{(time.time()-t0)/60:.1f}min", flush=True)
    return data


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    base_ep = ck_load_epoch(MODEL)
    print("=" * 92, flush=True)
    print(f"  下一代设施 continual 续训 (α={FC.PATROL/FC.PITCH:.2f}, "
          f"{FC.N_FIBER}光纤) | dev={dev}", flush=True)
    print(f"  从 {MODEL} 加载(ep={base_ep}) | 每轮 {N_TRAIN}训+{N_TEST}测, "
          f"{EPOCHS_PER_ROUND}ep/轮", flush=True)
    print(f"  本次轮号 r{START_ROUND}~r{START_ROUND+N_ROUNDS-1} (共{N_ROUNDS}轮), "
          f"gen_ep 到 {base_ep + N_ROUNDS*EPOCHS_PER_ROUND}", flush=True)
    print(f"  生图并行 N_WORKERS={N_WORKERS} | loss=raw_score 解码无λ", flush=True)
    print("=" * 92, flush=True)

    ck = torch.load(MODEL, map_location='cpu', weights_only=False)
    m = AM.make_model('full', 6).to(dev)
    m.load_state_dict(ck['state_dict'])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    op.load_state_dict(ck['optimizer'])
    print(f"  [加载] epoch={ck.get('epoch')} 继续训练", flush=True)

    history = load_history()   # 历史轮次(memory/自动重建), 新轮次追加
    if history:
        print(f"  [历史] 已载入 r1~r{history[-1]['round']} 共{len(history)}轮 "
              f"(从checkpoint重建, 上一轮的history文件可能已删)", flush=True)
    t_all = time.time()
    for k, rnd in enumerate(range(START_ROUND, START_ROUND + N_ROUNDS), start=1):
        print(f"\n{'='*92}\n轮 {rnd} (本次第{k}/{N_ROUNDS}轮)", flush=True)
        data = gen_round(rnd)
        if len(data) < N_TRAIN + 1:
            print(f"  图不足({len(data)}/{N_TRAIN+N_TEST}), 跳过", flush=True); continue
        train = [FC.to_dev(g, dev) for g in data[:N_TRAIN]]
        test = [FC.to_dev(g, dev) for g in data[N_TRAIN:N_TRAIN + N_TEST]]
        t0 = time.time()
        m.train()
        for ep in range(1, EPOCHS_PER_ROUND + 1):
            for gd in train:
                op.zero_grad()
                raw = m(gd['X'], gd['ei'], gd['gl'])
                u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
                wt = gd['wt']
                loss = FN.softplus(MARGIN - ((wt[u] + raw[u]) - (wt[v] + raw[v]))).mean()
                loss.backward(); op.step()
            if ep % 10 == 0 or ep == 1:
                print(f"    ep{ep:>3}/{EPOCHS_PER_ROUND}: loss={loss.item():.4f} "
                      f"[{time.time()-t0:.0f}s]", flush=True)
        m.eval()
        print(f"    [评估] {len(test)}张测试图开始...", flush=True)
        stats = evaluate(m, test, dev)
        print(f"    [评估] 完成 [{time.time()-t0:.0f}s]", flush=True)
        global_ep = base_ep + k * EPOCHS_PER_ROUND
        ckpt = f"{MODEL_PREFIX}_r{rnd}_ep{global_ep}.pt"
        torch.save(dict(state_dict=m.state_dict(), optimizer=op.state_dict(),
                        epoch=global_ep, round=rnd,
                        config=dict(pitch=FC.PITCH, patrol=FC.PATROL,
                                    alpha=FC.PATROL/FC.PITCH, n_fiber=FC.N_FIBER,
                                    loss_mode='raw_score', margin=MARGIN),
                        metrics=dict(greedy=float(stats[0]), gnn=float(stats[1]),
                                     gain=float(stats[2]), correct_rate=float(stats[3]),
                                     changed=float(stats[4]), fixed=float(stats[5]),
                                     loss=float(loss.item()))), ckpt)
        history.append(dict(round=rnd, epoch=global_ep,
                            greedy=float(stats[0]), gnn=float(stats[1]),
                            gain=float(stats[2]), correct_rate=float(stats[3]),
                            changed=float(stats[4]), fixed=float(stats[5]),
                            loss=float(loss.item()), n_train=len(train), n_test=len(test)))
        json.dump(history, open(HISTORY, 'w'), indent=2)
        print(f"  [保存] {ckpt} 贪心={stats[0]:.4f}% GNN={stats[1]:.4f}% 增益={stats[2]:+.4f}pp "
              f"修正率={stats[3]:.1f}% (改{stats[4]:.0f}/对{stats[5]:.0f}) "
              f"loss={loss.item():.4f} 用时{(time.time()-t0)/60:.1f}min", flush=True)
        del data, train, test
        if dev == 'cuda': torch.cuda.empty_cache()
        import gc; gc.collect()
        print(f"  [清理] 释放本轮图数据, 保留{ckpt}", flush=True)

    print("\n" + "=" * 92, flush=True)
    print(f"  {'轮':>4} {'ep':>6} {'贪心%':>10} {'GNN%':>10} {'增益':>10} "
          f"{'修正率':>9} {'改动':>8} {'改对':>8} {'loss':>9}", flush=True)
    for h in history:
        print(f"  {h['round']:>4} {h['epoch']:>6} {h['greedy']:>10.4f} {h['gnn']:>10.4f} "
              f"{h['gain']:>+10.4f} {h['correct_rate']:>8.1f}% {h['changed']:>8.0f} "
              f"{h['fixed']:>8.0f} {h['loss']:>9.4f}", flush=True)
    print(f"  总用时 {(time.time()-t_all)/3600:.1f}小时 | 历史 {HISTORY}", flush=True)
    print("=" * 92, flush=True)


if __name__ == '__main__':
    main()
