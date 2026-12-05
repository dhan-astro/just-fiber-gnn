#!/usr/bin/env python
"""GATv2(纯注意力) 10轮 continual —— 与 rawscore_continual.py 完全相同的流程, 只改骨架。

骨架消融显示 raw_score 范式下纯 GATv2(99.9032%) 优于 full(99.7344%, 含全局context),
本脚本用纯 GATv2 从头训练 10 轮 JUST 图, 与 full 版结果直接可比。

相同(保证可比):
  - 生图: 直接调用 just_continual 的 load_catalog/pick_pointing/build_graph/gen_round_data
  - 每轮 1200 训 + 300 测, seed = SEED + rnd*7919, 轮间继承模型+优化器, 每轮清理数据
  - 物理: patrol=6 pitch=10.4 collision=2 R=245mm, R_CUT=99
  - 骨架: gat(3层GATv2 4头, 无全局context), AdamW lr=1e-3 wd=1e-4, 100ep/轮
  - 评估指标: 贪心% / GNN% / 增益pp / 逐纤修正正确率 / 改动数 / 改对数

不同(消融变量):
  - 训练loss: softplus(MARGIN - ((w[u]+raw[u]) - (w[v]+raw[v])))
              w 塞进 loss, 尺度被 w 锚定 -> GNN 自己学出绝对打分尺度
  - 解码: score = w + raw (无 λ, 无归一化, 无 auto_lambda 15次扫描)
  - 兜底: 若 raw_score 结果 < 纯权重贪心, 取贪心 (保持"不低于贪心"的数学保证)

为何能去掉 λ: 当前 delta_only loss=softplus(0.5-(δu-δv)) 不含 w, δ尺度被压在
0.5 附近, 与 w(几千)脱节, 训练再久也学不会; raw_score 把 w 放进 loss 后,
尺度被 w 锚定, 时长消融(28训12测)显示无λ精度 99.72->99.84->99.91(ep100/200/400)。

用法: python gat_continual.py
环境变量: N_ROUNDS=10 N_TRAIN=1200 N_TEST=300 EPOCHS_PER_ROUND=100 MARGIN=50
          R_CUT=99 SEED=20261203 MODEL_PREFIX=gat
"""
import os, sys, time, json, torch, numpy as np, torch.nn.functional as FN
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import just_continual as JC
import arch_retest_exact as A
import gnn_on_standard_graph as G

N_ROUNDS = int(os.environ.get("N_ROUNDS", 10))
N_TRAIN = int(os.environ.get("N_TRAIN", 1200))
N_TEST = int(os.environ.get("N_TEST", 300))
EPOCHS_PER_ROUND = int(os.environ.get("EPOCHS_PER_ROUND", 100))
MARGIN = float(os.environ.get("MARGIN", 50.0))     # 按 w 尺度设的 hinge margin
MODEL_PREFIX = os.environ.get("MODEL_PREFIX", "gat")
HISTORY = f"{MODEL_PREFIX}_continual_history.json"


def todev(gd, dev):
    return dict(w=gd['w'], y=gd['y'], sel0=gd['sel0'], fid=gd['fid'],
                opt=gd['opt'], M=gd['M'],
                wt=torch.tensor(gd['w'], dtype=torch.float32, device=dev),
                X=gd['X'].to(dev), ei=gd['ei'].to(dev), gl=gd['gl'].to(dev),
                pairs=torch.tensor(gd['pairs'], dtype=torch.int64, device=dev))


def evaluate(m, test):
    """返回 [贪心%, GNN%, 增益pp, 修正正确率%, 改动数, 改对数]。无λ解码。"""
    rows = []
    with torch.no_grad():
        for gd in test:
            w, y, sel0, fid, M, opt = gd['w'], gd['y'], gd['sel0'], gd['fid'], gd['M'], gd['opt']
            base = float(w[sel0].sum())
            raw = m(gd['X'], gd['ei'], gd['gl']).detach().cpu().numpy()
            sc = w + raw                            # 无 λ, 无归一化
            sel = G.greedy(sc, M)
            total = float(w[sel].sum())
            if total < base - 1e-6:                 # 兜底: 不低于纯权重贪心
                sel, total = sel0, base
            s0s = JC.fiber_stars(sel0, fid)
            sa = JC.fiber_stars(sel, fid)
            ys = JC.fiber_stars(y, fid)
            changed = s0s != sa
            fixed = changed & (s0s != ys) & (sa == ys)
            rate = 100 * fixed.sum() / max(changed.sum(), 1)
            rows.append([100 * base / opt, 100 * total / opt,
                         100 * (total / base - 1), rate, changed.sum(), fixed.sum()])
    return np.array(rows).mean(axis=0)


def main():
    # CPU 上 torch 默认线程数=物理核数(本机28核->20线程), 实测比4线程慢3倍
    # (29.6ms/step vs 9.6ms/step), 超线程争抢。4~8线程是小图最优。GPU 不受影响。
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    print("=" * 88, flush=True)
    print(f"  GATv2(纯注意力) 10轮 continual (无 λ) | 每轮 {N_TRAIN}训+{N_TEST}测, {EPOCHS_PER_ROUND}ep/轮", flush=True)
    print(f"  loss: softplus({MARGIN} - (w+raw 的 pair 差))  |  解码: score = w + raw (无λ)", flush=True)
    print(f"  与 just_continual 完全相同的生图/骨架/评估流程, 仅替换 loss+解码", flush=True)
    print("=" * 88, flush=True)
    cat = JC.load_catalog()
    m = A.make_model('gat', 6).cuda() if torch.cuda.is_available() else A.make_model('gat', 6)
    dev = next(m.parameters()).device
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    t_all = time.time()
    for rnd in range(1, N_ROUNDS + 1):
        print(f"\n{'='*88}\n轮 {rnd}/{N_ROUNDS}", flush=True)
        data = JC.gen_round_data(cat, rnd)
        if len(data) < N_TRAIN + N_TEST:
            print(f"  图不足({len(data)}/{N_TRAIN+N_TEST}), 跳过", flush=True); continue
        train, test = data[:N_TRAIN], data[N_TRAIN:]
        train = [todev(g, dev) for g in train]
        test = [todev(g, dev) for g in test]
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
        m.eval()
        stats = evaluate(m, test)
        global_ep = rnd * EPOCHS_PER_ROUND
        ckpt = f"{MODEL_PREFIX}_round{rnd}_ep{global_ep}.pt"
        torch.save(dict(state_dict=m.state_dict(), optimizer=op.state_dict(),
                        epoch=global_ep, round=rnd, loss_mode='raw_score',
                        arch='gat', margin=MARGIN,
                        metrics=dict(greedy=float(stats[0]), gnn=float(stats[1]),
                                     gain=float(stats[2]), correct_rate=float(stats[3]),
                                     changed=float(stats[4]), fixed=float(stats[5]),
                                     loss=float(loss.item()))), ckpt)
        history.append(dict(round=rnd, epoch=global_ep, greedy=float(stats[0]),
                            gnn=float(stats[1]), gain=float(stats[2]),
                            correct_rate=float(stats[3]), changed=float(stats[4]),
                            fixed=float(stats[5]), loss=float(loss.item()),
                            n_train=len(train), n_test=len(test)))
        json.dump(history, open(HISTORY, 'w'), indent=2)
        print(f"  [保存] {ckpt} 贪心={stats[0]:.4f}% GNN={stats[1]:.4f}% 增益={stats[2]:+.4f}pp "
              f"正确率={stats[3]:.1f}% (改{stats[4]:.0f}/对{stats[5]:.0f}) "
              f"loss={loss.item():.4f} 用时{(time.time()-t0)/60:.1f}min", flush=True)
        n_del = len(train) + len(test)
        del data, train, test
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        import gc; gc.collect()
        print(f"  [清理] 释放本轮{n_del}张图(内存), 保留模型{ckpt}", flush=True)
    print("\n" + "=" * 88, flush=True)
    print(f"  {'轮':>4} {'ep':>6} {'贪心%':>11} {'GNN%':>11} {'增益':>11} "
          f"{'正确率':>9} {'改动':>7} {'改对':>7} {'loss':>9}", flush=True)
    for h in history:
        print(f"  {h['round']:>4} {h['epoch']:>6} {h['greedy']:>10.4f}% {h['gnn']:>10.4f}% "
              f"{h['gain']:>+10.4f}pp {h['correct_rate']:>8.1f}% {h['changed']:>7.0f} "
              f"{h['fixed']:>7.0f} {h['loss']:>9.4f}", flush=True)
    print(f"  总用时 {(time.time()-t_all)/3600:.1f}小时 | 历史 {HISTORY}", flush=True)
    print("=" * 88, flush=True)


if __name__ == '__main__':
    main()
