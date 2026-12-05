#!/usr/bin/env python
"""骨架消融: SAGE / GATv2 / full(GATv2+global) 同条件训练, 10张JUST图测试。

控制变量: 同一批训练图 + 同一 raw_score loss + 同一 epoch + 同一随机种子,
只换网络骨架。测试图独立生成(10张JUST真实星系图), 公平对比。

三种骨架 (arch_retest_exact.make_model):
  sage : 3层SAGEConv + LayerNorm + 残差
  gat  : 3层GATv2Conv(4头) + LayerNorm + 残差
  full : GATv2 + 全局context  (本仓库主推)

用法:
  python arch_ablation.py
  N_TRAIN=20 N_TEST=10 EPOCHS=100 python arch_ablation.py
环境变量: N_TRAIN N_TEST EPOCHS SEED TEST_SEED MARGIN
"""
import os, sys, time, json, numpy as np, torch, torch.nn.functional as FN
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import just_continual as JC
import arch_retest_exact as AM
import gnn_on_standard_graph as G
from ckpt_benchmark import load_random_test

N_TRAIN = int(os.environ.get("N_TRAIN", 20))
N_TEST = int(os.environ.get("N_TEST", 10))
EPOCHS = int(os.environ.get("EPOCHS", 100))
SEED = int(os.environ.get("SEED", 20261203))
TEST_SEED = int(os.environ.get("TEST_SEED", 20261204))
MARGIN = float(os.environ.get("MARGIN", 50.0))
KINDS = ["sage", "gat", "full"]


def to_cpu(gd):
    return dict(w=torch.tensor(gd['w'], dtype=torch.float32), M=gd['M'],
                opt=float(gd['opt']), sel0=gd['sel0'], fid=gd['fid'],
                X=gd['X'].cpu(), ei=gd['ei'].cpu(),
                gl=gd['gl'].cpu(), pairs=torch.tensor(gd['pairs'], dtype=torch.long))


def train_one(kind, train, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = AM.make_model(kind, 6)
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    m.train()
    for ep in range(epochs):
        for gd in train:
            op.zero_grad()
            raw = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            w = gd['w']
            loss = FN.softplus(MARGIN - ((w[u] + raw[u]) - (w[v] + raw[v]))).mean()
            loss.backward(); op.step()
    m.eval()
    return m


def evaluate(m, test):
    acc = []
    with torch.no_grad():
        for gd in test:
            w, M, opt = gd['w'], gd['M'], gd['opt']
            base = float(w[gd['sel0']].sum())
            raw = m(gd['X'], gd['ei'], gd['gl']).numpy()
            sc = w + raw
            sel = G.greedy(sc, M)
            total = float(w[sel].sum())
            if total < base - 1e-6: sel, total = gd['sel0'], base
            acc.append([100 * base / opt, 100 * total / opt])
    a = np.array(acc).mean(axis=0)
    return a[0], a[1], a[1] - a[0]


def main():
    print("=" * 88, flush=True)
    print(f"  骨架消融: SAGE / GATv2 / full  (raw_score loss, 同条件训练)", flush=True)
    print(f"  训练 {N_TRAIN} 图 × {EPOCHS}ep, 测试 {N_TEST} 张独立JUST图", flush=True)
    print("=" * 88, flush=True)
    cat = JC.load_catalog()
    # 训练图: 用固定 seed 从 JUST 生成
    train_raw = []
    for i in range(N_TRAIN):
        ra_c = 5 + (SEED + i * 37) % 80
        dec_c = 5 + (SEED + i * 53) % 80
        ra, dec, r_app, cm = JC.pick_pointing(cat, ra_c, dec_c, 0.6)
        g = JC.build_graph(ra, dec, r_app, cm, ra_c, dec_c)
        if g is not None: train_raw.append(g)
    print(f"  训练图 {len(train_raw)} 张", flush=True)
    train = [to_cpu(g) for g in train_raw]

    # 测试图: 用 ckpt_benchmark 的独立随机 seed (和之前评测同口径)
    test_raw = load_random_test(cat, N_TEST, TEST_SEED)
    test = [to_cpu(g) for g in test_raw]
    print(f"  测试图 {len(test)} 张 (独立seed={TEST_SEED})", flush=True)

    rows = []
    for kind in KINDS:
        t = time.time()
        m = train_one(kind, train, EPOCHS, SEED)
        g_acc, nn_acc, gain = evaluate(m, test)
        rows.append((kind, g_acc, nn_acc, gain))
        nparam = sum(p.numel() for p in m.parameters())
        print(f"  {kind:<6}: 贪心={g_acc:.4f}% GNN={nn_acc:.4f}% "
              f"增益={gain:+.4f}pp 参数={nparam:,} 用时{time.time()-t:.0f}s", flush=True)

    print("\n" + "=" * 88, flush=True)
    print(f"  {'骨架':<8}{'贪心%':>11}{'GNN%':>11}{'增益pp':>11}{'参数量':>12}")
    for kind, g, n, gain in rows:
        nparam = sum(p.numel() for p in AM.make_model(kind, 6).parameters())
        print(f"  {kind:<8}{g:>11.4f}{n:>11.4f}{gain:>+11.4f}{nparam:>12,}", flush=True)
    print("=" * 88, flush=True)
    json.dump([dict(kind=k, greedy=g, gnn=n, gain=gn) for k, g, n, gn in rows],
              open("arch_ablation_result.json", "w"), indent=2)


if __name__ == '__main__':
    main()
