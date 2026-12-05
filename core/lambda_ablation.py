#!/usr/bin/env python
"""消融: GNN 能否自己学出打分尺度, 从而不需要 lambda?

三种训练损失:
  delta_only   : loss = softplus(0.5 - (δu-δv))        当前方法, 只学相对序, 完全不用w
  w_plus_delta : loss = softplus(50 - (wu+δu - wv-δv)) 把w塞进loss, δ归一化到w尺度
  raw_score    : loss = softplus(50 - (wu+rawu - wv-rawv)) 极端: raw直接当score加到w

推理时也分两种:
  无λ  : score = w + 网络原始输出 (或 w+δ归一化)
  带λ  : score = w + λ·δ归一化

结论预期: delta_only 无λ会掉很多(尺度脱节), w_plus_delta/raw_score 无λ应显著改善。
"""
import sys, time, numpy as np, torch, torch.nn.functional as FN
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import just_continual as JC
import arch_retest_exact as A
from auto_lambda import greedy
from ckpt_benchmark import load_random_test

torch.set_num_threads(4)
N = int(__import__('os').environ.get('N', 60))
EPOCHS = int(__import__('os').environ.get('EPOCHS', 100))


def to_cpu(gd):
    return dict(
        w=torch.tensor(gd['w'], dtype=torch.float32),
        M=gd['M'], opt=float(gd['opt']),
        X=gd['X'].cpu(), ei=gd['ei'].cpu(), gl=gd['gl'].cpu(),
        pairs=torch.tensor(gd['pairs'], dtype=torch.long),
    )


def train_model(mode, train, epochs):
    torch.manual_seed(0)
    m = A.make_model('full', 6)
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    m.train()
    for ep in range(epochs):
        for gd in train:
            op.zero_grad()
            raw = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            w, ws = gd['w'], float(gd['w'].std())
            if mode == 'delta_only':
                loss = FN.softplus(0.5 - (raw[u] - raw[v])).mean()
            elif mode == 'w_plus_delta':
                d = raw / (raw.std() + 1e-8) * ws
                loss = FN.softplus(50.0 - ((w[u] + d[u]) - (w[v] + d[v]))).mean()
            else:  # raw_score
                loss = FN.softplus(50.0 - ((w[u] + raw[u]) - (w[v] + raw[v]))).mean()
            loss.backward(); op.step()
    m.eval()
    return m


def eval_m(m, test, mode, lam=None):
    acc = []
    with torch.no_grad():
        for gd in test:
            w = gd['w'].numpy(); M = gd['M']; opt = gd['opt']
            raw = m(gd['X'], gd['ei'], gd['gl']).numpy()
            if mode == 'delta_only':
                d = raw / (raw.std() + 1e-8) * w.std()
            else:
                d = raw  # w_plus_delta/raw_score 已把尺度训进 raw
            if lam is None:
                sc = w + d
            else:
                sc = w + lam * (raw / (raw.std() + 1e-8) * w.std())
            acc.append(100 * w[greedy(sc, M)].sum() / opt)
    return float(np.mean(acc))


def main():
    print("=" * 88)
    print(f"  Lambda 消融: GNN 能否自己学出打分尺度?  N={N} EPOCHS={EPOCHS}")
    print("=" * 88)
    cat = JC.load_catalog()
    test = load_random_test(cat, N, 20261203)
    split = int(0.7 * len(test))
    train = [to_cpu(g) for g in test[:split]]
    ev = [to_cpu(g) for g in test[split:]]
    print(f"  训练 {len(train)} 图 / 评估 {len(ev)} 图\n")
    print(f"{'训练损失':<16}{'无λ(直接用)':>14}{'λ=1':>10}{'λ=35':>10}{'用时':>8}")
    for mode in ['delta_only', 'w_plus_delta', 'raw_score']:
        t = time.time()
        m = train_model(mode, train, EPOCHS)
        a0 = eval_m(m, ev, mode, None)
        a1 = eval_m(m, ev, mode, 1)
        a35 = eval_m(m, ev, mode, 35)
        print(f"{mode:<16}{a0:>14.4f}{a1:>10.4f}{a35:>10.4f}{time.time()-t:>7.0f}s", flush=True)
    print("=" * 88)


if __name__ == '__main__':
    main()
