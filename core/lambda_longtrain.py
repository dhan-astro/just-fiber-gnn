#!/usr/bin/env python
"""验证: "一直训练能否学会尺度" —— 两种 loss 随时间的学习曲线。

delta_only: loss 不含 w, δ尺度被压在margin 0.5附近, 预期无λ永远学不会
raw_score : loss 含 w, 尺度被w锚定, 预期无λ随epoch提升

在 100/200/400 epoch 处评估 无λ / λ=35 精度。
"""
import sys, time, numpy as np, torch, torch.nn.functional as FN
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import just_continual as JC
import arch_retest_exact as A
from auto_lambda import greedy
from ckpt_benchmark import load_random_test

torch.set_num_threads(4)
N = int(__import__('os').environ.get('N', 40))
CKPT = [100, 200, 400]


def to_cpu(gd):
    return dict(w=torch.tensor(gd['w'], dtype=torch.float32), M=gd['M'],
                opt=float(gd['opt']), X=gd['X'].cpu(), ei=gd['ei'].cpu(),
                gl=gd['gl'].cpu(), pairs=torch.tensor(gd['pairs'], dtype=torch.long))


def eval_m(m, test, mode, lam=None):
    acc = []
    with torch.no_grad():
        for gd in test:
            w = gd['w'].numpy(); M = gd['M']; opt = gd['opt']
            raw = m(gd['X'], gd['ei'], gd['gl']).numpy()
            d = raw / (raw.std() + 1e-8) * w.std() if mode == 'delta_only' else raw
            sc = w + d if lam is None else w + lam * (raw / (raw.std() + 1e-8) * w.std())
            acc.append(100 * w[greedy(sc, M)].sum() / opt)
    return float(np.mean(acc))


def run(mode, train, ev):
    torch.manual_seed(0)
    m = A.make_model('full', 6)
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    m.train()
    t0 = time.time()
    out = []
    for ep in range(1, max(CKPT) + 1):
        for gd in train:
            op.zero_grad()
            raw = m(gd['X'], gd['ei'], gd['gl'])
            u, v = gd['pairs'][:, 0], gd['pairs'][:, 1]
            w, ws = gd['w'], float(gd['w'].std())
            if mode == 'delta_only':
                loss = FN.softplus(0.5 - (raw[u] - raw[v])).mean()
            else:
                loss = FN.softplus(50.0 - ((w[u] + raw[u]) - (w[v] + raw[v]))).mean()
            loss.backward(); op.step()
        if ep in CKPT:
            m.eval()
            a0 = eval_m(m, ev, mode, None)
            a35 = eval_m(m, ev, mode, 35)
            m.train()
            out.append((ep, a0, a35))
            print(f"    {mode:<12} ep{ep:>3}: 无λ={a0:.4f}%  λ=35={a35:.4f}%  "
                  f"[{time.time()-t0:.0f}s]", flush=True)
    return out


def main():
    print("=" * 84)
    print(f"  时长消融: 一直训练能否学会尺度?  N={N}  epochs={CKPT}")
    print("=" * 84)
    cat = JC.load_catalog()
    test = load_random_test(cat, N, 20261203)
    split = int(0.7 * len(test))
    train = [to_cpu(g) for g in test[:split]]
    ev = [to_cpu(g) for g in test[split:]]
    print(f"  训练 {len(train)} / 评估 {len(ev)}\n")
    for mode in ['delta_only', 'raw_score']:
        run(mode, train, ev)
    print("=" * 84)


if __name__ == '__main__':
    main()
