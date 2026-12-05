#!/usr/bin/env python
"""诊断: 同一个 checkpoint 在不同轮次的测试集上评估, 量化测试集差异造成的精度波动。

用途: history 里每轮 GNN 精度在 97.7~98.2 之间跳, 若用同一模型在不同测试集上
也能跳出同样幅度, 说明波动来自测试集难度差异(每轮 seed 不同), 而非模型退化。

用法:
  python core/diag_testset_variance.py                          # 模式1: 同一模型 across 测试集
  MODE=SAME_TEST CKPTS=r15,r16,r17,r18,r19 python core/diag_testset_variance.py
      # 模式2: 多个checkpoint 在【同一测试集】上评估, 看模型是否在轮间漂移
"""
import os, sys, time, torch, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import future_continual as FC
import future_continual10 as F
import arch_retest_exact as AM


def gen_seeds(rnd, n):
    """复现 gen_round 的测试图 seed: 测试图是每轮的第 N_TRAIN..N_TRAIN+N_TEST 张。"""
    return [F.SEED + rnd * 7919 + (F.N_TRAIN + i) * 37 for i in range(n)]


def ckpt_for_round(r):
    """按轮号找 checkpoint (兼容 ep 不连续的历史)。"""
    import glob
    c = sorted(glob.glob(f"future_a100_r{r}_ep*.pt"))
    return c[-1] if c else None


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    mode = os.environ.get('MODE', 'ACROSS_TEST')
    n = int(os.environ.get('N_PER_SET', 30))

    if mode == 'ALL_CKPT':
        # 模式3: 固定一批测试图, 评估所有 checkpoint -> 真实学习曲线(排除测试集噪声)
        test_rnd = int(os.environ.get('TEST_RND', 19))
        seeds = gen_seeds(test_rnd, n)
        t = time.time()
        with ProcessPoolExecutor(max_workers=4) as ex:
            data = [g for g in ex.map(FC.make_graph, seeds) if g is not None]
        gs = [FC.to_dev(g, dev) for g in data]
        print(f"固定测试集 r{test_rnd} ({len(gs)}张) 生图{time.time()-t:.0f}s, 评估所有checkpoint", flush=True)
        import glob as _g
        paths = {}
        for p in _g.glob("future_a100_r*_ep*.pt"):
            import re as _re
            mm = _re.search(r"_r(\d+)_ep", p)
            if mm:
                r = int(mm.group(1))
                if r not in paths or int(_re.search(r"_ep(\d+)", p).group(1)) > paths[r][0]:
                    paths[r] = (int(_re.search(r"_ep(\d+)", p).group(1)), p)
        vals = []
        for r in sorted(paths):
            ck = torch.load(paths[r][1], map_location='cpu', weights_only=False)
            m = AM.make_model('full', 6).to(dev)
            m.load_state_dict(ck['state_dict']); m.eval()
            st = F.evaluate(m, gs, dev)
            vals.append((r, st[1], st[3]))
            print(f"  r{r:>2}: GNN={st[1]:.4f}% 修正率={st[3]:.1f}%", flush=True)
        g = np.array([v[1] for v in vals])
        print("=" * 72, flush=True)
        print(f"固定测试集上全checkpoint: GNN 极差={g.max()-g.min():.4f}pp 标准差={g.std():.4f}", flush=True)
        print(f"前5轮均值={g[:5].mean():.4f}% 后5轮均值={g[-5:].mean():.4f}% "
              f"变化={g[-5:].mean()-g[:5].mean():+.4f}pp", flush=True)
        return

    if mode == 'SAME_TEST':
        # 模式2: 多个 checkpoint 在【同一批测试图】上评估 -> 纯模型漂移
        rounds = [int(x) for x in os.environ.get('CKPTS', '15,16,17,18,19').split(',')]
        test_rnd = int(os.environ.get('TEST_RND', 19))
        seeds = gen_seeds(test_rnd, n)
        t = time.time()
        with ProcessPoolExecutor(max_workers=4) as ex:
            data = [g for g in ex.map(FC.make_graph, seeds) if g is not None]
        gs = [FC.to_dev(g, dev) for g in data]
        print(f"固定测试集 r{test_rnd} ({len(gs)}张), 评估 {len(rounds)} 个 checkpoint", flush=True)
        print(f"生图用时 {time.time()-t:.0f}s", flush=True)
        vals = []
        for r in rounds:
            p = ckpt_for_round(r)
            if not p: continue
            ck = torch.load(p, map_location='cpu', weights_only=False)
            m = AM.make_model('full', 6).to(dev)
            m.load_state_dict(ck['state_dict']); m.eval()
            st = F.evaluate(m, gs, dev)
            vals.append((r, st[1], st[3]))
            print(f"  ckpt r{r:>2} (ep{ck.get('epoch')}): GNN={st[1]:.4f}% "
                  f"修正率={st[3]:.1f}%", flush=True)
        g = np.array([v[1] for v in vals])
        print("=" * 72, flush=True)
        print(f"同一测试集上跨 checkpoint: GNN 极差={g.max()-g.min():.4f}pp "
              f"标准差={g.std():.4f}", flush=True)
        print("若此极差也接近 0.5pp, 说明是模型权重在轮间漂移(训练本身导致)。", flush=True)
        return

    # 模式1: 同一模型 across 不同测试集 -> 测试集差异
    ckpt = os.environ.get('MODEL', 'future_a100_r19_ep2500.pt')
    sets = [int(x) for x in os.environ.get('SETS', '7,11,15,19').split(',')]
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    m = AM.make_model('full', 6).to(dev)
    m.load_state_dict(ck['state_dict'])
    m.eval()
    print(f"checkpoint={ckpt} (ep={ck.get('epoch')}) dev={dev} 每组{n}张 测试集轮号={sets}", flush=True)

    rows = []
    for rnd in sets:
        seeds = gen_seeds(rnd, n)
        t = time.time()
        with ProcessPoolExecutor(max_workers=4) as ex:
            data = [g for g in ex.map(FC.make_graph, seeds) if g is not None]
        gs = [FC.to_dev(g, dev) for g in data]
        st = F.evaluate(m, gs, dev)
        rows.append(st)
        print(f"  测试集r{rnd:>2}: GNN={st[1]:.4f}% 贪心={st[0]:.4f}% "
              f"增益={st[2]:+.4f}pp 修正率={st[3]:.1f}% 用时{time.time()-t:.0f}s", flush=True)

    g = np.array([r[1] for r in rows])
    print("=" * 72, flush=True)
    print(f"同一模型跨测试集: GNN 均值={g.mean():.4f}% 标准差={g.std():.4f} "
          f"极差={g.max()-g.min():.4f}pp", flush=True)
    print("若此极差接近 history 的 0.50pp 极差, 说明波动主要来自测试集差异。", flush=True)


if __name__ == '__main__':
    main()
