#!/usr/bin/env python
"""自动寻找甜点 λ 的通用模块 (auto sweet-spot finder)。

核心原理:
  score = w + λ·Δ, λ 不需要训练/标签。
  贪心解码后 Σw 可直接算(不需 opt), 所以:
    对一组候选 λ 各跑一次贪心, 选 Σw 最大的 λ = 该图的甜点。

关键性质:
  1) λ=0 永远在候选里 -> 自动结果 ≥ 纯权重贪心 (底线保证)
  2) 逐图自适应 -> 10w自动选λ≈1, 25w自动选λ≈0.05, 无需手动调
  3) 不依赖 opt / 精确标签 (合法, 因为Σw就是MWIS目标本身)

提供两个函数:
  find_best_lambda(w, delta, M, lams) -> (best_lambda, best_sel, best_sum, all_sums)
  decode_auto(w, delta, M, lams)      -> 选中集合 (直接调用)

用法:
  from auto_lambda import find_best_lambda, decode_auto
  lam, sel, total, table = find_best_lambda(w, delta, M)
  sel = decode_auto(w, delta, M)

自测: python auto_lambda.py
"""
import os
import numpy as np


def greedy(score, M):
    """权重贪心: 按score降序, 不冲突则选。"""
    sel = np.zeros(len(score), bool)
    blk = np.zeros(len(score), bool)
    for u in np.argsort(-score):
        u = int(u)
        if not blk[u]:
            sel[u] = True; blk[u] = True
            blk[M.indices[M.indptr[u]:M.indptr[u+1]]] = True
    return sel


DEFAULT_LAMS = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]


def find_best_lambda(w, delta, M, lams=DEFAULT_LAMS, verbose=False):
    """自动找甜点: 扫候选λ, 选贪心后Σw最大的。

    返回:
      best_lambda: 最优λ
      best_sel   : 该λ下的选中集合(bool)
      best_sum   : 该λ下的Σw
      all_sums   : {λ: Σw} 明细
    """
    all_sums = {}
    best_lam, best_sel, best_sum = None, None, -1.0
    for lam in lams:
        sc = w + lam * delta
        sel = greedy(sc, M)
        total = float(w[sel].sum())
        all_sums[lam] = total
        if total > best_sum:          # 严格大于 -> 平局时倾向更小的λ(更保守)
            best_sum, best_lam, best_sel = total, lam, sel
    if verbose:
        base = all_sums.get(0, 0.0)
        print("  自动寻优 λ 扫描:")
        for lam in lams:
            mark = " <-- 甜点" if lam == best_lam else ""
            print(f"    λ={lam:>5}: Σw={all_sums[lam]:.0f} "
                  f"({100*(all_sums[lam]/base-1):+.4f}%){mark}")
    return best_lam, best_sel, best_sum, all_sums


def decode_auto(w, delta, M, lams=DEFAULT_LAMS):
    """直接返回自动寻优后的选中集合(最简接口)。"""
    _, sel, _, _ = find_best_lambda(w, delta, M, lams)
    return sel


if __name__ == "__main__":
    # 自测: 构造一个小图, 验证 λ=0 底线 + 自动选优
    import sys
    sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
    from author_graph_cache import get_graph
    import gnn_on_standard_graph as G
    cg = get_graph(0)
    w, M = cg["w"], cg["M"]
    rng = np.random.default_rng(0)
    # 模拟一个"有用的"GNN修正: 在真实甜点方向加噪声
    opt_sel = G.greedy(w, M)
    delta = rng.normal(0, 1, len(w)).astype(np.float64)
    delta = delta / (delta.std()+1e-8) * w.std() * 0.01

    base_sum = float(w[greedy(w, M)].sum())
    lam, sel, total, table = find_best_lambda(w, delta, M, verbose=True)
    auto_sum = float(w[sel].sum())
    print(f"\n  纯权重贪心 Σw = {base_sum:.0f}")
    print(f"  自动寻优   Σw = {auto_sum:.0f}  (λ={lam})")
    print(f"  底线校验: 自动 ≥ 纯权重 ? {auto_sum >= base_sum}  "
          f"(必须True, 因为λ=0在候选里)")
