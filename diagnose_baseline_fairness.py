#!/usr/bin/env python
"""诊断：同台竞技里 GA/NFA 是否实现不公平？

疑点：
  1. GA 87% < Greedy 92% —— GA 应该至少能退化到纯权重贪心
  2. NFA 78% —— top_k=2 是否太保守
  3. Greedy(log-eff) 93.6% > 权重 92.1% —— 是否合理

检查：
  - GA 解码用 keys*w，纯权重贪心对应 keys 全相等（不在初始种群里）
    测：把纯权重贪心的 key 注入初始种群，GA 是否立刻 >= Greedy
  - GA 更长预算（10s）是否追上
  - NFA 不同 top_k (2/4/8/全部)
"""
import os, sys, time, math, random
from collections import defaultdict
import numpy as np
sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import author_gen_trap as ag
from author_gen_trap import gen_with_hotspots, to_matrix, exact
from head_to_head import build_adj, solve_ga, solve_nfa, greedy_by_score

ag.N_STARS = 8000; ag.COLLISION = 12.0; ag.HOT_RATIO = 0.0
import data_generator as dg
dg.COLLISION_THRESHOLD = 12.0

sd = 20261126 + 20000 + 101
fibers, stars, cand, grps = gen_with_hotspots(sd)
w, A, _, _ = to_matrix(cand, grps)
opt, y, t_hi, nb = exact(w, A)
M = build_adj(A)
n = len(w)
fiber = np.array([c[0] for c in cand], np.int64)
deg = np.diff(M.indptr).astype(float)
print(f"图: {n}节点 {M.nnz//2}边 opt={opt:.0f} HiGHS={t_hi:.3f}s B&B={nb}")

g_w = greedy_by_score(w, M)
print(f"\nGreedy(权重) = {100*w[g_w].sum()/opt:.4f}%")
g_eff = greedy_by_score(np.log1p(w)/(deg+1), M)
print(f"Greedy(log-eff) = {100*w[g_eff].sum()/opt:.4f}%")

# GA 不同预算
for T in [2, 5, 10]:
    t = time.perf_counter(); v = solve_ga(w, M, T, sd); dt = time.perf_counter()-t
    print(f"GA({T}s) = {100*v/opt:.4f}%  (实跑{dt:.2f}s)")

# 关键诊断：把纯权重贪心的 key 注入 GA 初始种群
# 纯权重贪心 = keys 全相等 = 解码顺序即权重降序
def ga_with_injected(w, M, max_time, seed, inject):
    rng = np.random.default_rng(seed); POP = 25
    def decode(keys):
        pri = keys*w
        order = np.argsort(-pri)
        sel = np.zeros(len(w), bool); blocked = np.zeros(len(w), bool); tot = 0.0
        for u in order:
            u = int(u)
            if not blocked[u]:
                sel[u]=True; tot+=w[u]; blocked[u]=True
                blocked[M.indices[M.indptr[u]:M.indptr[u+1]]]=True
        return tot
    pop = [rng.random(len(w)) for _ in range(POP)]
    pop[0] = inject  # 注入"完美key"
    best = 0.0; t0=time.time()
    while time.time()-t0 < max_time:
        fits = [decode(ind) for ind in pop]
        best = max(best, max(fits))
        idx = np.argsort(-np.array(fits)); pop=[pop[i] for i in idx]
        new = pop[:5]
        while len(new)<POP:
            i1=int(rng.integers(0,POP-1)); i2=int(rng.integers(0,POP-1))
            mask=rng.random(len(w))<0.5
            child=np.where(mask,pop[i1],pop[i2])
            if rng.random()<0.2:
                mi=rng.integers(0,len(w),size=max(1,len(w)//20))
                child[mi]=rng.random(len(mi))
            new.append(child)
        pop=new
    return best

perfect_key = np.ones(n)  # keys全1 → pri=w → 纯权重贪心
v = ga_with_injected(w, M, 0.5, sd, perfect_key)
print(f"\nGA(注入完美key后0.5s) = {100*v/opt:.4f}%  <- 应>=Greedy权重")

# NFA 不同 top_k
print("\nNFA top_k 扫描:")
for tk in [2, 4, 8, 20, 10000]:
    t=time.perf_counter(); v=solve_nfa(w, M, fiber, tk); dt=time.perf_counter()-t
    print(f"  top_k={tk:<6} = {100*v/opt:.4f}%  ({dt:.3f}s)")
