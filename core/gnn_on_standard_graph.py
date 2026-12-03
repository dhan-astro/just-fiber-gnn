#!/usr/bin/env python
"""独立实现的 MWIS 工具函数（仅 greedy）。

本模块只保留一个函数：冲突图上的权重贪心构造独立集。
这是教科书式的贪心算法（按分数降序扫描，冲突则跳过），
是本仓库独立编写的实现，不复制、不依赖任何第三方求解器的代码。

JUST 生图与训练只用这里的 greedy()；其余历史 LAMOST 实验代码已移除。
"""
import numpy as np


def greedy(score, M):
    """按 score 降序贪心构造独立集：选中 u 即屏蔽其所有邻居（不可逆）。

    参数:
        score: (n,) 打分数组（可以是权重 w，也可以是 w+λ·delta）
        M:     (n,n) scipy.sparse 冲突邻接矩阵
    返回:
        sel:   (n,) bool 数组，True=选中
    """
    n = len(score)
    sel = np.zeros(n, dtype=bool)
    blk = np.zeros(n, dtype=bool)
    for u in np.argsort(-score):
        u = int(u)
        if not blk[u]:
            sel[u] = True
            blk[u] = True
            blk[M.indices[M.indptr[u]:M.indptr[u+1]]] = True
    return sel
