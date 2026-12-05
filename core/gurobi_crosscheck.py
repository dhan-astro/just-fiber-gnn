#!/usr/bin/env python
"""多 MIP 求解器精确解交叉验证: HiGHS / Gurobi / CBC / SCIP (opt 一致性 + 速度)。

用途: 证明精度分母 opt 不依赖特定求解器 —— 四个独立 MIP 求解器在同一问题上
给出相同的最优值。这是论文里"精确解 oracle"可信度的加分项。

求解器:
  - HiGHS : SciPy milp, 主 oracle, 无规模限制
  - Gurobi: 本机为 size-limited 许可证(2000变量/2000约束), JUST全图~2500节点超限,
            因此用 1000 节点诱导子图验证; FULL_LICENSE=1 可在全图验证
  - CBC   : pulp 2.7 自带, 无规模限制
  - SCIP  : pyscipopt 6.3 自带, 无规模限制, 显式 setObjective + limits/gap=0

精度注意: CBC/SCIP 经文本/浮点转换有 ~1e-8 相对精度损失(实测 opt 差 ~0.05/270万),
          故一致性判据: Gurobi 1e-3, CBC/SCIP 0.1。

用法:
  python gurobi_crosscheck.py
  N_TEST=5 SUB_N=1000 python gurobi_crosscheck.py
  FULL_LICENSE=1 python gurobi_crosscheck.py              # 需完整 Gurobi 许可证
  WITH_CBC=0 WITH_SCIP=0 python gurobi_crosscheck.py      # 跳过 CBC/SCIP
"""
import os, sys, time, numpy as np, scipy.sparse as sp
from scipy.optimize import milp, Bounds, LinearConstraint
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))

import gurobipy as gp
from ckpt_benchmark import load_random_test
import just_continual as JC

WITH_CBC = os.environ.get("WITH_CBC", "1") == "1"
WITH_SCIP = os.environ.get("WITH_SCIP", "1") == "1"

N_TEST = int(os.environ.get("N_TEST", 3))
SUB_N = int(os.environ.get("SUB_N", 1000))
TEST_SEED = int(os.environ.get("TEST_SEED", 20261203))
FULL = os.environ.get("FULL_LICENSE", "0") == "1"


def sub_graph(gd, max_nodes):
    """取前 max_nodes 节点的诱导子图, 只保留两端都在内的冲突组。"""
    n = min(max_nodes, len(gd["w"]))
    origA = gd["A"].tocsr()
    groups_ok = []
    for r in range(origA.shape[0]):
        cols = origA.indices[origA.indptr[r]:origA.indptr[r+1]]
        if np.all(cols < n):
            groups_ok.append(r)
    A_sub = origA[groups_ok][:, :n].tocsr()
    return gd["w"][:n], A_sub


def gurobi_solve(w, A):
    m = gp.Model()
    m.setParam("OutputFlag", 0)
    x = m.addMVar(len(w), vtype=gp.GRB.BINARY)
    m.addConstr(A @ x <= 1)
    m.setObjective(w @ x, gp.GRB.MAXIMIZE)
    t = time.time()
    m.optimize()
    dt = time.time() - t
    return dt, (float(m.ObjVal) if m.Status == gp.GRB.OPTIMAL else None), m.Status


def highs_solve(w, A):
    t = time.time()
    r = milp(c=-w.astype(float), integrality=np.ones(len(w)), bounds=Bounds(0, 1),
             constraints=LinearConstraint(A, -np.inf, 1), options={"mip_rel_gap": 0.0})
    return time.time() - t, (float(-r.fun) if r.x is not None else None)


def cbc_solve(w, A):
    """pulp 自带 CBC, 无规模限制。"""
    import pulp
    prob = pulp.LpProblem("mwis", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(len(w))]
    for r in range(A.shape[0]):
        cols = A.indices[A.indptr[r]:A.indptr[r+1]]
        prob += pulp.lpSum(x[int(c)] for c in cols) <= 1
    prob += pulp.lpSum(float(w[i]) * x[i] for i in range(len(w)))
    t = time.time()
    st = prob.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=0))
    dt = time.time() - t
    obj = float(pulp.value(prob.objective)) if st == pulp.LpStatusOptimal else None
    return dt, obj


def scip_solve(w, A):
    """pyscipopt 自带 SCIP, 无规模限制。须显式 setObjective。"""
    from pyscipopt import Model, quicksum
    m = Model()
    m.hideOutput()
    m.setParam("limits/gap", 0.0)
    x = {i: m.addVar(vtype="B") for i in range(len(w))}
    for r in range(A.shape[0]):
        cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
        m.addCons(quicksum(x[int(c)] for c in cols) <= 1)
    m.setObjective(quicksum(float(w[i]) * x[i] for i in range(len(w))), "maximize")
    t = time.time()
    m.optimize()
    dt = time.time() - t
    obj = float(m.getObjVal()) if m.getStatus() == "optimal" else None
    return dt, obj


def main():
    solvers = ["HiGHS", "Gurobi"] + (["CBC"] if WITH_CBC else []) + (["SCIP"] if WITH_SCIP else [])
    print("=" * 100)
    print(f"  多 MIP 求解器精确解交叉验证 | N_TEST={N_TEST} "
          f"{'全图' if FULL else f'子图{SUB_N}节点(Gurobi受限许可证)'}")
    print(f"  求解器: {' / '.join(solvers)}")
    print("=" * 100)
    cat = JC.load_catalog()
    test = load_random_test(cat, N_TEST, TEST_SEED)
    rows = []
    for i, gd in enumerate(test):
        w, A = (gd["w"], gd["A"]) if FULL else sub_graph(gd, SUB_N)
        t_h, opt_h = highs_solve(w, A)
        t_g, opt_g, _ = gurobi_solve(w, A)
        t_c, opt_c = cbc_solve(w, A) if WITH_CBC else (0.0, None)
        t_s, opt_s = scip_solve(w, A) if WITH_SCIP else (0.0, None)
        ok_g = opt_h is not None and opt_g is not None and abs(opt_h - opt_g) < 1e-3
        ok_c = opt_h is not None and opt_c is not None and abs(opt_h - opt_c) < 0.1
        ok_s = opt_h is not None and opt_s is not None and abs(opt_h - opt_s) < 0.1
        rows.append((len(w), t_h, t_g, t_c, t_s, ok_g, ok_c, ok_s))
        print(f"  图{i+1:>2}: n={len(w):>4}  "
              f"HiGHS={1000*t_h:>6.1f}ms  Gurobi={1000*t_g:>6.1f}ms  "
              f"CBC={1000*t_c:>6.1f}ms  SCIP={1000*t_s:>6.1f}ms  "
              f"一致 G={int(ok_g)} C={int(ok_c)} S={int(ok_s)}  opt={opt_h:.0f}", flush=True)
    print("-" * 100)
    print(f"  一致率: Gurobi {sum(r[5] for r in rows)}/{len(rows)} | "
          f"CBC {sum(r[6] for r in rows)}/{len(rows)} | "
          f"SCIP {sum(r[7] for r in rows)}/{len(rows)}")
    print(f"  平均解时: HiGHS {1000*np.mean([r[1] for r in rows]):.2f}ms | "
          f"Gurobi {1000*np.mean([r[2] for r in rows]):.2f}ms | "
          f"CBC {1000*np.mean([r[3] for r in rows]):.2f}ms | "
          f"SCIP {1000*np.mean([r[4] for r in rows]):.2f}ms")
    print("=" * 100)


if __name__ == "__main__":
    main()
