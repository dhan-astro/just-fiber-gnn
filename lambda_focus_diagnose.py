#!/usr/bin/env python
"""诊断: 16w甜点为何是0.5(候选整点)? 是没对准还是真甜点?

疑点:
  1) 0.5 是候选列表[0,0.02,0.05,0.1,0.2,0.5,1,2,5]里的整点, 可能粗网格没对准真甜点
  2) 内部25w验证甜点0.05, 用户正式跑25w甜点0.5 -> 训练随机性导致delta幅度不同
  3) delta归一化到w.std()量级, 但"有效修正幅度"因训练而异 -> λ数值不稳定

诊断:
  16w节点, 3次不同torch种子训练, 每次做【细粒度λ扫描】(0~1.5, 步长0.02, 76个点)
  输出: 每次的甜点λ(细网格) / 粗网格会选到的λ / 提升 / 曲线形状
  看: 甜点是否稳定? 粗网格0.5是真甜点还是伪影?

环境变量: SEEDS=0,1,2 EPOCHS=70 N_TRAIN=1 N_TEST=1
固定作者图16w / COLLISION=6 / 命令给用户本地跑。
"""
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, r"C:/Users/Administrator/WorkBuddy/2026-11-26-20-15-37")
import guarded_decode as GD
from auto_lambda import find_best_lambda, DEFAULT_LAMS

SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
EPOCHS = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 1))
N_TEST = int(os.environ.get("N_TEST", 1))
SEED = 20261126
N_STARS = int(round(160000 / 1.5))
FINE_LAMS = np.round(np.arange(0, 1.51, 0.02), 3)   # 细网格 0~1.5 步长0.02


def build():
    graphs = []
    for i in range(N_TRAIN + N_TEST):
        g = GD.gen_graph(SEED + 1000 + i*37, N_STARS)
        F = GD.features(g["w"], g["M"])
        ei = np.vstack([g["M"].tocoo().row, g["M"].tocoo().col]).astype(np.int64)
        pairs = []
        rng = np.random.default_rng(SEED + i)
        for f in np.unique(g["fid"]):
            idx = np.where(g["fid"] == f)[0]
            if len(idx) < 2: continue
            hi = idx[np.argsort(-g["w"][idx])[:max(1,len(idx)//2)]]
            lo = idx[np.argsort(g["w"][idx])[:max(1,len(idx)//2)]]
            pairs.append((rng.choice(hi), rng.choice(lo)))
        graphs.append(dict(g=g, F=F, ei=ei, pairs=np.array(pairs,dtype=np.int64)))
    return graphs


def train_with_seed(graphs, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    xs = [torch.tensor(gd["F"]) for gd in graphs]
    eis = [torch.tensor(gd["ei"], dtype=torch.int64) for gd in graphs]
    ps = [(torch.tensor(gd["pairs"][:,0]), torch.tensor(gd["pairs"][:,1])) for gd in graphs]
    m = GD.ScoreNet(xs[0].shape[1])
    optm = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(epochs):
        for i in range(len(xs)):
            optm.zero_grad(); sc = m(xs[i], eis[i]); u,v = ps[i]
            loss = torch.nn.functional.softplus(0.5-(sc[u]-sc[v])).mean()
            loss.backward(); optm.step()
    m.eval()
    return m


def main():
    t0 = time.time()
    print(f"甜点对焦诊断: 16w节点, {len(SEEDS)}次训练, 细网格λ={FINE_LAMS[0]}~{FINE_LAMS[-1]} 步长0.02", flush=True)
    print(f"粗网格(自动寻优实际用的)={DEFAULT_LAMS}", flush=True)
    graphs = build()
    train = graphs[:N_TRAIN]; test = graphs[N_TRAIN:]
    print(f"\n{'seed':>5} {'粗网格选λ':>10} {'细网格甜点λ':>12} {'细网格Σw':>13} "
          f"{'粗网格Σw':>13} {'差':>10}", flush=True)
    fine_best, coarse_best = [], []
    for sd in SEEDS:
        m = train_with_seed(train, EPOCHS, sd)
        with torch.no_grad():
            delta = m(torch.tensor(test[0]["F"]), torch.tensor(test[0]["ei"], dtype=torch.int64)).numpy()
        delta = delta/(delta.std()+1e-8)*test[0]["g"]["w"].std()
        w, M = test[0]["g"]["w"], test[0]["g"]["M"]
        # 细网格
        fine_sums = [float(w[GD.greedy(w+l*delta, M)].sum()) for l in FINE_LAMS]
        fi = int(np.argmax(fine_sums))
        fl, fs = FINE_LAMS[fi], fine_sums[fi]
        # 粗网格
        cl, _, cs, _ = find_best_lambda(w, delta, M, DEFAULT_LAMS)
        print(f"{sd:>5} {cl:>10} {fl:>12.3f} {fs:>13.0f} {cs:>13.0f} {fs-cs:>+10.0f}", flush=True)
        fine_best.append(fl); coarse_best.append(cl)
        # 打印细网格曲线峰值附近(前5)
        top5 = np.argsort(-np.array(fine_sums))[:5]
        print(f"      细网格Top5: " + " ".join(f"λ={FINE_LAMS[i]:.2f}:{fine_sums[i]:.0f}" for i in sorted(top5)), flush=True)
    print(f"\n甜点稳定性: 细网格={fine_best} 粗网格={coarse_best}", flush=True)
    print(f"  细网格标准差={np.std(fine_best):.4f}  粗网格标准差={np.std(coarse_best):.4f}", flush=True)
    if np.std(coarse_best) > 0.05:
        print("  -> 粗网格甜点随训练种子大幅波动 => 0.5可能是对齐到候选整点的伪影", flush=True)
    print(f"总用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
