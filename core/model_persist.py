#!/usr/bin/env python
"""模型参数保存与加载 —— 训练完保留权重, 之后直接加载推理。

两种模式:
  train : 用标准环境训练 full 骨架(GATv2+全局), 保存权重到 .pt 文件
  infer : 加载已保存的权重, 在新图上推理(不重新训练), 报贪心 vs GNN 对比

保存内容(checkpoint):
  state_dict : 网络全部权重/偏置
  config     : 重建网络所需全部信息(model_type, in_dim, hidden, heads, teacher, epochs)
  说明        : teacher/解码配方不在网络里, 记在config便于复现

用法:
  python model_persist.py train   # 训练并保存
  python model_persist.py infer   # 加载并推理
环境变量: EPOCHS=70 N_TRAIN=3 MODEL=./model_full_exact.pt
"""
import os, sys, time, numpy as np, torch
import torch.nn.functional as FN

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import standard_env_correct as S
import gnn_on_standard_graph as G
import arch_retest_exact as A
from auto_lambda import find_best_lambda

MODE = sys.argv[1] if len(sys.argv) > 1 else "train"
MODEL_PATH = os.environ.get("MODEL", "model_full_exact.pt")
EPOCHS = int(os.environ.get("EPOCHS", 70))
N_TRAIN = int(os.environ.get("N_TRAIN", 3))
N_TEST = int(os.environ.get("N_TEST", 3))
TRAIN_SEEDS = [int(x) for x in os.environ.get("TRAIN_SEEDS", "0").split(",")]
MODEL_TYPE = os.environ.get("MODEL_TYPE", "full")
SEED = S.SEED


def save_model(m, path, in_dim, epochs, tseed):
    ckpt = {
        "state_dict": m.state_dict(),
        "config": {
            "model_type": MODEL_TYPE,
            "in_dim": int(in_dim),
            "hidden": A.H,
            "heads": A.HEADS,
            "teacher": "exact",
            "epochs": epochs,
            "train_seed": tseed,
            "n_train": N_TRAIN,
        },
    }
    torch.save(ckpt, path)
    nparams = sum(p.numel() for p in m.parameters())
    print(f"  [保存] 模型已写入 {path}  参数量={nparams:,}  文件大小={os.path.getsize(path)/1024:.0f}KB", flush=True)


def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"模型文件不存在: {path}")
    ckpt = torch.load(path, map_location="cpu")
    cfg = ckpt["config"]
    m = A.make_model(cfg["model_type"], cfg["in_dim"])
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    print(f"  [加载] {path} | 骨架={cfg['model_type']} teacher={cfg['teacher']} "
          f"epochs={cfg['epochs']} in_dim={cfg['in_dim']}", flush=True)
    return m, cfg


def train_mode():
    t0 = time.time()
    print("=" * 74, flush=True)
    print(f"  train 模式: 训练 {MODEL_TYPE} 骨架, exact teacher, {EPOCHS}ep", flush=True)
    print(f"  模型将保存到 {MODEL_PATH}", flush=True)
    print("=" * 74, flush=True)
    # 建训练图（标准环境 A, 物理参数固定）
    data = []
    for i in range(N_TRAIN):
        g = S.gen_graph(SEED + 1000 + i * 37, 875.0, 14600)
        opt, y = A.exact_vec(g["w"], g["A"])
        if opt is None: continue
        X = torch.tensor(S.features(g["w"], g["M"]), dtype=torch.float32)
        coo = g["M"].tocoo()
        ei = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64)
        gl = torch.tensor(A.global_feat(g), dtype=torch.float32)
        data.append(dict(X=X, ei=ei, gl=gl, pairs=A.exact_pairs(g, y, SEED + i)))
        print(f"    训练图{i+1}: n={g['n']}", flush=True)
    tseed = TRAIN_SEEDS[0]
    torch.manual_seed(tseed); np.random.seed(tseed)
    m = A.make_model(MODEL_TYPE, data[0]["X"].shape[1])
    op = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        for gd in data:
            op.zero_grad()
            sc = m(gd["X"], gd["ei"], gd["gl"])
            pr = gd["pairs"]
            u, v = torch.tensor(pr[:, 0]), torch.tensor(pr[:, 1])
            loss = FN.softplus(0.5 - (sc[u] - sc[v])).mean()
            loss.backward(); op.step()
        if (ep + 1) % 10 == 0:
            print(f"    epoch {ep+1}/{EPOCHS} loss={loss.item():.4f}", flush=True)
    m.eval()
    save_model(m, MODEL_PATH, data[0]["X"].shape[1], EPOCHS, tseed)
    print(f"  训练+保存用时 {time.time()-t0:.0f}s", flush=True)


def infer_mode():
    t0 = time.time()
    print("=" * 74, flush=True)
    print("  infer 模式: 加载已保存权重, 在新图上推理(无训练)", flush=True)
    print("=" * 74, flush=True)
    m, cfg = load_model(MODEL_PATH)
    # 用训练图之外的新图测试（seed 从 N_TRAIN 之后开始）
    print(f"\n  {'#':>3} {'权重贪心':>11} {'GNN打分':>11} {'增益':>11} {'甜点λ':>8}", flush=True)
    rows = []
    with torch.no_grad():
        for k in range(N_TEST):
            i = N_TRAIN + k
            g = S.gen_graph(SEED + 1000 + i * 37, 875.0, 14600)
            opt, y = A.exact_vec(g["w"], g["A"])
            if opt is None: continue
            X = torch.tensor(S.features(g["w"], g["M"]), dtype=torch.float32)
            coo = g["M"].tocoo()
            ei = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.int64)
            gl = torch.tensor(A.global_feat(g), dtype=torch.float32)
            w, M = g["w"], g["M"]
            base_sum = float(w[G.greedy(w, M)].sum())
            d = m(X, ei, gl).numpy()
            d = d / (d.std() + 1e-8) * w.std()
            lam, sel, total, _ = find_best_lambda(w, d, M, S.LAMS)
            assert total >= base_sum - 1e-6
            ga = 100 * base_sum / opt
            aa = 100 * total / opt
            print(f"  {k+1:>3} {ga:>10.4f}% {aa:>10.4f}% {aa-ga:>+10.4f}pp {lam:>8.2f}", flush=True)
            rows.append([ga, aa, aa - ga])
    if rows:
        r = np.array(rows)
        print(f"  {'均值':>3} {r[:,0].mean():>10.4f}% {r[:,1].mean():>10.4f}% "
              f"{r[:,2].mean():>+10.4f}pp  胜/负={(r[:,2]>0).sum()}/{(r[:,2]<0).sum()}", flush=True)
    print(f"  推理用时 {time.time()-t0:.0f}s (不含训练)", flush=True)


def main():
    if MODE == "train":
        train_mode()
    elif MODE == "infer":
        infer_mode()
    else:
        print("用法: python model_persist.py train | infer", flush=True)


if __name__ == "__main__":
    main()
