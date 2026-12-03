#!/usr/bin/env python
"""在【正确的标准图】上测 GNN——14600星/875mm/每纤5候选/权重贪心95.12%。

修正之前的bug：所有参数显式传递，不再用模块级N_STARS。
干净的训练/测试分离：N张训练图训一个模型，M张独立测试图只做前向。

对比训练目标：bce / focal / anchor_pair
判据：GNN能否在独立测试图上稳定超过权重贪心(95.12%)。

用法: python gnn_on_standard_graph.py
"""
import os, sys, time, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as FN
from scipy.sparse import coo_matrix
from scipy.optimize import milp, Bounds, LinearConstraint

# 作者代码仅用于旧的 LAMOST 生图(gen_graph)。JUST 生图只用本模块的 greedy/features,
# 不依赖作者代码 —— 找不到时给占位对象, 保证 import 本模块不崩。
try:
    import data_generator as dg
except ImportError:
    class _Stub:
        COLLISION_THRESHOLD = 6.0
        def generate_lamost_fibers(self): raise RuntimeError("需要作者代码 data_generator.py")
        def generate_random_stars(self, *a): raise RuntimeError("需要作者代码 data_generator.py")
        def build_candidates_and_conflicts(self, *a): raise RuntimeError("需要作者代码 data_generator.py")
    dg = _Stub()

N_STARS = int(os.environ.get("N_STARS", 14600))
COLLISION = float(os.environ.get("COLLISION", 12.0))
EPOCHS = int(os.environ.get("EPOCHS", 50))
N_TRAIN = int(os.environ.get("N_TRAIN", 6))
N_TEST = int(os.environ.get("N_TEST", 8))
SEED = int(os.environ.get("SEED", 20261126))
GAMMA = float(os.environ.get("GAMMA", 2.0))
dg.COLLISION_THRESHOLD = COLLISION


def gen_graph(seed):
    random.seed(seed); np.random.seed(seed)
    fibers = dg.generate_lamost_fibers()
    stars = dg.generate_random_stars(N_STARS)
    cand, groups_raw = dg.build_candidates_and_conflicts(fibers, stars)
    n = len(cand)
    w = np.array([c[2] for c in cand], np.float64)
    fid = np.array([c[0] for c in cand], np.int64)
    key2idx = {(int(f),int(s)):i for i,(f,s,_) in enumerate(cand)}
    groups = []
    for grp in groups_raw:
        gi = [key2idx[(int(f),int(s))] for f,s in grp]
        if len(gi) > 1: groups.append(gi)
    rr,cc=[],[]
    for r,gp in enumerate(groups):
        for u in gp: rr.append(r);cc.append(u)
    A=coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(groups),n)).tocsr()
    M=(A.T@A).tocsr(); M.setdiag(0); M.eliminate_zeros()
    return dict(w=w,fid=fid,n=n,groups=groups,A=A,M=M)


def exact(w,A,time_limit=None,gap=0.0):
    """精确求解 MWIS；超时安全。
    正常返回 (目标值, 0/1解)。若超时且已有 incumbent，返回 (下界目标, 该解) 并在
    res 上标记 status；若连可行解都没有，返回 (nan, None)，调用方必须处理 None。
    time_limit/gap 可从环境变量 EXACT_TIME_LIMIT / EXACT_GAP 覆盖。"""
    import os
    if time_limit is None:
        time_limit = float(os.environ.get("EXACT_TIME_LIMIT", 300))
    if gap is None:
        gap = float(os.environ.get("EXACT_GAP", 0.0))
    res = milp(c=-w, integrality=np.ones(len(w)), bounds=Bounds(0,1),
               constraints=LinearConstraint(A,-np.inf,1),
               options={"mip_rel_gap":gap, "time_limit":time_limit})
    if res.x is None:
        # 没有任何可行整数解（超时前未找到 incumbent）
        return float("nan"), None
    x = (res.x > 0.5).astype(np.float32)
    val = float(w @ x)                      # 用解直接算目标，不依赖 res.fun 的 inf/sign
    if res.status != 0:
        print(f"[exact] 未证最优 status={res.status} msg={res.message} "
              f"返回incumbent目标={val:.4f} (真实最优>=此值)", flush=True)
    return val, x


def greedy(score,M):
    n=len(score);sel=np.zeros(n,bool);blk=np.zeros(n,bool)
    for u in np.argsort(-score):
        u=int(u)
        if not blk[u]:
            sel[u]=True;blk[u]=True
            blk[M.indices[M.indptr[u]:M.indptr[u+1]]]=True
    return sel


def features(w,M):
    n=len(w);deg=np.diff(M.indptr).astype(np.float32)
    ind,ptr=M.indices,M.indptr
    nbr_sum=np.array([w[ind[ptr[u]:ptr[u+1]]].sum() for u in range(n)])
    nbr_max=np.array([w[ind[ptr[u]:ptr[u+1]]].max() if deg[u] else 0 for u in range(n)])
    wf=(w-w.mean())/(w.std()+1e-8)
    F=np.stack([wf,np.log1p(deg),np.sqrt(deg),np.log1p(nbr_sum),np.log1p(nbr_max)],1)
    return ((F-F.mean(0))/(F.std(0)+1e-8)).astype(np.float32)


def focal_loss(logits,y,gamma=GAMMA,alpha=None):
    p=torch.sigmoid(logits)
    ce=FN.binary_cross_entropy_with_logits(logits,y,reduction="none")
    p_t=p*y+(1-p)*(1-y)
    loss=(1-p_t).pow(gamma)*ce
    if alpha is not None:
        loss=(alpha*y+(1-alpha)*(1-y))*loss
    return loss.mean()


def build_pairs(fid,y,w):
    us,vs=[],[]
    for f in np.unique(fid):
        idx=np.where(fid==f)[0]
        pos=idx[y[idx]>0.5];neg=idx[y[idx]<0.5]
        if len(pos)==0 or len(neg)==0:continue
        us.extend([pos[0]]*len(neg));vs.extend(neg.tolist())
    return np.array(us,np.int64),np.array(vs,np.int64)


class Net(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
        self.gate=nn.Parameter(torch.tensor(-6.0))
    def forward(self,x,wn,anchored):
        d=self.net(x).squeeze(-1)
        return wn+torch.sigmoid(self.gate)*d if anchored else d


def train_model(graphs,mode,epochs):
    """在所有训练图上训一个模型。"""
    xs=[torch.tensor(gd["F"]) for gd in graphs]
    ws=[torch.tensor(gd["wn"]) for gd in graphs]
    ys=[torch.tensor(gd["y"]) for gd in graphs]
    all_y=torch.cat(ys);pos=all_y.mean().item()
    anchored=mode!="bce"
    m=Net(xs[0].shape[1])
    optm=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4)
    pw=torch.tensor([min((1-pos)/max(pos,1e-3),200)])
    pairs=None
    if mode=="anchor_pair":
        pairs=[(torch.tensor(u),torch.tensor(v)) for u,v in
               [build_pairs(gd["g"]["fid"],gd["y"],gd["g"]["w"]) for gd in graphs]]
    for ep in range(epochs):
        for i in range(len(xs)):
            optm.zero_grad()
            s=m(xs[i],ws[i],anchored)
            if mode=="bce":
                loss=FN.binary_cross_entropy_with_logits(s,ys[i],pos_weight=pw)
            elif mode=="focal":
                loss=focal_loss(s,ys[i],alpha=min(1-pos,0.99))
            else:
                bce=FN.binary_cross_entropy_with_logits(s,ys[i],pos_weight=pw)
                uu,vv=pairs[i]
                loss=bce+2.0*FN.softplus(1.0-(s[uu]-s[vv])).mean()
            loss.backward();optm.step()
    m.eval()
    return m,anchored


def predict(m,anchored,gd):
    with torch.no_grad():
        return m(torch.tensor(gd["F"]),torch.tensor(gd["wn"]),anchored).numpy()


def run():
    t0=time.time()
    print(f"标准图GNN评估: {N_STARS}星 COLLISION={COLLISION} 训练{N_TRAIN}图 测试{N_TEST}图 {EPOCHS}ep",flush=True)
    graphs=[]
    for i in range(N_TRAIN+N_TEST):
        sd=SEED+1000+i*37
        g=gen_graph(sd)
        opt,y=exact(g["w"],g["A"])
        sel0=greedy(g["w"],g["M"])
        gacc=100*g["w"][sel0].sum()/opt
        F=features(g["w"],g["M"])
        wn=((g["w"]-g["w"].mean())/(g["w"].std()+1e-8)).astype(np.float32)
        cnt=np.bincount(g["fid"]);pf=cnt[cnt>0].mean()
        graphs.append(dict(g=g,opt=opt,y=y,F=F,wn=wn,gacc=gacc))
        tag="train" if i<N_TRAIN else "test"
        print(f"  [{tag}] 图{i+1}: n={g['n']} 每纤={pf:.1f} 权重贪心={gacc:.4f}% 正样本={100*y.mean():.2f}%",flush=True)
    train=graphs[:N_TRAIN];test=graphs[N_TRAIN:]
    modes=["bce","focal","anchor_pair"]
    trained={}
    for m in modes:
        print(f"\n训练 {m}...",flush=True)
        trained[m]=train_model(train,m,EPOCHS)

    print("\n独立测试图:",flush=True)
    print(f"{'#':>3} {'权重贪心':>10} "+" ".join(f"{m:>14}" for m in modes),flush=True)
    rows=[]
    for k,gd in enumerate(test):
        accs=[]
        for m in modes:
            model,anchored=trained[m]
            score=predict(model,anchored,gd)
            sel=greedy(score,gd["g"]["M"])
            accs.append(100*gd["g"]["w"][sel].sum()/gd["opt"])
        print(f"{k+1:>3} {gd['gacc']:>10.4f} "+" ".join(f"{a:>14.4f}" for a in accs),flush=True)
        rows.append([gd["gacc"]]+accs)
    r=np.array(rows)
    print("\n汇总(独立测试图):",flush=True)
    print(f"  权重贪心={r[:,0].mean():.4f}%",flush=True)
    for j,m in enumerate(modes):
        d=r[:,j+1]-r[:,0]
        print(f"  {m:<12}={r[:,j+1].mean():.4f}% 差值={d.mean():+.4f}pp 胜/负={(d>0).sum()}/{(d<0).sum()}",flush=True)
    print(f"总用时 {time.time()-t0:.1f}s",flush=True)


if __name__=="__main__":
    run()
