# -*- coding: utf-8 -*-
"""
强基线 2/3：NCF（神经协同过滤）与 LightGCN（图卷积协同过滤）适配到回复预测

- NCF：用户/批注 ID 嵌入 + 数值特征 → MLP → pairwise 训练
- LightGCN：用户—批注二部图，2 层传播，BPR 训练，仅用 ID 信号（无特征）

用法：python algolib/reply_baselines_nn.py --which ncf|lightgcn|all
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "algolib", "cache_big_task.pkl")
FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]
SEED = 20261209


def load():
    df = pd.read_pickle(CACHE)
    if "gkey" not in df.columns:
        df["gkey"] = df["uid"].astype(str) + "|" + df["t"].astype(str)
    cut = df["t"].quantile(0.8)
    return df[df.t <= cut].reset_index(drop=True), df[df.t > cut].reset_index(drop=True)


def gnorm(d):
    X = d[FEATS].to_numpy(float)
    key = d["gkey"].to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ndcg(d, k=10):
    vals = []
    for _, g in d.groupby("gkey"):
        g = g.sort_values("score", ascending=False)
        y = g["label"].to_numpy()
        if y.sum() == 0:
            continue
        top, ideal = y[:k], sorted(y, reverse=True)[:k]
        dcg = sum(v / np.log2(i + 2) for i, v in enumerate(top))
        idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
        vals.append(dcg / idcg if idcg > 0 else 0)
    return float(np.mean(vals)) if vals else 0.0


def build_pairs(tr, Xtr, ktr):
    y = tr["label"].to_numpy(int)
    order = np.argsort(ktr)
    ks, xs = ktr[order], order
    b = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, bb in zip(b[:-1], b[1:]):
        idx = xs[a:bb]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    return np.array(pos), np.array(neg)


class NCF(nn.Module):
    def __init__(self, n_users, n_items, dim=32, nfeat=5):
        super().__init__()
        self.ue = nn.Embedding(n_users, dim)
        self.ie = nn.Embedding(n_items, dim)
        nn.init.normal_(self.ue.weight, std=0.05)
        nn.init.normal_(self.ie.weight, std=0.05)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim + nfeat, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, u, i, f):
        return self.mlp(torch.cat([self.ue(u), self.ie(i), f], dim=1)).squeeze(-1)


def run_ncf(tr, te):
    users = {u: k for k, u in enumerate(tr["uid"].unique())}
    items = {a: k for k, a in enumerate(pd.concat([tr["rpid"], te["rpid"]]).unique())}
    Xtr = torch.tensor(gnorm(tr), dtype=torch.float32)
    Xte = torch.tensor(gnorm(te), dtype=torch.float32)
    utr = torch.tensor([users.get(u, 0) for u in tr["uid"]])
    itr = torch.tensor([items.get(a, 0) for a in tr["rpid"]])
    ute = torch.tensor([users.get(u, 0) for u in te["uid"]])
    ite = torch.tensor([items.get(a, 0) for a in te["rpid"]])

    ktr = tr["gkey"].to_numpy()
    pos, neg = build_pairs(tr, Xtr.numpy(), ktr)
    model = NCF(len(users), len(items))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    pos_t, neg_t = torch.tensor(pos), torch.tensor(neg)
    bs = 2048
    rng = np.random.default_rng(SEED)
    for ep in range(3):
        perm = rng.permutation(len(pos))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            p, n = pos_t[idx], neg_t[idx]
            sp = model(utr[p], itr[p], Xtr[p])
            sn = model(utr[n], itr[n], Xtr[n])
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"  NCF epoch {ep+1} done", flush=True)

    with torch.no_grad():
        s = model(ute, ite, Xte).numpy()
    t = te.copy(); t["score"] = s
    # 冷启动下绝大多数用户/批注无嵌入，得分全为 0；此时 NDCG 无意义（并列分数会受原始顺序影响）
    nonzero = float((s != 0).mean())
    n_val = ndcg(t) if nonzero > 0.9 else float("nan")
    return auc(s, te["label"].to_numpy()), n_val, nonzero


def run_lightgcn(tr, te):
    """纯 ID 的 LightGCN（无特征），用于说明协同过滤在稀疏场景下的上限"""
    users = {u: k for k, u in enumerate(tr["uid"].unique())}
    items = {a: k for k, a in enumerate(pd.concat([tr["rpid"], te["rpid"]]).unique())}
    n_u, n_i = len(users), len(items)
    nu = n_u + n_i

    pos_tr = tr[tr.label == 1]
    edges = [(users[u], n_u + items[a]) for u, a in zip(pos_tr["uid"], pos_tr["rpid"])
             if u in users and a in items]
    ei = torch.tensor([[a, b] for a, b in edges], dtype=torch.long).t()
    ei = torch.cat([ei, ei.flip(0)], dim=1)

    # 归一化邻接
    deg = torch.zeros(nu)
    deg.index_add_(0, ei[0], torch.ones(ei.shape[1]))
    dinv = deg.pow(-0.5); dinv[torch.isinf(dinv)] = 0
    vals = dinv[ei[0]] * dinv[ei[1]]

    emb = torch.nn.Embedding(nu, 32)
    torch.nn.init.normal_(emb.weight, std=0.05)

    def propagate():
        x = emb.weight
        xs = [x]
        for _ in range(2):
            out = torch.zeros_like(x)
            out.index_add_(0, ei[0], x[ei[1]] * vals.unsqueeze(1))
            x = out
            xs.append(x)
        return torch.stack(xs, 0).mean(0)

    opt = torch.optim.Adam(emb.parameters(), lr=1e-2)
    pos_u = np.array([users[u] for u in pos_tr["uid"]])
    pos_i = np.array([n_u + items[a] for a in pos_tr["rpid"]])
    rng = np.random.default_rng(SEED)
    all_items = np.arange(n_u, nu)
    for ep in range(3):
        perm = rng.permutation(len(pos_u))
        for s in range(0, len(perm), 2048):
            idx = perm[s:s + 2048]
            E = propagate()
            u_vec = E[torch.tensor(pos_u[idx])]
            i_vec = E[torch.tensor(pos_i[idx])]
            negs = torch.tensor(rng.choice(all_items, size=len(idx)))
            n_vec = E[negs]
            loss = -torch.log(torch.sigmoid((u_vec * i_vec).sum(1) - (u_vec * n_vec).sum(1)) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"  LightGCN epoch {ep+1} done", flush=True)

    with torch.no_grad():
        E = propagate()
    ute = torch.tensor([users.get(u, -1) for u in te["uid"]])
    ite = torch.tensor([n_u + items.get(a, -1) for a in te["rpid"]])
    s = np.zeros(len(te))
    ok = (ute >= 0) & (ite >= n_u)
    s[ok.numpy()] = (E[ute[ok]] * E[ite[ok]]).sum(1).numpy()
    t = te.copy(); t["score"] = s
    # 冷启动下绝大多数用户/批注无嵌入，得分全为 0；此时 NDCG 无意义（并列分数会受原始顺序影响）
    nonzero = float((s != 0).mean())
    n_val = ndcg(t) if nonzero > 0.9 else float("nan")
    return auc(s, te["label"].to_numpy()), n_val, nonzero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all")
    args = ap.parse_args()
    torch.manual_seed(SEED)
    tr, te = load()
    print(f"train {len(tr):,}｜test {len(te):,}")
    rows = []
    if args.which in ("ncf", "all"):
        res = run_ncf(tr, te); a, n = res[0], res[1]
        print(f"NCF: AUC {a:.4f}｜NDCG@10 {n:.4f}")
        rows.append(("NCF（神经协同过滤）", a, n))
    if args.which in ("lightgcn", "all"):
        res = run_lightgcn(tr, te); a, n, nz = res[0], res[1], res[2]
        print(f"LightGCN: AUC {a:.4f}｜NDCG@10 {n}｜非零得分比例 {nz:.1%}")
        rows.append(("LightGCN（图卷积协同过滤）", a, n))

    p = os.path.join(BASE, "algolib", "reply_baselines_nn.md")
    lines = ["# 任务 B 强基线：NCF / LightGCN\n", "| 方法 | AUC | NDCG@10 |", "|---|---|---|"]
    for name, a, n in rows:
        n_txt = "—" if (isinstance(n, float) and np.isnan(n)) else f"{n:.4f}"
        lines.append(f"| {name} | {a:.4f} | {n_txt} |")
    lines.append("\n> 对照：线性融合 0.7577 / LightGBM 0.7918。")
    lines.append("> LightGCN 在冷启动下大量用户/批注无嵌入，NDCG 失效（以 — 表示）。")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
