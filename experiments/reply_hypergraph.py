# -*- coding: utf-8 -*-
"""
任务 B 上的真·超图实验：用户—批注—知识点 异质超图 + 超边卷积

与之前 HyperLite（手工共现特征）不同，这里用**可学习的**超边卷积：
    X1 = σ(Dv^{-1/2} H De^{-1} H^T Dv^{-1/2} X0 W)
再与数值特征拼接，用 pairwise 损失端到端训练。

超边类型：
  1) 同内容超边：同一视频下的根批注
  2) 同读者超边：同一读者回复过的根批注
  3) 同知识点超边：同一标签下的根批注

用法：python algolib/reply_hypergraph.py
输出：algolib/reply_hypergraph_report.md
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib.reply_task import build  # noqa: E402

SEED = 20261203
FEATS = ["f_sim", "f_like", "f_rc", "f_len", "f_floor", "f_uact", "f_kp_pop"]


def load_tags():
    v = pd.read_csv(os.path.join(BASE, "data_bili", "clean", "B", "videos.csv"))
    out = {}
    for r in v.itertuples():
        tags = str(getattr(r, "tags", "") or "").split("|")
        out[r.bvid] = tags[0].strip() if tags and tags[0].strip() else "未知"
    return out


def build_graph(df):
    tags = load_tags()
    users = {u: i for i, u in enumerate(df["uid"].unique())}
    roots = {a: i + len(users) for i, a in enumerate(df["rpid"].unique())}
    tagset = {t: i + len(users) + len(roots) for i, t in enumerate(set(tags.get(b, "未知") for b in df["bvid"]))}
    N = len(users) + len(roots) + len(tagset)

    edges = []
    # 1) 同内容
    for bvid, g in df.groupby("bvid"):
        nodes = [roots[a] for a in g["rpid"].unique() if a in roots]
        if len(nodes) >= 2:
            edges.append(nodes)
    # 2) 同读者（正样本里的回复）
    pos = df[df.label == 1]
    for uid, g in pos.groupby("uid"):
        nodes = [roots[a] for a in g["rpid"].unique() if a in roots]
        if len(nodes) >= 2:
            edges.append(nodes)
    # 3) 同知识点
    for bvid, g in df.groupby("bvid"):
        t = tags.get(bvid, "未知")
        nodes = [roots[a] for a in g["rpid"].unique() if a in roots]
        if len(nodes) >= 2:
            nodes.append(tagset[t])
            edges.append(nodes)

    rows, cols = [], []
    for e, nodes in enumerate(edges):
        for n in nodes:
            rows.append(n); cols.append(e)
    H = torch.sparse_coo_tensor(
        torch.tensor([rows, cols]), torch.ones(len(rows)), (N, len(edges))
    ).coalesce()
    return H, users, roots, tagset, N


class HyperConv(nn.Module):
    def __init__(self, n_nodes, dim=32):
        super().__init__()
        self.X0 = nn.Embedding(n_nodes, dim)
        nn.init.normal_(self.X0.weight, std=0.1)
        self.W = nn.Linear(dim, dim, bias=False)

    def forward(self, H, dv_inv, de_inv):
        # H (N,E), 行归一化
        X = self.X0.weight
        agg = torch.sparse.mm(H.t(), X)          # (E,d)：先按超边聚合节点
        agg = agg * de_inv.unsqueeze(1)
        out = torch.sparse.mm(H, agg)            # (N,d)：再回到节点
        out = out * dv_inv.unsqueeze(1)
        return torch.relu(self.W(out))


class Model(nn.Module):
    def __init__(self, n_nodes, dim=32, nfeat=7):
        super().__init__()
        self.hc = HyperConv(n_nodes, dim)
        self.mlp = nn.Sequential(nn.Linear(2 * dim + nfeat, 64), nn.ReLU(), nn.Linear(64, 1))

    def score(self, Xall, ui, ai, feat):
        xu = Xall[ui]; xa = Xall[ai]
        return self.mlp(torch.cat([xu, xa, feat], dim=1)).squeeze(-1)


def gnorm(df):
    X = df[FEATS].to_numpy(float)
    key = (df["uid"].astype(str) + "|" + df["t"].astype(str)).to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return torch.tensor(((X - mu) / sd), dtype=torch.float32), key


def auc_of(s, y):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    torch.manual_seed(SEED)
    df = build("B", "random")
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut].reset_index(drop=True), df[df.t > cut].reset_index(drop=True)
    H, users, roots, tagset, N = build_graph(df)

    # 归一化矩阵
    deg_v = torch.sparse.sum(H, dim=1).to_dense().clamp(min=1)
    deg_e = torch.sparse.sum(H, dim=0).to_dense().clamp(min=1)
    dv_inv = deg_v.pow(-0.5); de_inv = deg_e.pow(-1.0)

    Xtr, ktr = gnorm(tr); Xte, kte = gnorm(te)
    ui_tr = torch.tensor([users[u] for u in tr["uid"]]); ai_tr = torch.tensor([roots[a] for a in tr["rpid"]])
    ui_te = torch.tensor([users[u] for u in te["uid"]]); ai_te = torch.tensor([roots[a] for a in te["rpid"]])
    ytr = tr["label"].to_numpy(int)

    model = Model(N)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)

    # 训练对
    rng = np.random.default_rng(SEED)
    order = np.argsort(ktr); ks, xs = ktr[order], order
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = xs[a:b]
        p, n = idx[ytr[idx] == 1], idx[ytr[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    pos, neg = np.array(pos), np.array(neg)
    print(f"train {len(tr):,}｜test {len(te):,}｜nodes {N}｜pairs {len(pos):,}")

    for epoch in range(3):
        perm = rng.permutation(len(pos))
        tot = 0.0
        for i in range(0, len(perm), 4096):
            idx = perm[i:i + 4096]
            Xall = model.hc(H, dv_inv, de_inv)   # 每批重算，避免计算图被复用
            sp = model.score(Xall, ui_tr[torch.tensor(pos[idx])], ai_tr[torch.tensor(pos[idx])], Xtr[torch.tensor(pos[idx])])
            sn = model.score(Xall, ui_tr[torch.tensor(neg[idx])], ai_tr[torch.tensor(neg[idx])], Xtr[torch.tensor(neg[idx])])
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"epoch {epoch+1} loss {tot/max(1,len(perm)//4096):.4f}", flush=True)

    with torch.no_grad():
        Xall = model.hc(H, dv_inv, de_inv)
        s = model.score(Xall, ui_te, ai_te, Xte).numpy()
    auc_hg = auc_of(s, te["label"].to_numpy())
    # 诊断：把超图表示置零，只用数值特征（验证是不是嵌入拖累）
    with torch.no_grad():
        zero = torch.zeros_like(Xall[ui_te])
        s_feat = model.mlp(torch.cat([zero, zero, Xte], dim=1)).squeeze(-1).numpy()
    auc_feat = auc_of(s_feat, te["label"].to_numpy())
    base = auc_of(Xte[:, FEATS.index("f_rc")].numpy(), te["label"].to_numpy())

    lines = [
        "# 任务 B：真·超图实验\n",
        f"> 节点 {N}（用户+批注+知识点）｜超边 {H.shape[1]}｜train {len(tr):,}｜test {len(te):,}",
        "> 超边类型：同内容 / 同读者 / 同知识点",
        "",
        "| 方法 | AUC |", "|---|---|",
        f"| 只用回复数 | {base:.4f} |",
        f"| **超图卷积 + 特征** | **{auc_hg:.4f}** |",
        f"| 同模型、但把超图表示置零（只留数值特征） | {auc_feat:.4f} |",
        "",
        "> 对照：任务 B 之前的线性融合 AUC = 0.6590。",
    ]
    path = os.path.join(BASE, "algolib", "reply_hypergraph_report.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
