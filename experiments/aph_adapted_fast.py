# -*- coding: utf-8 -*-
"""
APH 中文适配版（向量化实现，快）

原论文：Liu et al., APH, WSDM 2025（官方代码 github.com/dianziliu/APH）
中文适配：规则抽取方面 + 情感词典三分类 + 方面表现感知的注意力聚合 + pairwise 训练
诚实声明：这是对 APH 核心机制的重实现，不是官方代码的运行结果。

用法：python algolib/aph_adapted_fast.py
输出：algolib/aph_adapted_report.md
"""
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "algolib", "cache_big_task.pkl")
ASPECT_CACHE = os.path.join(BASE, "algolib", "cache_aph_aspects.pkl")
SEED = 20261209
DIM = 32
MAXK = 2

STOP = set("的了是在我你他她它这那有和就不都也很还吗呢吧啊呀哦嗯个一之与及然后因为所以如果但是可以没有自己知道觉得事情时候内容东西问题一个两个")
POS_WORDS = ["好", "棒", "赞", "厉害", "喜欢", "爱", "精彩", "有用", "感动", "支持",
             "感谢", "专业", "不错", "优秀", "牛", "强", "值得", "舒服", "治愈", "学到"]
NEG_WORDS = ["差", "烂", "垃圾", "讨厌", "骗", "无聊", "失望", "错误", "蠢", "恶心",
             "浪费时间", "不推荐", "看不懂", "胡说", "离谱", "尴尬", "难受", "劝退"]


def cjk_runs(t):
    return re.findall(r"[\u4e00-\u9fa5]{2,6}", str(t))


def extract_one(t):
    t = str(t)[:100]
    asp, seen = [], set()
    for run in cjk_runs(t):
        if run in STOP or run in seen:
            continue
        seen.add(run)
        asp.append(run[:4] if len(run) >= 4 else run)
        if len(asp) >= MAXK:
            break
    if not asp:
        asp = ["内容"]
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    s = 2 if pos > neg else (0 if neg > pos else 1)
    return asp, s


def load_aspects(texts_dict):
    if os.path.exists(ASPECT_CACHE):
        return pickle.load(open(ASPECT_CACHE, "rb"))
    print(f"抽取方面（{len(texts_dict):,} 条）...")
    d = {k: extract_one(v) for k, v in texts_dict.items()}
    pickle.dump(d, open(ASPECT_CACHE, "wb"))
    return d


class APH(nn.Module):
    def __init__(self, n_users, n_items, n_aspects):
        super().__init__()
        self.ue = nn.Embedding(n_users + 1, DIM, padding_idx=0)
        self.ie = nn.Embedding(n_items + 1, DIM, padding_idx=0)
        self.ae = nn.Embedding(n_aspects + 1, DIM, padding_idx=0)
        self.se = nn.Embedding(3, DIM)
        self.W1 = nn.Linear(DIM, DIM, bias=False)
        self.W2 = nn.Linear(DIM, DIM, bias=False)
        self.W3 = nn.Linear(DIM, DIM, bias=False)
        self.W4 = nn.Linear(DIM, DIM, bias=False)
        self.mlp = nn.Sequential(nn.Linear(3 * DIM, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        for e in (self.ue, self.ie, self.ae, self.se):
            nn.init.normal_(e.weight, std=0.05)

    def item_repr(self, items, asp, sent, mask):
        xi = self.ie(items)                       # (B,d)
        xa = self.ae(asp)                         # (B,k,d)
        xs = self.se(sent).mean(1)                # (B,d)
        q = torch.tanh(self.W2(xs).unsqueeze(1) + self.W3(xa))       # (B,k,d)
        score = torch.relu(self.W1(xi).unsqueeze(1) * q).sum(-1)     # (B,k)
        score = score.masked_fill(~mask, -1e9)
        w = torch.softmax(score, -1)
        return (w.unsqueeze(-1) * self.W4(xa)).sum(1)                # (B,d)

    def forward(self, u, i, asp, sent, mask):
        xu = self.ue(u)
        xi = self.item_repr(i, asp, sent, mask)
        return self.mlp(torch.cat([xu, xi, self.ie(i)], -1)).squeeze(-1)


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


def main():
    torch.manual_seed(SEED)
    df = pd.read_pickle(CACHE)
    if "gkey" not in df.columns:
        df["gkey"] = df["uid"].astype(str) + "|" + df["t"].astype(str)
    asp = load_aspects(dict(zip(df["rpid"], df["root_text"])))
    print(f"方面缓存 {len(asp):,}")

    users = {u: k + 1 for k, u in enumerate(df["uid"].unique())}
    items = {a: k + 1 for k, a in enumerate(df["rpid"].unique())}
    aspects = {}
    for plist, _ in asp.values():
        for a in plist:
            aspects.setdefault(a, len(aspects) + 1)

    cut = df["t"].quantile(0.8)
    tr = df[df.t <= cut].reset_index(drop=True)
    te = df[df.t > cut].reset_index(drop=True)

    def pack(d):
        u = torch.tensor([users.get(x, 0) for x in d["uid"]], dtype=torch.long)
        i = torch.tensor([items.get(x, 0) for x in d["rpid"]], dtype=torch.long)
        A = torch.zeros(len(d), MAXK, dtype=torch.long)
        S = torch.ones(len(d), MAXK, dtype=torch.long)
        M = torch.zeros(len(d), MAXK, dtype=torch.bool)
        for r, x in enumerate(d["rpid"]):
            pl, s = asp.get(x, (["内容"], 1))
            for c, a in enumerate(pl[:MAXK]):
                A[r, c] = aspects.get(a, 0)
                S[r, c] = s
                M[r, c] = True
        return u, i, A, S, M

    utr, itr, atr, str_, mtr = pack(tr)
    ute, ite, ate, ste, mte = pack(te)
    y = tr["label"].to_numpy(int)

    ktr = tr["gkey"].to_numpy()
    order = np.argsort(ktr); ks, xs = ktr[order], order
    b = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a_, b_ in zip(b[:-1], b[1:]):
        idx = xs[a_:b_]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    pos_t, neg_t = torch.tensor(pos), torch.tensor(neg)
    print(f"训练对 {len(pos_t):,}")

    model = APH(len(users), len(items), len(aspects))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    rng = np.random.default_rng(SEED)
    bs = 1024
    for ep in range(3):
        perm = rng.permutation(len(pos_t))
        tot = 0.0
        for s0 in range(0, len(perm), bs):
            idx = torch.tensor(perm[s0:s0 + bs])
            pj, nj = pos_t[idx], neg_t[idx]
            sp = model(utr[pj], itr[pj], atr[pj], str_[pj], mtr[pj])
            sn = model(utr[nj], itr[nj], atr[nj], str_[nj], mtr[nj])
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"epoch {ep+1} loss {tot / max(1, len(perm)//bs):.4f}", flush=True)

    with torch.no_grad():
        s = model(ute, ite, ate, ste, mte).numpy()
    t = te.copy(); t["score"] = s
    a = auc(s, te["label"].to_numpy())
    n = ndcg(t)
    # 冷启动分层：只评估“读者与批注都在训练集中出现过”的样本
    seen_u = set(tr["uid"].unique())
    seen_i = set(tr["rpid"].unique())
    warm = te["uid"].isin(seen_u) & te["rpid"].isin(seen_i)
    warm_mask = warm.to_numpy()
    a_warm = auc(s[warm_mask], te["label"].to_numpy()[warm_mask]) if warm_mask.sum() > 100 else float("nan")
    print(f"warm 样本 {int(warm_mask.sum()):,} / {len(te):,}，warm AUC {a_warm}")
    lines = [
        "# APH 中文适配版结果\n",
        f"> 方面数 {len(aspects):,}｜用户 {len(users):,}｜批注 {len(items):,}",
        f"> train {len(tr):,}｜test {len(te):,}｜候选 1 正 + 10 负",
        "",
        "| 方法 | AUC | NDCG@10 |", "|---|---|---|",
        f"| **APH 中文适配版** | **{a:.4f}** | {n:.4f} |",
        "",
        "> 对照：LightGBM 0.7918 / 线性 0.7577 / NCF 0.6768 / LightGCN 0.5001。",
        f"> 冷启动分层：读者与批注均在训练集出现的样本 {int(warm_mask.sum()):,} 条，warm AUC = {a_warm:.4f}",
        "> 说明：这是对 APH（WSDM 2025）核心机制的中文适配重实现，非官方代码运行结果；",
        "> 方面抽取采用规则+停用词，情感用词典三分类，测试集与主实验完全一致。",
    ]
    p = os.path.join(BASE, "algolib", "aph_adapted_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
