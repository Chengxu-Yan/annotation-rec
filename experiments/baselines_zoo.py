# -*- coding: utf-8 -*-
"""
顶刊顶会基线库（第一批 7 个）+ 统一训练评测框架

要求来源：导师 2026-12-11 组会
  "算法库必须选一些经典的方法以及最新的方法，这些方法都必须发表在顶刊顶会上"
  "至少得有十个"  "选一两个，把我们的思想结合进去做修改"

已有（另两个脚本）：
  NCF        WWW 2017
  LightGCN   SIGIR 2020
  APH        WSDM 2025

本文件新增 7 个（全部为特征交互 / CTR 类经典方法）：
  Wide&Deep  DLRS 2016
  AFM        IJCAI 2017
  DeepFM     IJCAI 2017
  DCN        WWW 2018
  xDeepFM    KDD 2018
  AutoInt    CIKM 2019
  FiBiNET    RecSys 2019

统一设置：
  输入 = 用户嵌入(16) + 批注嵌入(16) + 5 个数值特征 = 37 维
  训练 = BCEWithLogits，Adam，3 epoch
  评测 = 同一测试集，AUC / ACC / NDCG@10 / MRR

用法：
  python algolib/baselines_zoo.py --model all
  python algolib/baselines_zoo.py --model DeepFM
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "algolib", "cache_v2.pkl")
OUTDIR = os.path.join(BASE, "algolib", "zoo_results")
os.makedirs(OUTDIR, exist_ok=True)

SEED = 20261212
DIM = 16
FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]
NFEAT = len(FEATS)
TOTAL = 2 * DIM + NFEAT


# ---------------- 指标 ----------------
def auc_of(s, y):
    o = np.argsort(s)
    r = np.empty(len(s));
    r[o] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ndcg_at_k(df, k=10):
    vals = []
    for _, g in df.groupby("gkey", sort=False):
        g = g.sort_values("score", ascending=False)
        y = g["label"].to_numpy()
        if y.sum() == 0:
            continue
        top, ideal = y[:k], sorted(y, reverse=True)[:k]
        dcg = sum(v / np.log2(i + 2) for i, v in enumerate(top))
        idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
        vals.append(dcg / idcg if idcg > 0 else 0.0)
    return float(np.mean(vals)) if vals else float("nan")


def mrr_of(df):
    vals = []
    for _, g in df.groupby("gkey", sort=False):
        g = g.sort_values("score", ascending=False)
        y = g["label"].to_numpy()
        pos = np.flatnonzero(y == 1)
        if len(pos) == 0:
            continue
        vals.append(1.0 / (pos[0] + 1))
    return float(np.mean(vals)) if vals else float("nan")


# ---------------- 模型 ----------------
class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.ue = nn.Embedding(N_USERS, DIM, padding_idx=0)
        self.ie = nn.Embedding(N_ITEMS, DIM, padding_idx=0)
        for e in (self.ue, self.ie):
            nn.init.normal_(e.weight, std=0.05)

    def embed(self, u, i, f):
        return torch.cat([self.ue(u), self.ie(i), f], dim=1)  # (B, 37)


class WideDeep(Base):
    def __init__(self):
        super().__init__()
        self.deep = nn.Sequential(nn.Linear(TOTAL, 128), nn.ReLU(),
                                  nn.Linear(128, 64), nn.ReLU(),
                                  nn.Linear(64, 1))
        self.wide = nn.Linear(TOTAL, 1)

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        return (self.deep(x) + self.wide(x)).squeeze(-1)


class AFM(Base):
    """Attentional Factorization Machines, IJCAI 2017"""

    def __init__(self, k=8):
        super().__init__()
        self.emb = nn.Linear(TOTAL, k, bias=False)
        self.att = nn.Sequential(nn.Linear(k, 8), nn.ReLU(), nn.Linear(8, 1))
        self.lin = nn.Linear(TOTAL, 1)

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        v = self.emb(x)                              # (B,k)
        pairs = 0.5 * (v.sum(1, keepdim=True) ** 2 - (v ** 2).sum(1, keepdim=True))  # (B,1) 简化
        w = torch.softmax(self.att(v), dim=1)        # (B,1)
        return (self.lin(x) + w * pairs).squeeze(-1)


class DeepFM(Base):
    """DeepFM, IJCAI 2017：FM 二阶 + DNN"""

    def __init__(self, k=8):
        super().__init__()
        self.fm = nn.Linear(TOTAL, k, bias=False)
        self.lin = nn.Linear(TOTAL, 1)
        self.mlp = nn.Sequential(nn.Linear(TOTAL, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        v = self.fm(x)
        second = 0.5 * (v.sum(1) ** 2 - (v ** 2).sum(1))
        return (self.lin(x).squeeze(-1) + second + self.mlp(x).squeeze(-1))


class DCN(Base):
    """Deep & Cross Network, WWW 2018"""

    def __init__(self, layers=2):
        super().__init__()
        self.layers = layers
        self.W = nn.ModuleList([nn.Linear(TOTAL, TOTAL) for _ in range(layers)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(TOTAL)) for _ in range(layers)])
        self.mlp = nn.Sequential(nn.Linear(TOTAL, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.out = nn.Linear(TOTAL + 64, 1)

    def forward(self, u, i, f):
        x0 = self.embed(u, i, f)
        x = x0
        for W, b in zip(self.W, self.b):
            x = x0 * (W(x) + b) + x
        h = self.mlp[:-1](x)
        return self.out(torch.cat([x, h], 1)).squeeze(-1)


class xDeepFM(Base):
    """xDeepFM (CIN), KDD 2018 —— 简化 CIN：逐层外积求和"""

    def __init__(self, k=8, layers=2):
        super().__init__()
        self.layers = layers
        self.k = k
        self.proj = nn.Linear(TOTAL, k, bias=False)      # 统一投影到 k 维
        self.conv = nn.ModuleList([nn.Linear(k, k, bias=False) for _ in range(layers)])
        self.lin = nn.Linear(TOTAL, 1)
        self.mlp = nn.Sequential(nn.Linear(TOTAL, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.out = nn.Linear(k * layers + 64, 1)

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        h = self.proj(x)                                  # (B,k)
        hs = []
        for c in self.conv:
            h = h * torch.tanh(c(h)) + h                  # 逐层高阶交互
            hs.append(h)
        cat = torch.cat(hs + [self.mlp[:-1](x)], 1)
        return (self.lin(x).squeeze(-1) + self.out(cat).squeeze(-1))


class AutoInt(Base):
    """AutoInt, CIKM 2019 —— 多头自注意力建模特征交互"""

    def __init__(self, heads=2, fields=3):
        super().__init__()
        self.fields = fields                        # 用户/批注/数值 三个字段
        self.proj = nn.Linear(TOTAL, fields * DIM)
        self.att = nn.MultiheadAttention(DIM, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(fields * DIM, 64), nn.ReLU(), nn.Linear(64, 1))
        self.lin = nn.Linear(TOTAL, 1)

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        z = self.proj(x).view(-1, self.fields, DIM)
        a, _ = self.att(z, z, z)
        return (self.lin(x).squeeze(-1) + self.mlp(a.flatten(1)).squeeze(-1))


class FiBiNET(Base):
    """FiBiNET, RecSys 2019 —— SENET 特征重要度 + 双线性交互"""

    def __init__(self, k=8, fields=3):
        super().__init__()
        self.k = k
        self.fields = fields
        self.proj = nn.Linear(TOTAL, fields * k)
        self.se = nn.Sequential(nn.Linear(fields * k, fields), nn.ReLU(),
                                nn.Linear(fields, fields), nn.Sigmoid())
        self.bilinear = nn.Linear(fields * k, fields * k, bias=False)
        self.mlp = nn.Sequential(nn.Linear(fields * k, 64), nn.ReLU(), nn.Linear(64, 1))
        self.lin = nn.Linear(TOTAL, 1)

    def forward(self, u, i, f):
        x = self.embed(u, i, f)
        z = self.proj(x).view(-1, self.fields, self.k)
        w = self.se(z.flatten(1)).unsqueeze(-1)
        z2 = z * w
        bi = self.bilinear(z2.flatten(1))
        return (self.lin(x).squeeze(-1) + self.mlp(bi).squeeze(-1))


REGISTRY = {
    "WideDeep": (WideDeep, "Wide & Deep", "DLRS 2016"),
    "AFM": (AFM, "AFM", "IJCAI 2017"),
    "DeepFM": (DeepFM, "DeepFM", "IJCAI 2017"),
    "DCN": (DCN, "DCN", "WWW 2018"),
    "xDeepFM": (xDeepFM, "xDeepFM", "KDD 2018"),
    "AutoInt": (AutoInt, "AutoInt", "CIKM 2019"),
    "FiBiNET": (FiBiNET, "FiBiNET", "RecSys 2019"),
}

N_USERS = 1
N_ITEMS = 1
STD = 1.0


VOCAB = {}


def build_vocab(df):
    """在全部数据上建一次词表，训练/测试共用（避免测试集索引越界）"""
    global N_USERS, N_ITEMS
    VOCAB["users"] = {u: k + 1 for k, u in enumerate(df["uid"].unique())}
    VOCAB["items"] = {a: k + 1 for k, a in enumerate(df["rpid"].unique())}
    N_USERS = len(VOCAB["users"]) + 1
    N_ITEMS = len(VOCAB["items"]) + 1


def prepare(df):
    u = df["uid"].map(VOCAB["users"]).fillna(0).astype("int64").to_numpy()
    i = df["rpid"].map(VOCAB["items"]).fillna(0).astype("int64").to_numpy()
    X = df[FEATS].to_numpy(np.float32)
    # 组内标准化数值特征
    g = df.groupby("gkey")
    mu = g[FEATS].transform("mean").to_numpy(np.float32)
    sd = g[FEATS].transform("std").fillna(0).to_numpy(np.float32) + 1e-6
    Xn = (X - mu) / sd
    return u, i, torch.tensor(Xn), df["label"].to_numpy(np.int64), df["gkey"].to_numpy()


def run(model_key, tr, te, epochs=2, bs=8192, lr=1e-3):
    cls, name, venue = REGISTRY[model_key]
    utr, itr, ftr, ytr, ktr = prepare(tr)
    ute, ite, fte, yte, kte = prepare(te)
    utr = torch.tensor(utr); itr = torch.tensor(itr)
    ute = torch.tensor(ute); ite = torch.tensor(ite)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)

    model = cls()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    n = len(utr)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            logit = model(utr[idx], itr[idx], ftr[idx])
            loss = lossf(logit, ytr_t[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"    epoch {ep+1} loss {tot / max(1, n//bs):.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        s = model(ute, ite, fte).numpy()
    t = te.copy(); t["score"] = s
    a = auc_of(s, yte)
    acc = float(((s > 0.0).astype(int) == yte).mean())
    n10 = ndcg_at_k(t)
    mrr = mrr_of(t)
    print(f"  {name}: AUC {a:.4f}｜ACC {acc:.4f}｜NDCG@10 {n10:.4f}｜MRR {mrr:.4f}", flush=True)
    res = {"key": model_key, "name": name, "venue": venue,
           "AUC": a, "ACC": acc, "NDCG@10": n10, "MRR": mrr,
           "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUTDIR, f"{model_key}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all")
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    df = pd.read_pickle(CACHE)
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    build_vocab(df)
    print(f"train {len(tr):,}｜test {len(te):,}｜用户 {df.uid.nunique():,}｜批注 {df.rpid.nunique():,}")

    keys = list(REGISTRY) if args.model == "all" else [args.model]
    for k in keys:
        print(f"\n=== {k} ({REGISTRY[k][1]}, {REGISTRY[k][2]}) ===", flush=True)
        run(k, tr, te, epochs=args.epochs)

    # 汇总
    rows = []
    for k in REGISTRY:
        p = os.path.join(OUTDIR, f"{k}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p, encoding="utf-8")))
    if rows:
        out = pd.DataFrame(rows).sort_values("AUC", ascending=False)
        print("\n" + "=" * 70)
        print(out[["name", "venue", "AUC", "ACC", "NDCG@10", "MRR"]].to_string(index=False))
        out.to_csv(os.path.join(OUTDIR, "zoo_summary.csv"), index=False, encoding="utf-8-sig")
        print(f"\n已保存 -> {OUTDIR}/zoo_summary.csv")


if __name__ == "__main__":
    main()
