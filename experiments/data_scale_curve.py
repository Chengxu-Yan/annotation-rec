# -*- coding: utf-8 -*-
"""
数据量-效果曲线：合并“自采数据”与“导师数据”，按不同训练规模评估。

合并口径：
  旧数据 data_bili/clean/B/comments.csv（1,399 视频 / 15,917 回复）
  新数据 data_extra/bilibili_comments.csv（153 视频 / 77,994 回复）
统一特征（全部为因果口径）：文本相似、因果回复数、长度、视频热度、读者活跃度

用法：python algolib/data_scale_curve.py
输出：algolib/data_scale_report.md
"""
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 20261209
NEG = 10
CACHE = os.path.join(BASE, "algolib", "cache_merged.pkl")
FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(len(t) - n + 1)] if len(t) >= n else []


def load_old():
    p = os.path.join(BASE, "data_bili", "clean", "B", "comments.csv")
    d = pd.read_csv(p, dtype={"rpid": str, "root_rpid": str}, low_memory=False)
    out = pd.DataFrame({
        "uid": d["uid_hash"].astype(str),
        "bvid": d["bvid"].astype(str),
        "rpid": d["rpid"].astype(str),
        "root_rpid": d["root_rpid"].fillna("").astype(str),
        "text": d["text"].fillna("").astype(str),
        "like": pd.to_numeric(d["like"], errors="coerce").fillna(0),
        "t": pd.to_datetime(pd.to_numeric(d["ctime"], errors="coerce"), unit="s", errors="coerce"),
        "src": "old",
    })
    return out


def load_new():
    p = os.path.join(BASE, "data_extra", "anonymized", "bilibili_comments.csv")
    d = pd.read_csv(p, low_memory=False)
    out = pd.DataFrame({
        "uid": d["user_mid"].astype(str),
        "bvid": d["bv_id"].astype(str),
        "rpid": d["rpid"].astype(str),
        "root_rpid": d["root_rpid"].fillna(0).astype("int64").astype(str),
        "text": d["content"].fillna("").astype(str),
        "like": pd.to_numeric(d["like_count"], errors="coerce").fillna(0),
        "t": pd.to_datetime(d["create_time"], errors="coerce"),
        "src": "new",
    })
    out.loc[out["root_rpid"].isin(["0", "nan", ""]), "root_rpid"] = ""
    return out


def build():
    old, new = load_old(), load_new()
    d = pd.concat([old, new], ignore_index=True).dropna(subset=["t"])
    d = d[d["text"].str.len() > 0]
    print(f"旧 {len(old):,} + 新 {len(new):,} = {len(d):,} 条评论")

    roots = d[d["root_rpid"] == ""].copy()
    reps = d[d["root_rpid"] != ""].copy()
    root_ids = set(roots["rpid"])
    reps = reps[reps["root_rpid"].isin(root_ids)]
    print(f"根批注 {len(roots):,}｜有效回复 {len(reps):,}")

    # 因果回复数
    rep_times = defaultdict(list)
    for r in reps.itertuples():
        rep_times[r.root_rpid].append(r.t)
    rep_times = {k: np.sort(np.array([np.datetime64(x) for x in v])) for k, v in rep_times.items()}

    def causal_rc(rid, t):
        ts = rep_times.get(rid)
        return 0 if ts is None else int(np.searchsorted(ts, np.datetime64(t), side="left"))

    vpop = d.groupby("bvid").size().to_dict()
    hist = defaultdict(list)
    for r in d.sort_values("t").itertuples():
        hist[r.uid].append((r.t, str(r.text)[:100]))

    dfc = Counter()
    for t in roots["text"]:
        for g in set(ngrams(t)):
            dfc[g] += 1
    N = len(roots)
    idf = lambda g: np.log((1 + N) / (1 + dfc.get(g, 0))) + 1.0

    all_roots = roots[["rpid", "bvid", "text", "like"]].to_dict("records")
    rng = np.random.default_rng(SEED)
    rows = []
    for r in reps.itertuples():
        h = [t for (tt, t) in hist.get(r.uid, []) if tt < r.t]
        htext = "".join(h)[-200:]
        rows.append({"uid": r.uid, "bvid": r.bvid, "rpid": r.root_rpid, "t": r.t,
                     "text": r.text, "hist": htext, "hist_n": len(h),
                     "rc": causal_rc(r.root_rpid, r.t), "label": 1})
        for _ in range(NEG):
            nr = all_roots[rng.integers(len(all_roots))]
            if nr["bvid"] == r.bvid or nr["rpid"] == r.root_rpid:
                continue
            rows.append({"uid": r.uid, "bvid": nr["bvid"], "rpid": nr["rpid"], "t": r.t,
                         "text": nr["text"], "hist": htext, "hist_n": len(h),
                         "rc": causal_rc(nr["rpid"], r.t), "label": 0})
    df = pd.DataFrame(rows)
    print("样本", len(df))

    def sim(row):
        a, b = set(ngrams(row["hist"])), set(ngrams(row["text"]))
        if not a or not b:
            return 0.0
        inter = a & b
        if not inter:
            return 0.0
        num = sum(idf(g) ** 2 for g in inter)
        da = np.sqrt(sum(idf(g) ** 2 for g in a))
        db = np.sqrt(sum(idf(g) ** 2 for g in b))
        return float(num / (da * db + 1e-6))

    print("计算相似度 ...")
    df["f_sim"] = [sim(r) for _, r in df.iterrows()]
    df["f_rc"] = np.log1p(df["rc"].astype(float))
    df["f_len"] = df["text"].str.len()
    df["f_vpop"] = df["bvid"].map(lambda b: np.log1p(vpop.get(b, 0)))
    df["f_uact"] = np.log1p(df["hist_n"])
    df["gkey"] = df["uid"].astype(str) + "|" + df["t"].astype(str)
    return df


def gnorm(d):
    X = d[FEATS].to_numpy(float)
    key = d["gkey"].to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd, key


def train(X, key, y):
    order = np.argsort(key)
    ks, xs = key[order], order
    b = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, bb in zip(b[:-1], b[1:]):
        idx = xs[a:bb]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    pos, neg = np.array(pos), np.array(neg)
    w = np.zeros(X.shape[1])
    for _ in range(150):
        g = 1 / (1 + np.exp(-(X[pos] @ w - X[neg] @ w)))
        grad = -((1 - g)[:, None] * X[pos]).sum(0) / len(pos) + ((1 - g)[:, None] * X[neg]).sum(0) / len(pos)
        w -= 0.4 * grad
    return w


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    if os.path.exists(CACHE):
        df = pd.read_pickle(CACHE)
        print("从缓存加载", len(df))
    else:
        df = build()
        df.to_pickle(CACHE)
        print("缓存到", CACHE)

    cut = df["t"].quantile(0.8)
    tr = df[df.t <= cut].copy()
    te = df[df.t > cut].copy()
    Xte, kte = gnorm(te)
    yte = te["label"].to_numpy()
    print(f"train {len(tr):,}｜test {len(te):,}")

    groups = tr["gkey"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(SEED)
    lines = ["# 数据量-效果曲线（合并自采 + 导师数据）\n",
             f"> 合并后：评论 {len(df) // 11 * 11:,} 行样本前｜样本 {len(df):,}｜test {len(te):,}",
             "", "| 训练组数 | 训练样本 | AUC |", "|---|---|---|"]
    for frac in [0.05, 0.1, 0.25, 0.5, 1.0]:
        n = max(1, int(len(groups) * frac))
        pick = rng.choice(groups, size=min(n, len(groups)), replace=False)
        sub = tr[tr["gkey"].isin(set(pick))]
        X, k = gnorm(sub)
        w = train(X, k, sub["label"].to_numpy(int))
        a = auc(Xte @ w, yte)
        lines.append(f"| {len(pick):,}（{int(frac*100)}%） | {len(sub):,} | {a:.4f} |")
        print(f"frac={frac}: groups={len(pick):,} rows={len(sub):,} AUC={a:.4f}")

    p = os.path.join(BASE, "algolib", "data_scale_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
