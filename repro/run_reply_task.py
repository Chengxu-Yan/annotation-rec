# -*- coding: utf-8 -*-
"""
可独立运行的复现脚本（只依赖 numpy / pandas）

用法：
    python run_reply_task.py --input data/sample_bilibili_comments.csv
    python run_reply_task.py --input /path/to/bilibili_comments.csv --neg 10

输入 CSV 需要包含（列名兼容两种）：
    bv_id / bvid, rpid, root_rpid, user_mid / uid,
    content / text, like_count, create_time, reply_count
其中 root_rpid 为 0 或空表示一级评论，否则指向父评论。

输出：AUC、NDCG@10，以及各特征权重
"""
import argparse
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(len(t) - n + 1)] if len(t) >= n else []


def pick(df, *names):
    for n in names:
        if n in df.columns:
            return df[n]
    raise KeyError(f"缺少列：{names}")


def load(path):
    d = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({
        "uid": pick(d, "user_mid", "uid").astype(str),
        "bvid": pick(d, "bv_id", "bvid").astype(str),
        "rpid": pick(d, "rpid").astype(str),
        "root_rpid": pick(d, "root_rpid").fillna(0).astype(str),
        "text": pick(d, "content", "text").fillna("").astype(str),
        "like": pd.to_numeric(pick(d, "like_count", "like"), errors="coerce").fillna(0),
        "t": pd.to_datetime(pick(d, "create_time", "ctime"), errors="coerce"),
    })
    out["root_rpid"] = out["root_rpid"].replace({"nan": "", "0": ""})
    out = out.dropna(subset=["t"])
    out = out[out["text"].str.len() > 0]
    return out


def build(d, neg=10, seed=20261209):
    rng = np.random.default_rng(seed)
    roots = d[d["root_rpid"] == ""].copy()
    reps = d[d["root_rpid"] != ""].copy()
    reps = reps[reps["root_rpid"].isin(set(roots["rpid"]))].copy()
    if len(reps) == 0:
        sys.exit("没有可用的回复关系（root_rpid 全为空？）")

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
    N = max(1, len(roots))

    def idf(g):
        return np.log((1 + N) / (1 + dfc.get(g, 0))) + 1.0

    all_roots = roots[["rpid", "bvid", "text"]].to_dict("records")
    rows = []
    for r in reps.itertuples():
        h = [t for (tt, t) in hist.get(r.uid, []) if tt < r.t]
        htext = "".join(h)[-200:]
        rows.append({"uid": r.uid, "bvid": r.bvid, "rpid": r.root_rpid, "t": r.t,
                     "text": r.text, "hist": htext, "hist_n": len(h),
                     "rc": causal_rc(r.root_rpid, r.t), "label": 1})
        for _ in range(neg):
            nr = all_roots[rng.integers(len(all_roots))]
            if nr["bvid"] == r.bvid or nr["rpid"] == r.root_rpid:
                continue
            rows.append({"uid": r.uid, "bvid": nr["bvid"], "rpid": nr["rpid"], "t": r.t,
                         "text": nr["text"], "hist": htext, "hist_n": len(h),
                         "rc": causal_rc(nr["rpid"], r.t), "label": 0})
    df = pd.DataFrame(rows)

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

    df["f_sim"] = [sim(r) for _, r in df.iterrows()]
    df["f_rc"] = np.log1p(df["rc"].astype(float))
    df["f_len"] = df["text"].str.len()
    df["f_vpop"] = df["bvid"].map(lambda b: np.log1p(vpop.get(b, 0)))
    df["f_uact"] = np.log1p(df["hist_n"])
    df["gkey"] = df["uid"] + "|" + df["t"].astype(str)
    print(f"根批注 {len(roots):,}｜回复 {len(reps):,}｜样本 {len(df):,}")
    return df


FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]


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
    if len(pos) == 0:
        sys.exit("训练集没有正负对，检查数据时间切分")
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="bilibili_comments.csv 路径")
    ap.add_argument("--neg", type=int, default=10, help="每条正样本的负样本数")
    args = ap.parse_args()

    d = load(args.input)
    print(f"读取 {len(d):,} 条评论｜{d.bvid.nunique()} 个视频")
    df = build(d, args.neg)
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut], df[df.t > cut]
    print(f"train {len(tr):,}｜test {len(te):,}")

    Xtr, ktr = gnorm(tr)
    Xte, kte = gnorm(te)
    w = train(Xtr, ktr, tr["label"].to_numpy(int))
    te = te.copy()
    te["score"] = Xte @ w

    a = auc(te["score"].to_numpy(), te["label"].to_numpy())
    n = ndcg(te)
    print("\n=== 结果 ===")
    print(f"AUC      = {a:.4f}")
    print(f"NDCG@10  = {n:.4f}")
    print("特征权重:", {f: round(float(v), 3) for f, v in zip(FEATS, w)})
    print("\n说明：本演示只用了仓库自带的小样本（4 个视频），作用是验证流程是否跑通，")
    print("      数值与论文不同属正常。论文使用完整数据（315k 评论 / 78k 回复），AUC = 0.7577。")


if __name__ == "__main__":
    main()
