# -*- coding: utf-8 -*-
"""
跨平台实验：微博（帖内候选）+ B 站模型迁移

微博数据：weibo_comment.csv（16,408 条，其中 3,672 条二级评论）
任务：给定读者与同一帖子下的一级评论，预测他会回复哪一条（帖内排序）

两个设置：
  A. 微博内训练 → 微博测试（同平台上限参考）
  B. B 站训练 → 微博测试（跨平台泛化）
共用特征：文本相似、长度、帖子热度、读者活跃（微博没有回复数字段）

用法：python algolib/cross_platform.py
"""
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

SEED = 20261209
NEG = 10
SHARED = ["f_sim", "f_len", "f_vpop", "f_uact", "f_rc"]


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(len(t) - n + 1)] if len(t) >= n else []


def build_weibo():
    p = os.path.join(BASE, "data_extra", "weibo_comment.csv")
    d = pd.read_csv(p)
    d["content"] = d["content"].fillna("").astype(str)
    d = d[d["content"].str.len() > 0].copy()
    d["t"] = pd.to_datetime(d["created_at"], errors="coerce")
    d = d.dropna(subset=["t"])
    def sid(x):
        if pd.isna(x):
            return ""
        try:
            return str(int(float(x)))
        except Exception:
            return str(x)

    d["comment_id"] = d["comment_id"].map(sid)
    d["parent_id"] = d["parent_id"].map(sid)
    lvl1 = d[d["comment_level"] == 1]
    lvl2 = d[d["comment_level"] == 2]
    lvl1_ok = lvl2[lvl2["parent_id"].isin(set(lvl1["comment_id"]))].copy()
    print(f"微博评论 {len(d):,}｜一级 {len(lvl1):,}｜二级(有父) {len(lvl1_ok):,}")

    # 帖内一级评论索引
    by_post = defaultdict(list)
    for r in lvl1.itertuples():
        by_post[r.post_mid].append((r.comment_id, r.content))
    post_size = {k: len(v) for k, v in by_post.items()}

    # 用户历史
    hist = defaultdict(list)
    for r in d.sort_values("t").itertuples():
        hist[r.uid].append((r.t, str(r.content)[:100]))

    # IDF（以一级评论为语料）
    dfc = Counter()
    for t in lvl1["content"]:
        for g in set(ngrams(t)):
            dfc[g] += 1
    N = len(lvl1)
    idf = lambda g: np.log((1 + N) / (1 + dfc.get(g, 0))) + 1.0

    # 因果回复数：每个父评论在时刻 t 之前已有的二级回复
    rep_times = defaultdict(list)
    for r in lvl2.itertuples():
        if r.parent_id:
            rep_times[r.parent_id].append(np.datetime64(r.t))
    rep_times = {k: np.sort(np.array(v)) for k, v in rep_times.items()}

    def causal_rc(pid, t):
        ts = rep_times.get(pid)
        if ts is None:
            return 0
        return int(np.searchsorted(ts, np.datetime64(t), side="left"))

    rng = np.random.default_rng(SEED)
    rows = []
    for r in lvl1_ok.itertuples():
        cands = by_post.get(r.post_mid, [])
        pos = [c for c in cands if c[0] == r.parent_id]
        if not pos:
            continue
        h = [t for (tt, t) in hist.get(r.uid, []) if tt < r.t]
        htext = "".join(h)[-200:]
        others = [c for c in cands if c[0] != r.parent_id]
        if not others:
            continue
        pick = rng.choice(len(others), size=min(NEG, len(others)), replace=False)
        for cid, txt, lab in [(pos[0][0], pos[0][1], 1)] + [(others[i][0], others[i][1], 0) for i in pick]:
            rows.append({"uid": r.uid, "post": r.post_mid, "t": r.t, "cid": cid,
                         "text": txt, "hist": htext, "hist_n": len(h), "label": lab,
                         "rc": causal_rc(cid, r.t)})
    df = pd.DataFrame(rows)
    print("微博样本", len(df))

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
    df["f_len"] = df["text"].str.len()
    df["f_vpop"] = df["post"].map(lambda x: np.log1p(post_size.get(x, 0)))
    df["f_uact"] = np.log1p(df["hist_n"])
    df["f_rc"] = np.log1p(df["rc"].astype(float))
    return df


def gnorm(d, feats):
    X = d[feats].to_numpy(float)
    key = (d["uid"].astype(str) + "|" + d["t"].astype(str)).to_numpy()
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
    wb = build_weibo()
    cut = wb["t"].quantile(0.8)
    wtr, wte = wb[wb.t <= cut].copy(), wb[wb.t > cut].copy()
    print(f"微博 train {len(wtr):,} / test {len(wte):,}")

    # A：微博内训练 → 微博测试
    Xa, ka = gnorm(wtr, SHARED)
    wa = train(Xa, ka, wtr["label"].to_numpy(int))
    Xb, kb = gnorm(wte, SHARED)
    auc_a = auc(Xb @ wa, wte["label"].to_numpy())

    # B：B 站训练（同一组特征）→ 微博测试
    from algolib.reply_task_big import FEATS  # noqa
    big = pd.read_pickle(os.path.join(BASE, "algolib", "cache_big_task.pkl"))
    cutb = big["t"].quantile(0.8)
    btr = big[big.t <= cutb]
    Xbig, kbig = gnorm(btr, SHARED)
    wbig = train(Xbig, kbig, btr["label"].to_numpy(int))
    auc_b = auc(Xb @ wbig, wte["label"].to_numpy())

    # 参考：只用长度（微博无热度信息）
    auc_len = auc(wte["f_len"].to_numpy(float), wte["label"].to_numpy())

    lines = [
        "# 跨平台实验：B 站 → 微博\n",
        f"> 微博：{len(wb):,} 条样本（1 正 + {NEG} 负，帖内候选）｜train {len(wtr):,}｜test {len(wte):,}",
        f"> 共用特征：{', '.join(SHARED)}",
        "",
        "| 设置 | AUC | 含义 |", "|---|---|---|",
        f"| 微博内训练 → 微博测试 | {auc_a:.4f} | 同平台上限参考 |",
        f"| **B 站训练 → 微博测试** | **{auc_b:.4f}** | 跨平台泛化 |",
        f"| 只用长度 | {auc_len:.4f} | 弱基线 |",
        "",
        "> 随机基线 0.5。",
    ]
    p = os.path.join(BASE, "algolib", "cross_platform_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
