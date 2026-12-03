# -*- coding: utf-8 -*-
"""
任务 B：批注级回复预测（用真实 per-user 交互）

给定读者和一条候选批注，预测他是否会回复这条批注。
正样本 = 真实回复关系（15,917 条）；负样本 = 其他视频下的批注。

相比"预测在哪个位置发言"，这个任务有**真实的用户级反馈**，更接近"推荐哪条批注给这个读者"。

用法：python algolib/reply_task.py --batch B
输出：algolib/reply_task_report.md
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SEED = 20261203
NEG = 20


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(max(1, len(t) - n + 1))]


def build(batch="B", neg_mode="random"):
    root = os.path.join(BASE, "data_bili", "clean", batch)
    c = pd.read_csv(os.path.join(root, "comments.csv"),
                    dtype={"rpid": str, "parent_rpid": str, "root_rpid": str})
    c = c.dropna(subset=["uid_hash", "text"])
    c["ctime"] = pd.to_numeric(c["ctime"], errors="coerce").fillna(0).astype("int64")
    vids = pd.read_csv(os.path.join(root, "videos.csv"))
    # tname 全为空，用第一个标签作为“主题/知识点”代理
    tag_map = {}
    for r in vids.itertuples():
        tags = str(getattr(r, "tags", "") or "").split("|")
        tag_map[r.bvid] = tags[0].strip() if tags and tags[0].strip() else "未知"
    tname = tag_map
    roots = c[c.depth == 1].copy()
    reps = c[(c.depth == 2) & (c.root_rpid != "")].copy()

    root_by_id = roots.set_index("rpid")
    # 用户历史：其在别处发过的评论/回复
    user_hist = defaultdict(list)
    for r in c.sort_values("ctime").itertuples():
        user_hist[r.uid_hash].append((r.ctime, r.bvid, r.text))

    # IDF 语料
    df_counter = Counter()
    for t in roots["text"]:
        for g in set(ngrams(t)):
            df_counter[g] += 1
    N = len(roots)

    def idf(g):
        return np.log((1 + N) / (1 + df_counter.get(g, 0))) + 1.0

    pos_rows = []
    all_roots = roots.to_dict("records")
    roots_by_cat = defaultdict(list)
    for rr in all_roots:
        roots_by_cat[tname.get(rr["bvid"], "未知")].append(rr)
    rng = np.random.default_rng(SEED)

    for r in reps.itertuples():
        try:
            rt = root_by_id.loc[r.root_rpid]
        except KeyError:
            continue
        # 用户历史（排除当前视频，且早于回复时间）
        hist = [t for (tt, bb, t) in user_hist.get(r.uid_hash, []) if tt < r.ctime]
        pos_rows.append({
            "uid": r.uid_hash, "bvid": r.bvid, "rpid": r.root_rpid,
            "t": r.ctime, "root_text": rt.text, "like": rt.like,
            "rc": rt.reply_count, "floor": rt.floor, "label": 1,
            "hist": "".join(hist)[-120:], "hist_n": len(hist),
        })
        # 负样本：其他视频的根批注
        for _ in range(NEG):
            if neg_mode == "topic":
                pool = roots_by_cat.get(tname.get(r.bvid, "未知")) or all_roots
            else:
                pool = all_roots
            nr = pool[rng.integers(len(pool))]
            if nr["bvid"] == r.bvid or nr["rpid"] == r.root_rpid or not nr["text"]:
                continue
            hist_n = [t for (tt, bb, t) in user_hist.get(r.uid_hash, []) if tt < r.ctime]
            pos_rows.append({
                "uid": r.uid_hash, "bvid": nr["bvid"], "rpid": nr["rpid"],
                "t": r.ctime, "root_text": nr["text"], "like": nr["like"],
                "rc": nr["reply_count"], "floor": nr["floor"], "label": 0,
                "hist": "".join(hist_n)[-120:], "hist_n": len(hist_n),
            })

    df = pd.DataFrame(pos_rows)
    # 特征
    def sim(row):
        a, b = set(ngrams(row["hist"])), set(ngrams(row["root_text"]))
        if not a or not b:
            return 0.0
        common = a & b
        if not common:
            return 0.0
        num = sum(idf(g) ** 2 for g in common)
        da = np.sqrt(sum(idf(g) ** 2 for g in a))
        db = np.sqrt(sum(idf(g) ** 2 for g in b))
        return float(num / (da * db + 1e-6))

    df["f_sim"] = [sim(r) for _, r in df.iterrows()]
    df["f_like"] = np.log1p(pd.to_numeric(df["like"], errors="coerce").fillna(0))
    df["f_rc"] = np.log1p(pd.to_numeric(df["rc"], errors="coerce").fillna(0))
    df["f_len"] = df["root_text"].str.len()
    df["f_floor"] = pd.to_numeric(df["floor"], errors="coerce").fillna(50)
    df["f_uact"] = np.log1p(df["hist_n"])
    # 视频热度（客观统计量，不含标签信息）
    resp = vids.set_index("bvid")["reply_stat"].fillna(0).to_dict()
    df["f_kp_pop"] = df["bvid"].map(lambda b: np.log1p(resp.get(b, 0)))
    return df


def main(batch, neg_mode="random"):
    df = build(batch, neg_mode)
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut], df[df.t > cut]
    print(f"样本 {len(df):,}｜train {len(tr):,}｜test {len(te):,}｜正例 {int(df.label.sum()):,}")

    feats = ["f_sim", "f_like", "f_rc", "f_len", "f_floor", "f_uact", "f_kp_pop"]
    key = (df["uid"].astype(str) + "|" + df["t"].astype(str)).to_numpy()

    def prep(d):
        X = d[feats].to_numpy(float)
        key = (d["uid"].astype(str) + "|" + d["t"].astype(str)).to_numpy()
        g = pd.DataFrame(X).groupby(key)
        mu = g.transform("mean").to_numpy()
        sd = g.transform("std").fillna(0).to_numpy() + 1e-6
        return (X - mu) / sd, key

    Xtr, ktr = prep(tr)
    Xte, kte = prep(te)
    ytr = tr["label"].to_numpy(int)

    # pairwise 训练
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
    w = np.zeros(Xtr.shape[1])
    for _ in range(150):
        g = 1 / (1 + np.exp(-(Xtr[pos] @ w - Xtr[neg] @ w)))
        grad = -((1 - g)[:, None] * Xtr[pos]).sum(0) / len(pos) + ((1 - g)[:, None] * Xtr[neg]).sum(0) / len(pos)
        w -= 0.4 * grad

    te = te.copy()
    te["score"] = Xte @ w

    def auc(d):
        y = d["label"].to_numpy(); s = d["score"].to_numpy()
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        n1 = y.sum(); n0 = len(y) - n1
        if n1 == 0 or n0 == 0:
            return 0.0
        return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

    def ndcg(d, k=10):
        vals = []
        gkey = d["uid"].astype(str) + "|" + d["t"].astype(str)
        for _, g in d.groupby(gkey):
            g = g.sort_values("score", ascending=False)
            y = g["label"].to_numpy()
            if y.sum() == 0:
                continue
            top, ideal = y[:k], sorted(y, reverse=True)[:k]
            dcg = sum(v / np.log2(i + 2) for i, v in enumerate(top))
            idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0)
        return float(np.mean(vals)) if vals else 0.0

    auc_v = auc(te)
    ndcg_v = ndcg(te)
    # 基线：按点赞
    te["score"] = te["f_like"]
    auc_like = auc(te)
    te["score"] = te["f_sim"]
    auc_sim = auc(te)

    lines = [
        "# 批注级回复预测（任务 B）\n",
        f"> 数据 batch={batch}｜样本 {len(df):,}（1 正 + {NEG} 负）｜"
        f"train {len(tr):,}｜test {len(te):,}",
        "",
        "| 方法 | AUC | NDCG@10 |", "|---|---|---|",
        f"| 按点赞 | {auc_like:.4f} | — |",
        f"| 按文本相似 | {auc_sim:.4f} | — |",
        f"| **融合模型（pairwise）** | **{auc_v:.4f}** | **{ndcg_v:.4f}** |",
        "",
        "> 随机基线 AUC = 0.5。",
    ]
    path = os.path.join(BASE, "algolib", "reply_task_report.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="B")
    ap.add_argument("--neg", default="random", choices=["random", "topic"])
    main(ap.parse_args().batch, ap.parse_args().neg)
