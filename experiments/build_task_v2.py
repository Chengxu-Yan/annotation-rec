# -*- coding: utf-8 -*-
"""
用合并后的最新数据集构建任务 B 样本（回复预测）

数据：data_extra/final_dataset/comments_all.csv（约 40 万条，含 13.4 万条回复）
任务：给定读者 + 候选批注，预测是否会回复
特征：文本相似 / 因果回复数 / 长度 / 内容热度 / 读者活跃度

输出：algolib/cache_v2.pkl

用法：python build_task_v2.py
"""
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data_extra", "final_dataset", "comments_all.csv")
OUT = os.path.join(BASE, "algolib", "cache_v2.pkl")
SEED = 20261212
NEG = 10


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(len(t) - n + 1)] if len(t) >= n else []


def main():
    d = pd.read_csv(SRC, low_memory=False)
    print(f"原始 {len(d):,} 条")
    d["text"] = d["text"].fillna("").astype(str)
    d = d[d["text"].str.len() > 0]
    d["t"] = pd.to_datetime(d["t"], errors="coerce")
    d = d.dropna(subset=["t"])

    # parent_id 统一成字符串
    d["parent_id"] = pd.to_numeric(d["parent_id"], errors="coerce").fillna(0).astype("int64").astype(str)
    d["item_id"] = d["item_id"].astype(str)
    d["content_id"] = d["content_id"].astype(str)
    d["uid"] = d["uid"].astype(str)

    roots = d[d["parent_id"] == "0"].copy()
    reps = d[d["parent_id"] != "0"].copy()
    root_ids = set(roots["item_id"])
    reps = reps[reps["parent_id"].isin(root_ids)].copy()
    print(f"根批注 {len(roots):,}｜有效回复 {len(reps):,}")

    root_by_id = roots.set_index("item_id")

    # 因果回复时间
    rep_times = defaultdict(list)
    for r in reps.itertuples():
        rep_times[r.parent_id].append(r.t)
    rep_times = {k: np.sort(np.array([np.datetime64(x) for x in v])) for k, v in rep_times.items()}

    def causal_rc(rid, t):
        ts = rep_times.get(rid)
        return 0 if ts is None else int(np.searchsorted(ts, np.datetime64(t), side="left"))

    vpop = d.groupby("content_id").size().to_dict()
    hist = defaultdict(list)
    for r in d.sort_values("t").itertuples():
        hist[r.uid].append((r.t, str(r.text)[:100]))

    dfc = Counter()
    for t in roots["text"]:
        for g in set(ngrams(t)):
            dfc[g] += 1
    N = max(1, len(roots))
    idf = lambda g: np.log((1 + N) / (1 + dfc.get(g, 0))) + 1.0

    all_roots = roots[["item_id", "content_id", "text"]].to_dict("records")
    rng = np.random.default_rng(SEED)
    rows = []
    for r in reps.sort_values("t").itertuples():
        try:
            rt = root_by_id.loc[r.parent_id]
        except KeyError:
            continue
        h = [x for x in hist.get(r.uid, []) if x[0] < r.t]
        htext = "".join(x[1] for x in h)[-200:]
        rows.append({"uid": r.uid, "content_id": r.content_id, "rpid": r.parent_id,
                     "t": r.t, "text": rt.text, "hist": htext, "hist_n": len(h),
                     "rc": causal_rc(r.parent_id, r.t), "label": 1})
        for _ in range(NEG):
            nr = all_roots[rng.integers(len(all_roots))]
            if nr["content_id"] == r.content_id or nr["item_id"] == r.parent_id:
                continue
            rows.append({"uid": r.uid, "content_id": nr["content_id"], "rpid": nr["item_id"],
                         "t": r.t, "text": nr["text"], "hist": htext, "hist_n": len(h),
                         "rc": causal_rc(nr["item_id"], r.t), "label": 0})
    df = pd.DataFrame(rows)
    print(f"样本 {len(df):,}")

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

    print("计算文本相似 ...")
    df["f_sim"] = [sim(r) for _, r in df.iterrows()]
    df["f_rc"] = np.log1p(df["rc"].astype(float))
    df["f_len"] = df["text"].str.len().astype(float)
    df["f_vpop"] = df["content_id"].map(lambda b: np.log1p(vpop.get(b, 0)))
    df["f_uact"] = np.log1p(df["hist_n"].astype(float))
    df["gkey"] = df["uid"] + "|" + df["t"].astype(str)

    cut = df["t"].quantile(0.8)
    df["split"] = np.where(df["t"] <= cut, "train", "test")
    df = df.reset_index(drop=True)
    df.to_pickle(OUT)
    print(f"train {(df.split=='train').sum():,}｜test {(df.split=='test').sum():,}")
    print(f"内容数 {df.content_id.nunique():,}｜用户 {df.uid.nunique():,}")
    print(f"已保存 -> {OUT}")


if __name__ == "__main__":
    main()
