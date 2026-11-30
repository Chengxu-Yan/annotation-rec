# -*- coding: utf-8 -*-
"""algolib.evaluate —— 排序指标（按 (用户, 内容) 分组）"""
import numpy as np


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def evaluate(df, score_col, split="test", k=10):
    sub = df[df["split"] == split]
    if not len(sub):
        return None
    recalls, ndcgs, mrrs, p1s, sizes = [], [], [], [], []
    for _, g in sub.groupby(["uid_hash", "bvid"]):
        g = g.sort_values(score_col, ascending=False)
        y = g["label"].to_numpy()
        if y.sum() == 0:
            continue
        sizes.append(len(y))
        top = y[:k]
        recalls.append(top.sum() / y.sum())
        ideal = sorted(y, reverse=True)[:k]
        ndcgs.append(dcg(top) / dcg(ideal) if dcg(ideal) > 0 else 0.0)
        pos = np.where(y == 1)[0]
        mrrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        p1s.append(1.0 if y[0] == 1 else 0.0)
    if not sizes:
        return None
    return {
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
        "MRR": round(float(np.mean(mrrs)), 4),
        "P@1": round(float(np.mean(p1s)), 4),
        "候选数(均值)": round(float(np.mean(sizes)), 1),
        "组数": len(sizes),
    }
