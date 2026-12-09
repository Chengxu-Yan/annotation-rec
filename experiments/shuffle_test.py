# -*- coding: utf-8 -*-
"""
标签打乱测试（泄漏自检）

做法：在每个 (读者, 时刻) 组内随机打乱 label，再训练与评测。
若 AUC 仍显著高于 0.5，说明特征里含有标签信息（泄漏）；正常应回落到 ~0.5。

用法：python algolib/shuffle_test.py
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib.reply_task import build  # noqa: E402
from algolib.reply_strong import FEATS, pairs, train_linear  # noqa: E402

SEED = 20261203


def gnorm(d):
    X = d[FEATS].to_numpy(float)
    key = (d["uid"].astype(str) + "|" + d["t"].astype(str)).to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd, key


def auc_of(s, y):
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def shuffle_within_group(df, seed=SEED):
    rng = np.random.default_rng(seed)
    d = df.copy()
    key = (d["uid"].astype(str) + "|" + d["t"].astype(str))
    for _, idx in d.groupby(key).groups.items():
        vals = d.loc[idx, "label"].to_numpy().copy()
        rng.shuffle(vals)
        d.loc[idx, "label"] = vals
    return d


def main():
    df = build("B", "random")
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut].copy(), df[df.t > cut].copy()

    # 原始
    Xtr, ktr = gnorm(tr); Xte, kte = gnorm(te)
    pos, neg = pairs(Xtr, ktr, tr["label"].to_numpy(int))
    w = train_linear(Xtr, pos, neg)
    auc_true = auc_of(Xte @ w, te["label"].to_numpy())

    # 打乱
    tr_s = shuffle_within_group(tr); te_s = shuffle_within_group(te)
    Xtr_s, ktr_s = gnorm(tr_s); Xte_s, kte_s = gnorm(te_s)
    pos_s, neg_s = pairs(Xtr_s, ktr_s, tr_s["label"].to_numpy(int))
    w_s = train_linear(Xtr_s, pos_s, neg_s)
    auc_shuf = auc_of(Xte_s @ w_s, te_s["label"].to_numpy())

    # 有历史子集
    mask = te_s["f_uact"] > 0.01
    auc_shuf_hist = auc_of((Xte_s @ w_s)[mask.to_numpy()], te_s["label"].to_numpy()[mask.to_numpy()])
    mask2 = te["f_uact"] > 0.01
    auc_true_hist = auc_of((Xte @ w)[mask2.to_numpy()], te["label"].to_numpy()[mask2.to_numpy()])

    lines = [
        "# 标签打乱测试（泄漏自检）\n",
        f"> 样本 {len(df):,}｜train {len(tr):,}｜test {len(te):,}",
        "",
        "| 设置 | AUC |", "|---|---|",
        f"| 真实标签 | {auc_true:.4f} |",
        f"| **组内打乱标签** | **{auc_shuf:.4f}** |",
        f"| 真实标签（有历史子集） | {auc_true_hist:.4f} |",
        f"| 打乱标签（有历史子集） | {auc_shuf_hist:.4f} |",
        "",
        "判断标准：打乱后应接近 0.5。若仍显著高于 0.5，说明特征泄漏了标签信息。",
    ]
    p = os.path.join(BASE, "algolib", "shuffle_test_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
