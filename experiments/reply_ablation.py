# -*- coding: utf-8 -*-
"""
任务 B 的消融与冷启动分析

- 消融：逐组去掉特征，看 AUC 掉多少
- 冷启动：按读者是否有历史分成两组，分别看 AUC

用法：python algolib/reply_ablation.py
输出：algolib/reply_ablation_report.md
"""
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib.reply_task import build  # noqa: E402

SEED = 20261203
FEATS = ["f_sim", "f_like", "f_rc", "f_len", "f_floor", "f_uact", "f_kp_pop"]
NAMES = {"f_sim": "文本相似", "f_like": "点赞", "f_rc": "回复数", "f_len": "长度",
         "f_floor": "楼层", "f_uact": "读者活跃", "f_kp_pop": "视频热度"}


def prep(d, feats):
    X = d[feats].to_numpy(float)
    key = (d["uid"].astype(str) + "|" + d["t"].astype(str)).to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd, key


def train_eval(tr, te, feats):
    Xtr, ktr = prep(tr, feats)
    Xte, kte = prep(te, feats)
    y = tr["label"].to_numpy(int)
    rng = np.random.default_rng(SEED)
    order = np.argsort(ktr)
    ks, xs = ktr[order], order
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = xs[a:b]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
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

    s = Xte @ w
    y2 = te["label"].to_numpy()
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1 = y2.sum(); n0 = len(y2) - n1
    auc = (ranks[y2 == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else 0.0
    return float(auc)


def main():
    df = build("B", "random")
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut], df[df.t > cut]

    lines = ["# 任务 B：消融与冷启动\n",
             f"> 样本 {len(df):,}｜train {len(tr):,}｜test {len(te):,}｜指标 AUC\n",
             "## 一、消融（逐组去掉特征）\n",
             "| 配置 | AUC | Δ |", "|---|---|---|"]
    full = train_eval(tr, te, FEATS)
    lines.append(f"| 全量（{len(FEATS)} 特征） | {full:.4f} | — |")
    print("full", round(full, 4))
    deltas = []
    for f in FEATS:
        cols = [x for x in FEATS if x != f]
        v = train_eval(tr, te, cols)
        lines.append(f"| 去掉 {NAMES[f]} | {v:.4f} | {v-full:+.4f} |")
        deltas.append((NAMES[f], v - full))
        print("drop", NAMES[f], round(v, 4))

    lines += ["", "## 二、冷启动分层（按读者有无历史）\n",
              "| 人群 | 组数 | AUC |", "|---|---|---|"]
    for name, mask in (("无历史（新读者）", te.f_uact <= 0.01), ("有历史", te.f_uact > 0.01)):
        sub = te[mask]
        tr_sub = tr  # 训练不变
        if len(sub) < 100:
            continue
        v = train_eval(tr_sub, sub, FEATS)
        lines.append(f"| {name} | {sub.groupby(['uid','t']).ngroups:,} | {v:.4f} |")
        print(name, round(v, 4))

    lines += ["", "## 三、读法\n",
              "- Δ 为负说明该特征有贡献；为正说明是噪声；",
              "- 若“去掉视频热度”掉分最多，说明模型仍主要依赖热度先验；",
              "- 新读者 AUC 明显更低，说明个性化特征依赖历史，冷启动仍是难点。"]
    open(os.path.join(BASE, "algolib", "reply_ablation_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
