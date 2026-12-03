# -*- coding: utf-8 -*-
"""
任务 B 的强基线：非线性模型（MLP、FM）对比线性 pairwise

目的：回答"是不是模型太简单"——如果 MLP/FM 也提升有限，说明信号已接近上限。

用法：python algolib/reply_strong.py
输出：algolib/reply_strong_report.md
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


def prep(d):
    X = d[FEATS].to_numpy(float)
    key = (d["uid"].astype(str) + "|" + d["t"].astype(str)).to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    X = (X - mu) / sd
    return X, key


def pairs(X, key, y, seed=SEED):
    rng = np.random.default_rng(seed)
    order = np.argsort(key)
    ks, xs = key[order], order
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = xs[a:b]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    return np.array(pos), np.array(neg)


def auc_of(scores, y):
    order = np.argsort(scores)
    ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def train_linear(X, pos, neg, epochs=150, lr=0.4):
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        g = 1 / (1 + np.exp(-(X[pos] @ w - X[neg] @ w)))
        grad = -((1 - g)[:, None] * X[pos]).sum(0) / len(pos) + ((1 - g)[:, None] * X[neg]).sum(0) / len(pos)
        w -= lr * grad
    return w


def train_mlp(X, pos, neg, hidden=16, epochs=40, lr=0.1, seed=SEED):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W1 = rng.normal(0, 0.1, (d, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, 0.1, hidden); b2 = 0.0
    for _ in range(epochs):
        hp = np.tanh(X[pos] @ W1 + b1); hn = np.tanh(X[neg] @ W1 + b1)
        sp = hp @ W2 + b2; sn = hn @ W2 + b2
        g = 1 / (1 + np.exp(-(sp - sn)))
        dsp = -(1 - g) / len(pos); dsn = (1 - g) / len(pos)
        gW2 = hp.T @ dsp + hn.T @ dsn
        gb2 = dsp.sum() + dsn.sum()
        ghp = np.outer(dsp, W2) * (1 - hp ** 2)
        ghn = np.outer(dsn, W2) * (1 - hn ** 2)
        gW1 = X[pos].T @ ghp + X[neg].T @ ghn
        gb1 = ghp.sum(0) + ghn.sum(0)
        W1 -= lr * gW1; b1 -= lr * gb1; W2 -= lr * gW2; b2 -= lr * gb2
    return lambda Z: np.tanh(Z @ W1 + b1) @ W2 + b2


def train_fm(X, pos, neg, k=4, epochs=30, lr=0.05, seed=SEED):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    w = np.zeros(d); V = rng.normal(0, 0.05, (d, k))

    def score(Z):
        lin = Z @ w
        inter = 0.5 * ((Z @ V) ** 2 - (Z ** 2) @ (V ** 2)).sum(1)
        return lin + inter

    for _ in range(epochs):
        sp = score(X[pos]); sn = score(X[neg])
        g = 1 / (1 + np.exp(-(sp - sn)))
        coef = -(1 - g) / len(pos)
        for idx, sg in ((pos, coef), (neg, -coef)):
            Z = X[idx]
            w -= lr * (Z * sg[:, None]).sum(0)
            ZV = Z @ V
            sg3 = sg[:, None, None]
            gradV = (Z[:, :, None] * ZV[:, None, :] - (Z ** 2)[:, :, None] * V[None, :, :]) * sg3
            V -= lr * gradV.sum(0)
    return score


def main():
    df = build("B", "random")
    cut = df["t"].quantile(0.8)
    tr, te = df[df.t <= cut], df[df.t > cut]
    Xtr, ktr = prep(tr); Xte, kte = prep(te)
    ytr, yte = tr["label"].to_numpy(int), te["label"].to_numpy()

    pos, neg = pairs(Xtr, ktr, ytr)
    print(f"train {len(tr):,} / test {len(te):,} / pairs {len(pos):,}")

    rows = []
    w = train_linear(Xtr, pos, neg)
    rows.append(("线性 pairwise（当前方法）", auc_of(Xte @ w, yte)))

    f_mlp = train_mlp(Xtr, pos, neg)
    rows.append(("MLP pairwise（16 隐层）", auc_of(f_mlp(Xte), yte)))

    f_fm = train_fm(Xtr, pos, neg)
    rows.append(("FM（二阶交互, k=4）", auc_of(f_fm(Xte), yte)))

    # 单特征
    for col, name in [("f_rc", "只用回复数"), ("f_sim", "只用文本相似"), ("f_like", "只用点赞")]:
        rows.append((name, auc_of(te[col].to_numpy(float), yte)))

    lines = ["# 任务 B：强基线对比\n",
             f"> train {len(tr):,}｜test {len(te):,}｜特征 {len(FEATS)} 个｜指标 AUC\n",
             "| 方法 | AUC |", "|---|---|"]
    for n, v in sorted(rows, key=lambda x: -x[1]):
        lines.append(f"| {n} | {v:.4f} |")
    lines += ["", "## 读法\n",
              "- 若 MLP / FM 与线性模型差距 < 0.01，说明**特征已接近上限**，不是模型太简单；",
              "- 若差距明显，说明存在非线性交互，值得进一步建模。"]
    open(os.path.join(BASE, "algolib", "reply_strong_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
