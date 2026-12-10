# -*- coding: utf-8 -*-
"""
强基线（方案 B）：LightGBM / NCF / LightGCN 在任务 B（批注级回复预测）上的对比

数据：algolib/cache_big_task.pkl（合并 B 站数据，848,497 行，1 正 + 10 负）
切分：按时间 80/20（与主实验一致）
指标：AUC、NDCG@10

用法：python algolib/reply_baselines.py --which all
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "algolib", "cache_big_task.pkl")
FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]
SEED = 20261209


def load():
    df = pd.read_pickle(CACHE)
    if "gkey" not in df.columns:
        df["gkey"] = df["uid"].astype(str) + "|" + df["t"].astype(str)
    cut = df["t"].quantile(0.8)
    tr = df[df.t <= cut].reset_index(drop=True)
    te = df[df.t > cut].reset_index(drop=True)
    return tr, te


def gnorm_fit(d):
    """按组 (uid|t) 做 z-score，返回标准化后的矩阵与组键"""
    X = d[FEATS].to_numpy(float)
    key = d["gkey"].to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd, key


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


def run_lightgbm(tr, te):
    import lightgbm as lgb
    Xtr, _ = gnorm_fit(tr)
    Xte, _ = gnorm_fit(te)
    ytr, yte = tr["label"].to_numpy(), te["label"].to_numpy()
    # 组内标准化后直接作为特征；LGBM 不需要再手工归一化
    dtr = lgb.Dataset(Xtr, label=ytr)
    params = dict(objective="binary", metric="auc", learning_rate=0.05,
                  num_leaves=63, min_data_in_leaf=200, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=SEED)
    model = lgb.train(params, dtr, num_boost_round=300)
    s = model.predict(Xte)
    t = te.copy(); t["score"] = s
    return auc(s, yte), ndcg(t), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="lightgbm")
    args = ap.parse_args()
    tr, te = load()
    print(f"train {len(tr):,}｜test {len(te):,}")

    rows = []
    if args.which in ("lightgbm", "all"):
        a, n, model = run_lightgbm(tr, te)
        print(f"LightGBM: AUC {a:.4f}｜NDCG@10 {n:.4f}")
        rows.append(("LightGBM（梯度提升树）", a, n))
        imp = sorted(zip(FEATS, model.feature_importance("gain")), key=lambda x: -x[1])
        print("特征重要性:", [(f, round(float(v), 0)) for f, v in imp])

    lines = ["# 任务 B 强基线对比\n", f"> train {len(tr):,}｜test {len(te):,}｜候选 1 正 + 10 负", "",
             "| 方法 | AUC | NDCG@10 |", "|---|---|---|"]
    for name, a, n in rows:
        lines.append(f"| {name} | {a:.4f} | {n:.4f} |")
    lines += ["", "> 对照：现有线性融合模型 AUC 0.7577 / NDCG 0.6153。"]
    p = os.path.join(BASE, "algolib", "reply_strong_baselines.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
