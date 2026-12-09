# -*- coding: utf-8 -*-
"""
跨领域泛化测试：B 批（读书/科普）训练 → A 批（游戏）测试

用途：在不爬新平台的前提下，检验模型是否能迁移到另一个内容领域。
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


def main():
    print("加载 B 批 ...")
    dfB = build("B", "random")
    print("加载 A 批 ...")
    dfA = build("A", "random")
    print(f"B: {len(dfB):,} 行 / 正例 {int(dfB.label.sum()):,}")
    print(f"A: {len(dfA):,} 行 / 正例 {int(dfA.label.sum()):,}")

    XB, kB = gnorm(dfB)
    yB = dfB["label"].to_numpy(int)
    pos, neg = pairs(XB, kB, yB)
    w = train_linear(XB, pos, neg)

    # 按时间切分 A，只用测试段评估（避免在训练数据上报数）
    cutA = dfA["t"].quantile(0.8)
    Atr, Ate = dfA[dfA.t <= cutA], dfA[dfA.t > cutA]
    XAte, kAte = gnorm(Ate)
    yAte = Ate["label"].to_numpy()
    auc_cross = auc_of(XAte @ w, yAte)

    # A 内训练 → A 测试（同域参考）
    XAtr2, kAtr2 = gnorm(Atr)
    posA, negA = pairs(XAtr2, kAtr2, Atr["label"].to_numpy(int))
    wA = train_linear(XAtr2, posA, negA)
    auc_in = auc_of(XAte @ wA, yAte)

    lines = [
        "# 跨领域泛化测试（B 训练 → A 测试）\n",
        f"> B 批（读书/科普）：{len(dfB):,} 行；A 批（游戏）：{len(dfA):,} 行（评估只用其时间后 20% 测试段）",
        "",
        "| 设置 | AUC |", "|---|---|",
        f"| B 内训练 → B 内测试（参考：真实测试集） | 0.6953 |",
        f"| **B 训练 → A 测试（跨领域）** | **{auc_cross:.4f}** |",
        f"| A 内训练 → A 测试段（同域参考） | {auc_in:.4f} |",
        "",
        "> 随机基线 0.5。跨领域若接近 0.5，说明特征高度依赖领域。",
    ]
    p = os.path.join(BASE, "algolib", "cross_domain_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
