# -*- coding: utf-8 -*-
"""
一键运行所有已注册模型，输出统一对比表。

用法：
    python src/run_all.py                      # 用仓库自带样例
    python src/run_all.py --csv 你的数据.csv    # 用你自己的数据
"""
import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import evaluate, models  # noqa: E402
from src.data import load_csv  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CSV = os.path.join(ROOT, "data", "sample_B.csv")


def main(csv_path):
    print(f"[1/3] 读取数据：{csv_path}")
    df = load_csv(csv_path)
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    print(f"      样本 {len(df):,} | 训练 {len(train):,} | 测试 {len(test):,} "
          f"| 组 {df.groupby(['uid_hash', 'bvid']).ngroups:,}")

    print("[2/3] 训练 / 打分 ...")
    rows = []
    for name, cls in models.REGISTRY.items():
        if not getattr(cls, "ACTIVE", True):
            print(f"      {name:<12} 跳过（待启用）")
            continue
        t0 = time.time()
        m = cls().fit(train)
        t = test.copy()
        t["score"] = m.score(t)
        met = evaluate.evaluate(t, "score")
        if met:
            rows.append({"方法": name, **met, "耗时(s)": round(time.time() - t0, 2)})
            print(f"      {name:<12} " + " ".join(f"{k}={v}" for k, v in met.items()))

    res = pd.DataFrame(rows)
    cols = ["方法", "Recall@10", "NDCG@10", "MRR", "P@1", "候选数(均值)", "组数", "耗时(s)"]
    res = res[[c for c in cols if c in res.columns]]

    out_md = os.path.join(ROOT, "results", "results_latest.md")
    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    lines = [
        "# 对比结果\n",
        f"> 数据：{os.path.basename(csv_path)}｜样本 {len(df):,}｜"
        f"训练 {len(train):,}｜测试 {len(test):,}｜"
        f"组 {df.groupby(['uid_hash', 'bvid']).ngroups:,}",
        "",
        "| " + " | ".join(res.columns) + " |",
        "|" + "---|" * len(res.columns),
    ]
    for _, r in res.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in res.columns) + " |")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("[3/3] 完成 ->", out_md)
    print()
    print(res.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DEFAULT_CSV)
    main(ap.parse_args().csv)
