# -*- coding: utf-8 -*-
"""
交叉编码器实验：直接对 (读者历史, 候选锚点批注) 建模，而不是先算向量相似度。

动机：前面的实验证明"先算余弦再融合"无效——相似度不等于"读者会在这里发言"。
交叉编码器让模型自己学习两者的交互，是语义模型更合理的用法。

用法：python algolib/cross_encoder.py --batch B
输出：algolib/cross_encoder_report.md
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib import data as data_mod  # noqa: E402

MODEL_DIR = os.path.join(BASE, "models", "bge-small-zh-v1.5")
SEED = 20261202
N_TRAIN_GROUPS = 12000
N_TEST_GROUPS = 3000
NEG_PER_POS = 4
MAXLEN = 128


def load_texts(users):
    dms = pd.read_csv(os.path.join(BASE, "data_bili", "clean", "B", "danmaku.csv"))
    dms = dms.dropna(subset=["text"])
    dms = dms[dms["uid_hash"].isin(users)]
    dms["bucket"] = (dms["progress_ms"].fillna(0) // 30000).astype(int)
    dms["anchor"] = dms["bvid"].astype(str) + "#" + dms["bucket"].astype(str)
    dms = dms.sort_values("ctime")
    anchor_text = dms.groupby("anchor")["text"].apply(lambda s: "".join(str(t) for t in s)[:100]).to_dict()
    ub_text = dms.groupby(["uid_hash", "bvid"])["text"].apply(lambda s: "".join(str(t) for t in s)[-100:]).to_dict()
    return anchor_text, ub_text


def ndcg(df, k=10):
    vals = []
    for _, g in df.groupby(["uid_hash", "bvid"]):
        g = g.sort_values("score", ascending=False)
        y = g["label"].to_numpy()
        if y.sum() == 0:
            continue
        top, ideal = y[:k], sorted(y, reverse=True)[:k]
        dcg = sum(v / np.log2(i + 2) for i, v in enumerate(top))
        idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
        vals.append(dcg / idcg if idcg > 0 else 0)
    return float(np.mean(vals))


class CrossEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL_DIR)
        self.head = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, **batch):
        h = self.bert(**batch).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


def main(batch):
    torch.manual_seed(SEED)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    df = data_mod.get_dataset(batch)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    anchor_text, ub_text = load_texts(set(df["uid_hash"].unique()))

    tr_groups = tr[["uid_hash", "bvid"]].drop_duplicates().sample(
        n=min(N_TRAIN_GROUPS, tr.groupby(["uid_hash", "bvid"]).ngroups), random_state=SEED)
    tr_sub = tr.merge(tr_groups, on=["uid_hash", "bvid"])

    te_groups = te[["uid_hash", "bvid"]].drop_duplicates().sample(
        n=min(N_TEST_GROUPS, te.groupby(["uid_hash", "bvid"]).ngroups), random_state=SEED)
    te_sub = te.merge(te_groups, on=["uid_hash", "bvid"]).reset_index(drop=True)

    from collections import defaultdict
    ub_map = defaultdict(dict)
    for (uu, bb), t in ub_text.items():
        ub_map[uu][bb] = t

    def hist(u, b):
        d = ub_map.get(u, {})
        parts = [t for bb, t in d.items() if bb != b]
        return "".join(parts)[:100]

    def make_text(df_):
        return [f"读者历史：{hist(u, b)}；候选位置批注：{anchor_text.get(a, '')}"
                for u, b, a in zip(df_["uid_hash"], df_["bvid"], df_["anchor"])]

    # 训练对：每组 1 正 + k 负（同一正样本对应自己的负样本）
    pos_list, neg_list = [], []
    for _, g in tr_sub.groupby(["uid_hash", "bvid"]):
        p = g[g.label == 1]
        n = g[g.label == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        pr = p.iloc[0]
        for _, nr in n.sample(min(NEG_PER_POS, len(n)), random_state=SEED).iterrows():
            pos_list.append(pr)
            neg_list.append(nr)
    P = pd.DataFrame(pos_list).reset_index(drop=True)
    N = pd.DataFrame(neg_list).reset_index(drop=True)
    print(f"训练组 {len(tr_groups):,}｜训练对 {len(P):,}｜测试组 {len(te_groups):,}")

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = CrossEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
    model.train()

    def encode_batch(texts):
        return tok(texts, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")

    bs = 16
    n = len(P)
    for epoch in range(2):
        perm = rng.permutation(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            bp = encode_batch(make_text(P.iloc[idx]))
            bn = encode_batch(make_text(N.iloc[idx]))
            sp = model(**bp)
            sn = model(**bn)
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
            if i % (bs * 200) == 0:
                print(f"  epoch{epoch+1} {i}/{n} loss {tot/max(1,i//bs+1):.4f} {time.time()-t0:.0f}s", flush=True)
        print(f"epoch {epoch+1} done, avg loss {tot/max(1,n//bs):.4f}, {time.time()-t0:.0f}s")

    model.eval()
    scores = []
    with torch.no_grad():
        texts = make_text(te_sub)
        for i in range(0, len(texts), 64):
            b = encode_batch(texts[i:i + 64])
            scores.append(model(**b).numpy())
    te_sub["score"] = np.concatenate(scores)
    ce = ndcg(te_sub)
    te_sub["score"] = te_sub["f_pop"]
    pop = ndcg(te_sub)

    lines = [
        "# 交叉编码器实验\n",
        f"> 模型：bge-small-zh（共享编码 (读者历史, 候选批注) 拼接文本）｜测试组 {len(te_groups):,}",
        f"> 训练：{len(tr_groups):,} 组、{len(P):,} 对、2 epoch、CPU",
        "",
        "| 方法（同一测试子集） | NDCG@10 |", "|---|---|",
        f"| 按热度 | {pop:.4f} |",
        f"| **交叉编码器** | **{ce:.4f}** |",
        "",
    ]
    path = os.path.join(BASE, "algolib", "cross_encoder_report.md")
    open(path, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    print(f"用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="B")
    main(ap.parse_args().batch)
