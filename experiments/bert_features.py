# -*- coding: utf-8 -*-
"""
BERT 语义特征实验：用中文预训练模型（bge-small-zh）编码"读者历史"和"锚点批注"，
计算余弦相似度作为新特征，验证是否能突破 0.22 的天花板。

用法：python algolib/bert_features.py --batch B
输出：algolib/bert_report.md
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib import data as data_mod  # noqa: E402
from algolib.models import HyperLite  # noqa: E402

MODEL_DIR = os.path.join(BASE, "models", "bge-small-zh-v1.5")
SEED = 20261202


def load_texts(users=None):
    """返回 anchor_text 和 (user,bvid) 粒度的文本，便于排除“当前内容”避免泄漏"""
    dms = pd.read_csv(os.path.join(BASE, "data_bili", "clean", "B", "danmaku.csv"))
    dms = dms.dropna(subset=["text"])
    if users is not None:
        dms = dms[dms["uid_hash"].isin(users)]
    dms["bucket"] = (dms["progress_ms"].fillna(0) // 30000).astype(int)
    dms["anchor"] = dms["bvid"].astype(str) + "#" + dms["bucket"].astype(str)
    dms = dms.sort_values("ctime")
    anchor_text = dms.groupby("anchor")["text"].apply(lambda s: "".join(str(t) for t in s)[:120]).to_dict()
    ub_text = dms.groupby(["uid_hash", "bvid"])["text"].apply(lambda s: "".join(str(t) for t in s)[-120:]).to_dict()
    return anchor_text, ub_text


@torch.no_grad()
def embed(texts, tok, mdl, bs=128, maxlen=96):
    out = []
    for i in range(0, len(texts), bs):
        batch = texts[i:i + bs]
        b = tok(batch, padding=True, truncation=True, max_length=maxlen, return_tensors="pt")
        h = mdl(**b).last_hidden_state[:, 0]
        h = torch.nn.functional.normalize(h, dim=1)
        out.append(h)
    return torch.cat(out).numpy()


def gnorm(df, cols):
    key = (df["uid_hash"].astype(str) + "|" + df["bvid"].astype(str)).to_numpy()
    X = np.column_stack(cols)
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd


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


def train_pairwise(X, y, key, epochs=120, lr=0.4, seed=SEED):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    order = np.argsort(key)
    ks, xs = key[order], order
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = xs[a:b]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p[:2]:
            pick = rng.choice(n, size=min(4, len(n)), replace=False)
            pos.extend([pi] * len(pick))
            neg.extend(pick)
    pos, neg = np.array(pos), np.array(neg)
    w = np.zeros(X.shape[1])
    for _ in range(epochs):
        g = 1 / (1 + np.exp(-(X[pos] @ w - X[neg] @ w)))
        grad = -((1 - g)[:, None] * X[pos]).sum(0) / len(pos) + ((1 - g)[:, None] * X[neg]).sum(0) / len(pos)
        w -= lr * grad
    return w, mu, sd


def main(batch):
    t0 = time.time()
    df = data_mod.get_dataset(batch)
    tr, te = df[df.split == "train"], df[df.split == "test"].copy()
    print(f"数据 {len(df):,}｜train {len(tr):,}｜test {len(te):,}")

    anchor_text, ub_text = load_texts(set(df["uid_hash"].unique()))
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    mdl = AutoModel.from_pretrained(MODEL_DIR).eval()

    anchors = df["anchor"].unique()
    pairs = list(ub_text.keys())
    print(f"编码 {len(anchors):,} 个锚点 + {len(pairs):,} 个(读者,内容)对 ...")
    A = embed([anchor_text.get(a, "") for a in anchors], tok, mdl)
    P = embed([ub_text[k] for k in pairs], tok, mdl)
    aidx = {a: i for i, a in enumerate(anchors)}
    pidx = {k: i for i, k in enumerate(pairs)}

    # 读者向量 = 他在“其它内容”下的批注均值（排除当前内容，避免泄漏）
    from collections import defaultdict
    user_vecs = defaultdict(list)
    for (u, b) in pairs:
        user_vecs[u].append((b, P[pidx[(u, b)]]))

    def hist_vec(u, b):
        vs = [v for (bb, v) in user_vecs.get(u, []) if bb != b]
        if not vs:
            return None
        return np.mean(vs, axis=0)

    ai = df["anchor"].map(aidx).to_numpy()
    sim = np.zeros(len(df), dtype=np.float32)
    cache = {}
    for i, (u, b) in enumerate(zip(df["uid_hash"], df["bvid"])):
        key = (u, b)
        if key not in cache:
            cache[key] = hist_vec(u, b)
        hv = cache[key]
        sim[i] = float(np.dot(hv, A[ai[i]])) if hv is not None else 0.0
    df["f_bert"] = sim
    tr, te = df[df.split == "train"], df[df.split == "test"].copy()
    print(f"语义相似度：mean {sim.mean():.3f}, std {sim.std():.3f}｜{time.time()-t0:.0f}s")

    hl = HyperLite().fit(tr)
    tr_h, te_h = hl.score(tr), hl.score(te)
    feats = {
        "f_pop": (tr["f_pop"].to_numpy(float), te["f_pop"].to_numpy(float)),
        "f_users": (tr["f_users"].to_numpy(float), te["f_users"].to_numpy(float)),
        "f_pos": (tr["f_pos"].to_numpy(float), te["f_pos"].to_numpy(float)),
        "f_textsim": (tr["f_textsim"].to_numpy(float), te["f_textsim"].to_numpy(float)),
        "f_bert": (tr["f_bert"].to_numpy(float), te["f_bert"].to_numpy(float)),
        "f_hyper": (tr_h, te_h),
    }
    key_tr = (tr["uid_hash"].astype(str) + "|" + tr["bvid"].astype(str)).to_numpy()
    key_te = (te["uid_hash"].astype(str) + "|" + te["bvid"].astype(str)).to_numpy()
    ytr = tr["label"].to_numpy(int)

    def run(cols):
        Xtr = gnorm(tr, [feats[c][0] for c in cols])
        Xte = gnorm(te, [feats[c][1] for c in cols])
        w, mu, sd = train_pairwise(Xtr, ytr, key_tr)
        t = te.copy()
        t["score"] = ((Xte - mu) / sd) @ w
        return ndcg(t)

    base_cols = ["f_pop", "f_users", "f_pos", "f_textsim", "f_hyper"]
    r_base = run(base_cols)
    r_bert = run(["f_bert"])
    r_both = run(base_cols + ["f_bert"])
    r_no_hyper = run(["f_pop", "f_users", "f_pos", "f_bert"])

    lines = [
        "# BERT 语义特征实验\n",
        f"> 模型：BAAI/bge-small-zh-v1.5（512 维，CPU）｜数据 {len(df):,}｜测试组 {te.groupby(['uid_hash','bvid']).ngroups:,}",
        f"> 特征：读者历史与锚点批注的 [CLS] 向量余弦相似度",
        "",
        "| 特征组合 | NDCG@10 |", "|---|---|",
        f"| 原特征（热度+用户+位置+手工文本+超图） | {r_base:.4f} |",
        f"| 只用 BERT 相似度 | {r_bert:.4f} |",
        f"| 原特征 + BERT | **{r_both:.4f}** |",
        f"| 去掉手工文本、加 BERT | {r_no_hyper:.4f} |",
        "",
    ]
    path = os.path.join(BASE, "algolib", "bert_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="B")
    main(ap.parse_args().batch)
