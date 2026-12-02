# -*- coding: utf-8 -*-
"""
学习型文本编码实验（字符级 CNN，不依赖预训练模型）

背景：手工文本特征（字符 n-gram 余弦）已被消融证明零贡献；
这里用 torch 训练一个字符级 CNN，把"读者历史"和"候选锚点下的批注"编码成向量，
再与数值特征融合排序，验证"学习到的文本表示"是否能带来增益。

用法：python algolib/text_cnn.py --batch B
输出：algolib/text_cnn_report.md
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "data_bili"))

from algolib import data as data_mod  # noqa: E402

SEED = 20261202
MAX_CHAR = 4000
LEN_H, LEN_A = 64, 40
N_TRAIN_GROUPS = 30000
N_TEST_GROUPS = 3000
NEG_PER_POS = 6


def build_texts():
    dms = pd.read_csv(os.path.join(BASE, "data_bili", "clean", "B", "danmaku.csv"))
    dms = dms.dropna(subset=["text"])
    dms["bucket"] = (dms["progress_ms"].fillna(0) // 30000).astype(int)
    dms["anchor"] = dms["bvid"].astype(str) + "#" + dms["bucket"].astype(str)
    dms = dms.sort_values("ctime")
    anchor_text = dms.groupby("anchor")["text"].apply(lambda s: "".join(str(t) for t in s)[:120]).to_dict()
    user_text = dms.groupby("uid_hash")["text"].apply(lambda s: "".join(str(t) for t in s)[-120:]).to_dict()
    return anchor_text, user_text


def build_vocab(texts):
    from collections import Counter
    c = Counter()
    for t in texts:
        c.update(t)
    chars = [ch for ch, _ in c.most_common(MAX_CHAR - 2)]
    stoi = {ch: i + 2 for i, ch in enumerate(chars)}   # 0 pad, 1 unk
    return stoi


def encode(s, stoi, maxlen):
    ids = [stoi.get(ch, 1) for ch in str(s)][:maxlen]
    ids += [0] * (maxlen - len(ids))
    return ids


class TextCNN(nn.Module):
    def __init__(self, vocab, emb=64, nfeat=5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.conv_h = nn.Conv1d(emb, 64, 3, padding=1)
        self.conv_a = nn.Conv1d(emb, 64, 3, padding=1)
        self.mlp = nn.Sequential(nn.Linear(128 + nfeat, 64), nn.ReLU(), nn.Linear(64, 1))

    def enc(self, x, conv):
        e = self.emb(x).transpose(1, 2)
        h = torch.relu(conv(e))
        return h.max(dim=2).values

    def forward(self, hx, ax, feat):
        v = torch.cat([self.enc(hx, self.conv_h), self.enc(ax, self.conv_a), feat], dim=1)
        return self.mlp(v).squeeze(-1)


def main(batch):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    df = data_mod.get_dataset(batch)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    anchor_text, user_text = build_texts()
    stoi = build_vocab(list(anchor_text.values())[:20000] + list(user_text.values())[:20000])
    print(f"词表 {len(stoi)}｜数据 {len(df):,}")

    def make_rows(sub, neg_per_pos=None):
        out = []
        for (uid, bvid), g in sub.groupby(["uid_hash", "bvid"]):
            if g["label"].sum() == 0:
                continue
            pos = g[g.label == 1]
            neg = g[g.label == 0]
            if neg_per_pos:
                neg = neg.sample(min(neg_per_pos, len(neg)), random_state=SEED)
            out.append(pd.concat([pos, neg]))
        return pd.concat(out) if out else pd.DataFrame(columns=sub.columns)

    # 训练集抽样
    tr_groups = tr[["uid_hash", "bvid"]].drop_duplicates().sample(
        n=min(N_TRAIN_GROUPS, tr.groupby(["uid_hash", "bvid"]).ngroups), random_state=SEED)
    tr_sub = tr.merge(tr_groups, on=["uid_hash", "bvid"])
    tr_rows = make_rows(tr_sub, NEG_PER_POS)
    te_groups = te[["uid_hash", "bvid"]].drop_duplicates().sample(
        n=min(N_TEST_GROUPS, te.groupby(["uid_hash", "bvid"]).ngroups), random_state=SEED)
    te_sub = te.merge(te_groups, on=["uid_hash", "bvid"])
    print(f"训练组 {len(tr_groups):,}｜训练行 {len(tr_rows):,}｜测试组 {len(te_groups):,}｜测试行 {len(te_sub):,}")

    def to_tensors(sub):
        hx = torch.tensor([encode(user_text.get(u, ""), stoi, LEN_H) for u in sub["uid_hash"]], dtype=torch.long)
        ax = torch.tensor([encode(anchor_text.get(a, ""), stoi, LEN_A) for a in sub["anchor"]], dtype=torch.long)
        feat = torch.tensor(sub[["f_pop", "f_users", "f_pos", "f_hist_len", "f_hyper"]].fillna(0).to_numpy(np.float32))
        return hx, ax, feat

    tr_rows = tr_rows.copy()
    tr_rows["f_hyper"] = 0.0
    te_sub = te_sub.copy()
    te_sub["f_hyper"] = 0.0
    tr_hx, tr_ax, tr_f = to_tensors(tr_rows)
    te_hx, te_ax, te_f = to_tensors(te_sub)
    y = torch.tensor(tr_rows["label"].to_numpy(np.float32))
    grp = (tr_rows["uid_hash"].astype(str) + "|" + tr_rows["bvid"].astype(str)).to_numpy()

    model = TextCNN(len(stoi) + 2, nfeat=5)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    # pairwise 训练：每组 1 正 + k 负
    pos_idx, neg_idx = [], []
    order = np.argsort(grp)
    ks, xs = grp[order], order
    bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = xs[a:b]
        p = idx[y[idx].numpy() == 1]
        n = idx[y[idx].numpy() == 0]
        for pi in p:
            neg_idx.extend(n.tolist())
            pos_idx.extend([pi] * len(n))
    pos_idx = torch.tensor(pos_idx, dtype=torch.long)
    neg_idx = torch.tensor(neg_idx, dtype=torch.long)

    bs = 1024
    n = len(pos_idx)
    for epoch in range(6):
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            sp = model(tr_hx[pos_idx[idx]], tr_ax[pos_idx[idx]], tr_f[pos_idx[idx]])
            sn = model(tr_hx[neg_idx[idx]], tr_ax[neg_idx[idx]], tr_f[neg_idx[idx]])
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"epoch {epoch+1} loss {tot / max(1, (n // bs)):.4f}｜{time.time()-t0:.0f}s")

    with torch.no_grad():
        s = model(te_hx, te_ax, te_f).numpy()
    te_sub = te_sub.copy()
    te_sub["score"] = s

    def ndcg(d, k=10):
        vals = []
        for _, g in d.groupby(["uid_hash", "bvid"]):
            g = g.sort_values("score", ascending=False)
            yy = g["label"].to_numpy()
            if yy.sum() == 0:
                continue
            top = yy[:k]
            ideal = sorted(yy, reverse=True)[:k]
            dcg = sum(v / np.log2(i + 2) for i, v in enumerate(top))
            idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
            vals.append(dcg / idcg if idcg > 0 else 0)
        return float(np.mean(vals))

    cnn = ndcg(te_sub)
    te_sub["score"] = te_sub["f_pop"]
    pop = ndcg(te_sub)
    te_sub["score"] = te_sub["f_textsim"]
    ts = ndcg(te_sub)

    lines = [
        "# 学习型文本编码实验（字符 CNN）\n",
        f"> 训练组 {len(tr_groups):,}（每组 1 正 + {NEG_PER_POS} 负，pairwise）｜"
        f"测试组 {len(te_groups):,}（全候选）",
        f"> 词表 {len(stoi)}｜字符 embedding 64｜6 epoch｜CPU",
        "",
        "| 方法（同一测试子集） | NDCG@10 |", "|---|---|",
        f"| 按热度（Popularity） | {pop:.4f} |",
        f"| 手工文本特征（IDF 余弦） | {ts:.4f} |",
        f"| **字符 CNN（学习型编码）** | **{cnn:.4f}** |",
        "",
        "说明：测试子集为随机抽取的 3,000 组（全候选），用于在可接受时间内验证；"
        "与全量表的数字不可直接比较。",
    ]
    path = os.path.join(BASE, "algolib", "text_cnn_report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"用时 {time.time()-t0:.0f}s -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="B")
    main(ap.parse_args().batch)
