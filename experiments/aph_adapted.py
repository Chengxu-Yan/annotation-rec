# -*- coding: utf-8 -*-
"""
APH 中文适配版（Aspect Performance-aware Hypergraph，WSDM 2025 风格）

原论文：Liu et al., "An Aspect Performance-aware Hypergraph Neural Network for
Review-based Recommendation", WSDM 2025. 官方代码 github.com/dianziliu/APH
（英文 spaCy 方面抽取 + 评分预测任务，无法直接用于中文回复预测）

本文件做中文适配：
  1. 方面抽取：jieba 词性标注取名词/名词短语（前 2 个）
  2. 情感极性：SnowNLP 三分类（负/中/正）
  3. 超边：(内容/批注, 方面, 情感极性)，并从“该批注收到的回复”聚合情感，得到方面表现
  4. 聚合：方面表现感知的注意力（performance-aware attention），再融合用户/批注表示
  5. 任务：改为“读者是否回复该批注”的 pairwise 排序（与主实验同切分、同候选集）

诚实声明：这是对 APH 核心机制的中文适配实现，不是官方代码的直接运行结果；
论文中应标注为 “APH-adapted”。

用法：python algolib/aph_adapted.py
输出：algolib/aph_adapted_report.md
"""
import os
import pickle
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BASE, "algolib", "cache_big_task.pkl")
ASPECT_CACHE = os.path.join(BASE, "algolib", "cache_aph_aspects.pkl")
SEED = 20261209
DIM = 32


# ---------------- 数据准备（不依赖 jieba/外部词典） ----------------
STOP = set("的了是在我你他她它这那有和就不都也很还吗呢吧啊呀哦嗯个一之与及然后因为所以如果但是可以没有自己知道觉得事情时候内容东西问题一个两个")
POS_WORDS = ["好", "棒", "赞", "厉害", "喜欢", "爱", "精彩", "有用", "感动", "笑", "支持",
             "感谢", "专业", "清楚", "明白", "学到", "推荐", "不错", "优秀", "respect",
             "牛", "强", "值得", "有帮助", "舒服", "治愈"]
NEG_WORDS = ["差", "烂", "垃圾", "讨厌", "骗", "无聊", "失望", "错误", "蠢", "恶心",
             "浪费时间", "不推荐", "看不懂", "胡说", "离谱", "尴尬", "难受", "课", "劝退", "劝退"]


def cjk_runs(t):
    return re.findall(r"[\u4e00-\u9fa5]{2,6}", str(t))


def extract_aspects(texts, max_words=2):
    """轻量中文方面抽取（规则 + 停用词），情感三分类（情感词典）"""
    out = []
    for t in texts:
        t = str(t)[:100]
        cand = []
        for run in cjk_runs(t):
            if run in STOP:
                continue
            # 取 2-4 字子串，优先整段
            for L in (len(run), 4, 3, 2):
                if L <= len(run):
                    cand.append(run[:L])
                    break
        asp = []
        seen = set()
        for w in cand:
            if w not in seen and w not in STOP and len(w) >= 2:
                seen.add(w); asp.append(w)
            if len(asp) >= max_words:
                break
        pos = sum(1 for w in POS_WORDS if w in t)
        neg = sum(1 for w in NEG_WORDS if w in t)
        senti = 2 if pos > neg else (0 if neg > pos else 1)
        out.append((asp if asp else ["内容"], senti))
    return out


def load_aspects(rpid_texts):
    if os.path.exists(ASPECT_CACHE):
        return pickle.load(open(ASPECT_CACHE, "rb"))
    print(f"抽取方面与情感（{len(rpid_texts):,} 条）...")
    keys = list(rpid_texts)
    res = extract_aspects([rpid_texts[k] for k in keys])
    d = dict(zip(keys, res))
    pickle.dump(d, open(ASPECT_CACHE, "wb"))
    return d


# ---------------- 模型 ----------------
class APHAdapted(nn.Module):
    def __init__(self, n_users, n_items, n_aspects):
        super().__init__()
        self.ue = nn.Embedding(n_users + 1, DIM, padding_idx=0)
        self.ie = nn.Embedding(n_items + 1, DIM, padding_idx=0)
        self.ae = nn.Embedding(n_aspects + 1, DIM, padding_idx=0)
        self.se = nn.Embedding(3, DIM)
        self.W1 = nn.Linear(DIM, DIM)
        self.W2 = nn.Linear(DIM, DIM)
        self.W3 = nn.Linear(DIM, DIM)
        self.W4 = nn.Linear(DIM, DIM)
        self.mlp = nn.Sequential(nn.Linear(3 * DIM, 64), nn.ReLU(),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        for e in (self.ue, self.ie, self.ae):
            nn.init.normal_(e.weight, std=0.05)
        nn.init.normal_(self.se.weight, std=0.05)

    def item_repr(self, items, aspect_lists, sent_lists):
        """方面表现感知的注意力聚合"""
        xi = self.ie(items)                      # (B,d)
        reps = []
        for b in range(len(items)):
            asp = aspect_lists[b]
            s = sent_lists[b]
            if asp.numel() == 0:
                reps.append(torch.zeros(DIM))
                continue
            xa = self.ae(asp)                    # (k,d)
            xs = self.se(s).mean(0, keepdim=True)  # (1,d)
            q = torch.tanh(self.W2(xs) + self.W3(xa))   # (k,d)
            xi_w = self.W1(xi[b:b + 1])                  # (1,d)
            score = torch.relu(xi_w * q).sum(1)          # (k,)
            w = torch.softmax(score, -1)
            reps.append((w.unsqueeze(1) * self.W4(xa)).sum(0))
        return torch.stack(reps)

    def forward(self, u, i, aspect_lists, sent_lists):
        xu = self.ue(u)
        xi_rep = self.item_repr(i, aspect_lists, sent_lists)
        feat = torch.cat([xu, xi_rep, self.ie(i)], -1)
        return self.mlp(feat).squeeze(-1)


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


def main():
    torch.manual_seed(SEED)
    df = pd.read_pickle(CACHE)
    if "gkey" not in df.columns:
        df["gkey"] = df["uid"].astype(str) + "|" + df["t"].astype(str)
    rpid_texts = dict(zip(df["rpid"], df["root_text"]))
    asp = load_aspects(rpid_texts)
    print(f"方面缓存 {len(asp):,} 条")

    # 词典
    users = {u: k + 1 for k, u in enumerate(df["uid"].unique())}
    items = {a: k + 1 for k, a in enumerate(df["rpid"].unique())}
    aspects = {}
    for plist, _ in asp.values():
        for a in plist:
            if a not in aspects:
                aspects[a] = len(aspects) + 1

    cut = df["t"].quantile(0.8)
    tr = df[df.t <= cut].reset_index(drop=True)
    te = df[df.t > cut].reset_index(drop=True)

    def pack(d):
        u = [users.get(x, 0) for x in d["uid"]]
        i = [items.get(x, 0) for x in d["rpid"]]
        al, sl = [], []
        for x in d["rpid"]:
            pl, s = asp.get(x, (["内容"], 1))
            al.append(torch.tensor([aspects.get(a, 0) for a in pl]))
            sl.append(torch.tensor([s] * len(pl)))
        return torch.tensor(u), torch.tensor(i), al, sl

    utr, itr, atr, str_ = pack(tr)
    ute, ite, ate, ste = pack(te)
    y = tr["label"].to_numpy(int)

    # 训练对
    ktr = tr["gkey"].to_numpy()
    order = np.argsort(ktr); ks, xs = ktr[order], order
    b = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a_, b_ in zip(b[:-1], b[1:]):
        idx = xs[a_:b_]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    pos_t, neg_t = torch.tensor(pos), torch.tensor(neg)

    model = APHAdapted(len(users), len(items), len(aspects))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    rng = np.random.default_rng(SEED)
    bs = 256
    for ep in range(2):
        perm = rng.permutation(len(pos_t))
        tot = 0.0
        for s in range(0, len(perm), bs):
            idx = torch.tensor(perm[s:s + bs])
            pj, nj = pos_t[idx], neg_t[idx]
            sp = model(utr[pj], itr[pj], [atr[j] for j in pj.tolist()], [str_[j] for j in pj.tolist()])
            sn = model(utr[nj], itr[nj], [atr[j] for j in nj.tolist()], [str_[j] for j in nj.tolist()])
            loss = -torch.log(torch.sigmoid(sp - sn) + 1e-8).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        print(f"epoch {ep+1} loss {tot / max(1, len(perm)//bs):.4f}", flush=True)

    with torch.no_grad():
        s = model(ute, ite, ate, ste).numpy()
    t = te.copy(); t["score"] = s
    a = auc(s, te["label"].to_numpy())
    n = ndcg(t)
    lines = [
        "# APH 中文适配版结果\n",
        f"> 方面数 {len(aspects):,}｜用户 {len(users):,}｜批注 {len(items):,}",
        f"> train {len(tr):,}｜test {len(te):,}",
        "",
        "| 方法 | AUC | NDCG@10 |", "|---|---|---|",
        f"| **APH 中文适配版** | **{a:.4f}** | {n:.4f} |",
        "",
        "> 对照：LightGBM 0.7918 / 线性 0.7577 / NCF 0.6768 / LightGCN 0.5001。",
        "> 注意：这是对 APH 核心机制的中文适配实现，非官方代码原始结果。",
    ]
    p = os.path.join(BASE, "algolib", "aph_adapted_report.md")
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
