# -*- coding: utf-8 -*-
"""
知识点锚定的跨内容冷启动 —— 在扩展数据集（39.6 万条）上重跑

知识点来源（按优先级）：
  1. 自采数据的 video_tags（取第一个标签，如"有声书""文学"）
  2. 爬取数据的标题中《书名》
  3. 爬取数据的搜索关键词（读书/书单/名著解读…）

评测：按内容 8:2 划分，测试内容在训练集完全未出现（真实冷启动）

输出：algolib/kp_v2_report.md

用法：python kp_coldstart_v2.py
"""
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "data_extra", "final_dataset", "comments_all.csv")
OUT = os.path.join(BASE, "algolib", "kp_v2_report.md")
SEED = 20261212
NEG = 10
BASE_FEATS = ["f_sim", "f_rc", "f_len", "f_vpop", "f_uact"]
KP_FEATS = ["kp_match", "kp_pref", "kp_pop"]


def ngrams(t, n=2):
    t = str(t)
    return [t[i:i + n] for i in range(len(t) - n + 1)] if len(t) >= n else []


def build_kp_map():
    """构造 内容ID → 知识点"""
    kp = {}
    # 1) 自采 video_tags
    p1 = os.path.join(BASE, "data_bili", "clean", "B", "comments.csv")
    if os.path.exists(p1):
        c = pd.read_csv(p1, usecols=["bvid", "video_tags"], low_memory=False)
        c = c.dropna(subset=["video_tags"]).drop_duplicates("bvid")
        for r in c.itertuples():
            tags = str(r.video_tags).split("|")
            if tags and tags[0].strip() and tags[0].strip() != "nan":
                kp[str(r.bvid)] = tags[0].strip()
    # 2) 爬取数据：书名 > 搜索关键词
    p2 = os.path.join(BASE, "data_extra", "crawl_books", "videos.jsonl")
    if os.path.exists(p2):
        for line in open(p2, encoding="utf-8"):
            try:
                r = json.loads(line)
            except Exception:
                continue
            bv = str(r.get("bvid", ""))
            if not bv or bv in kp:
                continue
            # 只用主题级标签，不用书名（书名无法跨内容迁移）
            if r.get("keyword"):
                kp[bv] = str(r["keyword"]).strip()
    return kp


def build():
    d = pd.read_csv(SRC, low_memory=False)
    d["text"] = d["text"].fillna("").astype(str)
    d = d[d["text"].str.len() > 0]
    d["t"] = pd.to_datetime(d["t"], errors="coerce")
    d = d.dropna(subset=["t"])
    d["parent_id"] = pd.to_numeric(d["parent_id"], errors="coerce").fillna(0).astype("int64").astype(str)
    d["item_id"] = d["item_id"].astype(str)
    d["content_id"] = d["content_id"].astype(str)
    d["uid"] = d["uid"].astype(str)

    kpmap = build_kp_map()
    d["kp"] = d["content_id"].map(kpmap)
    before = len(d)
    d = d.dropna(subset=["kp"])
    print(f"有知识点标注: {len(d):,} / {before:,} ({len(d)/before*100:.1f}%)")
    N_KP = int(d["kp"].nunique())
    print(f"知识点数: {N_KP:,}")

    roots = d[d["parent_id"] == "0"].copy()
    reps = d[d["parent_id"] != "0"].copy()
    root_ids = set(roots["item_id"])
    reps = reps[reps["parent_id"].isin(root_ids)].copy()
    print(f"根批注 {len(roots):,}｜有效回复 {len(reps):,}")

    root_by_id = roots.set_index("item_id")
    rep_times = defaultdict(list)
    for r in reps.itertuples():
        rep_times[r.parent_id].append(r.t)
    rep_times = {k: np.sort(np.array([np.datetime64(x) for x in v])) for k, v in rep_times.items()}

    def causal_rc(rid, t):
        ts = rep_times.get(rid)
        return 0 if ts is None else int(np.searchsorted(ts, np.datetime64(t), side="left"))

    vpop = d.groupby("content_id").size().to_dict()
    hist = defaultdict(list)
    for r in d.sort_values("t").itertuples():
        hist[r.uid].append((r.t, r.content_id, str(r.text)[:100]))

    dfc = Counter()
    for t in roots["text"]:
        for g in set(ngrams(t)):
            dfc[g] += 1
    N = max(1, len(roots))
    idf = lambda g: np.log((1 + N) / (1 + dfc.get(g, 0))) + 1.0

    # 知识点热度（因果累积）
    kp_reply = defaultdict(int)
    kp_total = defaultdict(int)

    all_roots = roots[["item_id", "content_id", "text", "kp"]].to_dict("records")
    rng = np.random.default_rng(SEED)
    rows = []

    def kpf(cand_kp, kp_cnt, h_total):
        return {
            "kp_match": 1.0 if cand_kp in kp_cnt else 0.0,
            "kp_pref": kp_cnt.get(cand_kp, 0) / h_total,
            "kp_pop": kp_reply.get(cand_kp, 0) / max(1, kp_total.get(cand_kp, 1)),
        }

    for r in reps.sort_values("t").itertuples():
        try:
            rt = root_by_id.loc[r.parent_id]
        except KeyError:
            continue
        h = [x for x in hist.get(r.uid, []) if x[0] < r.t]
        htext = "".join(x[2] for x in h)[-200:]
        # 读者历史知识点（按内容）
        h_kpcnt = Counter()
        for (tt, cid, txt) in hist.get(r.uid, []):
            if tt < r.t:
                k = kpmap.get(cid)
                if k:
                    h_kpcnt[k] += 1
        h_total = max(1, sum(h_kpcnt.values()))

        rows.append({"uid": r.uid, "content_id": r.content_id, "rpid": r.parent_id,
                     "t": r.t, "text": rt.text, "hist": htext, "hist_n": len(h),
                     "rc": causal_rc(r.parent_id, r.t), "label": 1,
                     **kpf(rt.kp, h_kpcnt, h_total)})
        for _ in range(NEG):
            nr = all_roots[rng.integers(len(all_roots))]
            if nr["content_id"] == r.content_id or nr["item_id"] == r.parent_id:
                continue
            rows.append({"uid": r.uid, "content_id": nr["content_id"], "rpid": nr["item_id"],
                         "t": r.t, "text": nr["text"], "hist": htext, "hist_n": len(h),
                         "rc": causal_rc(nr["item_id"], r.t), "label": 0,
                         **kpf(nr["kp"], h_kpcnt, h_total)})
        kp_total[rt.kp] += 1
        kp_reply[rt.kp] += 1

    df = pd.DataFrame(rows)
    print(f"样本 {len(df):,}")

    def sim(row):
        a, b = set(ngrams(row["hist"])), set(ngrams(row["text"]))
        if not a or not b:
            return 0.0
        inter = a & b
        if not inter:
            return 0.0
        num = sum(idf(g) ** 2 for g in inter)
        da = np.sqrt(sum(idf(g) ** 2 for g in a))
        db = np.sqrt(sum(idf(g) ** 2 for g in b))
        return float(num / (da * db + 1e-6))

    print("计算文本相似 ...")
    df["f_sim"] = [sim(r) for _, r in df.iterrows()]
    df["f_rc"] = np.log1p(df["rc"].astype(float))
    df["f_len"] = df["text"].str.len().astype(float)
    df["f_vpop"] = df["content_id"].map(lambda b: np.log1p(vpop.get(b, 0)))
    df["f_uact"] = np.log1p(df["hist_n"].astype(float))
    df["gkey"] = df["uid"] + "|" + df["t"].astype(str)
    return df, N_KP


def gnorm(d, feats):
    X = d[feats].to_numpy(float)
    key = d["gkey"].to_numpy()
    g = pd.DataFrame(X).groupby(key)
    mu = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0).to_numpy() + 1e-6
    return (X - mu) / sd, key


def train(X, key, y):
    order = np.argsort(key)
    ks, xs = key[order], order
    b = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    pos, neg = [], []
    for a, bb in zip(b[:-1], b[1:]):
        idx = xs[a:bb]
        p, n = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(p) == 0 or len(n) == 0:
            continue
        for pi in p:
            neg.extend(n.tolist()); pos.extend([pi] * len(n))
    pos, neg = np.array(pos), np.array(neg)
    w = np.zeros(X.shape[1])
    for _ in range(150):
        g = 1 / (1 + np.exp(-(X[pos] @ w - X[neg] @ w)))
        grad = -((1 - g)[:, None] * X[pos]).sum(0) / len(pos) + ((1 - g)[:, None] * X[neg]).sum(0) / len(pos)
        w -= 0.4 * grad
    return w


def auc(s, y):
    o = np.argsort(s); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def run(tr, te, feats):
    Xtr, ktr = gnorm(tr, feats)
    Xte, _ = gnorm(te, feats)
    w = train(Xtr, ktr, tr["label"].to_numpy(int))
    return Xte @ w, w


def main():
    df, n_kp = build()
    # 按内容 8:2 划分（真冷启动）
    vids = df["content_id"].unique()
    rng = np.random.default_rng(SEED)
    rng.shuffle(vids)
    n = int(len(vids) * 0.8)
    trv = set(vids[:n])
    tr = df[df.content_id.isin(trv)].reset_index(drop=True)
    te = df[~df.content_id.isin(trv)].reset_index(drop=True)
    print(f"按内容切分: train {len(tr):,} / test {len(te):,}")
    print(f"  训练内容 {len(trv)} / 测试内容 {len(vids)-n}")

    rows = []
    for name, feats in (("基线（5 内容特征）", BASE_FEATS),
                        ("+ 仅 kp_match", BASE_FEATS + ["kp_match"]),
                        ("+ 仅 kp_pref", BASE_FEATS + ["kp_pref"]),
                        ("+ 仅 kp_pop", BASE_FEATS + ["kp_pop"]),
                        ("+ 三个知识点特征", BASE_FEATS + KP_FEATS)):
        s, _ = run(tr, te, feats)
        a = auc(s, te["label"].to_numpy())
        rows.append((name, a))
        print(f"  {name}: AUC {a:.4f}")

    # 随机噪声对照
    rng2 = np.random.default_rng(0)
    tr2, te2 = tr.copy(), te.copy()
    for c in ("noise1", "noise2", "noise3"):
        tr2[c] = rng2.normal(size=len(tr2))
        te2[c] = rng2.normal(size=len(te2))
    s, _ = run(tr2, te2, BASE_FEATS + ["noise1", "noise2", "noise3"])
    a_noise = auc(s, te2["label"].to_numpy())
    rows.append(("+ 三个随机噪声特征（对照）", a_noise))
    print(f"  噪声对照: AUC {a_noise:.4f}")

    base = rows[0][1]
    lines = ["# 知识点锚定的跨内容冷启动（扩展数据集）\n",
             f"> 数据 {len(df):,} 样本｜内容 {df.content_id.nunique():,}｜知识点 {n_kp:,}",
             f"> 知识点定义：内容主题标签（自采 video_tags / 标题书名 / 搜索关键词）",
             f"> 切分：按内容 8:2，**测试内容在训练集完全未出现**",
             f"> train {len(tr):,}｜test {len(te):,}｜训练内容 {len(trv)}｜测试内容 {len(vids)-n}",
             "", "| 配置 | AUC | Δ |", "|---|---|---|"]
    for name, a in rows:
        lines.append(f"| {name} | {a:.4f} | {a-base:+.4f} |")
    lines += ["", "## 读法\n",
              "- 知识点三特征应显著优于基线；",
              "- 随机噪声对照应几乎无增益（验证增益来自知识点而非特征数量）。"]
    open(OUT, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
