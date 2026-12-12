# -*- coding: utf-8 -*-
"""
最终数据集合并与分析（导师 2026-12-11 要求）

要求：≥10 个内容单元、≥100 万条用户内容、活跃用户人均交互 >10 条

合并来源：
  1. data_extra/anonymized/bilibili_comments.csv   导师提供的 B 站评论
  2. data_extra/crawl_books/comments.jsonl         新采集的图书类视频评论
  3. data_extra/crawl_books/danmaku.jsonl          新采集的弹幕
  4. data_extra/weibo_comment.csv                  微博评论
  5. data_extra/tencent_video_comments.csv         腾讯视频评论
  6. data_bili/clean/B/comments.csv                自采 B 站评论

输出：
  data_extra/final_dataset/comments_all.csv
  data_extra/final_dataset/active_users.csv
  data_extra/final_dataset/统计报告.md
  data_extra/final_dataset/*.png  分析的图

用法：python build_final_dataset.py
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data_extra", "final_dataset")
os.makedirs(OUT, exist_ok=True)
CRAWL = os.path.join(BASE, "data_extra", "crawl_books")


def F(size, bold=False):
    p = "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"
    return ImageFont.truetype(p, size)


def hist_png(data, bins, title, xlabel, ylabel, fname, log_y=True):
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), "white");
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 160, 140, 1500, 760
    d.rectangle([x0, y0, x1, y1], outline="#888", width=2)
    d.text((x0, y0 - 55), title, font=F(32, True), fill="#1a1a1a")
    tw = d.textlength(xlabel, font=F(24))
    d.text(((x0 + x1) / 2 - tw / 2, y1 + 25), xlabel, font=F(24), fill="#1a1a1a")
    cnt, edges = np.histogram(data, bins=bins)
    if log_y:
        cnt = np.log1p(cnt)
    vmax = cnt.max() if cnt.max() > 0 else 1
    bw = (x1 - x0) / len(cnt)
    for i, v in enumerate(cnt):
        bh = (v / vmax) * (y1 - y0 - 40)
        d.rectangle([x0 + bw * i + 1, y1 - bh, x0 + bw * (i + 1) - 1, y1], fill="#4C78A8")
    for i in range(0, len(cnt), max(1, len(cnt) // 10)):
        lb = f"{edges[i]:.0f}"
        d.text((x0 + bw * i, y1 + 8), lb, font=F(18), fill="#1a1a1a")
    d.text((x1 - 250, y0 - 40), "(log scale)", font=F(20), fill="#666")
    img.save(os.path.join(OUT, fname), dpi=(200, 200))


def load_all():
    frames = []

    p1 = os.path.join(BASE, "data_extra", "anonymized", "bilibili_comments.csv")
    if os.path.exists(p1):
        d = pd.read_csv(p1, low_memory=False)
        frames.append(pd.DataFrame({
            "content_id": d["bv_id"].astype(str), "cid_kind": "video",
            "item_id": d["rpid"].astype(str),
            "parent_id": pd.to_numeric(d["root_rpid"], errors="coerce").fillna(0).astype("int64").astype(str),
            "uid": "bili:" + d["user_mid"].astype(str),
            "text": d["content"].fillna("").astype(str),
            "t": pd.to_datetime(d["create_time"], errors="coerce"),
            "source": "advisor_bili",
        }))

    p2 = os.path.join(CRAWL, "comments.jsonl")
    if os.path.exists(p2):
        rows = []
        with open(p2, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        if rows:
            d = pd.DataFrame(rows)
            frames.append(pd.DataFrame({
                "content_id": d["bvid"].astype(str), "cid_kind": "video",
                "item_id": d["rpid"].astype(str), "parent_id": d["root_rpid"].astype(str),
                "uid": "bili:" + d["user_mid"].astype(str),
                "text": d["content"].fillna("").astype(str),
                "t": pd.to_datetime(d["create_time"], unit="s", errors="coerce"),
                "source": "crawl_comment",
            }))

    p2b = os.path.join(CRAWL, "comments_login.jsonl")
    if os.path.exists(p2b):
        rows = []
        with open(p2b, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        if rows:
            d = pd.DataFrame(rows)
            frames.append(pd.DataFrame({
                "content_id": d["bvid"].astype(str), "cid_kind": "video",
                "item_id": "login:" + d["rpid"].astype(str), "parent_id": d["root_rpid"].astype(str),
                "uid": "bili:" + d["user_mid"].astype(str),
                "text": d["content"].fillna("").astype(str),
                "t": pd.to_datetime(d["create_time"], unit="s", errors="coerce"),
                "source": "crawl_login",
            }))

    p3 = os.path.join(CRAWL, "danmaku.jsonl")
    if os.path.exists(p3):
        rows = []
        with open(p3, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        if rows:
            d = pd.DataFrame(rows).drop_duplicates(subset=["bvid", "mid_hash", "progress_ms", "content"])
            frames.append(pd.DataFrame({
                "content_id": d["bvid"].astype(str), "cid_kind": "video",
                "item_id": "dm:" + d["bvid"].astype(str) + ":" + (d["progress_ms"] // 30000).astype(str),
                "parent_id": "0",
                "uid": "bili:" + d["mid_hash"].astype(str),
                "text": d["content"].fillna("").astype(str),
                "t": pd.NaT,
                "source": "crawl_danmaku",
            }))

    p4 = os.path.join(BASE, "data_extra", "weibo_comment.csv")
    if os.path.exists(p4):
        d = pd.read_csv(p4, low_memory=False)
        frames.append(pd.DataFrame({
            "content_id": d["post_mid"].astype(str), "cid_kind": "post",
            "item_id": d["comment_id"].astype(str),
            "parent_id": d["parent_id"].fillna("0").astype(str),
            "uid": "weibo:" + d["uid"].astype(str),
            "text": d["content"].fillna("").astype(str),
            "t": pd.to_datetime(d["created_at"], errors="coerce"),
            "source": "weibo",
        }))

    p5 = os.path.join(BASE, "data_extra", "tencent_video_comments.csv")
    if os.path.exists(p5):
        d = pd.read_csv(p5, low_memory=False)
        frames.append(pd.DataFrame({
            "content_id": d["vid"].astype(str), "cid_kind": "video",
            "item_id": "tx:" + d["comment_id"].astype(str),
            "parent_id": d["root_comment_id"].fillna("0").astype(str),
            "uid": "tencent:" + d["user_id"].astype(str),
            "text": d["content"].fillna("").astype(str),
            "t": pd.to_datetime(d["create_time"], errors="coerce"),
            "source": "tencent",
        }))

    p6 = os.path.join(BASE, "data_bili", "clean", "B", "comments.csv")
    if os.path.exists(p6):
        d = pd.read_csv(p6, dtype={"rpid": str, "root_rpid": str}, low_memory=False)
        frames.append(pd.DataFrame({
            "content_id": d["bvid"].astype(str), "cid_kind": "video",
            "item_id": "self:" + d["rpid"].astype(str),
            "parent_id": d["root_rpid"].fillna("0").astype(str),
            "uid": "self:" + d["uid_hash"].astype(str),
            "text": d["text"].fillna("").astype(str),
            "t": pd.to_datetime(pd.to_numeric(d["ctime"], errors="coerce"), unit="s", errors="coerce"),
            "source": "self_bili",
        }))

    d = pd.concat(frames, ignore_index=True)
    d = d[d["text"].str.len() > 0]
    d = d.drop_duplicates(subset=["content_id", "item_id"])
    return d


def main():
    print("合并所有来源 ...")
    d = load_all()
    print(f"合并后 {len(d):,} 条")

    d["is_reply"] = (~d["parent_id"].isin(["0", "", "nan"])) & d["parent_id"].notna()
    d["len"] = d["text"].str.len()

    d.to_csv(os.path.join(OUT, "comments_all.csv"), index=False, encoding="utf-8-sig")

    n_all = len(d)
    n_content = d["content_id"].nunique()
    n_user = d["uid"].nunique()
    per_user = d.groupby("uid").size()
    per_content = d.groupby("content_id").size()
    active = set(per_user[per_user > 10].index)
    rich = d[d["uid"].isin(active)]

    print(f"内容 {n_content:,}｜用户 {n_user:,}｜评论 {n_all:,}｜活跃用户 {len(active):,}")

    rich.to_csv(os.path.join(OUT, "active_users.csv"), index=False, encoding="utf-8-sig")

    # 图
    hist_png(per_user.values, 50, f"每个用户的评论数分布（{n_user:,} 位用户）",
             "用户发表条数（截断 50）", "频数", "fig1_user.png")
    hist_png(per_content.values, 40, f"每个内容的评论数分布（{n_content} 个内容）",
             "该内容评论数", "频数", "fig2_content.png")
    hist_png(d["len"].values, 50, f"评论长度分布（中位 {int(d['len'].median())} 字）",
             "字符数（截断 200）", "频数", "fig3_len.png")

    # 报告
    lines = ["# 最终数据集统计报告\n",
             "> 合并 6 个来源，去重后统计。日期：2026-12-12\n",
             "## 一、总体规模\n",
             "| 指标 | 数值 |", "|---|---|",
             f"| **内容单元** | **{n_content:,}** |",
             f"| **用户数** | **{n_user:,}** |",
             f"| **用户内容总数** | **{n_all:,}** |",
             f"| 其中回复/二级 | {int(d['is_reply'].sum()):,} |",
             f"| 人均条数 | {n_all/n_user:.2f} |",
             f"| 评论长度中位数 | {int(d['len'].median())} 字 |",
             "",
             "## 二、各来源贡献\n",
             "| 来源 | 条数 | 内容数 | 用户数 |", "|---|---|---|---|"]
    for s, g in d.groupby("source"):
        lines.append(f"| {s} | {len(g):,} | {g['content_id'].nunique():,} | {g['uid'].nunique():,} |")
    lines += ["", "## 三、对照导师要求\n",
              "| 要求 | 现状 | 是否达成 |", "|---|---|---|",
              f"| ≥10 个内容单元 | {n_content:,} | {'✅' if n_content>=10 else '❌'} |",
              f"| ≥100 万条 | {n_all:,} | {'✅' if n_all>=1_000_000 else '❌ 差 '+f'{1_000_000-n_all:,}'} |",
              f"| 活跃用户（>10 条） | {len(active):,} 人 | {'✅ 已单列子集' if len(active)>0 else '❌'} |",
              "",
              "## 四、活跃用户子集\n",
              "| 指标 | 数值 |", "|---|---|",
              f"| 活跃用户数 | {len(active):,} |",
              f"| 覆盖条数 | {len(rich):,} |",
              f"| 人均条数 | {len(rich)/max(1,len(active)):.2f} |",
              f"| 覆盖内容 | {rich['content_id'].nunique():,} |",
              "", "## 五、用户活跃度分位\n", "| 分位 | 条数 |", "|---|---|"]
    for q in [50, 75, 90, 95, 99, 99.9]:
        lines.append(f"| P{q} | {np.percentile(per_user.values, q):.0f} |")
    lines += ["", "## 六、分析图\n",
              "![fig1](fig1_user.png)", "![fig2](fig2_content.png)", "![fig3](fig3_len.png)"]
    with open(os.path.join(OUT, "统计报告.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
