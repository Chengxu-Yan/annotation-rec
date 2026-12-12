# -*- coding: utf-8 -*-
"""
统计当前数据到底对应多少本书

背景：我们爬的是 B 站「图书/读书」类视频，视频 ≠ 书。
     一个视频可能讲一本书、多本书，也可能只是泛泛讲读书方法。

方法：从视频标题里提取《书名号》内的书名，去重统计。

用法：python count_books.py
"""
import json
import os
import re
from collections import Counter

BASE = os.path.dirname(os.path.abspath(__file__))
CRAWL = os.path.join(BASE, "data_extra", "crawl_books")

# 常见非书名/泛称，排除掉
NOISE = {"全集", "合集", "书单", "推荐", "排行榜", "必读", "经典", "好书"}


def load_titles():
    titles = []
    p = os.path.join(CRAWL, "videos.jsonl")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    titles.append(json.loads(line))
                except Exception:
                    pass
    return titles


def clean_book(name):
    name = name.strip()
    # 去掉括号里的补充说明
    name = re.sub(r"[（(].*?[)）]", "", name).strip()
    name = re.sub(r"[，,。.、:：；;！!？?\s]+$", "", name)
    return name


def main():
    vids = load_titles()
    print(f"视频总数: {len(vids):,}")

    books = Counter()
    no_book = 0
    multi = 0
    for v in vids:
        t = str(v.get("title", ""))
        found = re.findall(r"《(.*?)》", t)
        found = [clean_book(x) for x in found]
        found = [x for x in found if x and x not in NOISE and 1 <= len(x) <= 30]
        if not found:
            no_book += 1
            continue
        if len(found) > 1:
            multi += 1
        for b in found:
            books[b] += 1

    print(f"\n=== 书名号提取结果 ===")
    print(f"标题里含《书名》的视频: {len(vids)-no_book:,}（{((len(vids)-no_book)/len(vids)*100):.1f}%）")
    print(f"标题里没有书名的视频: {no_book:,}（{no_book/len(vids)*100:.1f}%）")
    print(f"一个视频提到多本书的: {multi:,}")
    print(f"\n**去重后的书名数（即『多少本书』）: {len(books):,} 本**")

    print(f"\n=== 出现次数最多的 20 本书 ===")
    for b, c in books.most_common(20):
        print(f"  {c:4d} 次  《{b}》")

    # 出现 >=2 次的（更像是在讲这本书）
    solid = {b: c for b, c in books.items() if c >= 2}
    print(f"\n出现 ≥2 次的书名: {len(solid):,} 本")
    print(f"只出现 1 次的: {len(books)-len(solid):,} 本")

    # 写入报告
    lines = [
        "# 数据对应多少本书\n",
        "> 说明：采集的是 B 站「图书 / 读书」类视频的评论。",
        "> 视频 ≠ 书——一个视频可能讲一本、多本，或只讲读书方法。",
        "> 因此用「标题中《书名号》内书名」做去重统计。\n",
        "## 一、视频规模\n",
        f"- 视频总数：**{len(vids):,}**",
        f"- 标题含《书名》的视频：{len(vids)-no_book:,}（{(len(vids)-no_book)/len(vids)*100:.1f}%）",
        f"- 标题无书名的视频：{no_book:,}（{no_book/len(vids)*100:.1f}%）",
        f"- 一个视频提到多本书：{multi:,}\n",
        "## 二、涉及书目\n",
        f"- **去重后书名数：{len(books):,} 本**",
        f"- 出现 ≥2 次的书：{len(solid):,} 本（可视为「确实在讲这本书」）",
        f"- 只出现 1 次的：{len(books)-len(solid):,} 本\n",
        "## 三、热门书目 Top 20\n",
        "| 书名 | 出现次数 |", "|---|---|",
    ]
    for b, c in books.most_common(20):
        lines.append(f"| 《{b}》 | {c} |")
    lines += ["", "## 四、对照导师要求\n",
              "| 要求 | 现状 |", "|---|---|",
              f"| ≥10 本书 | **{len(books):,} 本** |",
              f"| （更严格）出现≥2次的书 | {len(solid):,} 本 |"]

    p = os.path.join(BASE, "data_extra", "final_dataset", "书目统计.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n已输出 -> {p}")


if __name__ == "__main__":
    main()
