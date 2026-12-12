# -*- coding: utf-8 -*-
"""
B 站图书类评论采集器（可续跑、多线程、抗 412）

目标（导师 2026-12-11 要求）：≥10 本书、≥100 万条评论
做法：以"图书 / 读书"类关键词搜索视频 → 抓评论（根评论 + 全部子回复）

用法：
    python crawl_books.py --stage search     # 只收集视频列表
    python crawl_books.py --stage crawl      # 抓评论（可反复跑，自动续）
    python crawl_books.py --stage report     # 统计当前进度

输出：
    data_extra/crawl_books/videos.jsonl      视频列表
    data_extra/crawl_books/comments.jsonl    评论（每行一条）
    data_extra/crawl_books/progress.json     进度
"""
import argparse
import json
import os
import random
import re
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data_extra", "crawl_books")
os.makedirs(OUT, exist_ok=True)
VIDEOS = os.path.join(OUT, "videos.jsonl")
COMMENTS = os.path.join(OUT, "comments.jsonl")
PROGRESS = os.path.join(OUT, "progress.json")

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:123.0) Gecko/20100101 Firefox/123.0",
]

lock = threading.Lock()

KEYWORDS = [
    "读书", "好书推荐", "书单", "读后感", "经典书籍解读", "名著解读",
    "小说讲解", "有声书", "文学名著", "读书分享", "每日读书", "讲书",
    "书评", "阅读推荐", "好书精读", "畅销书推荐", "人文社科书籍",
    "历史书推荐", "哲学书推荐", "科普书籍推荐",
]


def ua():
    return {"User-Agent": random.choice(UA_POOL),
            "Referer": "https://www.bilibili.com/",
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9"}


def fetch_json(url, retries=6, base_sleep=1.5):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=ua())
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code in (412, 429):
                time.sleep(base_sleep * (2 ** i) + random.random())
                continue
            time.sleep(base_sleep * (i + 1))
        except Exception:
            time.sleep(base_sleep * (i + 1))
    return None


# ---------------- Stage 1: 搜索视频 ----------------
def stage_search():
    have = set()
    if os.path.exists(VIDEOS):
        with open(VIDEOS, encoding="utf-8") as f:
            for line in f:
                try:
                    have.add(json.loads(line)["bvid"])
                except Exception:
                    pass
    print(f"已有视频 {len(have):,}")

    n_new = 0
    with open(VIDEOS, "a", encoding="utf-8") as fout:
        for kw in KEYWORDS:
            for page in range(1, 21):
                u = ("https://api.bilibili.com/x/web-interface/search/type?search_type=video&keyword="
                     + urllib.parse.quote(kw) + f"&page={page}")
                d = fetch_json(u)
                if not d:
                    continue
                if d.get("code") != 0:
                    time.sleep(2)
                    continue
                res = (d.get("data") or {}).get("result") or []
                if not res:
                    break
                for r in res:
                    bv = r.get("bvid")
                    if not bv or bv in have:
                        continue
                    have.add(bv)
                    rec = {
                        "bvid": bv,
                        "aid": r.get("aid"),
                        "title": re.sub("<.*?>", "", str(r.get("title", ""))),
                        "keyword": kw,
                        "play": r.get("play"),
                        "review": r.get("review"),
                        "danmaku": r.get("video_review"),
                        "author": r.get("author"),
                        "pubdate": r.get("pubdate"),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_new += 1
                fout.flush()
                print(f"  [{kw}] page {page}: 新增 {len(res)}（累计 {len(have):,}）", flush=True)
                time.sleep(0.7 + random.random() * 0.6)
    print(f"搜索完成：新增 {n_new:,}｜总计 {len(have):,}")


# ---------------- Stage 2: 抓评论 ----------------
def load_videos():
    vids = []
    with open(VIDEOS, encoding="utf-8") as f:
        for line in f:
            try:
                vids.append(json.loads(line))
            except Exception:
                pass
    # 按评论数降序，优先抓评论多的
    vids.sort(key=lambda x: -(x.get("review") or 0))
    return vids


def fetch_video_comments(vid):
    """抓一个视频的全部根评论 + 子回复"""
    aid = vid.get("aid")
    bv = vid.get("bvid")
    if not aid:
        return []
    rows = []
    seen = set()
    nxt = 0
    for _ in range(6):                       # 根评论最多 6 页
        d = fetch_json(f"https://api.bilibili.com/x/v2/reply/main?type=1&oid={aid}&mode=3&next={nxt}&ps=20")
        if not d or d.get("code") != 0:
            break
        data = d.get("data") or {}
        reps = data.get("replies") or []
        cur = data.get("cursor") or {}
        for r in reps:
            rpid = r.get("rpid")
            if not rpid or rpid in seen:
                continue
            seen.add(rpid)
            rows.append(to_row(bv, aid, r, depth=1, root=rpid))
            # 子回复
            rc = r.get("rcount") or 0
            if rc > 0:
                for pn in range(1, min(3, rc // 20 + 1) + 1):
                    d2 = fetch_json(
                        f"https://api.bilibili.com/x/v2/reply/reply?type=1&oid={aid}&root={rpid}&pn={pn}&ps=20")
                    if not d2 or d2.get("code") != 0:
                        break
                    rr = (d2.get("data") or {}).get("replies") or []
                    for x in rr:
                        if x.get("rpid") not in seen:
                            seen.add(x.get("rpid"))
                            rows.append(to_row(bv, aid, x, depth=2, root=rpid))
                    if len(rr) < 20:
                        break
                    time.sleep(0.4)
        if cur.get("is_end") or not reps:
            break
        nxt = cur.get("next")
        if nxt is None:
            break
        time.sleep(0.4)
    return rows


def to_row(bv, aid, r, depth, root):
    c = r.get("content") or {}
    m = r.get("member") or {}
    return {
        "bvid": bv, "aid": aid, "rpid": str(r.get("rpid")),
        "root_rpid": str(root) if depth == 2 else "0",
        "depth": depth,
        "user_mid": m.get("mid"),
        "user_name": m.get("uname"),
        "content": c.get("message", ""),
        "like_count": r.get("like", 0),
        "reply_count": r.get("rcount", 0),
        "create_time": r.get("ctime"),
        "ip_location": (r.get("reply_control") or {}).get("location", "").replace("IP属地：", ""),
    }


def stage_crawl(workers=6, max_videos=None, target=1_000_000):
    vids = load_videos()
    done = set()
    cur_count = 0
    if os.path.exists(PROGRESS):
        p = json.load(open(PROGRESS, encoding="utf-8"))
        done = set(p.get("done", []))
        cur_count = p.get("comments", 0)
    if os.path.exists(COMMENTS):
        with open(COMMENTS, encoding="utf-8") as f:
            cur_count = sum(1 for _ in f)
    print(f"视频 {len(vids):,}｜已抓 {len(done):,} 个｜当前评论 {cur_count:,}")

    todo = [v for v in vids if v["bvid"] not in done and (v.get("review") or 0) >= 20]
    if max_videos:
        todo = todo[:max_videos]
    print(f"本次待抓 {len(todo):,} 个视频")

    stop = threading.Event()

    def work(v):
        if stop.is_set():
            return v["bvid"], [], False
        try:
            rows = fetch_video_comments(v)
            return v["bvid"], rows, len(rows) > 0
        except Exception:
            return v["bvid"], [], False

    t0 = time.time()
    with open(COMMENTS, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, v): v for v in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            bv, rows, ok = fut.result()
            with lock:
                for r in rows:
                    if r["content"]:
                        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                if ok:
                    done.add(bv)
                cur_count += len(rows)
                if i % 10 == 0 or i == len(todo):
                    el = time.time() - t0
                    rate = i / max(1e-6, el)
                    eta = (len(todo) - i) / max(1e-6, rate)
                    print(f"  {i}/{len(todo)} 视频｜评论 {cur_count:,}｜{rate:.2f} 视频/s｜预计还需 {eta/60:.0f} 分钟",
                          flush=True)
                    json.dump({"done": sorted(done), "comments": cur_count},
                              open(PROGRESS, "w", encoding="utf-8"), ensure_ascii=False)
            if cur_count >= target:
                stop.set()
                print(f"已达目标 {target:,}，停止")
                break
    json.dump({"done": sorted(done), "comments": cur_count},
              open(PROGRESS, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"结束：评论 {cur_count:,}｜用时 {(time.time()-t0)/60:.1f} 分钟")


# ---------------- Stage 3: 统计 ----------------
def stage_report():
    if not os.path.exists(COMMENTS):
        print("还没有评论数据"); return
    import pandas as pd
    rows = []
    with open(COMMENTS, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    d = pd.DataFrame(rows).drop_duplicates("rpid")
    print(f"评论 {len(d):,}｜视频 {d.bvid.nunique()}｜用户 {d.user_mid.nunique()}")
    print(f"回复 {int((d.depth==2).sum()):,}｜根评论 {int((d.depth==1).sum()):,}")
    pc = d.groupby("user_mid").size()
    print(f"人均 {pc.mean():.2f}｜中位 {pc.median():.0f}｜>10 条的用户 {int((pc>10).sum()):,}")
    print(f"每视频平均 {(len(d)/max(1,d.bvid.nunique())):.0f} 条")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="report", choices=["search", "crawl", "report"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-videos", type=int, default=None)
    ap.add_argument("--target", type=int, default=1_000_000)
    a = ap.parse_args()
    if a.stage == "search":
        stage_search()
    elif a.stage == "crawl":
        stage_crawl(a.workers, a.max_videos, a.target)
    else:
        stage_report()


if __name__ == "__main__":
    main()
