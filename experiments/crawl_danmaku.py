# -*- coding: utf-8 -*-
"""
弹幕采集器（提升数据规模）

背景：B 站评论接口已触发风控（code=-352），但弹幕接口仍可用。
弹幕在结构上等同于「用户在某个时间点留下的批注」，可作为位置级标注数据。

用 view 接口拿 cid → 分段拉取 seg.so（protobuf）→ 解析

用法：
    python crawl_danmaku.py --target 700000
输出：
    data_extra/crawl_books/danmaku.jsonl
"""
import argparse
import json
import os
import random
import struct
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data_extra", "crawl_books")
os.makedirs(OUT, exist_ok=True)
VIDEOS = os.path.join(OUT, "videos.jsonl")
DM = os.path.join(OUT, "danmaku.jsonl")
PROG = os.path.join(OUT, "danmaku_progress.json")

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
]
lock = threading.Lock()


def ua():
    return {"User-Agent": random.choice(UA_POOL), "Referer": "https://www.bilibili.com/"}


def get_bytes(url, retries=3, sleep=1.0):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=ua())
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 304:
                return b""
            if e.code in (412, 429):
                time.sleep(sleep * (2 ** i) + random.random())
                continue
            time.sleep(sleep * (i + 1))
        except Exception:
            time.sleep(sleep * (i + 1))
    return None


def get_json(url, retries=3):
    raw = get_bytes(url, retries)
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except Exception:
        return None


def parse_dmso(buf):
    """极简 protobuf 解析：DmSegMobileReply { repeated DanmakuElem elems = 1 }"""
    out = []
    i = 0
    n = len(buf)
    while i < n:
        # 读 tag
        tag = buf[i]; i += 1
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln = 0; shift = 0
            while i < n:
                b = buf[i]; i += 1
                ln |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            payload = buf[i:i + ln]; i += ln
            if field == 1:
                out.append(parse_elem(payload))
        elif wire == 0:
            while i < n and (buf[i] & 0x80):
                i += 1
            i += 1
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        else:
            break
    return [x for x in out if x]


def parse_elem(b):
    """DanmakuElem：1=id 2=progress 3=mode 4=fontsize 5=color 6=midHash 7=content ..."""
    d = {}
    i = 0
    n = len(b)
    while i < n:
        tag = b[i]; i += 1
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            v = 0; shift = 0
            while i < n:
                x = b[i]; i += 1
                v |= (x & 0x7F) << shift
                if not (x & 0x80):
                    break
                shift += 7
            if field == 2:
                d["progress_ms"] = v
        elif wire == 2:
            ln = 0; shift = 0
            while i < n:
                x = b[i]; i += 1
                ln |= (x & 0x7F) << shift
                if not (x & 0x80):
                    break
                shift += 7
            payload = b[i:i + ln]; i += ln
            if field in (6, 7, 8):
                try:
                    s = payload.decode("utf-8", "replace")
                except Exception:
                    s = ""
                if field == 7:
                    d["content"] = s
                elif field == 6:
                    d["mid_hash"] = s
                elif field == 8:
                    d["ctime"] = s
        elif wire == 1:
            i += 8
        elif wire == 5:
            i += 4
        else:
            break
    return d if d.get("content") and d.get("progress_ms") is not None else None


def crawl_video(bv):
    v = get_json(f"https://api.bilibili.com/x/web-interface/view?bvid={bv}")
    if not v or v.get("code") != 0:
        return bv, []
    data = v.get("data") or {}
    aid, cid = data.get("aid"), data.get("cid")
    dur = (data.get("duration") or 0)
    if not aid or not cid:
        return bv, []
    # 每段 6 分钟，最多 10 段
    segs = min(10, max(1, int(dur // 360) + 1))
    rows = []
    for s in range(1, segs + 1):
        raw = get_bytes(f"https://api.bilibili.com/x/v2/dm/web/seg.so?type=1&oid={cid}&pid={aid}&segment_index={s}")
        if not raw:
            break
        for e in parse_dmso(raw):
            e["bvid"] = bv
            e["cid"] = cid
            rows.append(e)
        time.sleep(0.25)
    return bv, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=700000)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    vids = []
    with open(VIDEOS, encoding="utf-8") as f:
        for line in f:
            try:
                vids.append(json.loads(line)["bvid"])
            except Exception:
                pass
    vids = list(dict.fromkeys(vids))

    done = set()
    cur = 0
    if os.path.exists(PROG):
        p = json.load(open(PROG, encoding="utf-8"))
        done = set(p.get("done", []))
        cur = p.get("count", 0)
    if os.path.exists(DM):
        with open(DM, encoding="utf-8") as f:
            cur = sum(1 for _ in f)
    print(f"视频 {len(vids):,}｜已抓 {len(done):,}｜当前弹幕 {cur:,}", flush=True)

    todo = [v for v in vids if v not in done]
    stop = threading.Event()
    t0 = time.time()

    def work(bv):
        if stop.is_set():
            return bv, []
        try:
            return crawl_video(bv)
        except Exception:
            return bv, []

    with open(DM, "a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(work, bv) for bv in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            bv, rows = fut.result()
            with lock:
                for r in rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                fout.flush()
                done.add(bv)
                cur += len(rows)
                if i % 20 == 0 or i == len(todo):
                    el = time.time() - t0
                    rate = i / max(1e-6, el)
                    print(f"  {i}/{len(todo)}｜弹幕 {cur:,}｜{rate:.2f} 视频/s｜还剩 {(len(todo)-i)/max(1e-6,rate)/60:.0f} 分钟", flush=True)
                    json.dump({"done": sorted(done), "count": cur}, open(PROG, "w", encoding="utf-8"), ensure_ascii=False)
            if cur >= a.target:
                stop.set()
                print(f"达到目标 {a.target:,}", flush=True)
                break
    json.dump({"done": sorted(done), "count": cur}, open(PROG, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"结束：弹幕 {cur:,}｜用时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
