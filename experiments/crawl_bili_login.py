# -*- coding: utf-8 -*-
"""
B 站登录态评论采集器

用法：
    1. 把浏览器里的 Cookie 粘贴到 data_extra/crawl_books/bili_cookie.txt（一行）
    2. python crawl_bili_login.py --test          # 先验证 cookie 是否有效
    3. python crawl_bili_login.py --target 640000 # 开始抓

Cookie 获取方法（Edge / Chrome）：
    a. 浏览器登录 https://www.bilibili.com
    b. 按 F12 → 上方选「网络 / Network」
    c. 刷新页面，点任意一个请求 → 右侧「标头 / Headers」
    d. 找到「请求标头 / Request Headers」里的 Cookie: 一行，整行复制
    e. 只要 SESSDATA 和 bili_jct 这两个就够，整行粘过来也可以

输出：data_extra/crawl_books/comments_login.jsonl（追加，可续跑）
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request

BASE = os.path.dirname(os.path.abspath(__file__))
CRAWL = os.path.join(BASE, "data_extra", "crawl_books")
COOKIE_FILE = os.path.join(CRAWL, "bili_cookie.txt")
OUT = os.path.join(CRAWL, "comments_login.jsonl")
PROG = os.path.join(CRAWL, "login_progress.json")
VIDEOS = os.path.join(CRAWL, "videos.jsonl")

UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
]


def load_cookie():
    """支持三种写法：
       1) 完整 Cookie 字符串（含 SESSDATA=...; bili_jct=...）
       2) 只填 SESSDATA 的值
       3) 只填 SESSDATA=值
    """
    if not os.path.exists(COOKIE_FILE):
        sys.exit(f"缺少 {COOKIE_FILE}")
    lines = []
    for ln in open(COOKIE_FILE, encoding="utf-8").read().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith("把这一行") or ln.startswith("获取方法") or ln.startswith("必须包含"):
            continue
        lines.append(ln)
    if not lines:
        sys.exit(f"{COOKIE_FILE} 是空的，请把 Cookie 或 SESSDATA 粘进去")
    raw = " ".join(lines).replace("\ufeff", "").strip()
    if raw.lower().startswith("cookie:"):
        raw = raw[7:].strip()

    # 只给了 SESSDATA 的值
    if "=" not in raw:
        raw = "SESSDATA=" + raw
    # 有 SESSDATA 但缺 buvid3 时补一个固定值（B 站接受任意 buvid3）
    if "buvid3=" not in raw:
        raw = raw + "; buvid3=C52BB871-069F-56DC-CE42-9BDE2A5F4E1A"
    return raw


COOKIE = None


def headers():
    return {
        "User-Agent": random.choice(UAS),
        "Referer": "https://www.bilibili.com/",
        "Origin": "https://www.bilibili.com",
        "Cookie": COOKIE,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "zh-CN,zh;q=0.9",
    }


def get_json(url, retries=4, base_sleep=2.0):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers())
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            if e.code in (412, 429):
                time.sleep(base_sleep * (2 ** i) + random.random() * 2)
                continue
            time.sleep(base_sleep * (i + 1))
        except Exception:
            time.sleep(base_sleep * (i + 1))
    return None


def to_row(bv, aid, r, depth, root):
    c = r.get("content") or {}
    m = r.get("member") or {}
    return {
        "bvid": bv, "aid": aid, "rpid": str(r.get("rpid")),
        "root_rpid": str(root) if depth == 2 else "0",
        "depth": depth,
        "user_mid": m.get("mid"), "user_name": m.get("uname"),
        "content": c.get("message", ""),
        "like_count": r.get("like", 0), "reply_count": r.get("rcount", 0),
        "create_time": r.get("ctime"),
        "ip_location": (r.get("reply_control") or {}).get("location", "").replace("IP属地：", ""),
    }


def crawl_video(v):
    bv, aid = v["bvid"], v["aid"]
    rows, seen, nxt = [], set(), 0
    for _ in range(30):                    # 根评论最多 30 页
        d = get_json(f"https://api.bilibili.com/x/v2/reply/main?type=1&oid={aid}&mode=3&next={nxt}&ps=20")
        if d is None:
            break
        if d.get("code") != 0:
            print(f"    code={d.get('code')} {d.get('message')}", flush=True)
            break
        data = d.get("data") or {}
        reps = data.get("replies") or []
        cur = data.get("cursor") or {}
        for r in reps:
            rpid = r.get("rpid")
            if not rpid or rpid in seen:
                continue
            seen.add(rpid)
            rows.append(to_row(bv, aid, r, 1, rpid))
            rc = r.get("rcount") or 0
            # 子回复是产量大头：每个有回复的根评论最多抓 3 页
            if rc > 0 and len(rows) < 4000:
                for pn in range(1, min(3, rc // 20 + 1) + 1):
                    d2 = get_json(f"https://api.bilibili.com/x/v2/reply/reply?type=1&oid={aid}&root={rpid}&pn={pn}&ps=20")
                    if d2 is None or d2.get("code") != 0:
                        break
                    rr = (d2.get("data") or {}).get("replies") or []
                    for x in rr:
                        if x.get("rpid") not in seen:
                            seen.add(x.get("rpid"))
                            rows.append(to_row(bv, aid, x, 2, rpid))
                    if len(rr) < 20:
                        break
                    time.sleep(0.8)
        if cur.get("is_end") or not reps:
            break
        nxt = cur.get("next")
        if nxt is None:
            break
        time.sleep(0.9)
    return rows


def test_cookie():
    global COOKIE
    COOKIE = load_cookie()
    print(f"Cookie 长度 {len(COOKIE)}")
    for k in ("SESSDATA", "bili_jct", "DedeUserID", "buvid3"):
        print(f"  含 {k}: {'是' if k in COOKIE else '否'}")

    # 导航接口验证登录
    d = get_json("https://api.bilibili.com/x/web-interface/nav")
    if d and d.get("code") == 0:
        data = d.get("data") or {}
        print(f"登录状态: isLogin={data.get('isLogin')} 用户名={data.get('uname')}")
    else:
        print("nav 接口:", (d or {}).get("code"), (d or {}).get("message"))

    # 关键测试：能拿多少条评论
    vids = []
    with open(VIDEOS, encoding="utf-8") as f:
        for line in f:
            try:
                vids.append(json.loads(line))
            except Exception:
                pass
    vids = [x for x in vids if x.get("aid")]
    vids.sort(key=lambda x: -(x.get("review") or 0))
    v = vids[0]
    print(f"\n测试视频 {v['bvid']}（站内评论数 {v.get('review')}）")
    t0 = time.time()
    rows = crawl_video(v)
    print(f"抓到 {len(rows)} 条，用时 {time.time()-t0:.1f}s")
    if len(rows) <= 5:
        print("\n⚠️ 只拿到很少的评论，说明 cookie 无效或仍是游客态")
        print("   请确认已登录，并复制了完整的 Cookie（含 SESSDATA）")
    else:
        print("\n✅ cookie 有效，可以开始正式抓取")
        print("   预期效率：每视频数百到数千条")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--target", type=int, default=640000)
    ap.add_argument("--max-hours", type=float, default=10)
    ap.add_argument("--shard", type=int, default=0, help="当前分片编号（从 0 开始）")
    ap.add_argument("--shards", type=int, default=1, help="总分片数")
    a = ap.parse_args()
    global COOKIE
    COOKIE = load_cookie()

    if a.test:
        test_cookie()
        return

    vids = []
    with open(VIDEOS, encoding="utf-8") as f:
        for line in f:
            try:
                vids.append(json.loads(line))
            except Exception:
                pass
    vids = [x for x in vids if x.get("aid")]
    vids.sort(key=lambda x: -(x.get("review") or 0))
    if a.shards > 1:
        vids = [v for i, v in enumerate(vids) if i % a.shards == a.shard]
        print(f"[分片 {a.shard}/{a.shards}] 分配到 {len(vids):,} 个视频", flush=True)

    done, cur = set(), 0
    if os.path.exists(PROG):
        p = json.load(open(PROG, encoding="utf-8"))
        done = set(p.get("done", []))
        cur = p.get("count", 0)
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            cur = sum(1 for _ in f)

    start = cur
    print(f"视频池 {len(vids):,}｜已抓 {len(done):,}｜起始 {cur:,}｜目标 +{a.target:,}", flush=True)
    todo = [v for v in vids if v["bvid"] not in done]
    t0 = time.time()
    deadline = t0 + a.max_hours * 3600

    with open(OUT, "a", encoding="utf-8") as fout:
        for i, v in enumerate(todo, 1):
            if time.time() > deadline or cur - start >= a.target:
                break
            try:
                rows = crawl_video(v)
            except Exception:
                rows = []
            for r in rows:
                if r.get("content"):
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            done.add(v["bvid"])
            cur += len(rows)
            if i % 5 == 0:
                el = time.time() - t0
                rate = (cur - start) / max(1e-6, el) * 60
                eta = (a.target - (cur - start)) / max(1e-6, rate) / 60
                print(f"  {i}/{len(todo)}｜总 {cur:,}｜本次+{cur-start:,}｜{rate:.0f} 条/分｜"
                      f"还需 {eta:.0f} 分钟", flush=True)
                json.dump({"done": sorted(done), "count": cur},
                          open(PROG, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump({"done": sorted(done), "count": cur}, open(PROG, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"结束：总 {cur:,}｜本次 +{cur-start:,}")


if __name__ == "__main__":
    main()
