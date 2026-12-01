# -*- coding: utf-8 -*-
"""
从一本纯文本电子书，生成「段落级知识点表」。

输入：book.txt（UTF-8 或 GBK）
输出：kp_table.csv，字段：
    kp_id, doc_id, chapter, char_start, char_end, kp_name, level, text

用法：
    python kp/build_kp_table.py --book kp/demo_book.txt --doc demo_book --out kp/kp_table.csv

设计说明（对应 10_知识点衔接方案.md 的接口契约）：
- char_start / char_end 是**全书字符偏移**，批注的锚点区间与它求交集即可挂靠；
- 颗粒度：段落级（每段 >= MIN_LEN 字才算一个知识点）；
- kp_name 目前用「章节名 + 段落首句」生成，后续可换成大模型抽取的关键词。
"""
import argparse
import csv
import os
import re

CHAPTER_PAT = re.compile(r"^\s*(第[一二三四五六七八九十百零〇\d]+[章节回卷]|Chapter\s+\d+)\s*(.*)$")
MIN_LEN = 30
NUM_ONLY = set("一二三四五六七八九十")


def is_title(line, next_line="", prev_line=""):
    """判断一行是否是章节/篇目标题（适配“标题独占一行、下一行是正文”的排版）"""
    s = line.strip()
    if not s or len(s) > 14:
        return False
    if re.fullmatch(r"[一二三四五六七八九十百零〇\d]+", s):
        return False
    # 《呐喊》自序 这类带书名号的标题放行
    if "《" in s and "》" in s:
        return True
    # 含标点的不是标题
    if re.search(r"[。，、；：！？\"”‘’（）…]", s):
        return False
    # 标题前后通常都是空行；下一行要有点内容
    if prev_line.strip():
        return False
    return len(next_line.strip()) >= 15


def read_text(path):
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb18030"):
        try:
            with open(path, encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise SystemExit("无法识别文件编码，请另存为 UTF-8")


def split_chapters(text):
    """按章节标题切分，返回 [(chapter_title, start_offset, chapter_text)]"""
    lines = text.splitlines(keepends=True)
    chapters, buf, offset, cur_title, cur_start = [], [], 0, "前言", 0
    def next_nonempty(i):
        """找下一行“像正文”的内容，跳过空行和小节序号（一、二…）"""
        for j in range(i + 1, min(i + 8, len(lines))):
            t = lines[j].strip()
            if not t:
                continue
            if t in NUM_ONLY or len(t) < 6:
                continue
            return lines[j]
        return ""

    for i, line in enumerate(lines):
        nxt = next_nonempty(i)
        m = CHAPTER_PAT.match(line)
        if m and len(m.group(2).strip()) > 10:
            m = None      # “第一回 是民国元年我初到北京…” 这种是正文，不是标题
        if m:
            if buf:
                chapters.append((cur_title, cur_start, "".join(buf)))
            cur_title = (m.group(1) + " " + m.group(2)).strip()
            cur_start = offset
            buf = [line]
        elif is_title(line, nxt, lines[i - 1] if i > 0 else ""):
            if buf:
                chapters.append((cur_title, cur_start, "".join(buf)))
            cur_title = line.strip()
            cur_start = offset
            buf = [line]
        else:
            buf.append(line)
        offset += len(line)
    if buf:
        chapters.append((cur_title, cur_start, "".join(buf)))
    return chapters


def build_rows(text, chapters, doc_id):
    rows, n = [], 0
    for title, ch_start, ch_text in chapters:
        # 按空行切段
        pos = ch_start
        for para in re.split(r"\n\s*\n", ch_text):
            p_start = text.find(para, pos)
            if p_start < 0:
                p_start = pos
            p_end = p_start + len(para)
            pos = p_end
            clean = para.strip()
            if len(clean) < MIN_LEN:
                continue
            n += 1
            first_sentence = re.split(r"[。！？!?]", clean)[0]
            first_sentence = re.sub(r"\s+", "", first_sentence)[:18]
            rows.append({
                "kp_id": f"kp_{n:04d}",
                "doc_id": doc_id,
                "chapter": title,
                "char_start": p_start,
                "char_end": p_end,
                "kp_name": first_sentence,
                "level": 3,
                "text": clean,
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--doc", default="demo_book")
    ap.add_argument("--out", default="kp/kp_table.csv")
    a = ap.parse_args()

    text = read_text(a.book)
    chapters = split_chapters(text)
    rows = build_rows(text, chapters, a.doc)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["kp_id", "doc_id", "chapter", "char_start",
                                          "char_end", "kp_name", "level", "text"])
        w.writeheader()
        w.writerows(rows)

    print(f"书：{a.book}｜{len(text):,} 字｜{len(chapters)} 章｜生成 {len(rows)} 个知识点")
    print(f"输出：{a.out}")
    for r in rows[:3]:
        print(f"  {r['kp_id']} [{r['chapter']}] {r['char_start']}-{r['char_end']} :: {r['kp_name']}")


if __name__ == "__main__":
    main()
