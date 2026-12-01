# -*- coding: utf-8 -*-
"""
把批注挂到知识点上（区间重叠匹配）。

输入：
  --kp   知识点表（build_kp_table.py 生成）
  --ann  批注表，需含 doc_id, char_start, char_end（可选 text）
输出：
  带 kp_id / kp_overlap 的批注表 + 控制台覆盖率统计

用法：
  python kp/attach_kp.py --kp kp/kp_table.csv --ann kp/demo_annotations.csv --out kp/annotations_with_kp.csv

规则：批注区间与该知识点区间有重叠即候选，取重叠长度最大的那个；
      重叠比例 < 0.1 视为“挂不上”（宁缺毋滥，避免把批注硬塞给不相关的知识点）。
"""
import argparse
import csv
from collections import Counter

MIN_OVERLAP_RATIO = 0.1


def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kp", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--out", default="kp/annotations_with_kp.csv")
    a = ap.parse_args()

    kps = load(a.kp)
    anns = load(a.ann)
    by_doc = {}
    for k in kps:
        by_doc.setdefault(k["doc_id"], []).append(k)

    out, hit, miss = [], 0, 0
    for r in anns:
        doc = r["doc_id"]
        s, e = int(float(r["char_start"])), int(float(r["char_end"]))
        best, best_ratio = None, 0.0
        for k in by_doc.get(doc, []):
            k0, k1 = int(k["char_start"]), int(k["char_end"])
            ov = overlap(s, e, k0, k1)
            if ov <= 0:
                continue
            ratio = ov / max(1, min(e - s, k1 - k0))
            if ratio > best_ratio:
                best, best_ratio = k, ratio
        if best and best_ratio >= MIN_OVERLAP_RATIO:
            r2 = dict(r, kp_id=best["kp_id"], kp_name=best["kp_name"],
                      kp_overlap=round(best_ratio, 3))
            hit += 1
        else:
            r2 = dict(r, kp_id="", kp_name="", kp_overlap=0.0)
            miss += 1
        out.append(r2)

    fields = list(out[0].keys())
    with open(a.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)

    total = hit + miss
    print(f"批注 {total} 条｜挂上 {hit} 条（{hit/max(1,total)*100:.1f}%）｜挂不上 {miss} 条")
    print(f"输出：{a.out}")
    c = Counter(r["kp_id"] for r in out if r["kp_id"])
    print("每个知识点下的批注数（前 5）：", c.most_common(5))


if __name__ == "__main__":
    main()
