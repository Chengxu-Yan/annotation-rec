# 知识点模块（KP）

> 作用：把电子书拆成**段落级知识点**，并把批注挂到知识点上。
> 这是"批注推荐"与"书册定制（知识点体系）"之间的接口层。

## 三个脚本

| 脚本 | 作用 |
|---|---|
| `build_kp_table.py` | 一本书 txt → `kp_table.csv`（kp_id / 章节 / 起止字符 / 名称） |
| `attach_kp.py` | 批注（含字符区间）→ 按重叠挂到知识点上 |
| `experiment_coldstart.py` | 跨书冷启动实验（机制验证） |

## 快速开始

```bash
# 1) 生成知识点表
python kp/build_kp_table.py --book kp/demo_book.txt --doc demo_book --out kp/kp_table.csv

# 2) 批注挂知识点
python kp/attach_kp.py --kp kp/kp_table.csv --ann kp/demo_annotations.csv --out kp/annotations_with_kp.csv

# 3) 跨书冷启动（机制验证）
python kp/experiment_coldstart.py
```

## 已跑通的真实案例：《呐喊》

| 指标 | 结果 |
|---|---|
| 原文 | 75,410 字 |
| 章节 | 23 个 |
| 知识点 | 616 个（平均 122 字/个） |
| 批注挂靠 | 277 / 300（92.3%） |

`kp_呐喊.csv` 就是这本书生成的知识点表，可直接查看格式。

## 跨书冷启动结果（机制验证，非论文结论）

| 方法 | NDCG@5 |
|---|---|
| Random | 0.5540 |
| 只用知识点热度 | 0.6195 |
| 只用读者偏好 | 0.7793 |
| 知识点热度 + 读者偏好 | 0.7893 |

⚠️ 数据为模拟（1500 虚拟读者、两本小书），只证明链路与机制，不证明效果。
详见 `results_coldstart.md`。

## 与上游的字段约定

| 字段 | 说明 |
|---|---|
| `kp_id` | 知识点唯一 ID |
| `doc_id` | 书籍 ID |
| `chapter` | 章节标题 |
| `char_start` / `char_end` | 在全书中的字符区间 |
| `kp_name` | 知识点名称 |

书册定制模块按这 5 列交付，即可零成本替换本模块的自建版本。
