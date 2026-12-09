# 复现指南（Reproduction Guide）

> 目标：**10 分钟内**在本地跑通任务 B（批注级回复预测）的核心流程。
> 只依赖 `numpy` + `pandas`，**不需要 GPU**。

---

## 一、环境准备

| 项 | 要求 |
|---|---|
| Python | 3.9 及以上（推荐 3.10–3.12） |
| 依赖 | numpy、pandas |
| 内存 | 演示样本 < 1 GB；完整数据约 4–6 GB |

```bash
pip install -r requirements.txt
```

## 二、跑通演示（用仓库自带的小样本）

```bash
python run_reply_task.py --input data/sample_bilibili_comments.csv
```

**预期输出**（4 个视频、33,612 条评论）：

```
读取 33,612 条评论｜4 个视频
根批注 23,788｜回复 9,824｜样本 83,961
train 67,170｜test 16,791

=== 结果 ===
AUC      = 0.7712
NDCG@10  = 0.6690
```

> 小样本只用于**验证流程**，数值与论文不同属正常。

## 三、用完整数据复现论文数字

完整数据为 `bilibili_comments.csv`（315,254 条评论 / 77,994 条回复），
字段与 `data/sample_bilibili_comments.csv` 一致（已脱敏）。

```bash
python run_reply_task.py --input /path/to/bilibili_comments.csv --neg 10
```

**论文数字**：

| 指标 | 数值 |
|---|---|
| AUC | **0.7577** |
| NDCG@10 | 0.6153 |

运行时间：特征构建约 15 分钟，训练 1–2 分钟（CPU）。

## 四、脚本与数据对应

| 脚本 | 需要的数据 | 说明 |
|---|---|---|
| `run_reply_task.py` | 评论 CSV | **主入口**，任务 B 全流程 |
| `../experiments/reply_task_big.py` | 完整评论 CSV + 视频表 | 论文主实验（含消融） |
| `../experiments/reply_task.py` | 自采数据管线 | 小数据版（AUC 0.6953） |
| `../experiments/cross_platform.py` | 微博评论 CSV | 跨平台负结果 |
| `../experiments/data_scale_curve.py` | 合并数据 | 数据量曲线 |
| `../experiments/shuffle_test.py` | 任务 B 数据 | 标签打乱泄漏自检 |

> ⚠️ `experiments/` 下的脚本依赖完整工作区的数据目录（`data_bili/`、`data_extra/`），
> 单独 clone 仓库**不能直接运行**；`repro/` 是本仓库提供的可独立运行版本。

## 五、输入字段说明

| 字段 | 必需 | 说明 |
|---|---|---|
| bv_id / bvid | ✅ | 内容 ID |
| rpid | ✅ | 评论 ID |
| root_rpid | ✅ | 父评论 ID；0 或空表示一级评论 |
| user_mid / uid | ✅ | 读者 ID（已哈希） |
| content / text | ✅ | 评论正文 |
| like_count | 可选 | 点赞数（**注意：抓取快照含未来信息，本文未使用**） |
| create_time | ✅ | 发布时间（用于时间切分与因果特征） |

## 六、常见问题

**Q：报错 `缺少列`**
A：检查 CSV 列名，脚本兼容 `bv_id/bvid`、`content/text`、`user_mid/uid` 三种写法。

**Q：AUC 明显偏低**
A：样本太小或回复关系稀疏。每个视频至少需要几十条回复。

**Q：为什么不用点赞数？**
A：点赞是抓取时刻的快照，包含"回复发生之后"的信息，会泄漏标签（详见论文 §5.4）。

**Q：能换成自己的数据吗？**
A：可以，按第五节字段准备 CSV 即可，无需改动代码。
