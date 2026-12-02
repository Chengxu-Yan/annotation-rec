# 实验脚本（需要完整工作区）

这三个脚本是在完整数据管线上跑的（依赖 `data_bili/` 与 `algolib/`），
放到本仓库是为了**可复现**，不能仅凭本仓库单独运行。

| 脚本 | 做什么 | 结果 |
|---|---|---|
| `text_cnn.py` | 字符级 CNN 编码批注文本（自训练） | NDCG@10 = 0.1643（低于热度 0.2111） |
| `bert_features.py` | 用 bge-small-zh 编码读者历史与候选批注，取余弦 | 0.1788（低于热度） |
| `cross_encoder.py` | 交叉编码器直接给 (历史, 批注) 打分 | 见 `results/cross_encoder_report.md` |

## 依赖

- PyTorch（CPU 版即可）
- transformers + 模型 `bge-small-zh-v1.5`（放在 `models/` 下）
- 数据：`data_bili/clean/B/`、`data_bili/task/B/`

## 一个重要教训

`bert_features.py` 的第一版把"含目标批注的读者历史"与"含该批注的锚点文本"算余弦，
指标虚高到 0.53；排除当前内容后回落到 0.18。

> **指标突然大幅提升时，先查信息泄漏，而不是先高兴。**
