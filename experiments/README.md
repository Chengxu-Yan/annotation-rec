# 实验脚本（需要完整工作区）

这三个脚本是在完整数据管线上跑的（依赖 `data_bili/` 与 `algolib/`），
放到本仓库是为了**可复现**，不能仅凭本仓库单独运行。

| 脚本 | 做什么 | 结果 |
|---|---|---|
| `text_cnn.py` | 字符级 CNN 编码批注文本（自训练） | NDCG@10 = 0.1643（低于热度 0.2111） |
| `bert_features.py` | 用 bge-small-zh 编码读者历史与候选批注，取余弦 | 0.1788（低于热度） |
| `cross_encoder.py` | 交叉编码器直接给 (历史, 批注) 打分 | 见 `results/cross_encoder_report.md` |
| `reply_task.py` | 任务 B：批注级回复预测（真实回复作标签） | AUC 0.659 / 0.642 |
| `reply_ablation.py` | 任务 B 消融与冷启动 | 文本 -0.049，回复数 -0.032 |
| `reply_strong.py` | 任务 B 强基线（MLP / FM） | 均低于线性模型 |
| `reply_hypergraph.py` | 用户—批注—知识点超图卷积 | 负结果（嵌入过拟合） |
| `reply_task_big.py` | 大数据版（315k 评论 / 78k 回复） | **AUC 0.7577** |
| `shuffle_test.py` | 标签打乱泄漏自检 | 0.4969（无泄漏） |
| `data_scale_curve.py` | 数据量-效果曲线 | 5%→100% AUC 不变 |
| `cross_platform.py` | B 站→微博跨平台 | 负结果（0.5421） |
| `cross_domain.py` | B 站读书→游戏跨领域 | 0.8909 |

## 依赖

- PyTorch（CPU 版即可）
- transformers + 模型 `bge-small-zh-v1.5`（放在 `models/` 下）
- 数据：`data_bili/clean/B/`、`data_bili/task/B/`

## 一个重要教训

`bert_features.py` 的第一版把"含目标批注的读者历史"与"含该批注的锚点文本"算余弦，
指标虚高到 0.53；排除当前内容后回落到 0.18。

> **指标突然大幅提升时，先查信息泄漏，而不是先高兴。**
