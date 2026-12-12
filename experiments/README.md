# experiments · 实验目录索引

> 本目录是「任务 B：批注级回复预测」与「知识点冷启动」的完整实现。
> 数据文件体积较大，不随仓库分发；脚本需配合工作区数据运行。

---

## 一、按流程排列

### 第 1 步：构建数据

| 脚本 | 作用 | 输入 → 输出 |
|---|---|---|
| `build_final_dataset.py` | 合并 6 个数据源并去重 | 各来源 CSV → `final_dataset/comments_all.csv` |
| `build_task_v2.py` | 构造回复预测样本（1 正 + 10 负） | `comments_all.csv` → `cache_v2.pkl` |
| `count_books.py` | 统计涉及书目 | `crawl_books/videos.jsonl` → 书目统计 |

**数据规模**：395,852 条评论 → 98,386 条正样本 → **1,073,510 条训练样本**

### 第 2 步：跑基线

| 脚本 | 内容 | 结果 |
|---|---|---|
| `baselines_zoo.py` | 7 个顶会特征交互基线 | 0.65 ~ 0.80 |
| `baselines_final_table.py` | 本文方法 + NCF + LightGCN + 总表 | **0.8480** |
| `baselines_enhanced.py` | 基线改造（注入本文两个思想） | +0.0059 / +0.0094 |

### 第 3 步：创新点与验证

| 脚本 | 内容 | 结果 |
|---|---|---|
| `kp_coldstart_v2.py` | 知识点锚定的跨内容冷启动 | 0.7957 → 0.8008 |
| `shuffle_test.py` | 标签打乱泄漏自检 | 0.4969 |
| `data_scale_curve.py` | 数据量-效果曲线 | 5%→100% 不变 |
| `cross_platform.py` | B 站 → 微博（负结果） | 0.5421 |
| `cross_domain.py` | 读书 → 游戏 | 0.8909 |

### 第 4 步：数据采集

| 脚本 | 内容 |
|---|---|
| `crawl_books.py` | B 站图书类视频搜索 + 评论采集（匿名态） |
| `crawl_bili_login.py` | 登录态评论采集（单视频可拿数千条） |
| `crawl_danmaku.py` | 弹幕采集（protobuf 解析） |

---

## 二、任务 A 的负结果（保留作论文动机）

| 脚本 | 方法 | 结果 |
|---|---|---|
| `reply_task.py` | 自采数据版回复预测（被多处 import） | 0.6953 |
| `reply_ablation.py` | 小数据版消融 + 冷启动分层 | — |
| `reply_strong.py` | MLP / FM 打分器对比 | 0.672 / 0.675 |
| `reply_hypergraph.py` | 用户—批注—知识点超图卷积 | 0.4331（过拟合） |
| `text_cnn.py` | 字符级 CNN 文本编码 | 0.1643 |
| `bert_features.py` | 预训练语义相似度特征 | 0.1788 |
| `cross_encoder.py` | 交叉编码器直接打分 | 0.1975 |
| `aph_adapted_fast.py` | APH（WSDM 2025）中文适配 | 0.5005 |

> `text_cnn.py` / `bert_features.py` / `cross_encoder.py` 需要 PyTorch 与
> `models/bge-small-zh-v1.5`（模型未随仓库分发）。

---

## 三、结果文件（`results/`）

| 文件 | 内容 |
|---|---|
| `result_table.md` | **13 个方法完整对比表**（含出处年份、AUC/ACC/NDCG/MRR） |
| `kp_v2_report.md` | 知识点冷启动主结果 |
| `kp_v2_coldstart_record.md` | 知识点冷启动的复现过程与踩坑记录 |
| `baselines_enhanced.md` | 基线改造实验 |
| `dataset_analysis.md` | 数据集分析（7 张分布图 + 统计） |
| `data_scale_report.md` | 数据量曲线 |
| `shuffle_test_report.md` | 泄漏自检 |
| `reply_*_report.md` | 任务 A/B 各阶段报告 |
| `aph_adapted_report.md` | APH 中文适配 |
| `cross_*_report.md` | 跨平台 / 跨领域 |

---

## 四、核心结论速查

| 项 | 数字 |
|---|---|
| 数据集 | 395,852 条评论 / 823 本书 / 1,576 内容 / 74,513 用户 |
| 训练样本 | 1,073,510（1 正 + 10 负） |
| 本文方法 | **AUC 0.8480** |
| 最强基线（NCF） | 0.8053 |
| 提升 | +0.0427（相对 5.3%） |
| 知识点冷启动 | 0.7957 → 0.8008（+0.0051） |
| 噪声对照 | -0.0048 |
| 泄漏自检 | 打乱后 0.4969 |
