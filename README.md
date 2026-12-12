# algolib · 批注推荐算法库

> 两个任务、一套数据管线、可复现实验。
> 全部实验使用**因果特征**（不含抓取快照信息）与**时间切分**，避免数据泄漏。

---

## 一、核心结果（v0.9，2026-12-12）

**数据**：395,852 条评论（823 本书 / 1,576 个内容 / 74,513 位用户），其中 98,386 条真实回复；
经 1:10 负采样得到 1,073,510 条训练样本。

**主结果**（13 个方法，同一数据/切分/候选集，AUC 为主指标）：

| 排名 | 方法 | 出处 | AUC |
|---|---|---|---|
| 1 | **本文方法（LightGBM + 因果特征）** | 本文 | **0.8480** |
| 2 | NCF | WWW 2017 | 0.8053 |
| 3 | DeepFM | IJCAI 2017 | 0.8031 |
| 4 | Wide & Deep | DLRS 2016 | 0.7928 |
| 5 | FiBiNET | RecSys 2019 | 0.7916 |
| 6 | xDeepFM | KDD 2018 | 0.7897 |
| 7 | DCN | WWW 2018 | 0.7871 |
| 8 | AutoInt | CIKM 2019 | 0.7761 |
| 9 | 按回复数排序 | 启发式 | 0.7273 |
| 10 | AFM | IJCAI 2017 | 0.6459 |
| 11 | 按文本相似排序 | 启发式 | 0.5749 |
| 12 | APH（中文适配） | WSDM 2025 | 0.5005 |
| 13 | LightGCN | SIGIR 2020 | 0.4996 |

完整表见 `experiments/results/result_table.md`。

---

## 二、目录导航

### 主任务（任务 B：批注级回复预测）★

| 脚本 | 内容 | 结果 |
|---|---|---|
| `build_final_dataset.py` | 合并 6 个数据源 → 39.6 万条 | — |
| `build_task_v2.py` | 构造任务样本（1 正 + 10 负） | 1,073,510 条 |
| `baselines_zoo.py` | 7 个顶会基线（DeepFM/DCN/AutoInt…） | 0.65 ~ 0.80 |
| `baselines_final_table.py` | 本文方法 + NCF + LightGCN + 总表 | **0.8480** |
| `baselines_enhanced.py` | 基线改造（注入本文两个思想） | +0.0059 / +0.0094 |
| `count_books.py` | 统计涉及书目 | **823 本** |
| `data_scale_curve.py` | 数据量-效果曲线 | 5%→100% 不变 |
| `shuffle_test.py` | 标签打乱泄漏自检 | 0.4969 |
| `cross_platform.py` | B 站 → 微博（负结果） | 0.5421 |

### 创新点（知识点锚定的跨内容冷启动）★

| 脚本 | 内容 | 结果 |
|---|---|---|
| `kp_coldstart_v2.py` | 知识点三特征 + 按内容冷启动 | 0.7957 → 0.8008（+0.0051） |
| `kp_coldstart_v2.py`（噪声对照） | 三个随机噪声特征 | -0.0048 |

详见 `experiments/results/kp_v2_report.md` 与 `kp_v2_coldstart_record.md`。

### 数据采集

| 脚本 | 内容 |
|---|---|
| `crawl_books.py` | B 站图书类视频搜索 + 评论采集 |
| `crawl_bili_login.py` | 登录态评论采集（单视频可拿数千条） |
| `crawl_danmaku.py` | 弹幕采集（protobuf 解析） |

### 任务 A（位置条件化排序）——已判定不可学，保留作论文动机

`reply_task.py`、`reply_ablation.py`、`reply_strong.py`、`reply_hypergraph.py`、
`text_cnn.py`、`bert_features.py`、`cross_encoder.py`、`aph_adapted_fast.py`

> ⚠️ `text_cnn.py` / `bert_features.py` / `cross_encoder.py` 需要 PyTorch 与
> `models/bge-small-zh-v1.5`（本地已删除，可按项目根的 `下载语义模型.bat` 重新下载）。

---

## 三、运行方式

```bash
# 完整流程（需先有 data_extra/final_dataset/comments_all.csv）
python experiments/build_task_v2.py            # 构造样本，约 10 分钟
python experiments/baselines_zoo.py --model all --epochs 2   # 7 个基线，约 8 分钟
python experiments/baselines_final_table.py    # 本文方法 + 总表，约 15 分钟

# 创新点
python experiments/kp_coldstart_v2.py

# 基线改造
python experiments/baselines_enhanced.py
```

**依赖**：numpy、pandas、lightgbm、torch（神经网络基线用）。

---

## 四、数据依赖

| 数据 | 路径 | 用到的脚本 |
|---|---|---|
| 合并数据集 | `data_extra/final_dataset/comments_all.csv` | 全部主实验 |
| 自采 B 站（含标签） | `data_bili/clean/B/comments.csv` | `kp_coldstart_v2.py`、任务 A |
| 爬取视频清单 | `data_extra/crawl_books/videos.jsonl` | 采集脚本、知识点映射 |

> 数据文件体积较大（65 MB ~ 186 MB），**不随仓库分发**，需单独获取。

---

## 五、三条防泄漏规则（本文核心方法贡献之一）

实验中遇到过 **5 次指标虚高**，全部由数据泄漏导致：

| 问题 | 虚高到 | 修正 |
|---|---|---|
| 中文文本用空格分词 | 0.99 | 改字符 2-gram + IDF |
| 历史包含目标批注 | 0.88 | 严格 `t' < t` 且排除自身 |
| 正负样本历史口径不对称 | 1.0000 | 统一"截止时刻前" |
| 点赞数是抓取快照（含未来信息） | 0.8399 | 剔除该特征 |
| 回复数未按预测时刻截断 | 0.958 | 改为因果回复数 |

**规则**：
1. 任何"随时间累积"的特征，必须按预测时刻截断；
2. 正负样本的特征计算口径必须完全一致；
3. 候选池规模必须与指标一起报告。

**自检方法**：组内打乱标签后重训，AUC 应回落到 0.5。

---

## 六、已知局限

1. 主表基线**未逐一调参**（统一 2 epoch）；单独调优后 DeepFM 可达 0.8273，仍低于本文 0.8480；
2. 知识点覆盖仅 **15.7%**（合作方数据无内容元信息）；
3. 跨平台迁移失败（B 站 → 微博 AUC 0.5421）；
4. 数据量受平台接口限制（单内容最多返回数百条根评论）。
