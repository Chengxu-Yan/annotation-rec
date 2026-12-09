<<<<<<< HEAD
# 批注推荐算法库 · AnnotationRec

> 面向"电子书批注推荐"的算法库：给定读者 + 阅读位置，从候选批注中排序出最有用的一条。
> 统一数据格式、统一评测口径、统一注册接口，方便快速对比不同方法。

---

## 1. 任务定义

```
输入：读者 u（历史批注/阅读进度）、内容 d、候选锚点集合 A_d
输出：对 u 而言有用的锚点（或批注）排序
```

评测口径（本库默认）：

| 项 | 设定 |
|---|---|
| 一个"组" | 一位读者 × 一个内容 |
| 候选集 | 该内容下全部锚点（30 秒时间窗，≥3 条批注），平均 47.6 个 |
| 正样本 | 该读者实际发过批注的锚点 |
| 切分 | 按时间 80 / 20，避免信息泄漏 |
| 指标 | Recall@10、NDCG@10、MRR、P@1 |

---

## 2. 快速开始

```bash
pip install -r requirements.txt
python src/run_all.py
```

输出会写入 `results/results_latest.md`。

使用自己的数据：

```bash
python src/run_all.py --csv /path/to/your_data.csv
```

数据列要求：`uid_hash, bvid, anchor, label, split, f_textsim, f_pop, f_users, f_pos, f_hist_len`

---

## 3. 已实现的算法

| 模型 | 说明 | 类型 |
|---|---|---|
| `Popularity` | 按锚点热度（批注条数）排序 | 非个性化基线 |
| `TextSim` | 读者历史文本与候选批注文本的相似度 | 文本匹配 |
| `Fusion` | 文本 + 热度 + 位置先验的线性融合 | 多信号 |
| `BPR_MF` | BPR 矩阵分解 | 协同过滤 |
| `AnchorCF` | 锚点共现的 Item-CF | 协同过滤 |
| `HyperLite` | 按"同内容/同读者"超边传播的超图轻量版 | 图/超图 |
| `NeuralRec` | 候选+用户特征 → MLP，pairwise 训练 | 新闻推荐式 |

### 实验结果（完整数据）

| 方法 | NDCG@10 | MRR | P@1 |
|---|---|---|---|
| **NeuralRec（新闻推荐式 MLP）** | **0.2236** | **0.1864** | **0.0744** |
| HyperLite（超图轻量版） | 0.2220 | 0.1836 | 0.0711 |
| Popularity（按热度） | 0.2214 | 0.1834 | 0.0712 |
| TextSim（文本相似） | 0.1772 | 0.1564 | 0.0628 |
| Fusion（多信号融合） | 0.1718 | 0.1451 | 0.0469 |
| AnchorCF（锚点共现） | 0.1800 | 0.1591 | 0.0657 |
| BPR_MF（矩阵分解） | 0.1793 | 0.1587 | 0.0655 |

> 说明：新闻推荐式 MLP 用成对比较（pairwise）训练后略高于热度基线，但提升很小（+0.002），
> 说明**仅靠现有手工特征已接近上限**，后续需要引入文本编码与真正的超图卷积。

---

## 4. 如何新增一个算法

在 `src/models.py` 末尾加一个类即可，注册后自动进入对比表：

```python
@register("MyMethod")
class MyMethod(BaseModel):
    name = "MyMethod"

    def fit(self, train_df):
        # 训练逻辑；不需要训练就 return self
        return self

    def score(self, df):
        # 返回每行一个分数，越大越靠前
        return df["f_textsim"].to_numpy()
```

---

## 4.1 知识点模块（kp/）

批注推荐的"位置"来自书里的段落/知识点。`kp/` 提供三件事：

| 脚本 | 作用 |
|---|---|
| `kp/build_kp_table.py` | 一本书 txt → 段落级知识点表（kp_id / 章节 / 起止字符 / 名称） |
| `kp/attach_kp.py` | 批注按字符区间重叠挂到知识点上 |
| `kp/experiment_coldstart.py` | 跨书冷启动实验（机制验证） |

真实案例：《呐喊》75,410 字 → 23 章 → **616 个段落级知识点**；300 条随机位置批注挂靠率 **92.3%**。

> 跨书冷启动（模拟数据）：随机 0.554 → 只用知识点热度 0.620 → 知识点+读者偏好 0.789。
> 数据为模拟，仅证明链路，不作论文结论。详见 `kp/results_coldstart.md`。

## 4.2 实验脚本（experiments/）

| 脚本 | 内容 | 结果 |
|---|---|---|
| `experiments/text_cnn.py` | 字符级 CNN 文本编码（自训练） | 0.1643（低于热度） |
| `experiments/bert_features.py` | 预训练语义相似度特征 | 0.1788（低于热度） |
| `experiments/cross_encoder.py` | 交叉编码器直接打分 | 见 results/ |

> 这些脚本依赖完整数据管线，需在工作区内运行；结果见 `experiments/results/`。

## 5. 目录结构

```
.
├── kp/                # 知识点：拆分、挂靠、冷启动实验
├── experiments/       # 文本编码实验（CNN / BERT / 交叉编码器）
├── src/
│   ├── data.py        # 数据读取
│   ├── evaluate.py    # 指标（Recall@K / NDCG@K / MRR / P@1）
│   ├── models.py      # 算法实现 + 注册表
│   └── run_all.py     # 一键跑全部算法
├── data/
│   └── sample_B.csv   # 120 组抽样样例（脱敏）
├── results/
│   └── results_B.md   # 完整数据上的对比结果
├── requirements.txt
└── LICENSE
```

---

## 6. 数据说明与合规

- 仓库**不包含**原始采集数据；`sample_B.csv` 为抽样脱敏样例，仅用于跑通流程。
- 原始数据来源为公开可见的用户评论与弹幕，用户标识已做哈希脱敏，不含昵称、头像等个人信息。
- 使用时请遵守数据来源平台的服务条款与学术伦理规范。

---

## 7. 引用

如果本库对你有帮助，欢迎引用后续论文（待补充）。

## License

MIT
=======
# 批注推荐算法库 · AnnotationRec

> 面向"电子书批注推荐"的算法库：给定读者 + 阅读位置，从候选批注中排序出最有用的一条。
> 统一数据格式、统一评测口径、统一注册接口，方便快速对比不同方法。

---

## 1. 任务定义

```
输入：读者 u（历史批注/阅读进度）、内容 d、候选锚点集合 A_d
输出：对 u 而言有用的锚点（或批注）排序
```

评测口径（本库默认）：

| 项 | 设定 |
|---|---|
| 一个"组" | 一位读者 × 一个内容 |
| 候选集 | 该内容下全部锚点（30 秒时间窗，≥3 条批注），平均 47.6 个 |
| 正样本 | 该读者实际发过批注的锚点 |
| 切分 | 按时间 80 / 20，避免信息泄漏 |
| 指标 | Recall@10、NDCG@10、MRR、P@1 |

---

## 2. 快速开始

```bash
pip install -r requirements.txt
python src/run_all.py
```

输出会写入 `results/results_latest.md`。

使用自己的数据：

```bash
python src/run_all.py --csv /path/to/your_data.csv
```

数据列要求：`uid_hash, bvid, anchor, label, split, f_textsim, f_pop, f_users, f_pos, f_hist_len`

---

## 3. 已实现的算法

| 模型 | 说明 | 类型 |
|---|---|---|
| `Popularity` | 按锚点热度（批注条数）排序 | 非个性化基线 |
| `TextSim` | 读者历史文本与候选批注文本的相似度 | 文本匹配 |
| `Fusion` | 文本 + 热度 + 位置先验的线性融合 | 多信号 |
| `BPR_MF` | BPR 矩阵分解 | 协同过滤 |
| `AnchorCF` | 锚点共现的 Item-CF | 协同过滤 |
| `HyperLite` | 按"同内容/同读者"超边传播的超图轻量版 | 图/超图 |
| `NeuralRec` | 候选+用户特征 → MLP，pairwise 训练 | 新闻推荐式 |

### 实验结果（完整数据）

| 方法 | NDCG@10 | MRR | P@1 |
|---|---|---|---|
| **NeuralRec（新闻推荐式 MLP）** | **0.2236** | **0.1864** | **0.0744** |
| HyperLite（超图轻量版） | 0.2220 | 0.1836 | 0.0711 |
| Popularity（按热度） | 0.2214 | 0.1834 | 0.0712 |
| TextSim（文本相似） | 0.1772 | 0.1564 | 0.0628 |
| Fusion（多信号融合） | 0.1718 | 0.1451 | 0.0469 |
| AnchorCF（锚点共现） | 0.1800 | 0.1591 | 0.0657 |
| BPR_MF（矩阵分解） | 0.1793 | 0.1587 | 0.0655 |

> 说明：新闻推荐式 MLP 用成对比较（pairwise）训练后略高于热度基线，但提升很小（+0.002），
> 说明**仅靠现有手工特征已接近上限**，后续需要引入文本编码与真正的超图卷积。

---

## 4. 如何新增一个算法

在 `src/models.py` 末尾加一个类即可，注册后自动进入对比表：

```python
@register("MyMethod")
class MyMethod(BaseModel):
    name = "MyMethod"

    def fit(self, train_df):
        # 训练逻辑；不需要训练就 return self
        return self

    def score(self, df):
        # 返回每行一个分数，越大越靠前
        return df["f_textsim"].to_numpy()
```

---

## 3.0 任务 B：批注级回复预测（主结果）

以 15,917 条真实回复为标签，21 个候选的排序任务：

| 负采样 | 方法 | AUC | NDCG@10 |
|---|---|---|---|
| 随机 | 按点赞 | 0.5537 | — |
| 随机 | 按文本相似 | 0.5464 | — |
| 随机 | **融合模型** | **0.6590** | 0.3383 |
| 同主题 | **融合模型** | **0.6419** | 0.5957 |

### 大数据版（315,254 条评论 / 77,994 条回复 / 153 视频）

| 方法 | AUC | NDCG@10 |
|---|---|---|
| 只用因果回复数 | 0.6689 | — |
| **融合模型（5 因果特征）** | **0.7577** | 0.6153 |

消融：去掉因果回复数 -0.0791、去掉文本相似 -0.0403。
标签打乱自检：0.4969（无泄漏）。
数据量曲线：5%→100% 训练数据，AUC 保持 0.797（数据量不是瓶颈）。
跨平台（B站→微博）：0.5421，**未成立**。

> 详见 `experiments/results/reply_big_report.md`、`data_scale_report.md`、`cross_platform_report.md`。

## 3.1 消融 / 冷启动 / 错误分析

完整数据上的分析结果见 `src/analysis_report.md`，错误案例明细见 `src/error_cases.csv`。

| 结论 | 证据 |
|---|---|
| 文本特征目前无贡献 | 去掉 text：NDCG 0.2220 → 0.2220；单用 text 仅 0.1777 |
| 超图特征与热度共线，反成噪声 | 去掉 hyper：0.2220 → **0.2249** |
| 冷用户并不更难 | 冷用户 0.2227 vs 温用户 0.2169（模型主要靠热度） |
| 瓶颈是特征表达力 | 所有方法都卡在 0.22 附近 |

## 4.1 知识点模块（kp/）

批注推荐的"位置"来自书里的段落/知识点。`kp/` 提供三件事：

| 脚本 | 作用 |
|---|---|
| `kp/build_kp_table.py` | 一本书 txt → 段落级知识点表（kp_id / 章节 / 起止字符 / 名称） |
| `kp/attach_kp.py` | 批注按字符区间重叠挂到知识点上 |
| `kp/experiment_coldstart.py` | 跨书冷启动实验（机制验证） |

真实案例：《呐喊》75,410 字 → 23 章 → **616 个段落级知识点**；300 条随机位置批注挂靠率 **92.3%**。

> 跨书冷启动（模拟数据）：随机 0.554 → 只用知识点热度 0.620 → 知识点+读者偏好 0.789。
> 数据为模拟，仅证明链路，不作论文结论。详见 `kp/results_coldstart.md`。

## 4.2 实验脚本（experiments/）

| 脚本 | 内容 | 结果 |
|---|---|---|
| `experiments/text_cnn.py` | 字符级 CNN 文本编码（自训练） | 0.1643（低于热度） |
| `experiments/bert_features.py` | 预训练语义相似度特征 | 0.1788（低于热度） |
| `experiments/cross_encoder.py` | 交叉编码器直接打分 | 见 results/ |

> 这些脚本依赖完整数据管线，需在工作区内运行；结果见 `experiments/results/`。

## 5. 目录结构

```
.
├── kp/                # 知识点：拆分、挂靠、冷启动实验
├── experiments/       # 文本编码实验（CNN / BERT / 交叉编码器）
├── src/
│   ├── data.py        # 数据读取
│   ├── evaluate.py    # 指标（Recall@K / NDCG@K / MRR / P@1）
│   ├── models.py      # 算法实现 + 注册表
│   └── run_all.py     # 一键跑全部算法
├── data/
│   └── sample_B.csv   # 120 组抽样样例（脱敏）
├── results/
│   └── results_B.md   # 完整数据上的对比结果
├── requirements.txt
└── LICENSE
```

---

## 6. 数据说明与合规

- 仓库**不包含**原始采集数据；`sample_B.csv` 为抽样脱敏样例，仅用于跑通流程。
- 原始数据来源为公开可见的用户评论与弹幕，用户标识已做哈希脱敏，不含昵称、头像等个人信息。
- 使用时请遵守数据来源平台的服务条款与学术伦理规范。

---

## 7. 引用

如果本库对你有帮助，欢迎引用后续论文（待补充）。

## License

MIT
>>>>>>> 19b5e70b0cae010e7a33f80fb1ee3547df120516
