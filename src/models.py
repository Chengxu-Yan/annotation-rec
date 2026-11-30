# -*- coding: utf-8 -*-
"""algolib.models —— baseline / 主方法统一接口 + 注册表

每个模型实现 fit(train_df) 与 score(df) -> np.array
新增模型只需继承 BaseModel 并 @register("名字")
"""
import numpy as np
import pandas as pd

REGISTRY = {}


def register(name):
    def deco(cls):
        REGISTRY[name] = cls
        return cls
    return deco


class BaseModel:
    name = "base"
    ACTIVE = True      # False = 暂不参与对比（缺数据/待启用）

    def fit(self, train_df):
        return self

    def score(self, df):
        raise NotImplementedError


@register("Popularity")
class Popularity(BaseModel):
    """按锚点热度排序（最弱基线）"""
    name = "Popularity"

    def score(self, df):
        return df["f_pop"].to_numpy()


@register("TextSim")
class TextSim(BaseModel):
    """按"用户历史文本"与"锚点批注文本"的相似度排序"""
    name = "TextSim"

    def score(self, df):
        return df["f_textsim"].to_numpy()


@register("Fusion")
class Fusion(BaseModel):
    """多信号线性融合（不需要训练，权重手设）"""
    name = "Fusion"

    def score(self, df):
        s = (0.6 * df["f_textsim"]
             + 0.25 * df["f_pop"] / max(1e-6, df["f_pop"].max())
             - 0.15 * (df["f_pos"] - 0.5).abs())
        return s.to_numpy()


@register("BPR_MF")
class BPR_MF(BaseModel):
    """BPR 矩阵分解（协同过滤强基线）"""
    name = "BPR_MF"

    def __init__(self, dim=16, epochs=25, lr=0.05, reg=1e-4, seed=20261129):
        self.dim, self.epochs, self.lr, self.reg, self.seed = dim, epochs, lr, reg, seed

    def fit(self, train_df):
        rng = np.random.default_rng(self.seed)
        users = {u: i for i, u in enumerate(train_df["uid_hash"].unique())}
        anchors = {a: i for i, a in enumerate(train_df["anchor"].unique())}
        self.users, self.anchors = users, anchors
        self.U = rng.normal(0, 0.1, (len(users), self.dim))
        self.A = rng.normal(0, 0.1, (len(anchors), self.dim))
        self.pop = train_df["f_pop"].mean()

        pos = train_df[train_df["label"] == 1]
        if not len(pos):
            return self
        by_user = {u: g["anchor"].to_numpy() for u, g in pos.groupby("uid_hash")}
        all_anchors = np.array(list(anchors.keys()))
        all_idx = np.arange(len(all_anchors))

        for _ in range(self.epochs):
            for u, pos_anchors in by_user.items():
                if u not in users:
                    continue
                ui = users[u]
                for a in pos_anchors:
                    if a not in anchors:
                        continue
                    ai = anchors[a]
                    neg = all_idx[rng.integers(0, len(all_idx))]
                    an = all_anchors[neg]
                    if an in anchors and anchors[an] == ai:
                        continue
                    aj = anchors[an]
                    x = self.U[ui] @ self.A[ai] - self.U[ui] @ self.A[aj]
                    g = 1.0 / (1.0 + np.exp(-x))
                    grad = (1 - g) * self.lr
                    self.U[ui] += grad * (self.A[ai] - self.A[aj]) - self.reg * self.U[ui]
                    self.A[ai] += grad * self.U[ui] - self.reg * self.A[ai]
                    self.A[aj] -= grad * self.U[ui] - self.reg * self.A[aj]
        return self

    def score(self, df):
        out = np.full(len(df), self.pop, dtype=float)
        u = df["uid_hash"].to_numpy()
        a = df["anchor"].to_numpy()
        for i, (uu, aa) in enumerate(zip(u, a)):
            if uu in self.users and aa in self.anchors:
                out[i] = self.U[self.users[uu]] @ self.A[self.anchors[aa]]
        return out

# ============================================================================
# 以下为新增模型（复制粘贴进 models.py 末尾即可）
# ============================================================================

@register("AnchorCF")
class AnchorCF(BaseModel):
    """基于锚点共现的协同过滤（ItemCF）

    思路：如果很多读者都在锚点 A 和锚点 B 发过批注，说明 A、B 相关。
    读者在 A 发过批注，就给他推荐 B。
    """
    name = "AnchorCF"

    def __init__(self, max_anchors_per_user=20):
        self.max_anchors_per_user = max_anchors_per_user

    def fit(self, train_df):
        pos = train_df[train_df["label"] == 1]
        # 用户 -> 他去过的锚点集合
        u2a = {}
        for u, g in pos.groupby("uid_hash"):
            a = list(dict.fromkeys(g["anchor"].tolist()))[: self.max_anchors_per_user]
            if a:
                u2a[u] = a
        self.u2a = u2a

        # 锚点出现次数（用于归一化，避免热门锚点通吃）
        cnt = {}
        for a in pos["anchor"]:
            cnt[a] = cnt.get(a, 0) + 1
        self.cnt = cnt

        # 锚点-锚点共现相似度
        pair = {}
        for anchors in u2a.values():
            for i in range(len(anchors)):
                for j in range(len(anchors)):
                    if i == j:
                        continue
                    key = (anchors[i], anchors[j])
                    pair[key] = pair.get(key, 0) + 1
        self.pair = pair
        return self

    def score(self, df):
        out = np.zeros(len(df), dtype=float)
        u = df["uid_hash"].to_numpy()
        a = df["anchor"].to_numpy()
        for i in range(len(df)):
            hist = self.u2a.get(u[i])
            if not hist:
                continue
            s = 0.0
            for h in hist:
                c = self.pair.get((h, a[i]), 0)
                if c:
                    s += c / np.sqrt(self.cnt.get(h, 1) * self.cnt.get(a[i], 1))
            out[i] = s
        return out


@register("HyperLite")
class HyperLite(BaseModel):
    """超图轻量版：把"同一内容下的锚点"和"同一读者去过的锚点"当成两类超边

    score(u, a) = 热度先验 + 读者-锚点超边传播 + 位置先验
    这条线对应导师说的"超边关系挖掘"，后续可以把超边换成真正的超图网络。
    """
    name = "HyperLite"

    def fit(self, train_df):
        pos = train_df[train_df["label"] == 1]
        self.anchor_pop = pos.groupby("anchor").size().to_dict()
        self.doc_anchors = pos.groupby("bvid")["anchor"].apply(lambda s: set(s)).to_dict()
        self.u2a = pos.groupby("uid_hash")["anchor"].apply(lambda s: set(s)).to_dict()
        # 锚点 -> 去过的读者集合（用于"同锚点超边"的传播）
        self.a2u = pos.groupby("anchor")["uid_hash"].apply(lambda s: set(s)).to_dict()
        return self

    def score(self, df):
        out = np.zeros(len(df), dtype=float)
        u = df["uid_hash"].to_numpy()
        a = df["anchor"].to_numpy()
        b = df["bvid"].to_numpy()
        f_pop = df["f_pop"].to_numpy()
        f_pos = df["f_pos"].to_numpy()
        for i in range(len(df)):
            s = 0.3 * f_pop[i]
            # 同内容超边：读者在这个内容里已经去过的锚点，和候选锚点共享同一批读者
            hist_doc = self.u2a.get(u[i], set()) & self.doc_anchors.get(b[i], set())
            if hist_doc:
                users_a = self.a2u.get(a[i], set())
                for h in hist_doc:
                    users_h = self.a2u.get(h, set())
                    inter = len(users_a & users_h)
                    if inter:
                        s += inter / np.sqrt(len(users_a) + 1)
            # 位置先验：读者一般从头往后看，略偏前
            s += 0.05 * (1.0 - abs(f_pos[i] - 0.35))
            out[i] = s
        return out



@register("KPTransfer")
class KPTransfer(BaseModel):
    """知识点迁移（轻量版）：把"知识点"当成跨内容复用的锚

    思路（对应创新点 2：知识点锚定 → 跨书冷启动）：
      1) 某知识点在全库的批注越多，越可能是热门知识点；
      2) 读者历史上在这个知识点下活跃过，说明他现在也更可能在这里开口。
    真实场景里，kp_id 由书册定制模块（黎宇芯）提供；这里用视频标签代理。
    ⚠️ 需要“段落级知识点”才能区分同一内容下的不同候选：当前用视频标签代理，
    组内候选共享同一 kp_id，无区分度，故默认不参与对比（ACTIVE=False）。
    """
    name = "KPTransfer"
    ACTIVE = False
    # 需要“段落级知识点”才能区分同一内容下的不同候选；
    # 当前用视频标签代理，组内无区分度，故默认不参与对比。等书册定制交付后置 True。
    ACTIVE = False

    def fit(self, train_df):
        pos = train_df[train_df["label"] == 1]
        self.kp_pop = pos.groupby("kp_id").size().to_dict()
        self.user_kp = pos.groupby(["uid_hash", "kp_id"]).size().to_dict()
        self.max_pop = max(self.kp_pop.values()) if self.kp_pop else 1
        return self

    def score(self, df):
        kp = df["kp_id"].to_numpy()
        u = df["uid_hash"].to_numpy()
        out = np.zeros(len(df), dtype=float)
        for i in range(len(df)):
            p = np.log1p(self.kp_pop.get(kp[i], 0)) / np.log1p(self.max_pop)
            h = self.user_kp.get((u[i], kp[i]), 0)
            out[i] = p + 0.5 * np.log1p(h)
        return out

# ============================================================================
# 新闻推荐式基线（CROWN 简化版）：用户侧特征 + 候选侧特征 → 两层 MLP
# 对应导师说的“新闻推荐”这一路（把一条批注当一条新闻来打分）
# ============================================================================

@register("NeuralRec")
class NeuralRec(BaseModel):
    """新闻推荐式基线（CROWN 简化）：候选特征 + 用户特征 → MLP，按“成对比较”训练

    与逐点分类不同，这里用 pairwise（BPR）损失直接优化“同一组里谁排前面”，
    更贴近排序任务，也避免正负样本极度不平衡导致的塌缩。
    """
    name = "NeuralRec"

    def __init__(self, hidden=16, epochs=30, lr=0.08, neg_per_pos=4, seed=20261130):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.neg_per_pos, self.seed = neg_per_pos, seed

    @staticmethod
    def _raw_feat(df):
        t = df["f_textsim"].to_numpy(float)
        p = df["f_pop"].to_numpy(float)
        return np.column_stack([
            t, p,
            df["f_users"].to_numpy(float),
            df["f_pos"].to_numpy(float),
            np.log1p(df["f_hist_len"].to_numpy(float)),
            t * p,
        ])

    @staticmethod
    def _group_norm(df, X):
        key = df["uid_hash"].astype(str) + "|" + df["bvid"].astype(str)
        g = pd.DataFrame(X).groupby(key.values)
        mu = g.transform("mean").to_numpy()
        sd = g.transform("std").fillna(0).to_numpy() + 1e-6
        return (X - mu) / sd

    def _prep(self, df):
        X = self._group_norm(df, self._raw_feat(df))
        return (X - self.g_mu) / self.g_sd

    def fit(self, train_df):
        rng = np.random.default_rng(self.seed)
        X0 = self._group_norm(train_df, self._raw_feat(train_df))
        self.g_mu, self.g_sd = X0.mean(0), X0.std(0) + 1e-6
        X = (X0 - self.g_mu) / self.g_sd
        y = train_df["label"].to_numpy(int)

        # 构造成对样本：每个正样本配 neg_per_pos 个同组负样本
        key = (train_df["uid_hash"].astype(str) + "|" + train_df["bvid"].astype(str)).to_numpy()
        pos_idx, neg_idx = [], []
        order = np.argsort(key)
        ks, xs = key[order], order
        bounds = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            idx = xs[a:b]
            pos = idx[y[idx] == 1]
            neg = idx[y[idx] == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            for pi in pos[:3]:
                pick = rng.choice(neg, size=min(self.neg_per_pos, len(neg)), replace=False)
                pos_idx.extend([pi] * len(pick))
                neg_idx.extend(pick)
        pos_idx, neg_idx = np.array(pos_idx), np.array(neg_idx)
        if len(pos_idx) == 0:
            self.W1 = np.zeros((X.shape[1], self.hidden)); self.b1 = np.zeros(self.hidden)
            self.W2 = np.zeros((self.hidden, 1)); self.b2 = np.zeros(1)
            return self

        d = X.shape[1]
        self.W1 = rng.normal(0, 0.1, (d, self.hidden)); self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, 0.1, (self.hidden, 1)); self.b2 = np.zeros(1)

        for _ in range(self.epochs):
            hp = np.tanh(X[pos_idx] @ self.W1 + self.b1)
            hn = np.tanh(X[neg_idx] @ self.W1 + self.b1)
            sp = (hp @ self.W2 + self.b2).ravel()
            sn = (hn @ self.W2 + self.b2).ravel()
            g = 1.0 / (1.0 + np.exp(-(sp - sn)))          # sigmoid(Δ)
            # d(-log sigmoid(Δ))/dΔ = -(1-g)
            dsp = -(1 - g)[:, None] / len(pos_idx)
            dsn = (1 - g)[:, None] / len(pos_idx)
            gW2 = hp.T @ dsp + hn.T @ dsn
            gb2 = dsp.sum(0) + dsn.sum(0)
            ghp = (dsp @ self.W2.T) * (1 - hp ** 2)
            ghn = (dsn @ self.W2.T) * (1 - hn ** 2)
            gW1 = X[pos_idx].T @ ghp + X[neg_idx].T @ ghn
            gb1 = ghp.sum(0) + ghn.sum(0)
            self.W1 -= self.lr * gW1; self.b1 -= self.lr * gb1
            self.W2 -= self.lr * gW2; self.b2 -= self.lr * gb2
        return self

    def score(self, df):
        X = self._prep(df)
        h = np.tanh(X @ self.W1 + self.b1)
        return (h @ self.W2 + self.b2).ravel()
