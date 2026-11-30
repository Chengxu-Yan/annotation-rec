# -*- coding: utf-8 -*-
"""数据层（仓库版）：从 CSV 读取已构造好的排序样本。

真实数据由采集/清洗脚本生成（不随仓库分发），仓库内提供 120 组抽样样例
用于复现流程：data/sample_B.csv
"""
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """读取排序样本。

    必需列：uid_hash, bvid, anchor, label, split,
            f_textsim, f_pop, f_users, f_pos, f_hist_len
    """
    df = pd.read_csv(path)
    need = {"uid_hash", "bvid", "anchor", "label", "split"}
    miss = need - set(df.columns)
    if miss:
        raise ValueError(f"数据缺少必需列：{miss}")
    return df
