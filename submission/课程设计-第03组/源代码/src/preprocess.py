"""配套 · 命令行入口
文件：src/preprocess.py

文本规范化、中文过滤、长度分桶（短≤10 / 中11–20 / 长≥21）、完全重复与近重复分组，以及按组划分 train/dev/test。
与 src/prepare_data.py 配合：本文件只提供预处理与划分函数，不直接写数据卡或分文件。

用法：
  python -m src.prepare_data （通过 prepare_data 调用本模块函数）

输出（由 prepare_data 落盘）：
  data/processed/zh_all.csv、zh_train.csv、zh_dev.csv、zh_test.csv；
  data/splits/zh_group_split_seed42.json/.csv；
  data/stats/* 统计表；
  data/data_card.json/.md。
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

# 标签按“消极 < 中性 < 积极”编码，所有模型、指标和 Demo 都共用这套顺序
LABEL2ID = {"消极": 0, "中性": 1, "积极": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABEL_ALIASES = {
    **LABEL2ID,
    "负面": 0,
    "negative": 0,
    "中性": 1,
    "neutral": 1,
    "正面": 2,
    "positive": 2,
}

# 长度分桶：短 ≤10 字，中 11–20 字，长 ≥21 字
LENGTH_BUCKETS = ("short", "medium", "long")
LENGTH_BUCKET_LABELS = {
    "short": "短(≤10)",
    "medium": "中(11–20)",
    "long": "长(≥21)",
}


def length_bucket_of(char_len: int) -> str:
    # 只按字符数分桶，保证划分、统计和报告使用同一套边界
    if int(char_len) <= 10:
        return "short"
    if int(char_len) <= 20:
        return "medium"
    return "long"

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
# 去重时只去掉空白和标点；\w 会保留汉字
_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_text(text: object) -> str:
    # 统一全角/半角，去掉控制字符，再把连续空白压成一个空格
    value = "" if text is None else str(text)
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u3000", " ")
    value = _CONTROL_RE.sub("", value)
    value = _WS_RE.sub(" ", value).strip()
    return value


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def script_profile(text: str) -> dict[str, int]:
    return {
        "han": len(_HAN_RE.findall(text)),
        "kana": len(_KANA_RE.findall(text)),
        "greek": len(_GREEK_RE.findall(text)),
        "hangul": len(_HANGUL_RE.findall(text)),
        "latin": len(_LATIN_RE.findall(text)),
    }


def is_chinese_text(text: str) -> bool:
    # 至少有一个汉字，且不含假名/希腊字母/韩文；股票代码里的拉丁字母保留
    profile = script_profile(text)
    return (
        profile["han"] > 0
        and profile["kana"] == 0
        and profile["greek"] == 0
        and profile["hangul"] == 0
    )


def dedup_key(text: str) -> str:
    # 去掉空白和标点后的内容键，用于判断“完全重复”
    return _PUNCT_RE.sub("", normalize_text(text)).lower()


def char_ngrams(text: str, n: int = 3) -> set[str]:
    key = dedup_key(text)
    if not key:
        return set()
    if len(key) <= n:
        return {key}
    return {key[i : i + n] for i in range(len(key) - n + 1)}


class _DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def near_duplicate_roots(
    texts: Sequence[str],
    threshold: float = 0.8,
    max_len_diff: int = 8,
    ngram_n: int = 3,
) -> list[int]:
    # 返回每条文本所属的组编号；Jaccard 达到阈值且长度接近就连边
    # 用倒排索引找候选，避免 3,000 多条文本两两全比
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold 必须在 (0, 1] 之间")
    keys = [dedup_key(t) for t in texts]
    grams = [char_ngrams(t, n=ngram_n) for t in texts]
    dsu = _DSU(len(texts))

    index: dict[str, list[int]] = defaultdict(list)
    for i, gs in enumerate(grams):
        for gram in gs:
            index[gram].append(i)

    for i, gs in enumerate(grams):
        if not gs:
            continue
        candidates: set[int] = set()
        for gram in gs:
            candidates.update(index[gram])
        for j in candidates:
            if j <= i:
                continue
            if abs(len(keys[i]) - len(keys[j])) > max_len_diff:
                continue
            other = grams[j]
            if not other:
                continue
            inter = len(gs & other)
            if inter == 0:
                continue
            union = len(gs) + len(other) - inter
            if inter / union >= threshold:
                dsu.union(i, j)

    return [dsu.find(i) for i in range(len(texts))]


@dataclass(frozen=True)
class GroupInfo:
    group_id: str
    label_id: int
    size: int
    mixed_labels: bool


def assign_groups(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label_id",
    threshold: float = 0.8,
    max_len_diff: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 给每条样本加 group_id，并返回每组的大小和主标签
    if df.empty:
        raise ValueError("cannot group an empty dataframe")
    roots = near_duplicate_roots(
        df[text_col].astype(str).tolist(),
        threshold=threshold,
        max_len_diff=max_len_diff,
    )
    out = df.copy()
    if "char_len" not in out.columns:
        out["char_len"] = out[text_col].astype(str).str.len()
    out["group_id"] = [f"g{root:06d}" for root in roots]
    out["length_bucket"] = out["char_len"].map(length_bucket_of)

    grouped = out.groupby("group_id", sort=True)
    group_info = grouped.agg(
        size=(text_col, "size"),
        label_id=(label_col, lambda s: int(s.value_counts().idxmax())),
        median_len=("char_len", "median"),
        n_labels=(label_col, "nunique"),
    )
    group_info["mixed_labels"] = group_info["n_labels"] > 1
    group_info["length_bucket"] = group_info["median_len"].map(length_bucket_of)
    group_info = group_info.drop(columns=["n_labels"])
    return out, group_info


def split_groups_stratified(
    df: pd.DataFrame,
    group_info: pd.DataFrame,
    seed: int = 42,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 每个“类别 × 长度桶”内部打乱组，再按累计样本数分到 train/dev/test
    # 这样类别比例和长度比例都接近，同时整组不会被拆开
    if not 0 < train_ratio < 1 or not 0 < dev_ratio < 1:
        raise ValueError("比例必须在 (0, 1) 之间")
    if train_ratio + dev_ratio >= 1:
        raise ValueError("train_ratio + dev_ratio 必须小于 1")

    if "length_bucket" not in group_info.columns:
        if "median_len" not in group_info.columns:
            raise ValueError("group_info 缺少 length_bucket/median_len")
        group_info = group_info.copy()
        group_info["length_bucket"] = group_info["median_len"].map(length_bucket_of)

    rng = np.random.default_rng(seed)
    assignments: dict[str, str] = {}
    test_ratio = 1.0 - train_ratio - dev_ratio

    for label in sorted(group_info["label_id"].unique().tolist()):
        for bucket in LENGTH_BUCKETS:
            gids = group_info.index[
                (group_info["label_id"] == label) & (group_info["length_bucket"] == bucket)
            ].tolist()
            if not gids:
                continue
            rng.shuffle(gids)
            sizes = group_info.loc[gids, "size"].to_numpy(dtype=int)
            total = int(sizes.sum())
            train_target = total * train_ratio
            dev_target = total * (train_ratio + dev_ratio)
            cumulative = 0
            for gid, size in zip(gids, sizes):
                if cumulative < train_target:
                    split = "train"
                elif cumulative < dev_target:
                    split = "dev"
                else:
                    split = "test"
                assignments[gid] = split
                cumulative += int(size)

    out = df.copy()
    out["split"] = out["group_id"].map(assignments)
    if out["split"].isna().any():
        missing = out.loc[out["split"].isna(), "group_id"].unique().tolist()
        raise RuntimeError(f"groups without split assignment: {missing}")

    # 最后做硬检查：组不跨 split，三个 split 和三个类别都要存在
    if out.groupby("group_id")["split"].nunique().max() != 1:
        raise RuntimeError("有近重复组跨了 train/dev/test")
    present = set(out["split"].unique())
    if present != {"train", "dev", "test"}:
        raise RuntimeError(f"缺少 split：{{'train','dev','test'}} - {present}")
    for split in ("train", "dev", "test"):
        labels = set(out.loc[out["split"] == split, "label_id"].unique())
        if labels != {0, 1, 2}:
            raise RuntimeError(f"split {split} 缺少类别：{labels}")

    summary = (
        out.groupby(["split", "label_id"], observed=True)
        .size()
        .reset_index(name="n")
        .pivot(index="split", columns="label_id", values="n")
        .fillna(0)
        .astype(int)
        .reindex(["train", "dev", "test"])
    )
    summary.columns = [ID2LABEL[int(c)] for c in summary.columns]
    summary["total"] = summary.sum(axis=1)
    summary["share"] = summary["total"] / summary["total"].sum()
    summary.attrs["test_ratio"] = test_ratio
    return out, summary.reset_index()


def length_stats(lengths: Iterable[int]) -> dict[str, float | int]:
    values = np.asarray(list(lengths), dtype=float)
    if values.size == 0:
        return {"n": 0, "mean": 0.0, "median": 0.0, "min": 0, "max": 0, "p90": 0, "p95": 0}
    return {
        "n": int(values.size),
        "mean": round(float(values.mean()), 2),
        "median": round(float(np.median(values)), 2),
        "min": int(values.min()),
        "max": int(values.max()),
        "p90": int(np.percentile(values, 90)),
        "p95": int(np.percentile(values, 95)),
    }
