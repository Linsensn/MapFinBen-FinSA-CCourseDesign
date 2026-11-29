# -*- coding: utf-8 -*-
# 本文件：读取已经清洗好的中文 FinSA 数据，并提供 train/dev 的加载接口。
# 说明：test 默认是锁住的，只有最后的评测脚本显式传 allow_test=True 才能读。

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.preprocess import ID2LABEL

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED = REPO_ROOT / "data" / "processed"
REQUIRED_COLUMNS = {"row_id", "text", "label", "label_id", "split", "group_id", "char_len"}


def load_split(
    split: str,
    processed_dir: str | Path = DEFAULT_PROCESSED,
    allow_test: bool = False,
) -> pd.DataFrame:
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"未知的 split：{split}")
    if split == "test" and not allow_test:
        raise RuntimeError("test 已锁定，只能在 M3 最终评测时读取")
    path = Path(processed_dir) / f"zh_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，请先运行 python -m src.prepare_data")
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列：{sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path} 是空文件")
    if df["text"].isna().any():
        raise ValueError(f"{path} 存在空文本")
    unknown = set(df["label_id"].unique()) - {0, 1, 2}
    if unknown:
        raise ValueError(f"{path} 存在未知标签：{unknown}")
    return df.reset_index(drop=True)


def load_train_dev(
    processed_dir: str | Path = DEFAULT_PROCESSED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_split("train", processed_dir)
    dev = load_split("dev", processed_dir)
    if set(train["split"]) != {"train"} or set(dev["split"]) != {"dev"}:
        raise RuntimeError("split 文件里的 split 列不正确")
    return train, dev


def label_name(label_id: int) -> str:
    return ID2LABEL[int(label_id)]
