"""配套 · 命令行入口
文件：src/data.py

读取已经清洗好的中文 FinSA 数据，提供 train/dev 加载接口；test 默认锁定，只有评测脚本显式允许才能读取。
与 src/train_svm.py、src/train_transformer.py 配合，本文件不做模型训练。

用法：
  from src.data import load_train_dev
  train, dev = load_train_dev("data/processed")

输出：无直接文件输出，返回 pandas DataFrame。
"""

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
