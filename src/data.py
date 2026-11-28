"""Load the prepared Chinese FinSA split without ever touching test during tuning."""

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
    """Load one split and validate it.

    ``test`` is guarded because the course protocol allows test evaluation only
    after every tuning run is frozen.  Evaluation scripts must opt in explicitly.
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unknown split: {split}")
    if split == "test" and not allow_test:
        raise RuntimeError("test is locked until the final M3 evaluation stage")
    path = Path(processed_dir) / f"zh_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run scripts/prepare_data.py first")
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path} is empty")
    if df["text"].isna().any():
        raise ValueError(f"{path} contains empty text")
    unknown = set(df["label_id"].unique()) - {0, 1, 2}
    if unknown:
        raise ValueError(f"{path} contains unknown label ids: {unknown}")
    return df.reset_index(drop=True)


def load_train_dev(
    processed_dir: str | Path = DEFAULT_PROCESSED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = load_split("train", processed_dir)
    dev = load_split("dev", processed_dir)
    if set(train["split"]) != {"train"} or set(dev["split"]) != {"dev"}:
        raise RuntimeError("split files contain unexpected split values")
    return train, dev


def label_name(label_id: int) -> str:
    return ID2LABEL[int(label_id)]
