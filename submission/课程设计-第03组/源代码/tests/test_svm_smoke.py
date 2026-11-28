# -*- coding: utf-8 -*-
# 本文件：用一个小数据集跑一遍 SVM 流程，确认能训练和预测。

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train_svm import evaluate_pipeline, make_pipeline  # noqa: E402


def _toy_frame() -> pd.DataFrame:
    rows = []
    templates = {
        0: ["跌停", "亏钱", "垃圾", "利空", "暴跌", "割肉"],
        1: ["公告", "停牌", "观望", "不知道", "平盘", "等等看"],
        2: ["涨停", "利好", "赚钱", "大涨", "买入", "新高"],
    }
    for label_id, phrases in templates.items():
        for i, phrase in enumerate(phrases * 8):
            rows.append(
                {
                    "row_id": f"r{label_id}_{i}",
                    "text": f"{phrase}股票{i}",
                    "label": {0: "消极", 1: "中性", 2: "积极"}[label_id],
                    "label_id": label_id,
                }
            )
    return pd.DataFrame(rows)


def test_svm_pipeline_fits_and_predicts() -> None:
    df = _toy_frame()
    feature_cfg = {
        "analyzer": "char",
        "ngram_range": [1, 3],
        "min_df": 1,
        "max_features": 10000,
    }
    pipeline = make_pipeline(
        "char",
        feature_cfg,
        C=1.0,
        class_weight="balanced",
        calibration={"method": "sigmoid", "cv": 3, "max_iter": 5000},
        seed=42,
    )
    pipeline.fit(df["text"].tolist(), df["label_id"].to_numpy())
    metrics, pred_df = evaluate_pipeline(pipeline, df)
    assert 0 <= metrics["macro_f1"] <= 1
    assert len(pred_df) == len(df)
    assert pred_df["pred_id"].isin([0, 1, 2]).all()
    assert pred_df["confidence"].between(0, 1).all()
