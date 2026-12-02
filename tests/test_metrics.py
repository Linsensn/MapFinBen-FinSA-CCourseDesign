"""配套 · 命令行入口
文件：tests/test_metrics.py

检查三分类指标、bootstrap 置信区间和 McNemar 检验的计算是否正常。
与 src/metrics.py 配合；本文件只做断言检查，不修改数据或模型。

用法：
  python -m pytest tests/test_metrics.py -q

输出：pytest 通过/失败报告，不生成数据文件。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import (  # noqa: E402
    bootstrap_ci,
    classification_report_frame,
    compute_metrics,
    confusion_matrix_frame,
    mcnemar_exact,
    prediction_frame,
)


def test_compute_metrics_known_values() -> None:
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 2, 2, 2]
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["n"] == 6
    assert abs(metrics["accuracy"] - 4 / 6) < 1e-9
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
    assert set(metrics["per_class"]) == {"消极", "中性", "积极"}
    assert metrics["macro_f1"] > 0
    assert metrics["weighted_f1"] > 0


def test_bootstrap_ci_ordering() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, size=90)
    y_pred = np.where(rng.random(90) < 0.7, y_true, rng.integers(0, 3, size=90))
    ci = bootstrap_ci(y_true, y_pred, metric="macro_f1", n_boot=100, seed=42)
    assert ci["lower"] <= ci["mean"] <= ci["upper"]
    assert 0 <= ci["lower"] <= 1
    assert 0 <= ci["upper"] <= 1


def test_mcnemar_identical_and_different() -> None:
    y = [0, 0, 1, 1, 2, 2]
    same = mcnemar_exact(y, y, y)
    assert same["p_value"] == 1.0
    other = mcnemar_exact(y, y, [2, 1, 0, 0, 1, 2])
    assert 0 <= other["p_value"] <= 1
    assert other["b"] + other["c"] > 0


def test_probability_metrics_and_frames() -> None:
    y_true = [0, 1, 2, 0]
    y_pred = [0, 1, 2, 1]
    proba = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
            [0.2, 0.5, 0.3],
        ]
    )
    metrics = compute_metrics(y_true, y_pred, proba)
    assert "macro_auc_ovr" in metrics
    assert "log_loss" in metrics
    report = classification_report_frame(metrics)
    cm = confusion_matrix_frame(metrics)
    assert list(report.columns) == ["label", "precision", "recall", "f1", "support"]
    assert cm.shape == (3, 3)

    df = pd.DataFrame(
        {
            "row_id": ["a", "b", "c", "d"],
            "text": ["x", "y", "z", "w"],
            "label": ["消极", "中性", "积极", "消极"],
            "label_id": y_true,
        }
    )
    pred_df = prediction_frame(df, y_pred, proba)
    assert len(pred_df) == 4
    assert {"prob_消极", "prob_中性", "prob_积极", "confidence", "correct"} <= set(pred_df.columns)
