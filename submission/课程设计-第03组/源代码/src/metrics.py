"""配套 · 命令行入口
文件：src/metrics.py

计算三分类指标（Macro-F1、Weighted-F1、Accuracy、MCC、Balanced Accuracy）、每类 P/R/F1、bootstrap 置信区间和 McNemar 检验。
与 src/train_svm.py、src/train_transformer.py、src/evaluate_test.py 配合；本文件不做训练或推理。

用法：
  from src.metrics import compute_metrics, confusion_matrix_frame, bootstrap_ci, mcnemar_test

输出：无直接文件输出，返回字典或 DataFrame。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

LABELS = [0, 1, 2]
LABEL_NAMES = ["消极", "中性", "积极"]


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: np.ndarray | None = None,
    labels: Sequence[int] = LABELS,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(labels)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )

    per_class = {}
    for i, label_id in enumerate(labels):
        name = LABEL_NAMES[i] if i < len(LABEL_NAMES) else str(label_id)
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    metrics: dict[str, Any] = {
        "n": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0)
        ),
        "mcc": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "per_class": per_class,
        "confusion_matrix": cm.astype(int).tolist(),
        "labels": labels,
    }

    if y_prob is not None:
        prob = np.asarray(y_prob, dtype=float)
        if prob.ndim != 2 or prob.shape[1] != len(labels):
            raise ValueError(f"y_prob must have shape (n, {len(labels)}), got {prob.shape}")
        if np.isfinite(prob).all():
            try:
                metrics["macro_auc_ovr"] = float(
                    roc_auc_score(y_true_arr, prob, multi_class="ovr", average="macro", labels=labels)
                )
            except ValueError:
                metrics["macro_auc_ovr"] = None
            try:
                metrics["log_loss"] = float(log_loss(y_true_arr, prob, labels=labels))
            except ValueError:
                metrics["log_loss"] = None
        else:
            metrics["macro_auc_ovr"] = None
            metrics["log_loss"] = None
    return metrics


def _metric_value(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    if metric == "weighted_f1":
        return float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0))
    if metric == "mcc":
        return float(matthews_corrcoef(y_true, y_pred))
    raise ValueError(f"unsupported metric for bootstrap: {metric}")


def bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    metric: str = "macro_f1",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    # 对评测样本做有放回抽样，取 2.5% 和 97.5% 分位数
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    n = len(y_true_arr)
    if n == 0:
        raise ValueError("empty evaluation set")
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values[i] = _metric_value(y_true_arr[idx], y_pred_arr[idx], metric)
    return {
        "mean": float(values.mean()),
        "lower": float(np.percentile(values, 2.5)),
        "upper": float(np.percentile(values, 97.5)),
        "n_boot": int(n_boot),
    }


def mcnemar_exact(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
) -> dict[str, Any]:
    # 只统计两个模型预测不一致的样本，再做精确二项检验
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(pred_a, dtype=int) == y
    b = np.asarray(pred_b, dtype=int) == y
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    if only_a + only_b == 0:
        return {"b": only_a, "c": only_b, "p_value": 1.0, "method": "exact_binomial"}
    result = binomtest(min(only_a, only_b), only_a + only_b, 0.5, alternative="two-sided")
    return {
        "b": only_a,
        "c": only_b,
        "p_value": float(result.pvalue),
        "method": "exact_binomial",
    }


def classification_report_frame(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, values in metrics["per_class"].items():
        rows.append(
            {
                "label": name,
                "precision": values["precision"],
                "recall": values["recall"],
                "f1": values["f1"],
                "support": values["support"],
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_frame(metrics: dict[str, Any]) -> pd.DataFrame:
    labels = LABEL_NAMES[: len(metrics["labels"])]
    return pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)


def prediction_frame(
    df: pd.DataFrame,
    y_pred: Sequence[int],
    y_prob: np.ndarray | None = None,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "row_id": df["row_id"].to_numpy(),
            "text": df["text"].to_numpy(),
            "true_id": df["label_id"].to_numpy(),
            "true_label": df["label"].to_numpy(),
            "pred_id": np.asarray(y_pred, dtype=int),
        }
    )
    out["pred_label"] = out["pred_id"].map({0: "消极", 1: "中性", 2: "积极"})
    if y_prob is not None:
        prob = np.asarray(y_prob, dtype=float)
        for i, name in enumerate(LABEL_NAMES):
            out[f"prob_{name}"] = prob[:, i]
        out["confidence"] = prob.max(axis=1)
    out["correct"] = out["true_id"] == out["pred_id"]
    return out
