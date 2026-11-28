"""Plot helpers with a Windows-friendly Chinese font fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

LABELS = ["消极", "中性", "积极"]
SPLITS = ["train", "dev", "test"]


def setup_style() -> str:
    chosen = "DejaVu Sans"
    for name in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            chosen = name
            break
        except Exception:
            continue
    # Set the seaborn style first: it resets font.sans-serif to Arial, which
    # would otherwise silently drop Chinese glyphs.
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["savefig.bbox"] = "tight"
    return chosen


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_class_distribution(df: pd.DataFrame, path: str | Path) -> Path:
    counts = (
        df.groupby(["split", "label"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(SPLITS)
        .fillna(0)
        .astype(int)
    )
    counts = counts.reindex(columns=[c for c in LABELS if c in counts.columns], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    counts.plot(kind="bar", ax=ax, color=["#d95f5f", "#8c8c8c", "#4c9f70"])
    ax.set_title("中文 FinSA 数据集类别分布")
    ax.set_xlabel("split")
    ax.set_ylabel("样本数")
    ax.legend(title="标签", loc="upper right")
    for container in ax.containers:
        ax.bar_label(container, fontsize=8, padding=2)
    ax.set_xticklabels(SPLITS, rotation=0)
    return _save(fig, path)


def plot_length_hist(df: pd.DataFrame, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.histplot(
        data=df,
        x="char_len",
        hue="split",
        hue_order=SPLITS,
        bins=30,
        element="step",
        stat="count",
        common_norm=False,
        ax=ax,
    )
    ax.axvline(64, color="#444444", linestyle="--", linewidth=1, label="最长 64 字附近")
    ax.set_title("中文 FinSA 文本长度分布")
    ax.set_xlabel("字符数")
    ax.set_ylabel("样本数")
    ax.legend(title="split", loc="upper right")
    return _save(fig, path)


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    path: str | Path,
    title: str = "混淆矩阵",
    labels: Sequence[str] = LABELS,
) -> Path:
    cm_arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        xticklabels=list(labels),
        yticklabels=list(labels),
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    return _save(fig, path)


def plot_per_class_f1(metrics: dict, path: str | Path, title: str = "各类别 F1") -> Path:
    names = list(metrics["per_class"].keys())
    values = [metrics["per_class"][n]["f1"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(names, values, color=["#d95f5f", "#8c8c8c", "#4c9f70"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title(title)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=9)
    return _save(fig, path)


def plot_tuning(tuning: pd.DataFrame, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    sns.barplot(data=tuning, x="feature", y="macro_f1", hue="class_weight", ax=ax)
    ax.set_ylim(0, max(0.75, float(tuning["macro_f1"].max()) + 0.08))
    ax.set_title("SVM 调参：dev Macro-F1")
    ax.set_xlabel("特征")
    ax.set_ylabel("dev Macro-F1")
    ax.legend(title="class_weight", loc="lower right")
    return _save(fig, path)


def plot_confidence_hist(pred_df: pd.DataFrame, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    sns.histplot(
        data=pred_df,
        x="confidence",
        hue="correct",
        bins=20,
        element="step",
        stat="count",
        common_norm=False,
        ax=ax,
    )
    ax.set_title("SVM dev 置信度分布")
    ax.set_xlabel("预测置信度（校准后）")
    ax.set_ylabel("样本数")
    return _save(fig, path)
