# -*- coding: utf-8 -*-
# 本文件：画数据分布图、SVM 混淆矩阵和调参图。
# 说明：一个文件里同时放画图函数和 main，不再单独拆 src/plots.py。

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager

REPO_ROOT = Path(__file__).resolve().parents[1]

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
    # 先设 seaborn 风格，再改字体，否则字体可能被重置成 Arial
    sns.set_style("whitegrid")
    plt.rcParams["font.family"] = chosen
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["savefig.bbox"] = "tight"
    return chosen


def save_fig(fig: plt.Figure, path: str | Path) -> Path:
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
    return save_fig(fig, path)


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
    return save_fig(fig, path)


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
    return save_fig(fig, path)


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
    return save_fig(fig, path)


def plot_tuning(tuning: pd.DataFrame, path: str | Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    sns.barplot(data=tuning, x="feature", y="macro_f1", hue="class_weight", ax=ax)
    ax.set_ylim(0, max(0.75, float(tuning["macro_f1"].max()) + 0.08))
    ax.set_title("SVM 调参：dev Macro-F1")
    ax.set_xlabel("特征")
    ax.set_ylabel("dev Macro-F1")
    ax.legend(title="class_weight", loc="lower right")
    return save_fig(fig, path)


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
    return save_fig(fig, path)


def load_json(path: Path) -> dict | None:
    if not path.exists():
        print(f"[跳过] 找不到 {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成数据分布图、SVM 混淆矩阵和调参图")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "report" / "figures")
    parser.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "report" / "tables")
    parser.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args(argv)

    font = setup_style()
    print(f"using font: {font}")
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.tables_dir.mkdir(parents=True, exist_ok=True)

    data_path = REPO_ROOT / "data" / "processed" / "zh_all.csv"
    if data_path.exists():
        df = pd.read_csv(data_path, encoding="utf-8-sig")
        print(plot_class_distribution(df, args.figures_dir / "01_dataset_class_distribution.png"))
        print(plot_length_hist(df, args.figures_dir / "02_dataset_length_hist.png"))
    else:
        print(f"[跳过] 找不到 {data_path}")

    svm_dir = args.results_root / "svm" / f"seed{args.seed}"
    metrics = load_json(svm_dir / "metrics_dev.json")
    if metrics is not None:
        confusion = metrics["confusion_matrix"]
        print(
            plot_confusion_matrix(
                confusion,
                args.figures_dir / "03_svm_dev_confusion_matrix.png",
                title="SVM+TF-IDF dev 混淆矩阵（seed 42）",
            )
        )
        print(
            plot_per_class_f1(
                metrics,
                args.figures_dir / "04_svm_dev_per_class_f1.png",
                title="SVM+TF-IDF dev 各类别 F1（seed 42）",
            )
        )
        table = [
            "# SVM+TF-IDF dev 指标（seed 42）",
            "",
            "| 指标 | 数值 |",
            "|---|---:|",
            f"| Accuracy | {metrics['accuracy']:.4f} |",
            f"| Macro-F1 | {metrics['macro_f1']:.4f} |",
            f"| Weighted-F1 | {metrics['weighted_f1']:.4f} |",
            f"| MCC | {metrics['mcc']:.4f} |",
            f"| Balanced Accuracy | {metrics['balanced_accuracy']:.4f} |",
            f"| Macro AUC (OVR) | {metrics.get('macro_auc_ovr', 'n/a')} |",
            f"| Macro-F1 95% CI | [{metrics['bootstrap']['macro_f1']['lower']:.4f}, {metrics['bootstrap']['macro_f1']['upper']:.4f}] |",
            "",
            "| 类别 | Precision | Recall | F1 | Support |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, values in metrics["per_class"].items():
            table.append(
                f"| {name} | {values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} | {values['support']} |"
            )
        (args.tables_dir / "svm_dev_metrics.md").write_text("\n".join(table) + "\n", encoding="utf-8")

    pred_path = svm_dir / "predictions_dev.csv"
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path, encoding="utf-8-sig")
        print(plot_confidence_hist(pred_df, args.figures_dir / "05_svm_dev_confidence.png"))

    tuning_path = args.results_root / "svm" / f"tuning_seed{args.seed}" / "tuning_dev.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path, encoding="utf-8-sig")
        print(plot_tuning(tuning, args.figures_dir / "06_svm_dev_tuning.png"))

    print(f"figures: {args.figures_dir}")
    print(f"tables:  {args.tables_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
