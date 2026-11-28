"""One-click figures for the M1 data/SVM stage.

Later milestones add transformer loss curves and the four-system comparison.
Missing experiment outputs are skipped instead of failing the whole run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plots import (  # noqa: E402
    plot_class_distribution,
    plot_confidence_hist,
    plot_confusion_matrix,
    plot_length_hist,
    plot_per_class_f1,
    plot_tuning,
    setup_style,
)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        print(f"[skip] missing {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "report" / "figures")
    parser.add_argument("--tables-dir", type=Path, default=REPO_ROOT / "report" / "tables")
    parser.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "outputs")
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
        print(f"[skip] missing {data_path}")

    svm_dir = args.outputs_root / "svm" / f"seed{args.seed}"
    metrics = _load_json(svm_dir / "metrics_dev.json")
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

    tuning_path = args.outputs_root / "svm" / f"tuning_seed{args.seed}" / "tuning_dev.csv"
    if tuning_path.exists():
        tuning = pd.read_csv(tuning_path, encoding="utf-8-sig")
        print(plot_tuning(tuning, args.figures_dir / "06_svm_dev_tuning.png"))

    print(f"figures: {args.figures_dir}")
    print(f"tables:  {args.tables_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
