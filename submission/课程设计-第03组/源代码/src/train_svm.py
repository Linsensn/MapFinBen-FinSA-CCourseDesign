"""配套 · 命令行入口
文件：src/train_svm.py

SVM + TF-IDF（字符/词级 n-gram）基线，在 dev 上调参 C 和 class_weight，3 个 seed 训练并输出 dev 指标。
与 src/metrics.py 计算指标，src/data.py 加载数据；test 不参与训练或调参。

用法：
  python -m src.train_svm --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force

输出（results/svm/ 下）：
  tuning_seed42/best_config.json、tuning_dev.csv；
  seed42/43/44/model.joblib、metrics_dev.json、summary_dev.csv、confusion_matrix_dev.csv、train_svm.log。
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, repo_path
from src.data import load_train_dev
from src.metrics import (
    LABEL_NAMES,
    LABELS,
    bootstrap_ci,
    classification_report_frame,
    compute_metrics,
    confusion_matrix_frame,
    prediction_frame,
)
from src.utils import assert_under, ensure_dir, git_commit, json_dump, set_seed, utc_now


def make_vectorizer(name: str, cfg: dict[str, Any]) -> TfidfVectorizer:
    analyzer = cfg.get("analyzer", "char" if name == "char" else "word")
    params: dict[str, Any] = {
        "analyzer": analyzer,
        "ngram_range": tuple(cfg.get("ngram_range", [1, 4] if name == "char" else [1, 2])),
        "min_df": int(cfg.get("min_df", 1)),
        "max_features": int(cfg.get("max_features", 200000)),
        "sublinear_tf": True,
        "norm": "l2",
        "lowercase": True,
    }
    if analyzer == "word":
        try:
            import jieba
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise RuntimeError("词级 SVM 需要 jieba，请先安装，或者改用字符 n-gram") from exc
        jieba.setLogLevel(logging.WARNING)
        params["tokenizer"] = jieba.lcut
        params["token_pattern"] = None
    return TfidfVectorizer(**params)


def make_pipeline(
    feature_name: str,
    feature_cfg: dict[str, Any],
    C: float,
    class_weight: str | None,
    calibration: dict[str, Any],
    seed: int,
) -> Pipeline:
    vectorizer = make_vectorizer(feature_name, feature_cfg)
    base = LinearSVC(
        C=float(C),
        class_weight=class_weight,
        max_iter=int(calibration.get("max_iter", 10000)),
        random_state=seed,
        dual="auto",
    )
    cv = StratifiedKFold(
        n_splits=int(calibration.get("cv", 3)),
        shuffle=True,
        random_state=seed,
    )
    calibrated = CalibratedClassifierCV(
        estimator=base,
        method=str(calibration.get("method", "sigmoid")),
        cv=cv,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", calibrated)])


def probabilities(pipeline: Pipeline, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    proba = pipeline.predict_proba(texts)
    classes = list(pipeline.classes_)
    if classes != LABELS:
        proba = proba[:, [classes.index(label) for label in LABELS]]
    pred = np.asarray(LABELS)[np.argmax(proba, axis=1)]
    return pred, proba


def evaluate_pipeline(
    pipeline: Pipeline,
    df: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    texts = df["text"].astype(str).tolist()
    y_true = df["label_id"].to_numpy(dtype=int)
    y_pred, proba = probabilities(pipeline, texts)
    metrics = compute_metrics(y_true, y_pred, proba)
    pred_df = prediction_frame(df, y_pred, proba)
    return metrics, pred_df


def _safe_reset_dir(path: Path, force: bool) -> None:
    target = assert_under(path, repo_path("results"))
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} 已存在，请加 --force 覆盖")
        shutil.rmtree(target)
    ensure_dir(target)


def run_tuning(
    config: dict[str, Any],
    train: pd.DataFrame,
    dev: pd.DataFrame,
    out_dir: Path,
    force: bool,
) -> tuple[dict[str, Any], pd.DataFrame]:
    _safe_reset_dir(out_dir, force)
    rows: list[dict[str, Any]] = []
    calibration = config["calibration"]
    classifier = config["classifier"]

    for feature_name, feature_cfg in config["features"].items():
        for C in classifier["C"]:
            for class_weight in classifier["class_weight"]:
                pipeline = make_pipeline(
                    feature_name,
                    feature_cfg,
                    C,
                    class_weight,
                    calibration,
                    seed=int(config.get("tuning_seed", 42)),
                )
                pipeline.fit(train["text"].astype(str).tolist(), train["label_id"].to_numpy(dtype=int))
                metrics, _ = evaluate_pipeline(pipeline, dev)
                row = {
                    "feature": feature_name,
                    "C": float(C),
                    "class_weight": "balanced" if class_weight == "balanced" else "none",
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "accuracy": metrics["accuracy"],
                    "balanced_accuracy": metrics["balanced_accuracy"],
                    "mcc": metrics["mcc"],
                }
                rows.append(row)
                logging.info(
                    "tune feature=%s C=%s weight=%s macro_f1=%.4f",
                    feature_name,
                    C,
                    class_weight,
                    metrics["macro_f1"],
                )

    tuning = pd.DataFrame(rows).sort_values(
        ["macro_f1", "weighted_f1", "accuracy"], ascending=False
    ).reset_index(drop=True)
    tuning.to_csv(out_dir / "tuning_dev.csv", index=False, encoding="utf-8-sig")
    best = tuning.iloc[0].to_dict()
    best_config = {
        "feature": str(best["feature"]),
        "C": float(best["C"]),
        "class_weight": None if best["class_weight"] == "none" else "balanced",
    }
    json_dump(best_config, out_dir / "best_config.json")
    json_dump(
        {
            "stage": "tuning",
            "split": "dev",
            "test_evaluated": False,
            "seed": int(config.get("tuning_seed", 42)),
            "n_train": int(len(train)),
            "n_dev": int(len(dev)),
            "best_config": best_config,
            "n_configs": int(len(tuning)),
        },
        out_dir / "run_meta.json",
    )
    return best_config, tuning


def run_seed(
    config: dict[str, Any],
    train: pd.DataFrame,
    dev: pd.DataFrame,
    best_config: dict[str, Any],
    seed: int,
    out_dir: Path,
    force: bool,
) -> dict[str, Any]:
    _safe_reset_dir(out_dir, force)
    feature_name = str(best_config["feature"])
    feature_cfg = config["features"][feature_name]
    pipeline = make_pipeline(
        feature_name,
        feature_cfg,
        float(best_config["C"]),
        best_config["class_weight"],
        config["calibration"],
        seed=seed,
    )
    pipeline.fit(train["text"].astype(str).tolist(), train["label_id"].to_numpy(dtype=int))
    metrics, pred_df = evaluate_pipeline(pipeline, dev)
    metrics["bootstrap"] = {
        "macro_f1": bootstrap_ci(
            dev["label_id"].to_numpy(dtype=int),
            pred_df["pred_id"].to_numpy(dtype=int),
            metric="macro_f1",
            n_boot=int(config.get("evaluation", {}).get("bootstrap_n", 1000)),
            seed=seed,
        ),
        "accuracy": bootstrap_ci(
            dev["label_id"].to_numpy(dtype=int),
            pred_df["pred_id"].to_numpy(dtype=int),
            metric="accuracy",
            n_boot=int(config.get("evaluation", {}).get("bootstrap_n", 1000)),
            seed=seed,
        ),
    }
    meta = {
        "stage": "final_dev",
        "split": "dev",
        "test_evaluated": False,
        "seed": int(seed),
        "model": "SVM+TF-IDF",
        "feature": feature_name,
        "C": float(best_config["C"]),
        "class_weight": best_config["class_weight"],
        "n_train": int(len(train)),
        "n_dev": int(len(dev)),
        "label_names": LABEL_NAMES,
        "git_commit": git_commit(),
        "generated_at_utc": utc_now(),
    }

    joblib.dump(
        {
            "pipeline": pipeline,
            "feature": feature_name,
            "C": float(best_config["C"]),
            "class_weight": best_config["class_weight"],
            "labels": LABELS,
            "label_names": LABEL_NAMES,
            "seed": int(seed),
        },
        out_dir / "model.joblib",
    )
    json_dump(metrics, out_dir / "metrics_dev.json")
    json_dump(meta, out_dir / "run_meta.json")
    pred_df.to_csv(out_dir / "predictions_dev.csv", index=False, encoding="utf-8-sig")
    classification_report_frame(metrics).to_csv(
        out_dir / "classification_report_dev.csv", index=False, encoding="utf-8-sig"
    )
    confusion_matrix_frame(metrics).to_csv(
        out_dir / "confusion_matrix_dev.csv", encoding="utf-8-sig"
    )
    logging.info(
        "seed=%s feature=%s C=%s macro_f1=%.4f accuracy=%.4f",
        seed,
        feature_name,
        best_config["C"],
        metrics["macro_f1"],
        metrics["accuracy"],
    )
    return {
        "seed": int(seed),
        "feature": feature_name,
        "C": float(best_config["C"]),
        "class_weight": best_config["class_weight"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
        "mcc": metrics["mcc"],
        "macro_f1_ci": metrics["bootstrap"]["macro_f1"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/svm.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--tune-seed", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    seeds = args.seeds or [int(s) for s in config.get("seeds", [42, 43, 44])]
    tune_seed = args.tune_seed if args.tune_seed is not None else int(config.get("tuning_seed", 42))
    config["tuning_seed"] = tune_seed
    set_seed(tune_seed)

    results_root = repo_path("results", "svm")
    ensure_dir(results_root)
    tuning_dir = results_root / f"tuning_seed{tune_seed}"
    log_path = results_root / "train_svm.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    logging.info("从 %s 读取 train/dev", repo_path("data", "processed"))
    train, dev = load_train_dev(repo_path("data", "processed"))
    logging.info("train=%d dev=%d，没有读取 test", len(train), len(dev))

    # 如果已有调参结果且没有 --force，就直接复用
    best_path = tuning_dir / "best_config.json"
    if best_path.exists() and not args.force:
        import json

        best_config = json.loads(best_path.read_text(encoding="utf-8"))
        logging.info("复用已有调参结果：%s", best_config)
    else:
        best_config, _ = run_tuning(config, train, dev, tuning_dir, force=True)

    summaries = []
    for seed in seeds:
        out_dir = results_root / f"seed{seed}"
        summaries.append(run_seed(config, train, dev, best_config, seed, out_dir, force=args.force))

    summary = pd.DataFrame(summaries)
    summary.to_csv(results_root / "summary_dev.csv", index=False, encoding="utf-8-sig")
    json_dump(
        {
            "model": "SVM+TF-IDF",
            "best_config": best_config,
            "tuning_seed": tune_seed,
            "seeds": seeds,
            "test_evaluated": False,
            "summary": summaries,
        },
        results_root / "summary_dev.json",
    )
    print(summary.to_string(index=False))
    print(f"\n结果目录：{results_root}")
    print("test 还没有评估，等所有实验调好后再统一评测。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
