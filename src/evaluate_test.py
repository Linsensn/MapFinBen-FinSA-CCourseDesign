"""配套 · 命令行入口
文件：src/evaluate_test.py

最终 test 评估：四组实验（SVM、BERT、FinBERT、Focal）各 3 个 seed，在锁定的 test 集上计算 Macro-F1、Accuracy、中性 F1 等指标，并做 McNemar 检验。
与 src/data.py（锁定 test 读取）、src/metrics.py（指标计算）配合；评估结束后写入 results/TEST_LOCK.json 防止重复评估。

用法：
  python -m src.evaluate_test --seeds 42 43 44
  python -m src.evaluate_test --force-test --reason "重跑最终评估"

输出（results/ 下）：
  TEST_LOCK.json、test_summary.csv、test_summary_mean.csv、test_summary.json、test_mcnemar.csv；
  各实验 seed*/confusion_matrix_test.csv、metrics_test.json、test_predictions.csv。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, repo_path
from src.data import load_split
from src.metrics import (
    LABEL_NAMES,
    LABELS,
    bootstrap_ci,
    classification_report_frame,
    compute_metrics,
    confusion_matrix_frame,
    mcnemar_exact,
    prediction_frame,
)
from src.utils import assert_under, git_commit, json_dump, utc_now

EXPERIMENTS = ["svm", "bert_ce", "finbert_ce", "finbert_focal"]
TEST_LOCK = REPO_ROOT / "results" / "TEST_LOCK.json"


def predict_svm(seed: int, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    path = repo_path("results", "svm", f"seed{seed}", "model.joblib")
    if not path.exists():
        raise FileNotFoundError(f"缺少 SVM 模型：{path}")
    obj = joblib.load(path)
    pipeline = obj["pipeline"]
    probs = pipeline.predict_proba(texts)
    classes = list(pipeline.classes_)
    if classes != LABELS:
        probs = probs[:, [classes.index(label) for label in LABELS]]
    pred = np.asarray(LABELS)[np.argmax(probs, axis=1)]
    return pred, probs


def load_transformer(experiment: str, seed: int, max_len: int):
    model_dir = repo_path("results", experiment, f"seed{seed}", "model")
    if not model_dir.exists():
        raise FileNotFoundError(f"缺少 Transformer 模型：{model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device, max_len


def predict_transformer(texts: list[str], tokenizer, model, device: str, max_len: int, batch_size: int = 64):
    all_probs = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        )
        enc = {key: value.to(device) for key, value in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    probs = np.vstack(all_probs)
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    return pred, probs


def save_result(out_dir: Path, df: pd.DataFrame, pred: np.ndarray, probs: np.ndarray,
                experiment: str, seed: int, force: bool) -> dict[str, Any]:
    target = assert_under(out_dir, repo_path("results"))
    if (target / "metrics_test.json").exists() and not force:
        raise FileExistsError(f"{target / 'metrics_test.json'} 已存在；加 --force-test 才能覆盖")
    target.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(df["label_id"].to_numpy(), pred, probs)
    metrics["bootstrap"] = {
        "macro_f1": bootstrap_ci(
            df["label_id"].to_numpy(), pred, metric="macro_f1", n_boot=1000, seed=seed
        ),
        "accuracy": bootstrap_ci(
            df["label_id"].to_numpy(), pred, metric="accuracy", n_boot=1000, seed=seed
        ),
    }
    metrics["experiment"] = experiment
    metrics["seed"] = seed
    metrics["split"] = "test"
    metrics["test_evaluated"] = True

    pred_df = prediction_frame(df, pred, probs)
    pred_df["experiment"] = experiment
    pred_df["seed"] = seed
    bad = pred_df[~pred_df["correct"]].copy()
    bad["error_type"] = ""
    bad.sort_values("confidence", ascending=False).to_csv(
        target / "bad_cases_test.csv", index=False, encoding="utf-8-sig"
    )
    pred_df.to_csv(target / "test_predictions.csv", index=False, encoding="utf-8-sig")
    classification_report_frame(metrics).to_csv(
        target / "classification_report_test.csv", index=False, encoding="utf-8-sig"
    )
    confusion_matrix_frame(metrics).to_csv(
        target / "confusion_matrix_test.csv", encoding="utf-8-sig"
    )
    json_dump(metrics, target / "metrics_test.json")
    json_dump(
        {
            "experiment": experiment,
            "seed": seed,
            "split": "test",
            "test_evaluated": True,
            "git_commit": git_commit(),
            "generated_at_utc": utc_now(),
        },
        target / "run_meta_test.json",
    )
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="四组实验的最终 test 评估")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--force-test", action="store_true", help="覆盖已有 test 结果并重新加锁")
    parser.add_argument("--reason", default="", help="强制重评的原因，会写进日志")
    args = parser.parse_args(argv)

    if TEST_LOCK.exists() and not args.force_test:
        raise RuntimeError(f"test 已锁：{TEST_LOCK}；如确需重评，加 --force-test --reason")
    if args.force_test and not args.reason:
        raise ValueError("--force-test 必须同时提供 --reason")
    if args.force_test:
        print(f"[警告] 强制重评 test：{args.reason}")
        TEST_LOCK.unlink(missing_ok=True)

    config = load_config("configs/base.yaml")
    max_len = int(config["data"].get("max_len", 96))
    test_df = load_split("test", allow_test=True)
    print(f"test rows={len(test_df)}; experiments={EXPERIMENTS}; seeds={args.seeds}")

    rows = []
    for experiment in EXPERIMENTS:
        for seed in args.seeds:
            if experiment == "svm":
                pred, probs = predict_svm(seed, test_df["text"].astype(str).tolist())
            else:
                tokenizer, model, device, _ = load_transformer(experiment, seed, max_len)
                pred, probs = predict_transformer(
                    test_df["text"].astype(str).tolist(), tokenizer, model, device, max_len
                )
            metrics = save_result(
                repo_path("results", experiment, f"seed{seed}"),
                test_df,
                pred,
                probs,
                experiment,
                seed,
                force=args.force_test,
            )
            rows.append(
                {
                    "experiment": experiment,
                    "seed": seed,
                    "macro_f1": metrics["macro_f1"],
                    "weighted_f1": metrics["weighted_f1"],
                    "accuracy": metrics["accuracy"],
                    "neutral_f1": metrics["per_class"]["中性"]["f1"],
                    "neutral_recall": metrics["per_class"]["中性"]["recall"],
                    "macro_f1_lower": metrics["bootstrap"]["macro_f1"]["lower"],
                    "macro_f1_upper": metrics["bootstrap"]["macro_f1"]["upper"],
                }
            )
            print(f"{experiment} seed={seed} macro_f1={metrics['macro_f1']:.4f}")

    summary = pd.DataFrame(rows)
    summary.to_csv(repo_path("results", "test_summary.csv"), index=False, encoding="utf-8-sig")
    agg = (
        summary.groupby("experiment", sort=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            accuracy_mean=("accuracy", "mean"),
            neutral_f1_mean=("neutral_f1", "mean"),
            neutral_recall_mean=("neutral_recall", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(repo_path("results", "test_summary_mean.csv"), index=False, encoding="utf-8-sig")
    json_dump(
        {
            "summary": rows,
            "mean": agg.to_dict(orient="records"),
            "test_rows": int(len(test_df)),
            "seeds": args.seeds,
            "git_commit": git_commit(),
            "generated_at_utc": utc_now(),
        },
        repo_path("results", "test_summary.json"),
    )

    # McNemar：用 seed 42 的配对预测，比较相邻实验组
    preds = {}
    for experiment in EXPERIMENTS:
        p = repo_path("results", experiment, "seed42", "test_predictions.csv")
        preds[experiment] = pd.read_csv(p, encoding="utf-8-sig").set_index("row_id")
    pairs = [("svm", "bert_ce"), ("bert_ce", "finbert_ce"), ("finbert_ce", "finbert_focal")]
    mcnemar_rows = []
    for a, b in pairs:
        common = preds[a].index.intersection(preds[b].index)
        y = preds[a].loc[common, "true_id"].to_numpy()
        pa = preds[a].loc[common, "pred_id"].to_numpy()
        pb = preds[b].loc[common, "pred_id"].to_numpy()
        res = mcnemar_exact(y, pa, pb)
        mcnemar_rows.append({"model_a": a, "model_b": b, **res, "n": len(common)})
    pd.DataFrame(mcnemar_rows).to_csv(
        repo_path("results", "test_mcnemar.csv"), index=False, encoding="utf-8-sig"
    )

    json_dump(
        {
            "locked_at_utc": utc_now(),
            "git_commit": git_commit(),
            "experiments": EXPERIMENTS,
            "seeds": args.seeds,
            "test_rows": int(len(test_df)),
            "summary": agg.to_dict(orient="records"),
            "force_reason": args.reason if args.force_test else None,
        },
        TEST_LOCK,
    )
    print(agg.to_string(index=False))
    print(f"test lock: {TEST_LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
