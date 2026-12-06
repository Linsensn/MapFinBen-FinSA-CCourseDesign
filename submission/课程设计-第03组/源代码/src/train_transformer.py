"""配套 · 命令行入口
文件：src/train_transformer.py

BERT-base / FinBERT / FinBERT+Focal 的微调入口，支持 tune_recipe / tune_focal / final 三种模式。
与 src/losses.py（Focal Loss）、src/metrics.py（指标）、src/data.py（数据加载）配合；②③④ 共用 BERT-base 在 dev 上选出的超参，④只换损失函数。

用法：
  python -m src.train_transformer --config configs/bert_ce.yaml --mode tune_recipe --force
  python -m src.train_transformer --config configs/bert_ce.yaml --mode final --seeds 42 43 44 --force
  python -m src.train_transformer --config configs/finbert_focal.yaml --mode tune_focal --force
  python -m src.train_transformer --config configs/finbert_focal.yaml --mode final --seeds 42 43 44 --force

输出（results/<experiment>/ 下）：
  seed42/43/44/model、train_log.csv、metrics_dev.json、summary_dev.csv、run_meta.json；
  tuning/ 下的调参结果；results/recipe.json、results/finbert_focal/focal_recipe.json。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("HF_HOME", str(REPO_ROOT / "models" / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from src.config import load_config, repo_path
from src.data import load_train_dev
from src.losses import focal_loss, inverse_frequency_alpha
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

ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.enc.items()}
        item["labels"] = self.labels[index]
        return item


class FocalTrainer(Trainer):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None, **kwargs):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.alpha = alpha

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        outputs = model(**inputs)
        logits = outputs.logits
        alpha = self.alpha.to(logits.device) if self.alpha is not None else None
        loss = focal_loss(logits, labels, gamma=self.gamma, alpha=alpha)
        return (loss, outputs) if return_outputs else loss


def make_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(np.mean(preds == labels)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
    }


def resolve_model(config: dict[str, Any]) -> tuple[str, bool]:
    model_cfg = config["model"]
    local_dir = model_cfg.get("local_dir")
    if local_dir:
        path = repo_path(local_dir)
        if path.exists() and any(path.iterdir()):
            return str(path), True
    return str(model_cfg["name"]), False


def load_tokenizer(model_path: str, local_only: bool):
    try:
        return AutoTokenizer.from_pretrained(model_path, local_files_only=local_only, use_fast=True)
    except Exception:
        # 有些金融权重没有 tokenizer_config，但 vocab.txt 是完整的
        return BertTokenizer.from_pretrained(model_path, local_files_only=local_only)


def build_model(model_path: str, local_only: bool):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        local_files_only=local_only,
    )
    model.config.problem_type = "single_label_classification"
    return model


def reset_dir(path: Path, force: bool) -> None:
    target = assert_under(path, repo_path("results"))
    if target.exists():
        if not force:
            raise FileExistsError(f"{target} 已存在，请加 --force 覆盖")
        shutil.rmtree(target)
    ensure_dir(target)


def run_single(
    config: dict[str, Any],
    seed: int,
    lr: float,
    epochs: int,
    gamma: float | None,
    alpha: str | None,
    out_dir: Path,
    force: bool,
) -> dict[str, Any]:
    reset_dir(out_dir, force)
    set_seed(seed)
    train_df, dev_df = load_train_dev(repo_path("data", "processed"))
    model_path, local_only = resolve_model(config)
    tokenizer = load_tokenizer(model_path, local_only)
    max_len = int(config["data"].get("max_len", 96))
    train_ds = SentimentDataset(
        train_df["text"].astype(str).tolist(), train_df["label_id"].tolist(), tokenizer, max_len
    )
    dev_ds = SentimentDataset(
        dev_df["text"].astype(str).tolist(), dev_df["label_id"].tolist(), tokenizer, max_len
    )

    loss_type = str(config.get("loss", {}).get("type", "ce")).lower()
    alpha_tensor = None
    if loss_type == "focal" and alpha == "inverse_freq":
        alpha_tensor = inverse_frequency_alpha(torch.tensor(train_df["label_id"].tolist()))
    model = build_model(model_path, local_only)

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=int(config["training"].get("batch_size", 32)),
        per_device_eval_batch_size=64,
        learning_rate=lr,
        warmup_ratio=float(config["training"].get("warmup_ratio", 0.1)),
        weight_decay=float(config["training"].get("weight_decay", 0.01)),
        max_grad_norm=float(config["training"].get("max_grad_norm", 1.0)),
        logging_strategy="epoch",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
        fp16=bool(config["training"].get("fp16", True)) and torch.cuda.is_available(),
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=int(config["training"].get("early_stopping_patience", 2)))]
    trainer_cls = FocalTrainer if loss_type == "focal" else Trainer
    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        compute_metrics=make_metrics,
        callbacks=callbacks,
        tokenizer=tokenizer,
    )
    if loss_type == "focal":
        trainer_kwargs.update(gamma=float(gamma if gamma is not None else 2.0), alpha=alpha_tensor)
    trainer = trainer_cls(**trainer_kwargs)

    start = time.time()
    trainer.train()
    elapsed = round(time.time() - start, 1)

    output = trainer.predict(dev_ds)
    logits = output.predictions[0] if isinstance(output.predictions, tuple) else output.predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = np.argmax(probs, axis=-1)
    metrics = compute_metrics(dev_df["label_id"].to_numpy(), pred, probs)
    metrics["bootstrap"] = {
        "macro_f1": bootstrap_ci(
            dev_df["label_id"].to_numpy(),
            pred,
            metric="macro_f1",
            n_boot=int(config.get("evaluation", {}).get("bootstrap_n", 1000)),
            seed=seed,
        ),
        "accuracy": bootstrap_ci(
            dev_df["label_id"].to_numpy(),
            pred,
            metric="accuracy",
            n_boot=int(config.get("evaluation", {}).get("bootstrap_n", 1000)),
            seed=seed,
        ),
    }

    trainer.save_model(str(out_dir / "model"))
    tokenizer.save_pretrained(str(out_dir / "model"))
    json_dump(metrics, out_dir / "metrics_dev.json")
    prediction_frame(dev_df, pred, probs).to_csv(
        out_dir / "predictions_dev.csv", index=False, encoding="utf-8-sig"
    )
    classification_report_frame(metrics).to_csv(
        out_dir / "classification_report_dev.csv", index=False, encoding="utf-8-sig"
    )
    confusion_matrix_frame(metrics).to_csv(out_dir / "confusion_matrix_dev.csv", encoding="utf-8-sig")
    pd.DataFrame(trainer.state.log_history).to_csv(
        out_dir / "train_log.csv", index=False, encoding="utf-8-sig"
    )
    json_dump(
        {
            "experiment": config.get("experiment", ""),
            "model": config["model"]["name"],
            "loss": loss_type,
            "gamma": gamma,
            "alpha": alpha,
            "seed": seed,
            "learning_rate": lr,
            "num_epochs": epochs,
            "batch_size": int(config["training"].get("batch_size", 32)),
            "max_len": max_len,
            "n_train": int(len(train_df)),
            "n_dev": int(len(dev_df)),
            "elapsed_sec": elapsed,
            "test_evaluated": False,
            "git_commit": git_commit(),
            "generated_at_utc": utc_now(),
        },
        out_dir / "run_meta.json",
    )
    return {
        "experiment": config.get("experiment", ""),
        "seed": seed,
        "model": config["model"]["name"],
        "loss": loss_type,
        "gamma": gamma,
        "alpha": alpha,
        "learning_rate": lr,
        "num_epochs": epochs,
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "accuracy": metrics["accuracy"],
        "neutral_f1": metrics["per_class"]["中性"]["f1"],
        "neutral_recall": metrics["per_class"]["中性"]["recall"],
        "elapsed_sec": elapsed,
    }


def load_recipe(path: Path) -> dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def tune_recipe(config: dict[str, Any], force: bool) -> dict[str, Any]:
    rows = []
    root = repo_path("results", "bert_ce", "tuning")
    for lr in config["training"]["learning_rate_candidates"]:
        out_dir = root / f"lr_{lr:g}"
        row = run_single(
            config,
            seed=int(config.get("project", {}).get("seed", 42)),
            lr=float(lr),
            epochs=int(config["training"].get("num_epochs", 4)),
            gamma=None,
            alpha=None,
            out_dir=out_dir,
            force=force,
        )
        rows.append(row)
        print(f"[tune] lr={lr:g} macro_f1={row['macro_f1']:.4f}")
    table = pd.DataFrame(rows).sort_values(["macro_f1", "weighted_f1"], ascending=False)
    best = table.iloc[0].to_dict()
    recipe = {
        "source": "bert_ce dev tuning",
        "learning_rate": float(best["learning_rate"]),
        "num_epochs": int(config["training"].get("num_epochs", 4)),
        "batch_size": int(config["training"].get("batch_size", 32)),
        "max_len": int(config["data"].get("max_len", 96)),
        "warmup_ratio": float(config["training"].get("warmup_ratio", 0.1)),
        "weight_decay": float(config["training"].get("weight_decay", 0.01)),
    }
    json_dump(recipe, repo_path("results", "recipe.json"))
    pd.DataFrame(rows).to_csv(root / "tuning_summary.csv", index=False, encoding="utf-8-sig")
    return recipe


def tune_focal(config: dict[str, Any], recipe: dict[str, Any], force: bool) -> dict[str, Any]:
    rows = []
    root = repo_path("results", "finbert_focal", "tuning")
    for gamma in config["focal"]["gamma_candidates"]:
        for alpha in config["focal"]["alpha_candidates"]:
            out_dir = root / f"g{gamma}_a{alpha}"
            row = run_single(
                config,
                seed=int(config.get("project", {}).get("seed", 42)),
                lr=float(recipe["learning_rate"]),
                epochs=int(recipe["num_epochs"]),
                gamma=float(gamma),
                alpha=str(alpha),
                out_dir=out_dir,
                force=force,
            )
            rows.append(row)
            print(f"[focal] gamma={gamma} alpha={alpha} macro_f1={row['macro_f1']:.4f}")
    table = pd.DataFrame(rows).sort_values(["macro_f1", "weighted_f1"], ascending=False)
    best = table.iloc[0].to_dict()
    focal_recipe = {
        "gamma": float(best["gamma"]),
        "alpha": None if str(best["alpha"]) in {"none", "None"} else str(best["alpha"]),
        "source": "finbert_focal dev tuning",
    }
    json_dump(focal_recipe, repo_path("results", "finbert_focal", "focal_recipe.json"))
    pd.DataFrame(rows).to_csv(root / "tuning_summary.csv", index=False, encoding="utf-8-sig")
    return focal_recipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BERT/FinBERT/Focal 微调")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["tune_recipe", "tune_focal", "final"], default="final")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    experiment = config.get("experiment")
    if not experiment:
        raise ValueError("config 里缺少 experiment 字段")

    recipe = load_recipe(repo_path("results", "recipe.json"))
    if args.mode == "tune_recipe":
        if experiment != "bert_ce":
            raise ValueError("tune_recipe 只能用于 bert_ce")
        recipe = tune_recipe(config, force=args.force)
        print(json.dumps(recipe, ensure_ascii=False, indent=2))
        return 0

    if recipe is None:
        recipe = {
            "learning_rate": float(config["training"].get("learning_rate", 3e-5)),
            "num_epochs": int(config["training"].get("num_epochs", 4)),
        }
        print("[warn] 没有 results/recipe.json，先用配置默认超参")

    if args.mode == "tune_focal":
        if experiment != "finbert_focal":
            raise ValueError("tune_focal 只能用于 finbert_focal")
        focal_recipe = tune_focal(config, recipe, force=args.force)
        print(json.dumps(focal_recipe, ensure_ascii=False, indent=2))
        return 0

    seeds = args.seeds or [int(s) for s in config.get("project", {}).get("seeds", [42, 43, 44])]
    gamma = None
    alpha = None
    if str(config.get("loss", {}).get("type", "ce")).lower() == "focal":
        focal_recipe = load_recipe(repo_path("results", "finbert_focal", "focal_recipe.json"))
        if focal_recipe:
            gamma = focal_recipe["gamma"]
            alpha = focal_recipe["alpha"]
        else:
            gamma = float(config.get("focal", {}).get("default_gamma", 2.0))
            alpha = config.get("focal", {}).get("default_alpha", None)
            print("[warn] 没有 focal_recipe.json，先用默认 gamma/alpha")

    rows = []
    for seed in seeds:
        out_dir = repo_path("results", experiment, f"seed{seed}")
        row = run_single(
            config,
            seed=seed,
            lr=float(recipe["learning_rate"]),
            epochs=int(recipe["num_epochs"]),
            gamma=gamma,
            alpha=alpha,
            out_dir=out_dir,
            force=args.force,
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    root = repo_path("results", experiment)
    table.to_csv(root / "summary_dev.csv", index=False, encoding="utf-8-sig")
    json_dump(
        {
            "experiment": experiment,
            "recipe": recipe,
            "gamma": gamma,
            "alpha": alpha,
            "seeds": seeds,
            "test_evaluated": False,
            "summary": rows,
        },
        root / "summary_dev.json",
    )
    print(table.to_string(index=False))
    print(f"\n结果目录：{root}")
    print("test 还没有评估，等所有实验调好后再统一评测。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
