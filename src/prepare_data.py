"""配套 · 命令行入口
文件：src/prepare_data.py

把公开的 MapFinSA train/valid 整理成中文 FinSA 子集，生成长度分桶、近重复分组、按“类别 × 长度桶”组级分层的 70/15/15 划分，并输出数据卡、统计表和划分清单。
算法在 src/preprocess.py，本文件负责参数解析、数据流编排和结果落盘。

用法：
  python -m src.prepare_data --force

输出（data/ 下）：
  data/processed/zh_all.csv、zh_train.csv、zh_dev.csv、zh_test.csv；
  data/splits/zh_group_split_seed42.json/.csv；
  data/stats/label_distribution_by_split.csv 等统计表；
  data/data_card.json/.md。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocess import (  # noqa: E402
    ID2LABEL,
    LABEL2ID,
    LENGTH_BUCKETS,
    LENGTH_BUCKET_LABELS,
    assign_groups,
    dedup_key,
    is_chinese_text,
    length_bucket_of,
    length_stats,
    normalize_text,
    script_profile,
    split_groups_stratified,
    text_sha256,
)

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
SPLIT_DIR = REPO_ROOT / "data" / "splits"
STATS_DIR = REPO_ROOT / "data" / "stats"

RAW_FILES = {
    "train": "MapFinSA_train.json",
    "valid": "MapFinSA_valid.json",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_language(text: str) -> str:
    profile = script_profile(text)
    if profile["kana"]:
        return "ja"
    if profile["greek"]:
        return "el"
    if profile["hangul"]:
        return "ko"
    if profile["han"] > 0:
        return "zh"
    if profile["latin"] > 0:
        return "latin"
    return "other"


def load_records(raw_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source, filename in RAW_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"缺少 {path}，请先运行 python data/download.py"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        for index, item in enumerate(data):
            if "text" not in item:
                raise KeyError(f"{filename}[{index}] 没有 text 字段")
            if source == "train":
                label = item.get("label")
            else:
                # valid 用 answer，不能固定 choices 的下标，因为选项顺序会变
                label = item.get("answer")
            text = normalize_text(item["text"])
            is_zh = is_chinese_text(text)
            if is_zh:
                if label not in LABEL2ID:
                    raise ValueError(
                        f"{filename}[{index}] 的中文标签 {label!r} 不认识；"
                        f"应该是 {sorted(LABEL2ID)} 之一"
                    )
                label_id = int(LABEL2ID[label])
            else:
                # 非中文行先留着，等统计完语言分布再过滤
                label_id = -1
            records.append(
                {
                    "source": source,
                    "source_id": str(item.get("id", "")),
                    "source_index": index,
                    "raw_text": str(item["text"]),
                    "text": text,
                    "label": label,
                    "label_id": label_id,
                    "is_chinese": is_zh,
                }
            )
    return records


def build_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame.from_records(records)
    df = df[df["text"].str.len() > 0].copy()
    df["char_len"] = df["text"].str.len()
    df["length_bucket"] = df["char_len"].map(length_bucket_of)
    df["raw_language"] = df["raw_text"].map(raw_language)
    df["text_sha256"] = df["text"].map(text_sha256)
    df["dedup_key"] = df["text"].map(dedup_key)
    return df


def grouped_split(
    df: pd.DataFrame,
    seed: int,
    train_ratio: float,
    dev_ratio: float,
    threshold: float,
    max_len_diff: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    grouped, group_info = assign_groups(
        df,
        text_col="text",
        label_col="label_id",
        threshold=threshold,
        max_len_diff=max_len_diff,
    )
    split_df, split_summary = split_groups_stratified(
        grouped,
        group_info,
        seed=seed,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
    )
    split_df = split_df.sort_values(["split", "row_id"]).reset_index(drop=True)
    return split_df, group_info, split_summary


def save_stats(
    df: pd.DataFrame,
    group_info: pd.DataFrame,
    split_summary: pd.DataFrame,
    stats_dir: Path,
) -> None:
    stats_dir.mkdir(parents=True, exist_ok=True)

    label_counts = (
        df.groupby(["split", "label_id"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "dev", "test"])
        .fillna(0)
        .astype(int)
    )
    label_counts.columns = [ID2LABEL[int(c)] for c in label_counts.columns]
    label_counts["total"] = label_counts.sum(axis=1)
    label_counts.to_csv(stats_dir / "label_distribution_by_split.csv", encoding="utf-8-sig")

    bucket_counts = (
        df.groupby(["split", "length_bucket"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "dev", "test"])
        .reindex(columns=list(LENGTH_BUCKETS), fill_value=0)
        .fillna(0)
        .astype(int)
    )
    bucket_counts.to_csv(stats_dir / "length_bucket_by_split.csv", encoding="utf-8-sig")
    pd.crosstab(df["label_id"], df["length_bucket"]).reindex(columns=list(LENGTH_BUCKETS), fill_value=0).to_csv(
        stats_dir / "length_bucket_by_label.csv", encoding="utf-8-sig"
    )

    length_rows = []
    for split in ("train", "dev", "test"):
        stats = length_stats(df.loc[df["split"] == split, "char_len"])
        stats["split"] = split
        length_rows.append(stats)
    length_df = pd.DataFrame(length_rows)[["split", "n", "mean", "median", "min", "max", "p90", "p95"]]
    length_df.to_csv(stats_dir / "length_by_split.csv", index=False, encoding="utf-8-sig")

    by_label = []
    for label_id in (0, 1, 2):
        sub = df[df["label_id"] == label_id]
        stats = length_stats(sub["char_len"])
        stats["label"] = ID2LABEL[label_id]
        by_label.append(stats)
    pd.DataFrame(by_label)[["label", "n", "mean", "median", "min", "max", "p90", "p95"]].to_csv(
        stats_dir / "length_by_label.csv", index=False, encoding="utf-8-sig"
    )

    # 记录组大小分布，方便检查近重复划分是否合理
    group_sizes = group_info["size"].value_counts().sort_index()
    group_size_df = group_sizes.rename("n_groups").reset_index()
    group_size_df.columns = ["group_size", "n_groups"]
    group_size_df.to_csv(
        stats_dir / "group_size_distribution.csv", index=False, encoding="utf-8-sig"
    )

    split_summary.to_csv(stats_dir / "split_summary.csv", index=False, encoding="utf-8-sig")


def build_data_card(
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
    group_info: pd.DataFrame,
    split_summary: pd.DataFrame,
    split_path: Path,
    seed: int,
    train_ratio: float,
    dev_ratio: float,
    threshold: float,
    max_len_diff: int,
    exact_removed: int,
    exact_conflicts: int,
    conflicting_rows: int,
    raw_lang_counts: Counter,
    raw_counts: dict[str, int],
    file_hashes: dict[str, str],
) -> dict[str, Any]:
    split_counts = (
        df.groupby(["split", "label_id"], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(["train", "dev", "test"])
        .fillna(0)
        .astype(int)
    )
    split_counts.columns = [ID2LABEL[int(c)] for c in split_counts.columns]
    split_counts["total"] = split_counts.sum(axis=1)

    label_counts = df["label_id"].value_counts().sort_index()
    label_distribution = {
        ID2LABEL[int(k)]: int(v) for k, v in label_counts.items()
    }

    largest_groups = []
    first_text = df.groupby("group_id")["text"].first()
    for gid in group_info.sort_values("size", ascending=False).head(10).index:
        largest_groups.append(
            {
                "group_id": gid,
                "size": int(group_info.loc[gid, "size"]),
                "label": ID2LABEL[int(group_info.loc[gid, "label_id"])],
                "mixed_labels": bool(group_info.loc[gid, "mixed_labels"]),
                "example": str(first_text.loc[gid])[:160],
            }
        )

    split_stats = {}
    for _, row in split_summary.iterrows():
        split = str(row["split"])
        sub = df[df["split"] == split]
        bucket_counts = {
            bucket: int((sub["length_bucket"] == bucket).sum()) for bucket in LENGTH_BUCKETS
        }
        split_stats[split] = {
            "total": int(row["total"]),
            "share": round(float(row["share"]), 4),
            "消极": int(row["消极"]),
            "中性": int(row["中性"]),
            "积极": int(row["积极"]),
            "length_bucket_counts": bucket_counts,
        }

    card = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "CCL 2026 MapFinBen / MapFinSA (CroFinSA) Chinese subset",
        "source_url": "https://github.com/HgITSE/MapFinBen/tree/main/data/MapFinSA",
        "license": "MIT (MapFinBen repository); cite the dataset paper and repo",
        "raw_files": {
            RAW_FILES[name]: {
                "source_split": name,
                "sha256": file_hashes[name],
                "rows": raw_counts[name],
            }
            for name in RAW_FILES
        },
        "raw_language_distribution": dict(sorted(raw_lang_counts.items())),
        "chinese_filter": {
            "rule": "has at least one Han character; no kana, Greek, or Hangul; empty rows dropped",
            "kept": int(len(df) + exact_removed + conflicting_rows),
            "final_after_dedup": int(len(df)),
            "exact_duplicates_removed": int(exact_removed),
            "conflicting_label_groups_dropped": int(exact_conflicts),
            "conflicting_label_rows_dropped": int(conflicting_rows),
        },
        "label_definition": {ID2LABEL[i]: i for i in (0, 1, 2)},
        "label_distribution": label_distribution,
        "split": {
            "protocol": "local grouped stratified split by label and length bucket; official test is not public",
            "stratify_by": ["label_id", "length_bucket"],
            "seed": int(seed),
            "ratios": {"train": train_ratio, "dev": dev_ratio, "test": round(1 - train_ratio - dev_ratio, 4)},
            "near_duplicate_threshold": threshold,
            "near_duplicate_max_len_diff": max_len_diff,
            "counts": split_stats,
            "manifest": split_path.relative_to(REPO_ROOT).as_posix(),
        },
        "length": {
            "buckets": {
                "short": {"max_chars": 10, "label": LENGTH_BUCKET_LABELS["short"]},
                "medium": {"min_chars": 11, "max_chars": 20, "label": LENGTH_BUCKET_LABELS["medium"]},
                "long": {"min_chars": 21, "label": LENGTH_BUCKET_LABELS["long"]},
            },
            "overall": length_stats(df["char_len"]),
            "by_split": {
                split: length_stats(df.loc[df["split"] == split, "char_len"])
                for split in ("train", "dev", "test")
            },
            "bucket_by_split": {
                split: {
                    bucket: int(((df["split"] == split) & (df["length_bucket"] == bucket)).sum())
                    for bucket in LENGTH_BUCKETS
                }
                for split in ("train", "dev", "test")
            },
        },
        "near_duplicates": {
            "n_groups": int(len(group_info)),
            "n_rows": int(len(df)),
            "max_group_size": int(group_info["size"].max()),
            "n_groups_gt1": int((group_info["size"] > 1).sum()),
            "n_mixed_label_groups": int(group_info["mixed_labels"].sum()),
            "largest_groups": largest_groups,
        },
        "known_issues": [
            "官方 test（1,200 条）未公开；本项目使用本地划分，不与 CCL 2026 榜单直接比较。",
            "中文子集是股吧/论坛短文本，不是财报或金融新闻长文本。",
            "中性类约占 22.4%，是少数类（minority），不是多数类；报告不能写“中性占绝大多数”。",
            "标签来自公开数据，可能含标注噪声；错例分析必须区分标签噪声与模型错误。",
            "近重复模板帖已按组划分，完全重复已删除；仍可能存在语义近重复。",
            "完全重复且标签冲突的组已整组删除，避免任意保留某一个标签。",
            "长度分桶为短≤10、中11–20、长≥21 字；组长度用组内中位长度，整组不拆。",
            "本地划分只用于课程设计，不能直接与官方 leaderboard 比较。",
        ],
    }
    return card


LANG_NAMES = {
    "zh": "中文",
    "ja": "日语",
    "el": "希腊语",
    "latin": "拉丁语系（英/西/葡/印尼）",
    "other": "纯数字/符号",
}


def render_card_markdown(card: dict[str, Any]) -> str:
    lines = [
        "# MapFinSA 中文子集数据卡",
        "",
        f"- 生成时间（UTC）：`{card['generated_at_utc']}`",
        f"- 数据来源：{card['source_url']}",
        f"- 许可：{card['license']}",
        f"- 标签定义：消极=0，中性=1，积极=2",
        "",
        "## 1. 原始文件",
        "",
        "| 文件 | 行数 | SHA-256 |",
        "|---|---:|---|",
    ]
    for name, meta in card["raw_files"].items():
        lines.append(f"| `{name}` | {meta['rows']} | `{meta['sha256']}` |")
    lines += [
        "",
        "## 2. 原始语言分布（脚本启发式）",
        "",
        "| 语言 | 行数 |",
        "|---|---:|",
    ]
    for lang, n in card["raw_language_distribution"].items():
        lines.append(f"| {LANG_NAMES.get(lang, lang)} (`{lang}`) | {n} |")
    lines += [
        "",
        "## 3. 中文过滤与去重",
        "",
        f"- 过滤规则：{card['chinese_filter']['rule']}",
        f"- 保留（去重前）：{card['chinese_filter']['kept']}",
        f"- 完全重复删除：{card['chinese_filter']['exact_duplicates_removed']}",
        f"- 标签冲突的重复组整组删除：{card['chinese_filter']['conflicting_label_groups_dropped']} 组 / {card['chinese_filter']['conflicting_label_rows_dropped']} 行",
        f"- 最终样本数：{card['chinese_filter']['final_after_dedup']}",
        "",
        "## 4. 类别分布",
        "",
        "| 标签 | 数量 | 占比 |",
        "|---|---:|---:|",
    ]
    total = sum(card["label_distribution"].values())
    for label, n in card["label_distribution"].items():
        lines.append(f"| {label} | {n} | {n / total:.2%} |")
    lines += [
        "",
        "## 5. 划分（类别 × 长度桶的组级分层协议）",
        "",
        f"- 随机种子：{card['split']['seed']}",
        f"- 比例：train {card['split']['ratios']['train']:.0%} / dev {card['split']['ratios']['dev']:.0%} / test {card['split']['ratios']['test']:.0%}",
        f"- 分层变量：`{', '.join(card['split']['stratify_by'])}`",
        f"- 近重复阈值：Jaccard ≥ {card['split']['near_duplicate_threshold']}，长度差 ≤ {card['split']['near_duplicate_max_len_diff']}",
        f"- 清单：`{card['split']['manifest']}`",
        "",
        "| split | 总数 | 占比 | 消极 | 中性 | 积极 | 短(≤10) | 中(11–20) | 长(≥21) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, meta in card["split"]["counts"].items():
        buckets = meta["length_bucket_counts"]
        lines.append(
            f"| {split} | {meta['total']} | {meta['share']:.2%} | {meta['消极']} | {meta['中性']} | {meta['积极']} | "
            f"{buckets['short']} | {buckets['medium']} | {buckets['long']} |"
        )
    lines += [
        "",
        "## 6. 文本长度与分桶",
        "",
        "| split | n | mean | median | min | max | p90 | p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, meta in card["length"]["by_split"].items():
        lines.append(
            f"| {split} | {meta['n']} | {meta['mean']} | {meta['median']} | {meta['min']} | {meta['max']} | {meta['p90']} | {meta['p95']} |"
        )
    lines += [
        "",
        "长度桶定义：短 ≤10 字；中 11–20 字；长 ≥21 字。组长度使用组内中位长度，整组不拆。",
        "",
        "| split | 短(≤10) | 中(11–20) | 长(≥21) |",
        "|---|---:|---:|---:|",
    ]
    for split, counts in card["length"]["bucket_by_split"].items():
        total_bucket = sum(counts.values())
        lines.append(
            f"| {split} | {counts['short']} ({counts['short']/total_bucket:.1%}) | "
            f"{counts['medium']} ({counts['medium']/total_bucket:.1%}) | "
            f"{counts['long']} ({counts['long']/total_bucket:.1%}) |"
        )
    lines += [
        "",
        "## 7. 近重复组",
        "",
        f"- 组数：{card['near_duplicates']['n_groups']}",
        f"- 最大组：{card['near_duplicates']['max_group_size']} 条",
        f"- 大于 1 条的组：{card['near_duplicates']['n_groups_gt1']}",
        f"- 标签混合组：{card['near_duplicates']['n_mixed_label_groups']}",
        "",
        "最大的几个组：",
        "",
        "| group_id | size | label | mixed | example |",
        "|---|---:|---|---|---|",
    ]
    for item in card["near_duplicates"]["largest_groups"]:
        example = str(item["example"]).replace("|", "\\|")
        lines.append(
            f"| {item['group_id']} | {item['size']} | {item['label']} | {item['mixed_labels']} | {example} |"
        )
    lines += [
        "",
        "## 8. 已知问题与使用限制",
        "",
    ]
    for issue in card["known_issues"]:
        lines.append(f"- {issue}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--stats-dir", type=Path, default=STATS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--dev-ratio", type=float, default=0.15)
    parser.add_argument("--near-dup-threshold", type=float, default=0.8)
    parser.add_argument("--max-len-diff", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args(argv)

    for directory in (args.processed_dir, args.split_dir, args.stats_dir):
        directory.mkdir(parents=True, exist_ok=True)
    all_path = args.processed_dir / "zh_all.csv"
    if all_path.exists() and not args.force:
        raise FileExistsError(f"{all_path} 已存在，请加 --force 重新生成")

    file_hashes = {name: sha256_file(args.raw_dir / filename) for name, filename in RAW_FILES.items()}
    raw_records = load_records(args.raw_dir)
    raw_df = pd.DataFrame.from_records(raw_records)
    raw_counts = raw_df["source"].value_counts().to_dict()
    raw_lang_counts = Counter(raw_df["raw_text"].map(raw_language))

    df = build_dataframe(raw_records)
    before_filter = len(df)
    df = df[df["is_chinese"]].copy()
    after_filter = len(df)
    df = df[df["text"].str.len() > 0].copy()

    # 先去完全重复，再做近重复分组
    dup_label_nunique = df.groupby("dedup_key")["label_id"].nunique()
    conflict_keys = dup_label_nunique[dup_label_nunique > 1].index
    exact_conflicts = int(len(conflict_keys))
    conflicting_rows = int(df["dedup_key"].isin(conflict_keys).sum())
    if conflicting_rows:
        df = df[~df["dedup_key"].isin(conflict_keys)].copy()
    exact_removed = int(len(df) - df["dedup_key"].nunique())
    df = df.drop_duplicates(subset="dedup_key", keep="first").copy()

    df = df.sort_values(["source", "source_index"], kind="stable").reset_index(drop=True)
    df["row_id"] = [f"zh_{i:06d}" for i in range(1, len(df) + 1)]

    split_df, group_info, split_summary = grouped_split(
        df,
        seed=args.seed,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        threshold=args.near_dup_threshold,
        max_len_diff=args.max_len_diff,
    )

    split_df = split_df[
        [
            "row_id",
            "source",
            "source_id",
            "source_index",
            "text",
            "label",
            "label_id",
            "char_len",
            "length_bucket",
            "text_sha256",
            "dedup_key",
            "group_id",
            "split",
        ]
    ].copy()
    split_df.to_csv(all_path, index=False, encoding="utf-8-sig")
    for split in ("train", "dev", "test"):
        split_df[split_df["split"] == split].to_csv(
            args.processed_dir / f"zh_{split}.csv", index=False, encoding="utf-8-sig"
        )

    split_manifest = {
        "protocol": "local grouped stratified split by label and length bucket; official test is not public",
        "stratify_by": ["label_id", "length_bucket"],
        "length_buckets": {
            "short": {"max_chars": 10, "label": LENGTH_BUCKET_LABELS["short"]},
            "medium": {"min_chars": 11, "max_chars": 20, "label": LENGTH_BUCKET_LABELS["medium"]},
            "long": {"min_chars": 21, "label": LENGTH_BUCKET_LABELS["long"]},
        },
        "seed": args.seed,
        "ratios": {
            "train": args.train_ratio,
            "dev": args.dev_ratio,
            "test": round(1 - args.train_ratio - args.dev_ratio, 4),
        },
        "near_duplicate_threshold": args.near_dup_threshold,
        "near_duplicate_max_len_diff": args.max_len_diff,
        "n_rows": int(len(split_df)),
        "rows": split_df[
            [
                "row_id",
                "group_id",
                "split",
                "label",
                "label_id",
                "char_len",
                "length_bucket",
                "text_sha256",
                "source",
                "source_id",
            ]
        ].to_dict(orient="records"),
    }
    split_path = args.split_dir / f"zh_group_split_seed{args.seed}.json"
    split_path.write_text(json.dumps(split_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    split_df[
        ["row_id", "group_id", "split", "label", "label_id", "char_len", "length_bucket", "text_sha256"]
    ].to_csv(
        args.split_dir / f"zh_group_split_seed{args.seed}.csv", index=False, encoding="utf-8-sig"
    )

    save_stats(split_df, group_info, split_summary, args.stats_dir)

    card = build_data_card(
        raw_df=raw_df,
        df=split_df,
        group_info=group_info,
        split_summary=split_summary,
        split_path=split_path,
        seed=args.seed,
        train_ratio=args.train_ratio,
        dev_ratio=args.dev_ratio,
        threshold=args.near_dup_threshold,
        max_len_diff=args.max_len_diff,
        exact_removed=exact_removed,
        exact_conflicts=exact_conflicts,
        conflicting_rows=conflicting_rows,
        raw_lang_counts=raw_lang_counts,
        raw_counts={k: int(v) for k, v in raw_counts.items()},
        file_hashes=file_hashes,
    )
    card_path = REPO_ROOT / "data" / "data_card.json"
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    (REPO_ROOT / "data" / "data_card.md").write_text(
        render_card_markdown(card), encoding="utf-8"
    )

    print("=" * 72)
    print("MapFinSA 中文子集处理完成")
    print(f"原始行数：      {len(raw_df)}（train={raw_counts.get('train', 0)}，valid={raw_counts.get('valid', 0)}）")
    print(f"中文过滤后：    {after_filter}（过滤前 {before_filter}）")
    print(f"完全重复：      删除 {exact_removed} 条，标签冲突组 {exact_conflicts} 组")
    print(f"近重复组：      {len(group_info)} 组（最大 {int(group_info['size'].max())} 条）")
    print("划分数量：")
    print(split_summary.to_string(index=False))
    print(f"数据卡：        {card_path}")
    print(f"划分清单：      {split_path}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
