"""配套 · 命令行入口
文件：tests/test_data.py

检查中文数据、split 划分和数据卡是否满足长度分桶、组级分层、标签分布等要求。
与 src/preprocess.py 配合；本文件只做断言检查，不修改数据。

用法：
  python -m pytest tests/test_data.py -q

输出：pytest 通过/失败报告，不生成数据文件。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocess import (  # noqa: E402
    LABEL2ID,
    LENGTH_BUCKETS,
    assign_groups,
    is_chinese_text,
    length_bucket_of,
    near_duplicate_roots,
    split_groups_stratified,
)

DATA_DIR = REPO_ROOT / "data"
ALL_PATH = DATA_DIR / "processed" / "zh_all.csv"
CARD_PATH = DATA_DIR / "data_card.json"
SPLIT_PATH = DATA_DIR / "splits" / "zh_group_split_seed42.json"


def test_chinese_filter_rejects_other_scripts() -> None:
    assert is_chinese_text("利好")
    assert is_chinese_text("OBV指标")
    assert is_chinese_text("$浙江广厦(SH600052)$ 明天创新高")
    assert not is_chinese_text("この結果、売上高は増加しました")  # kana
    assert not is_chinese_text("Η μέση αξία αυξήθηκε")  # Greek
    assert not is_chinese_text("Finnish M-real is starting negotiations")  # Latin
    assert not is_chinese_text("8、24")  # no Han
    assert not is_chinese_text("")  # empty


def test_length_bucket_boundaries() -> None:
    assert length_bucket_of(10) == "short"
    assert length_bucket_of(11) == "medium"
    assert length_bucket_of(20) == "medium"
    assert length_bucket_of(21) == "long"
    assert set(LENGTH_BUCKETS) == {"short", "medium", "long"}


def test_near_duplicate_groups_keep_template_together() -> None:
    texts = [
        "香溢融通600830融资融券信息1111",
        "香溢融通600830融资融券信息1126",
        "完全不同的另一条股票评论",
    ]
    roots = near_duplicate_roots(texts, threshold=0.8, max_len_diff=8)
    assert roots[0] == roots[1]
    assert roots[2] != roots[0]


def test_grouped_split_keeps_groups_intact() -> None:
    rows = []
    for label_id in (0, 1, 2):
        for group in range(12):
            for _ in range(2):
                rows.append(
                    {
                        "text": f"label{label_id} group{group} 股票评论",
                        "label_id": label_id,
                    }
                )
    df = pd.DataFrame(rows)
    grouped, group_info = assign_groups(df, threshold=0.95)
    assert "length_bucket" in group_info.columns
    assert set(group_info["length_bucket"]).issubset(set(LENGTH_BUCKETS))
    out, summary = split_groups_stratified(grouped, group_info, seed=42)
    assert out.groupby("group_id")["split"].nunique().max() == 1
    assert set(out["split"]) == {"train", "dev", "test"}
    assert set(summary.columns) == {"split", "消极", "中性", "积极", "total", "share"}


@pytest.mark.skipif(not ALL_PATH.exists(), reason="请先运行 python -m src.prepare_data")
def test_prepared_dataset_integrity() -> None:
    df = pd.read_csv(ALL_PATH)
    assert len(df) > 3000
    assert set(df["label_id"].unique()) == {0, 1, 2}
    assert set(df["split"].unique()) == {"train", "dev", "test"}
    assert df["row_id"].is_unique
    assert df["text"].notna().all()
    assert df["text"].map(is_chinese_text).all()
    assert df["char_len"].eq(df["text"].str.len()).all()
    assert df["length_bucket"].eq(df["char_len"].map(length_bucket_of)).all()
    assert set(df["length_bucket"]) == set(LENGTH_BUCKETS)

    # 近重复组不能跨 split
    assert df.groupby("group_id")["split"].nunique().max() == 1
    # 完全相同的文本也不能跨 split
    assert df.groupby("text_sha256")["split"].nunique().max() == 1

    for split in ("train", "dev", "test"):
        sub = df[df["split"] == split]
        assert len(sub) > 0
        assert set(sub["label_id"].unique()) == {0, 1, 2}
        assert set(sub["length_bucket"].unique()) == set(LENGTH_BUCKETS)
    assert 400 <= len(df[df["split"] == "test"]) <= 700


@pytest.mark.skipif(not CARD_PATH.exists(), reason="请先运行 python -m src.prepare_data")
def test_data_card_records_caveats() -> None:
    card = json.loads(CARD_PATH.read_text(encoding="utf-8"))
    assert card["split"]["seed"] == 42
    assert card["split"]["ratios"]["train"] == 0.70
    assert card["split"]["stratify_by"] == ["label_id", "length_bucket"]
    assert set(card["length"]["buckets"]) == set(LENGTH_BUCKETS)
    assert card["label_definition"] == {"消极": 0, "中性": 1, "积极": 2}
    assert any("未公开" in issue for issue in card["known_issues"])
    assert any("少数类" in issue for issue in card["known_issues"])


@pytest.mark.skipif(not SPLIT_PATH.exists(), reason="请先运行 python -m src.prepare_data")
def test_split_manifest_matches_prepared_rows() -> None:
    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    df = pd.read_csv(ALL_PATH)
    assert manifest["seed"] == 42
    assert manifest["n_rows"] == len(df)
    assert len(manifest["rows"]) == len(df)
    assert manifest["stratify_by"] == ["label_id", "length_bucket"]
    assert set(manifest["rows"][0]) >= {"row_id", "group_id", "split", "char_len", "length_bucket", "text_sha256"}
    assert {row["row_id"] for row in manifest["rows"]} == set(df["row_id"])
