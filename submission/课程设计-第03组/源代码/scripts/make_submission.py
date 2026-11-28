"""Assemble the course submission folder in the required structure.

Run at M4 after the final results exist:
    python scripts/make_submission.py

The generated package is:
    课程设计-第03组/
      源代码/{README.md,requirements.txt,data/,src/,configs/,results/,scripts/,tests/}
      课程设计-第03组-汇报PPT.pptx
      课程设计-第03组-成员贡献记录.xlsx
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEST = REPO_ROOT / "submission" / "课程设计-第03组"
SRC = DEST / "源代码"
IGNORE = shutil.ignore_patterns(
    "__pycache__", "*.py[cod]", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "*.joblib", "*.pt", "*.pth", "*.bin", "*.safetensors",
    "checkpoint*", "checkpoints", "trainer_state.json",
)


def copy_file(rel: str, dst_rel: str | None = None) -> None:
    src = REPO_ROOT / rel
    if not src.exists():
        print(f"[skip] missing {src}")
        return
    dst = SRC / (dst_rel or rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"[copy] {rel} -> {dst.relative_to(DEST)}")


def copy_tree(rel: str, dst_rel: str | None = None) -> None:
    src = REPO_ROOT / rel
    if not src.exists():
        print(f"[skip] missing {src}")
        return
    dst = SRC / (dst_rel or rel)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=IGNORE)
    print(f"[tree] {rel} -> {dst.relative_to(DEST)}")


def main() -> int:
    if not DEST.exists():
        print(f"missing {DEST}; create the group folder first")
        return 1
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True, exist_ok=True)

    copy_file("README.md")
    copy_file("requirements.txt")
    copy_file("data/README.md")
    copy_file("data/download.py")
    copy_file("data/data_card.md")
    copy_file("data/data_card.json")
    copy_file("data/splits/zh_group_split_seed42.json")
    copy_file("data/splits/zh_group_split_seed42.csv")

    copy_tree("src")
    copy_tree("configs")
    copy_tree("scripts")
    copy_tree("tests")

    # Results: metrics, predictions, figures, logs; model weights are excluded.
    copy_tree("results")
    if (REPO_ROOT / "report" / "figures").exists():
        copy_tree("report/figures", "results/figures")
    if (REPO_ROOT / "report" / "tables").exists():
        copy_tree("report/tables", "results/tables")

    # Root-level deliverables are already in DEST; verify them.
    for name in ["课程设计-第03组-汇报PPT.pptx", "课程设计-第03组-成员贡献记录.xlsx"]:
        p = DEST / name
        print(f"[{'ok' if p.exists() else 'missing'}] {p.relative_to(DEST)}")

    print(f"submission ready: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
