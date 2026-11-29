# -*- coding: utf-8 -*-
# 本文件：按课程要求组装“课程设计-第03组”提交包。
# 运行：python scripts/make_submission.py
# 说明：源代码、结果、PPT 和成员贡献记录都会复制到 submission/课程设计-第03组。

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

# 提交包只放运行项目需要的脚本；论文/PPT/贡献记录生成脚本留在仓库 scripts/
SUBMISSION_SCRIPTS = [
    "check_env.py",
    "prepare_data.py",
    "train_svm.py",
    "make_figures.py",
]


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
    for script in SUBMISSION_SCRIPTS:
        copy_file(f"scripts/{script}", f"scripts/{script}")
    # tests 只留在 Git 仓库做开发自检，不放进课程提交包

    # 结果只复制指标、预测、图和日志，模型权重复制时排除
    copy_tree("results")
    if (REPO_ROOT / "report" / "figures").exists():
        copy_tree("report/figures", "results/figures")
    if (REPO_ROOT / "report" / "tables").exists():
        copy_tree("report/tables", "results/tables")

    # 根目录的 PPT 和 XLSX 已生成，这里只检查是否存在
    for name in ["课程设计-第03组-汇报PPT.pptx", "课程设计-第03组-成员贡献记录.xlsx"]:
        p = DEST / name
        print(f"[{'ok' if p.exists() else 'missing'}] {p.relative_to(DEST)}")

    print(f"submission ready: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
