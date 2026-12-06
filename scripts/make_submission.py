"""配套 · 命令行入口
文件：scripts/make_submission.py

按课程要求组装“课程设计-第03组”提交包：复制源代码、配置、结果（不含模型权重）、PPT、成员贡献记录到提交包目录。
与 scripts/make_ppt.py、scripts/make_contributions.py 生成的产物配合；不包含 scripts/、tests/ 和模型权重。

用法：
  python scripts/make_submission.py

输出（submission/课程设计-第03组/ 下）：
  课程设计-第03组-汇报PPT.pptx、课程设计-第03组-成员贡献记录.xlsx、源代码/（含 README、requirements、demo.py、data、src、configs、results；不含模型权重）。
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
    "model", "checkpoint*", "checkpoints", "trainer_state.json",
)

# 运行代码都在 src/；论文、PPT、贡献记录生成脚本只留在仓库 scripts/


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
    copy_file("demo.py")
    copy_file("data/README.md")
    copy_file("data/data_card.md")
    copy_file("data/data_card.json")
    copy_file("data/splits/zh_group_split_seed42.json")
    copy_file("data/splits/zh_group_split_seed42.csv")

    copy_tree("src")
    copy_tree("configs")
    # tests 和 scripts 只留在 Git 仓库做开发自检，不放进课程提交包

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

    # 个人论文成品（DOCX + PDF）放到提交包根目录，方便按人收取
    papers_src = REPO_ROOT / "report" / "individual_papers" / "成品"
    if papers_src.exists():
        papers_dst = DEST / "个人论文"
        if papers_dst.exists():
            shutil.rmtree(papers_dst)
        papers_dst.mkdir(parents=True, exist_ok=True)
        for suffix in ("*.docx", "*.pdf"):
            for path in sorted(papers_src.glob(suffix)):
                shutil.copy2(path, papers_dst / path.name)
        print(f"[copy] 个人论文 -> {papers_dst.relative_to(DEST)}")

    print(f"submission ready: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
