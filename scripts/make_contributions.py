"""配套 · 命令行入口
文件：scripts/make_contributions.py

生成 5 人小组的成员分工与贡献记录 Excel。按流水线分工：数据与预处理、SVM、BERT、
FinBERT+Focal、评测与文档，每人一个可独立验收的模块。

用法：
  python scripts/make_contributions.py

输出（submission/课程设计-第03组/ 下）：
  课程设计-第03组-成员贡献记录.xlsx。
"""

from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "submission" / "课程设计-第03组"
OUT_XLSX = OUT_DIR / "课程设计-第03组-成员贡献记录.xlsx"

TITLE = "课程设计-第03组  成员分工与贡献（5 人）"
SUBTITLE = "题目：中文金融情感分析（CCL 2026 MapFinBen / MapFinSA 中文子集）"
HEADERS = ["序号", "成员", "学号", "分工", "主要工作", "可核验产出", "工作量占比", "个人论文侧重"]

ROWS = [
    ["1", "张晴", "202315000843", "数据与预处理",
     "数据下载与校验；中文过滤、标签映射；长度分桶（短≤10/中11–20/长≥21）；完全重复与近重复分组；按类别×长度桶做 70/15/15 划分；数据卡与统计表。",
     "src/preprocess.py；src/prepare_data.py；data/data_card.md；data/splits/zh_group_split_seed42.json；长度分桶统计表。",
     0.22, "数据来源、清洗、长度分层与划分"],
    ["2", "刘欣然", "202315000822", "SVM 基线",
     "char/word TF-IDF 特征比较；LinearSVC 与概率校准；C、class_weight 的 dev 调参；3 seeds；SVM 混淆矩阵与中性类错误分析。",
     "src/train_svm.py；configs/svm.yaml；results/svm/tuning_seed42/；results/svm/seed42-44/；SVM 小节初稿。",
     0.14, "SVM、TF-IDF、概率校准与基线错例"],
    ["3", "赵佩瑶", "202315000847", "BERT-base",
     "共享训练 recipe 的实现与冻结；bert-base-chinese 的 Trainer 训练、早停、3 seeds；loss 曲线与 BERT 错例。",
     "src/train_transformer.py；configs/bert_ce.yaml；results/bert_ce/seed42-44/；results/recipe.json；loss 曲线与指标表。",
     0.18, "BERT 结构、微调流程与通用预训练基线"],
    ["4", "赵晓萱", "202315000848", "FinBERT + Focal Loss",
     "Mengzi-BERT-base-fin 的加载与受控替换；确认 tokenizer/vocab/结构一致；FinBERT vs BERT 的领域增益分析；多分类 Focal Loss 实现；γ/α 的 dev 搜索；CE vs Focal 消融与中性类分析。",
     "configs/finbert_ce.yaml；configs/finbert_focal.yaml；src/losses.py；results/finbert_ce/seed42-44/；results/finbert_focal/seed42-44/；focal_recipe.json；消融表。",
     0.24, "FinBERT 领域预训练与 Focal Loss 消融"],
    ["5", "席世佳", "202315000835", "评测 / 可视化 / Demo / 文档",
     "统一指标、bootstrap 置信区间、McNemar 检验；test 锁定与一次性评估；一键图表；Gradio 单文件 Demo；小组报告、课程论文、PPT 与提交包。",
     "src/metrics.py；src/evaluate_test.py；src/make_figures.py；demo.py；report/课程设计报告.md；汇报 PPT；提交包。",
     0.22, "评测体系、统计检验、系统与复现"],
]


def style_sheet(ws, title: str, subtitle: str, headers: list[str], rows: list[list]) -> None:
    ws.sheet_view.showGridLines = False
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    c = ws.cell(row=1, column=1, value=title)
    c.font = Font(name="微软雅黑", size=16, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="1F4E79")
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(headers))
    c = ws.cell(row=2, column=1, value=subtitle)
    c.font = Font(name="微软雅黑", size=10, color="333333")
    c.alignment = Alignment(horizontal="left", vertical="center")
    ws.row_dimensions[2].height = 24

    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(name="微软雅黑", size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2E75B6")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = Border(*([Side(style="thin", color="FFFFFF")] * 4))
    ws.row_dimensions[3].height = 30

    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for i, row in enumerate(rows, start=4):
        for j, value in enumerate(row, start=1):
            c = ws.cell(row=i, column=j, value=value)
            c.font = Font(name="微软雅黑", size=9, color="222222")
            c.alignment = Alignment(horizontal="left" if j in (4, 5, 6, 8) else "center",
                                    vertical="center", wrap_text=True)
            c.border = border
            if i % 2 == 0:
                c.fill = PatternFill("solid", fgColor="EAF1F8")
        ws.row_dimensions[i].height = 86

    r = 4 + len(rows)
    ws.cell(row=r, column=1, value="合计").font = Font(name="微软雅黑", size=10, bold=True)
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=6)
    c = ws.cell(row=r, column=1)
    c.alignment = Alignment(horizontal="center", vertical="center")
    c.fill = PatternFill("solid", fgColor="D9E2F3")
    c.border = border
    c = ws.cell(row=r, column=7, value=f"=SUM(G4:G{3 + len(rows)})")
    c.font = Font(name="微软雅黑", size=10, bold=True, color="C00000")
    c.number_format = "0%"
    c.alignment = Alignment(horizontal="center", vertical="center")
    c.fill = PatternFill("solid", fgColor="FFF2CC")
    c.border = border
    c = ws.cell(row=r, column=8, value="必须为 100%")
    c.font = Font(name="微软雅黑", size=9, color="C00000")
    c.alignment = Alignment(horizontal="center", vertical="center")
    c.border = border

    widths = [6, 14, 12, 22, 56, 50, 12, 28]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A4"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)
    ws = wb.create_sheet("分工方案")
    style_sheet(ws, TITLE, SUBTITLE, HEADERS, ROWS)
    wb.save(OUT_XLSX)
    print(f"wrote {OUT_XLSX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
