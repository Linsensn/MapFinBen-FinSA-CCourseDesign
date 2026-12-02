"""配套 · 命令行入口
文件：scripts/make_contributions.py

生成 6 人小组的成员贡献记录 Excel，包含推荐流水线方案和两套备选分工方案。
本文件只生成贡献记录，不涉及模型或数据处理。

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

TITLE = "课程设计-第03组  成员贡献记录"
SUBTITLE = "题目：中文金融情感分析（CCL 2026 MapFinBen / MapFinSA 中文子集）"

HEADERS = ["序号", "成员", "学号", "角色", "主要工作", "可核验产出", "工作量占比", "个人论文侧重"]

SCHEME_1 = [
    ["1", "成员A（待填）", "待填", "组长 / 数据与预处理",
     "项目统筹；数据下载与校验；中文脚本过滤、标签映射、完全重复与近重复组划分；数据卡与 split 清单；协调各模块接口。",
     "data/download.py；src/prepare_data.py；data/data_card.md；data/splits/zh_group_split_seed42.json；长度分桶统计表。",
     0.18, "数据集介绍、统计分析、预处理与划分"],
    ["2", "成员B（待填）", "待填", "SVM 基线",
     "char/word TF-IDF 特征比较；LinearSVC 与概率校准；C、class_weight 的 dev 调参；SVM 混淆矩阵与中性类错误分析。",
     "src/train_svm.py；configs/svm.yaml；results/svm/tuning_seed42/；results/svm/seed42/；SVM 小节初稿。",
     0.16, "SVM、TF-IDF、校准与基线错例"],
    ["3", "成员C（待填）", "待填", "BERT-base 实验",
     "共享训练 recipe 的实现与冻结；bert-base-chinese 的 Trainer 训练、早停、3 seeds；loss 曲线与 BERT 错例。",
     "src/train_transformer.py；configs/bert_ce.yaml；results/bert_ce/seed42-44/；loss 曲线与指标表。",
     0.17, "BERT 结构、微调流程与通用预训练基线"],
    ["4", "成员D（待填）", "待填", "FinBERT / 领域预训练",
     "Mengzi-BERT-base-fin 的加载与受控替换；确认 tokenizer/vocab/结构一致；FinBERT vs BERT 的领域增益分析。",
     "configs/finbert_ce.yaml；results/finbert_ce/seed42-44/；模型对照表；FinBERT 小节初稿。",
     0.17, "FinBERT、领域预训练与受控变量"],
    ["5", "成员E（待填）", "待填", "Focal Loss / 消融",
     "多分类 Focal Loss 实现与数值检查；gamma/alpha 的 dev 搜索；per-class F1、中性类召回与难例分析。",
     "src/losses.py；configs/finbert_focal.yaml；results/finbert_focal/seed42-44/；消融表与 Focal 小节。",
     0.16, "Focal Loss 公式、γ/α 与消融分析"],
    ["6", "成员F（待填）", "待填", "评测 / 可视化 / Demo / 报告",
     "统一指标、bootstrap CI、McNemar；一键图表；Gradio 单文件 Demo；小组报告整合、PPT 与提交包。",
     "src/metrics.py；src/make_figures.py；demo.py；report/课程设计报告.md；汇报 PPT；提交包。",
     0.16, "评测体系、统计检验、系统与复现"],
]

SCHEME_2 = [
    ["1", "成员A（待填）", "待填", "数据与预处理",
     "数据下载/校验、中文过滤、去重/近重复组、划分、数据卡；为全组冻结 split。",
     "data/ 与 data_card；split 清单；数据统计图。", 0.12, "数据与预处理"],
    ["2", "成员B（待填）", "待填", "SVM 基线",
     "TF-IDF/SVM、概率校准、dev 调参、SVM 错例。",
     "SVM 代码/配置/结果；SVM 小节。", 0.18, "SVM 基线"],
    ["3", "成员C（待填）", "待填", "BERT-base",
     "BERT 训练 recipe、3 seeds、loss 曲线、BERT 错例。",
     "BERT 代码/配置/结果；BERT 小节。", 0.18, "BERT-base"],
    ["4", "成员D（待填）", "待填", "FinBERT",
     "Mengzi-fin 加载、受控对照、领域增益分析。",
     "FinBERT 代码/配置/结果；FinBERT 小节。", 0.18, "FinBERT"],
    ["5", "成员E（待填）", "待填", "Focal Loss",
     "Focal Loss 实现、γ/α 调参、per-class 分析。",
     "损失代码/配置/结果；Focal 小节。", 0.17, "Focal Loss"],
    ["6", "成员F（待填）", "待填", "评测/复现/报告",
     "指标、CI、McNemar、图表、Demo、报告与 PPT。",
     "指标脚本、图表、Demo、报告/PPT。", 0.17, "评测与系统"],
]

SCHEME_3 = [
    ["1", "成员A（待填）", "待填", "数据 + SVM",
     "数据清洗/划分 + SVM 基线 + 数据卡；作为传统方法 owner。",
     "数据脚本/数据卡；SVM 代码/结果。", 0.16, "数据与 SVM"],
    ["2", "成员B（待填）", "待填", "BERT 模型 owner",
     "BERT-base 训练、3 seeds、loss 曲线、错误分析。",
     "BERT 代码/配置/结果。", 0.18, "BERT"],
    ["3", "成员C（待填）", "待填", "FinBERT 模型 owner",
     "Mengzi-fin 训练、受控对照、领域分析。",
     "FinBERT 代码/配置/结果。", 0.18, "FinBERT"],
    ["4", "成员D（待填）", "待填", "Focal Loss owner",
     "Focal Loss 实现、γ/α 调参、消融分析。",
     "Focal 代码/配置/结果。", 0.18, "Focal Loss"],
    ["5", "成员E（待填）", "待填", "评测/复现 owner",
     "统一指标、CI/McNemar、test lock、复现实验。",
     "指标/复现脚本；结果核验记录。", 0.15, "评测与复现"],
    ["6", "成员F（待填）", "待填", "报告/PPT/Demo/整合",
     "小组报告、PPT、Gradio、提交包与答辩整合。",
     "报告/PPT/Demo/提交包。", 0.15, "系统与报告"],
]

NOTES = [
    ("推荐方案", "推荐方案一（按流水线分工）：每人一个可独立验收的模块，且都能对应到论文的一节；组长同时负责数据与接口，避免“只写报告不碰代码”。"),
    ("方案二", "按实验组分工：数据、SVM、BERT、FinBERT、Focal、评测/报告各一人；适合 6 人都能参与训练与结果分析。"),
    ("方案三", "主实验 + 报告双轨：4 个模型 owner + 评测/复现 + 报告/PPT/Demo；适合时间紧、需要快速产出最终提交包的组。"),
    ("填写要求", "把“成员A-F（待填）”替换为真实姓名和学号；工作量占比可按实际调整，但总和必须为 100%。"),
    ("答辩要求", "每名成员必须能说明自己模块的代码、配置、结果和错误案例；不能只挂名。"),
    ("个人论文", "每名成员围绕自己的模块写个人论文，使用同一数据划分和同一组指标；个人贡献要与本表一致。"),
    ("提交结构", "课程设计-第03组/源代码/{README.md,requirements.txt,data/README.md,src,configs,results}；根目录放汇报PPT和本XLSX。"),
]


def style_sheet(ws, title: str, subtitle: str, headers: list[str], rows: list[list], total_row: bool = True) -> None:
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
        ws.row_dimensions[i].height = 62

    if total_row:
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

    widths = [6, 14, 12, 20, 52, 46, 12, 28]
    for j, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = "A4"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.sheet_properties.pageSetUpPr.fitToPage = True


def add_notes(wb: Workbook) -> None:
    ws = wb.create_sheet("方案对比与填写说明")
    ws.sheet_view.showGridLines = False
    ws.merge_cells("A1:D1")
    c = ws["A1"]
    c.value = "三套六人分工方案对比与填写说明"
    c.font = Font(name="微软雅黑", size=16, bold=True, color="FFFFFF")
    c.fill = PatternFill("solid", fgColor="1F4E79")
    c.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    headers = ["方案", "核心思路", "优点", "风险/注意"]
    for j, h in enumerate(headers, start=1):
        c = ws.cell(row=3, column=j, value=h)
        c.font = Font(name="微软雅黑", size=10, bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="2E75B6")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border = Border(*([Side(style="thin", color="FFFFFF")] * 4))

    rows = [
        ["方案一（推荐）", "按数据→模型→评测→系统/报告的流水线分工，每人一个模块 owner",
         "职责最清晰，代码/结果/论文一节一一对应；适合 6 人都有明确产出",
         "组长需要额外做接口与进度协调；数据 owner 要尽早冻结 split"],
        ["方案二", "按实验组分工：数据、SVM、BERT、FinBERT、Focal、评测/报告",
         "与四组实验自然对应；每个人都能深入一个模型",
         "数据与 SVM 分开后，接口要对齐；报告 owner 压力较大"],
        ["方案三", "主实验 + 报告双轨：4 个模型 owner + 评测/复现 + 报告/PPT/Demo",
         "适合 deadline 前快速收口；模型 owner 责任明确",
         "数据/清洗可能被弱化；报告 owner 需要较早介入"],
    ]
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for i, row in enumerate(rows, start=4):
        for j, value in enumerate(row, start=1):
            c = ws.cell(row=i, column=j, value=value)
            c.font = Font(name="微软雅黑", size=9)
            c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            c.border = border
        ws.row_dimensions[i].height = 62

    r = 9
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=4)
    c = ws.cell(row=r, column=1, value="填写与答辩要求")
    c.font = Font(name="微软雅黑", size=11, bold=True, color="1F4E79")
    for i, (k, v) in enumerate(NOTES, start=r + 1):
        ws.cell(row=i, column=1, value=k).font = Font(name="微软雅黑", size=9, bold=True)
        ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=4)
        c = ws.cell(row=i, column=2, value=v)
        c.font = Font(name="微软雅黑", size=9)
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws.row_dimensions[i].height = 34

    ws.column_dimensions["A"].width = 20
    ws.column_dimensions["B"].width = 48
    ws.column_dimensions["C"].width = 42
    ws.column_dimensions["D"].width = 42
    ws.freeze_panes = "A4"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)

    ws = wb.create_sheet("推荐方案（流水线）")
    style_sheet(ws, TITLE + "（推荐方案：按流水线分工）", SUBTITLE, HEADERS, SCHEME_1)

    ws = wb.create_sheet("方案二（按实验组）")
    style_sheet(ws, TITLE + "（方案二：按实验组分工）", SUBTITLE, HEADERS, SCHEME_2)

    ws = wb.create_sheet("方案三（主实验+报告）")
    style_sheet(ws, TITLE + "（方案三：主实验 + 报告双轨）", SUBTITLE, HEADERS, SCHEME_3)

    add_notes(wb)
    wb.save(OUT_XLSX)
    print(f"wrote {OUT_XLSX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
