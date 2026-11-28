"""Create a lightweight M1 progress PPT for group 03.

The final M4 deck will replace the "待补" slides with the four-system results.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "submission" / "课程设计-第03组"
OUT_PPTX = OUT_DIR / "课程设计-第03组-汇报PPT.pptx"
FIG_DIR = REPO_ROOT / "report" / "figures"

BLUE = RGBColor(31, 78, 121)
LIGHT = RGBColor(234, 241, 248)
GRAY = RGBColor(90, 90, 90)
ORANGE = RGBColor(192, 80, 0)


def add_title_bar(slide, title: str) -> None:
    bar = slide.shapes.add_shape(1, 0, 0, Inches(13.333), Inches(0.75))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    tf = bar.text_frame
    tf.clear()
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    run = p.add_run()
    run.text = title
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = RGBColor(255, 255, 255)
    run.font.name = "微软雅黑"


def add_footer(slide, idx: int) -> None:
    box = slide.shapes.add_textbox(Inches(0.5), Inches(7.05), Inches(12.3), Inches(0.3))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    run = p.add_run()
    run.text = f"课程设计-第03组  |  {idx}"
    run.font.size = Pt(10)
    run.font.color.rgb = GRAY
    run.font.name = "微软雅黑"


def add_bullets(slide, items: list[tuple[str, str]], top: float = 1.05, height: float = 5.8) -> None:
    box = slide.shapes.add_textbox(Inches(0.55), Inches(top), Inches(12.2), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.clear()
    first = True
    for title, detail in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(10)
        r1 = p.add_run()
        r1.text = title
        r1.font.size = Pt(19)
        r1.font.bold = True
        r1.font.color.rgb = BLUE
        r1.font.name = "微软雅黑"
        if detail:
            r2 = p.add_run()
            r2.text = "  " + detail
            r2.font.size = Pt(14)
            r2.font.color.rgb = RGBColor(40, 40, 40)
            r2.font.name = "微软雅黑"


def add_image_slide(prs: Presentation, title: str, image: Path, caption: str, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)
    if image.exists():
        slide.shapes.add_picture(str(image), Inches(0.8), Inches(1.0), height=Inches(5.4))
    box = slide.shapes.add_textbox(Inches(0.8), Inches(6.45), Inches(11.8), Inches(0.4))
    p = box.text_frame.paragraphs[0]
    run = p.add_run()
    run.text = caption
    run.font.size = Pt(12)
    run.font.color.rgb = GRAY
    run.font.name = "微软雅黑"
    add_footer(slide, idx)


def add_table_slide(prs: Presentation, title: str, headers: list[str], rows: list[list[str]], idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, title)
    row_h = 0.55
    shape = slide.shapes.add_table(
        len(rows) + 1,
        len(headers),
        Inches(0.65),
        Inches(1.25),
        Inches(12.0),
        Inches(row_h * (len(rows) + 1)),
    )
    table = shape.table
    for r in table.rows:
        r.height = Inches(row_h)
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE
        for p in cell.text_frame.paragraphs:
            p.alignment = PP_ALIGN.CENTER
            for r in p.runs:
                r.font.size = Pt(12)
                r.font.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
                r.font.name = "微软雅黑"
    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if i % 2 == 0 else RGBColor(255, 255, 255)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(11)
                    r.font.name = "微软雅黑"
    add_footer(slide, idx)


def build() -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 cover
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BLUE
    box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.8), Inches(1.5))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "中文金融情感分析"
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = RGBColor(255, 255, 255)
    r.font.name = "微软雅黑"
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.85), Inches(11.8), Inches(0.8))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "CCL 2026 MapFinBen / MapFinSA 中文子集 · 四组对照与消融"
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(230, 240, 250)
    r.font.name = "微软雅黑"
    box = slide.shapes.add_textbox(Inches(0.8), Inches(4.6), Inches(11.8), Inches(1.1))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "第03组  |  6 人小组  |  郑州大学计算机与人工智能学院"
    r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(255, 255, 255)
    r.font.name = "微软雅黑"
    add_footer(slide, 1)

    # 2 task/data
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "任务与数据：先搞清楚“数据是什么”")
    add_bullets(
        slide,
        [
            ("任务", "中文金融文本三分类：消极 / 中性 / 积极（0/1/2）"),
            ("数据", "MapFinSA 是多语种基准；中文只占 17.8%，中文子集是股吧短文本"),
            ("规模", "公开 20,664 条 → 中文 3,688 条 → 去重/冲突清理后 3,675 条"),
            ("分布", "消极 38.12% / 中性 22.37% / 积极 39.51%；中性是少数类，不是多数类"),
            ("长度", "平均约 18 字，最长 65 字；大量 ≤10 字碎片、口语、反讽、股票代码"),
            ("关键", "官方 test 未公开；本地按近重复组分层 70/15/15，test=550，只评一次"),
        ],
    )
    add_footer(slide, 2)

    # 3 data cleaning
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "数据清洗与划分：避免近重复泄漏")
    add_bullets(
        slide,
        [
            ("① 只取 text", "valid 用 answer；不使用 query/conversations，避免提示泄漏"),
            ("② 规范化", "NFKC、控制字符、空白合并；保留标点/表情/股票代码"),
            ("③ 语言过滤", "含汉字且不含假名/希腊字母/韩文；拉丁字母允许（股票代码）"),
            ("④ 标签映射", "消极=0，中性=1，积极=2；valid choices 顺序不固定"),
            ("⑤ 完全重复", "去标点/空白后去重；3 组/7 行“重复但标签冲突”整组删除"),
            ("⑥ 近重复组", "字符 3-gram Jaccard≥0.8 且长度差≤8；整组不跨 split"),
            ("⑦ 划分", "按组分层 70/15/15，seed=42；train 2,574 / dev 551 / test 550"),
        ],
    )
    add_footer(slide, 3)

    # 4 design
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "四组受控对照：只改一个变量")
    add_bullets(
        slide,
        [
            ("① SVM+TF-IDF", "char(1,4) vs word(1,2)；C、class_weight 仅在 dev 上选"),
            ("② BERT-base-chinese+CE", "通用中文预训练基线；12 层 Transformer Encoder"),
            ("③ Mengzi-BERT-base-fin+CE", "同 tokenizer/同 vocab/同结构，只换金融领域预训练权重"),
            ("④ 同③+Focal Loss", "只换损失；γ∈{0.5,1,2}、α∈{None,inverse_freq} 仅在 dev 上调"),
            ("控制", "②③④ 共用同一训练 recipe、同一数据、同一评价脚本；3 seeds 42/43/44"),
            ("防泄漏", "test 在全部调参结束后一次性评估，并由 TEST_LOCK 记录"),
        ],
    )
    add_footer(slide, 4)

    # 5 current results
    add_table_slide(
        prs,
        "M1 当前结果：SVM dev 基线",
        ["seed", "Macro-F1", "Weighted-F1", "Accuracy", "中性 Recall", "中性 F1"],
        [
            ["42", "0.5502", "0.6050", "0.6461", "0.1393", "0.2252"],
            ["43", "0.5646", "0.6174", "0.6570", "0.1557", "0.2517"],
            ["44", "0.5558", "0.6110", "0.6534", "0.1393", "0.2282"],
        ],
        5,
    )

    # 6 confusion matrix
    add_image_slide(
        prs,
        "SVM 的关键错误：中性类被推向两极",
        FIG_DIR / "03_svm_dev_confusion_matrix.png",
        "seed 42：中性 122 条中仅 17 条正确；58 条→消极，47 条→积极。Macro-F1 主要被中性类拖低。",
        6,
    )

    # 7 data distribution
    add_image_slide(
        prs,
        "数据分布：train/dev/test 分层一致",
        FIG_DIR / "01_dataset_class_distribution.png",
        "train 2,574 / dev 551 / test 550；每个 split 的三类比例接近，便于受控比较。",
        7,
    )

    # 8 next steps
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "下一步：M2 训练，M3 才碰 test")
    add_bullets(
        slide,
        [
            ("M2", "BERT-base / FinBERT / Focal 的共享 recipe + 3 seeds；只读 train/dev"),
            ("评测", "Macro-F1 为主；Weighted-F1、Accuracy、per-class、混淆矩阵、MCC、bootstrap CI、McNemar"),
            ("M3", "全部调参冻结后一次性评估本地 test=550；写 TEST_LOCK；产出预测/指标/错例"),
            ("M4", "一键图表、小组报告、6 份个人论文模板、Gradio Demo、提交包与 PPT"),
            ("当前边界", "表 5 的 Transformer 结果仍标记“待补”，不填推测数字"),
        ],
    )
    add_footer(slide, 8)

    # 9 thanks
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = BLUE
    box = slide.shapes.add_textbox(Inches(0.8), Inches(2.5), Inches(11.8), Inches(1.2))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "谢谢，欢迎提问"
    r.font.size = Pt(40)
    r.font.bold = True
    r.font.color.rgb = RGBColor(255, 255, 255)
    r.font.name = "微软雅黑"
    box = slide.shapes.add_textbox(Inches(0.8), Inches(4.0), Inches(11.8), Inches(0.8))
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "课程设计-第03组  |  中文金融情感分析"
    r.font.size = Pt(18)
    r.font.color.rgb = RGBColor(230, 240, 250)
    r.font.name = "微软雅黑"
    add_footer(slide, 9)

    return prs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = build()
    prs.save(OUT_PPTX)
    print(f"wrote {OUT_PPTX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
