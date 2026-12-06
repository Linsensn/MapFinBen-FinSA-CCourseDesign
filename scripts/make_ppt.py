"""配套 · 命令行入口
文件：scripts/make_ppt.py

生成第03组最终汇报 PPT，把长度分层数据划分和四组 test 结果做成表格与图表插入幻灯片。
与 report/figures/ 下的图片及 results/ 下的真实指标配合；本文件不做模型训练。

用法：
  python scripts/make_ppt.py

输出（submission/课程设计-第03组/ 下）：
  课程设计-第03组-汇报PPT.pptx。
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

    # 第 1 页：封面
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
    r.text = "第03组  |  5 人小组  |  郑州大学计算机与人工智能学院"
    r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(255, 255, 255)
    r.font.name = "微软雅黑"
    add_footer(slide, 1)

    # 第 2 页：任务与数据
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "任务与数据：先搞清楚“数据是什么”")
    add_bullets(
        slide,
        [
            ("任务", "中文金融文本三分类：消极 / 中性 / 积极（0/1/2）"),
            ("数据", "MapFinSA 是多语种基准；中文只占 17.8%，中文子集是股吧短文本"),
            ("规模", "公开 20,664 条 → 中文 3,688 条 → 去重/冲突清理后 3,675 条"),
            ("分布", "消极 38.12% / 中性 22.37% / 积极 39.51%；中性是少数类，不是多数类"),
            ("长度", "短≤10 / 中11–20 / 长≥21 字；三个 split 比例约 28.8%/36.8%/34.4%"),
            ("关键", "官方 test 未公开；本地按“类别 × 长度桶”分层 70/15/15，test=547，只评一次"),
        ],
    )
    add_footer(slide, 2)

    # 第 3 页：数据清洗与划分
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
            ("⑦ 长度分桶", "短≤10 / 中11–20 / 长≥21；组内长度取中位长度"),
            ("⑧ 划分", "类别 × 长度桶内按组 70/15/15；train 2,578 / dev 550 / test 547"),
        ],
    )
    add_footer(slide, 3)

    # 第 4 页：四组实验设计
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "四组受控对照：只改一个变量")
    add_bullets(
        slide,
        [
            ("① SVM+TF-IDF", "char(1,4) vs word(1,2)；C、class_weight 仅在 dev 上选"),
            ("② BERT-base-chinese+CE", "通用中文预训练基线；12 层 Transformer Encoder"),
            ("③ Mengzi-BERT-base-fin+CE", "同 tokenizer/同 vocab/同结构，只换金融领域预训练权重"),
            ("④ 同③+Focal Loss", "只换损失；γ∈{0.5,1,2}、α∈{None,inverse_freq} 仅在 dev 上调，选中 γ=1.0"),
            ("控制", "②③④ 共用同一训练 recipe、同一数据、同一评价脚本；3 seeds 42/43/44"),
            ("防泄漏", "test 在全部调参结束后一次性评估，并由 TEST_LOCK 记录"),
        ],
    )
    add_footer(slide, 4)

    # 第 5 页：四组最终结果
    add_table_slide(
        prs,
        "最终结果：四组 test Macro-F1（3 seeds）",
        ["组", "Macro-F1", "Weighted-F1", "Accuracy", "中性 F1"],
        [
            ["① SVM", "0.509±0.003", "0.565", "0.609", "0.168"],
            ["② BERT", "0.558±0.016", "0.600", "0.611", "0.305"],
            ["③ FinBERT", "0.570±0.020", "0.614", "0.623", "0.306"],
            ["④ FinBERT+Focal", "0.574±0.008", "0.613", "0.621", "0.339"],
        ],
        5,
    )

    # 第 6 页：test Macro-F1
    add_image_slide(
        prs,
        "四组 test Macro-F1：FinBERT 显著优于 BERT，Focal 边际提升",
        FIG_DIR / "07_test_macro_f1.png",
        "SVM 0.509 → BERT 0.558 → FinBERT 0.570 → Focal 0.574；②vs③ p=0.0346，③vs④ p=0.396。",
        6,
    )

    # 第 7 页：四组混淆矩阵
    add_image_slide(
        prs,
        "四组 test 混淆矩阵：中性类仍是主要难点",
        FIG_DIR / "09_test_confusion_matrices.png",
        "SVM 几乎把中性推向两极；BERT/FinBERT 明显改善；Focal 进一步提升中性召回，但仍有不少中性被判成消极/积极。",
        7,
    )

    # 第 8 页：五人分工
    add_table_slide(
        prs,
        "五人分工：每人一个可独立验收的模块",
        ["成员", "分工", "占比"],
        [
            ["赵佩瑶", "数据与预处理", "22%"],
            ["刘欣然", "SVM 基线", "14%"],
            ["赵佩瑶", "BERT-base", "18%"],
            ["赵晓萱", "FinBERT + Focal Loss", "24%"],
            ["赵佩瑶", "评测 / 可视化 / Demo / 文档", "22%"],
        ],
        8,
    )

    # 第 9 页：调参与稳定性
    add_image_slide(
        prs,
        "调参与稳定性：先在 dev 上选，再冻结 recipe",
        FIG_DIR / "15_svm_tuning_heatmap.png",
        "SVM 比较 char/word、C 与 class_weight；BERT 比较学习率后固定 5e-5、4 epochs，FinBERT/Focal 共用同一 recipe。",
        9,
    )

    # 第 10 页：中性类误判
    add_image_slide(
        prs,
        "中性类被误判的方向：Focal 保留最多，但仍未解决",
        FIG_DIR / "22_neutral_error_breakdown.png",
        "SVM 几乎把中性推向两极；BERT/FinBERT 把更多中性留在中性；Focal 的中性保留比例最高，但仍有约三分之二被误判。",
        10,
    )

    # 第 11 页：结论与局限
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_title_bar(slide, "结论与局限")
    add_bullets(
        slide,
        [
            ("结论", "四组 test Macro-F1：0.509 / 0.558 / 0.570 / 0.574；Focal 对中性类最有效"),
            ("机制", "BERT 提供上下文，FinBERT 带来显著领域增益，Focal 把中性 F1 从 0.306 提到 0.339"),
            ("统计", "McNemar p=0.0346（②vs③，显著）、0.396（③vs④，不显著）"),
            ("局限", "本地 test 仅 547 条；中文子集是股吧短文本；标签噪声和近重复仍存在"),
            ("后续", "扩大评估集/交叉验证、更多 seed、类别重采样、阈值调整、领域继续预训练"),
        ],
    )
    add_footer(slide, 11)

    # 第 12 页：致谢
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
    add_footer(slide, 12)

    return prs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = build()
    prs.save(OUT_PPTX)
    print(f"wrote {OUT_PPTX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
