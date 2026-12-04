"""配套 · 命令行入口
文件：scripts/make_paper_docx.py

按期刊模板版式生成课程论文初稿（DOCX），把数据划分、SVM/BERT/FinBERT/Focal 实验结果和 test 评估数字写入正文与表格。
与 results/ 下的真实指标配合；生成后可转为 PDF 供提交。

用法：
  python scripts/make_paper_docx.py

输出（report/ 下）：
  202315000822-刘欣然-课程论文-初稿.docx（以及复制的最终版 .docx/.pdf）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

FIG_DIR = REPO_ROOT / "report" / "figures"
OUT_DIR = REPO_ROOT / "report"
OUT_DOCX = OUT_DIR / "202315000822-刘欣然-课程论文-初稿.docx"
SVM_METRICS = REPO_ROOT / "results" / "svm" / "seed42" / "metrics_dev.json"
SVM_SUMMARY = REPO_ROOT / "results" / "svm" / "summary_dev.csv"

# ---------------------------------------------------------------------------
# 排版辅助函数
# ---------------------------------------------------------------------------


def set_run_font(run, size: float = 10.5, bold: bool = False, east: str = "宋体", ascii_font: str = "Times New Roman") -> None:
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)


def add_paragraph(doc: Document, text: str, size: float = 10.5, bold: bool = False,
                  east: str = "宋体", align=WD_ALIGN_PARAGRAPH.JUSTIFY,
                  indent: bool = True, space_after: float = 3.0, line: float = 1.3):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Cm(0.74)
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, east=east)
    return p


def add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, size=12, bold=True, east="黑体")


def add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, size=10.5, bold=True, east="黑体")


def add_formula(doc: Document, text: str, number: str | None = None) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_run_font(run, size=10, east="Cambria Math", ascii_font="Cambria Math")
    if number:
        run2 = p.add_run(f"    ({number})")
        set_run_font(run2, size=10, east="宋体")


def add_caption(doc: Document, text: str, bold: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(text)
    set_run_font(run, size=9, bold=bold, east="宋体")


def shade_cell(cell, fill: str = "E7E6E6") -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def add_table(doc: Document, headers: list[str], rows: list[list[str]], font_size: float = 8.5) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    hdr = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(str(text))
        set_run_font(run, size=font_size, bold=True, east="黑体")
        shade_cell(hdr[i])
    for row in rows:
        cells = table.add_row().cells
        for i, text in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(text))
            set_run_font(run, size=font_size, east="宋体")


def add_figure(doc: Document, image: Path, caption: str, width_cm: float = 7.7) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.add_picture(str(image), width=Cm(width_cm))
    add_caption(doc, caption)


def set_two_columns(section) -> None:
    sectPr = section._sectPr
    cols = sectPr.xpath("./w:cols")
    if cols:
        col = cols[0]
    else:
        col = OxmlElement("w:cols")
        sectPr.append(col)
    col.set(qn("w:num"), "2")
    col.set(qn("w:space"), "425")


def load_metrics() -> dict:
    if SVM_METRICS.exists():
        return json.loads(SVM_METRICS.read_text(encoding="utf-8"))
    return {}


def build_doc() -> Document:
    metrics = load_metrics()
    doc = Document()
    doc.core_properties.title = "基于领域预训练与Focal Loss的中文金融情感分析"
    doc.core_properties.author = "刘欣然"
    doc.core_properties.subject = "自然语言处理课程设计（选题16）"

    # 页面按模板设置：A4、左右页边距不同
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.3)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(1.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    # ------------------------------ 题目和摘要 ------------------------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("基于领域预训练与Focal Loss的中文金融情感分析")
    set_run_font(run, size=20, bold=True, east="黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("——以 MapFinSA 股吧短文本为例")
    set_run_font(run, size=13, bold=True, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("刘欣然")
    set_run_font(run, size=11, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run("（郑州大学 计算机与人工智能学院，计算机1班，河南 郑州 450001）")
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("学号：202315000822    指导教师：周丽娟")
    set_run_font(run, size=9, east="宋体")

    abstract = (
        "针对中文金融情感分析中文本短、口语化强、类别不平衡和标注噪声等问题，"
        "本文基于 CCL 2026 MapFinBen/MapFinSA 中文子集开展三分类研究。"
        "首先对多语种原始数据进行脚本过滤、标签规范化、长度分桶、完全重复与近重复组划分，"
        "得到 3,675 条中文股吧短文本，并在“类别 × 长度桶”的每个单元格内按近重复组构造 train/dev/test。"
        "然后设计 SVM+TF-IDF、BERT-base-chinese、Mengzi-BERT-base-fin 和 Focal Loss "
        "四组受控对照实验，统一数据划分和评价指标，以 Macro-F1 为首要指标。"
        "SVM 的 dev Macro-F1 为 0.543±0.004；最终 test 上，四组 Macro-F1 分别为 "
        "0.509±0.003、0.558±0.016、0.570±0.020、0.574±0.008。"
        "FinBERT 相对 BERT 的增益达到 McNemar 显著（p=0.0346）；Focal Loss 将中性 F1 "
        "从 0.306 提升到 0.339，但整体增益不显著（p=0.396）。"
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("摘  要：")
    set_run_font(run, size=9, bold=True, east="黑体")
    run = p.add_run(abstract)
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("关键词：")
    set_run_font(run, size=9, bold=True, east="黑体")
    run = p.add_run("中文金融情感分析；MapFinSA；SVM；BERT；FinBERT；Focal Loss")
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("中图分类号：TP391    文献标志码：A")
    set_run_font(run, size=9, east="宋体")

    # 正文用模板的双栏版式
    body_section = doc.add_section(WD_SECTION.CONTINUOUS)
    set_two_columns(body_section)

    # ------------------------------ 1 引言 ------------------------------
    add_h1(doc, "1  引言")
    add_paragraph(
        doc,
        "金融文本情感分析旨在判断新闻、公告、研报或投资者评论所表达的情感倾向，"
        "是金融舆情监测、量化交易信号构建和投资者情绪研究的基础任务。"
        "与通用情感分析相比，金融文本的情感往往依赖收益、利率、监管、行业景气等专业语境，"
        "同一句话在“业绩预增”和“利好出尽”两种语境下可能具有相反含义，因此需要领域知识与上下文建模。",
    )
    add_paragraph(
        doc,
        "中文金融文本还呈现出两个突出特点。其一是文本形态高度异质：既有较长的年报和研报，"
        "也有股吧、雪球等平台上的极短评论；后者常含口语、反讽、股票代码、表情和错别字，"
        "长度往往不足 20 字。其二是类别分布和标注质量不稳定：投资者情绪中的“中性”边界模糊，"
        "短文本又缺乏足够上下文，导致人工标注一致性下降。若直接套用通用情感分类模型，"
        "很容易把“中性”误判为积极或消极，或以多数类为主导牺牲少数类。",
    )
    add_paragraph(
        doc,
        "本文使用 CCL 2026 MapFinBen/MapFinSA 中文子集。该数据集本身是多语种金融情感基准，"
        "中文只占一部分；中文子集又主要来自股吧短文本，与财报、新闻的分布差异明显。"
        "因此，本文首先解决“数据是什么、如何清洗、如何避免近重复泄漏”三个问题，"
        "再在同一划分上比较传统稀疏特征、通用中文 BERT、金融领域预训练 BERT 和 Focal Loss。"
        "本文的主要工作包括：（1）构建可复现的中文子集数据卡与近重复组划分；"
        "（2）设计四组受控对照实验，固定 tokenizer、结构和训练 recipe，只改变预训练权重或损失函数；"
        "（3）报告已完成的数据分析与 SVM 基线，并给出中性类错误的初步分析。",
    )

    # ------------------------------ 2 相关工作 ------------------------------
    add_h1(doc, "2  相关工作")
    add_h2(doc, "2.1  金融情感分析")
    add_paragraph(
        doc,
        "早期金融情感分析多采用词典、TF-IDF 与线性分类器，依靠情感词和 n-gram 特征建立基线。"
        "这类方法可解释性强、训练成本低，但对否定、反讽和领域新词不敏感。"
        "随着预训练语言模型的发展，BERT 及其金融领域变体成为主流。"
        "英文 FinBERT 在金融语料上继续预训练，并在金融文本信息抽取和情感分类上取得稳定提升"
        "[2-3]。中文侧，Mengzi-BERT 在中文语料上采用轻量化预训练策略[4]，"
        "MapFinBen/CroFinBen 则把金融评测扩展到多语种和低资源场景[1]。",
    )
    add_h2(doc, "2.2  中文金融预训练模型")
    add_paragraph(
        doc,
        "中文金融 BERT 的关键问题是“领域预训练是否真的带来增益”。如果对比模型使用不同的分词器、"
        "不同的层数或不同的训练超参数，性能差异就不能归因于领域语料。"
        "本文选择与 bert-base-chinese 具有相同词表、相同 12 层/768 维/12 头结构和相同 21128 词表大小的 "
        "Mengzi-BERT-base-fin 作为金融领域模型，使“只替换预训练权重”这一对照条件尽量严格。",
    )
    add_h2(doc, "2.3  类别不平衡与 Focal Loss")
    add_paragraph(
        doc,
        "Focal Loss 最初用于密集目标检测[5]，其核心是给易分样本降权、把梯度集中到难分样本上："
        "当预测概率接近真实标签时，(1-p)^γ 会显著减小该样本的损失。"
        "在文本分类中，它常被用于类别不平衡或难例较多的场景。"
        "但中文股吧数据的中性类只占约 22.4%，且短文本标注噪声较大；"
        "Focal Loss 既可能提升中性类召回，也可能放大噪声样本，因此必须用 per-class 指标和错例分析判断，"
        "不能预设它一定优于交叉熵。",
    )

    # ------------------------------ 3 数据与任务 ------------------------------
    add_h1(doc, "3  数据与任务")
    add_h2(doc, "3.1  任务定义")
    add_paragraph(
        doc,
        "给定一条中文金融文本 x，模型输出情感标签 y∈{消极, 中性, 积极}，编码为 {0,1,2}。"
        "评价以 Macro-F1 为首要指标，同时报告 Weighted-F1、Accuracy、各类别 Precision/Recall/F1、"
        "混淆矩阵、MCC 与 balanced accuracy。Macro-F1 对三类等权，能避免中性类较少时被多数类掩盖。",
    )
    add_h2(doc, "3.2  数据来源与中文子集")
    add_paragraph(
        doc,
        "MapFinSA 的公开文件包括 train（19,464 条）和 valid（1,200 条），官方 test（1,200 条）"
        "未在仓库中公开。原始数据混合中文、日语、希腊语和拉丁语系文本；"
        "按“含汉字且不含假名、希腊字母、韩文”的脚本规则过滤后，得到 3,688 条中文候选。"
        "中文子集主要是股吧/论坛短文本，平均约 18 字，最长 65 字，"
        "与财报、新闻长文本存在明显分布差异。",
    )
    add_h2(doc, "3.3  数据清洗与划分")
    add_paragraph(
        doc,
        "数据清洗遵循“只记录、可复现、不接触 test”的原则，具体步骤包括："
        "（1）只读取 text 字段；valid 的标签取 answer 字符串，不使用 query/conversations，避免提示泄漏；"
        "（2）做 NFKC、控制字符清理和空白合并，保留标点、表情和股票代码等情感线索；"
        "（3）按脚本规则过滤非中文文本；"
        "（4）把中文标签映射为消极=0、中性=1、积极=2；"
        "（5）按去掉空白和标点后的内容键删除完全重复；对“完全重复但标签冲突”的组整组删除；"
        "（6）用字符 3-gram Jaccard≥0.8 且长度差≤8 建立近重复组，整组不跨 split；"
        "（7）按字符数把文本分为短（≤10）、中（11–20）、长（≥21）三桶，组内长度取中位长度；"
        "（8）在“类别 × 长度桶”的每个单元格内，按近重复组累计样本量做 70%/15%/15% 划分，固定 seed=42。",
    )
    add_paragraph(
        doc,
        "最终得到 3,675 条中文样本：消极 1,401 条（38.12%）、中性 822 条（22.37%）、"
        "积极 1,452 条（39.51%）。划分为 train 2,578 条、dev 550 条、test 547 条。"
        "三个 split 的短/中/长比例分别约为 28.8%/36.8%/34.4%、28.9%/36.7%/34.4%、"
        "28.7%/36.9%/34.4%，类别与长度组成接近。近重复共 3,643 组，最大组 6 条，"
        "13 个多成员组；已检查没有组跨 split，也没有完全相同的文本跨 split。"
        "这里的 test 是本地构造的评估集，不是官方隐藏 test；所有结论只在本协议内比较。",
    )
    add_caption(doc, "表1  中文子集规模与划分", bold=True)
    add_table(
        doc,
        ["数据", "总数", "消极", "中性", "积极"],
        [
            ["原始公开数据", "20,664", "—", "—", "—"],
            ["中文过滤后", "3,688", "—", "—", "—"],
            ["最终中文数据", "3,675", "1,401", "822", "1,452"],
            ["train", "2,578", "983", "578", "1,017"],
            ["dev", "550", "209", "122", "219"],
            ["test", "547", "209", "122", "216"],
        ],
    )
    add_paragraph(
        doc,
        "表1中的类别比例说明：中性并不是“绝大多数”，而是只占 22.4% 的少数类。"
        "长度分桶同样参与划分：短文本在中性类上更难，Focal Loss 的假设应表述为"
        "“缓解中性类偏少 + 短文本难分”，而不是“缓解中性多数类”。",
    )
    add_figure(doc, FIG_DIR / "01_dataset_class_distribution.png", "图1  中文子集类别分布", width_cm=7.7)

    # ------------------------------ 4 方法 ------------------------------
    add_h1(doc, "4  方法")
    add_h2(doc, "4.1  SVM + TF-IDF 基线")
    add_paragraph(
        doc,
        "SVM 基线使用字符 n-gram TF-IDF 特征。对短文本而言，字符 n-gram 不依赖分词器，"
        "能保留“涨停”“利好”“出货”等局部搭配；词级 jieba 特征则受分词错误和稀疏性影响。"
        "分类器使用 LinearSVC，并通过 sigmoid 校准输出三类概率。"
        "线性 SVM 的目标可写为：",
    )
    add_formula(doc, "min_w,b  1/2 ||w||^2 + C Σ_i max(0, 1 - y_i(w^T x_i + b))", "1")
    add_paragraph(
        doc,
        "其中 C 控制正则化强度：C 越小，间隔越大、正则化越强；C 越大，越倾向拟合训练集。"
        "本文在 dev 上比较 C∈{0.1, 1.0, 10.0} 与 class_weight∈{None, balanced}，"
        "并比较 char(1,4) 与 word(1,2) 两种特征。注意：42/43/44 是随机种子，不是 C 的取值。",
    )
    add_h2(doc, "4.2  BERT-base-chinese + 交叉熵")
    add_paragraph(
        doc,
        "BERT 使用 12 层 Transformer Encoder，将 [CLS] 位置的上下文表示送入线性分类头：",
    )
    add_formula(doc, "h = BERT(x)[CLS],    p = softmax(W h + b)", "2")
    add_paragraph(
        doc,
        "训练损失为三类交叉熵：",
    )
    add_formula(doc, "L_CE = - (1/N) Σ_i Σ_c y_{i,c} log p_{i,c}", "3")
    add_paragraph(
        doc,
        "BERT-base-chinese 提供通用中文上下文表示，但对金融术语、业绩公告和股吧口语没有专门适应。"
        "它作为“通用预训练”基线，用来判断领域预训练是否带来额外收益。",
    )
    add_h2(doc, "4.3  FinBERT-Chinese + 交叉熵")
    add_paragraph(
        doc,
        "本文使用 Langboat/mengzi-bert-base-fin 作为金融领域预训练模型。它与 bert-base-chinese "
        "具有相同的 12 层/768 维/12 头/3072 前馈维度和相同的 21128 词表，"
        "因此可以在不改变 tokenizer 和网络结构的前提下，只替换预训练权重。"
        "该模型在中文金融语料上继续做掩码语言建模，理论上更能覆盖财报、公告和金融新闻中的术语；"
        "但它是否适应股吧短文本和口语表达，需要实验验证，不能先验假定一定提升。",
    )
    add_h2(doc, "4.4  Focal Loss")
    add_paragraph(
        doc,
        "Focal Loss 在交叉熵前乘以调制因子 (1-p)^γ，并可加入类别权重 α_c：",
    )
    add_formula(doc, "L_FL = - (1/N) Σ_i Σ_c α_c (1-p_{i,c})^γ y_{i,c} log p_{i,c}", "4")
    add_paragraph(
        doc,
        "γ=0 且 α_c=1 时退化为普通交叉熵；γ 越大，易分样本被降权越明显。"
        "本文只在 dev 上搜索 γ∈{0.5, 1, 2} 与 α∈{None, inverse_freq}，不接触 test。"
        "由于中性类是少数类，Focal Loss 可能提升中性召回，但也可能把标签噪声当成难例反复学习；"
        "因此必须同时报告三类 F1 和错例，而不能只看总体 Macro-F1。",
    )
    add_h2(doc, "4.5  受控消融设计")
    add_paragraph(
        doc,
        "四组实验分别为：① SVM+TF-IDF；② BERT-base-chinese+CE；③ Mengzi-BERT-base-fin+CE；"
        "④ 同③+Focal Loss。四组共用同一份“类别 × 长度桶”分层 split；②③④ 还共用同一 tokenizer、"
        "最大长度、batch size、学习率搜索空间、epoch、warmup 和 early stopping 规则；④只改变损失函数。"
        "这样，②→③的差异可归因于领域预训练权重，③→④的差异可归因于损失函数。"
        "主实验使用 seed 42/43/44 三个随机种子，报告 mean±std 和 bootstrap 95% CI。",
    )

    # ------------------------------ 5 实验设置 ------------------------------
    add_h1(doc, "5  实验设置")
    add_h2(doc, "5.1  实验环境")
    add_paragraph(
        doc,
        "实验在 Windows 11、Python 3.12.16、PyTorch 2.5.1+cu121、Transformers 4.46.3、"
        "scikit-learn 1.9.1 下完成，GPU 为 NVIDIA GeForce RTX 4060 Laptop（8 GB）。"
        "数据和预训练权重一次性下载后，训练与推理在本地离线运行，不调用外部 API。",
    )
    add_h2(doc, "5.2  训练与调参")
    add_paragraph(
        doc,
        "SVM 在 train 上拟合，在 dev 上比较特征、C 与 class_weight；"
        "选中配置后，用同一配置在 seed 42/43/44 下重复校准与评估。"
        "BERT/FinBERT/Focal 使用 max_len=96、batch=32、warmup ratio 0.1、weight decay 0.01、"
        "early stopping patience 2；先在 BERT-base 的 dev 上比较学习率 {2e-5, 3e-5, 5e-5}，"
        "选中 5e-5、4 epochs 后冻结给③④。Focal Loss 只在 dev 上搜索 γ∈{0.5,1,2} 与 "
        "α∈{None, inverse_freq}，最终选中 γ=1.0、α=inverse_freq。",
    )
    add_h2(doc, "5.3  评价指标")
    add_paragraph(
        doc,
        "以 Macro-F1 为首要指标，同时报告 Weighted-F1、Accuracy、各类别 Precision/Recall/F1、"
        "混淆矩阵、MCC 和 balanced accuracy。对 Macro-F1 与 Accuracy 计算 1,000 次 bootstrap "
        "95% 置信区间；对成对模型使用 McNemar 检验。test 评估在全部调参结束后只执行一次，"
        "并由 TEST_LOCK 机制记录，防止反复查看 test。",
    )
    add_caption(doc, "表2  SVM 三个随机种子的 dev 结果", bold=True)
    add_table(
        doc,
        ["seed", "特征", "C", "Macro-F1", "Weighted-F1", "Accuracy"],
        [
            ["42", "char", "1.0", "0.5473", "0.5998", "0.6345"],
            ["43", "char", "1.0", "0.5418", "0.5968", "0.6345"],
            ["44", "char", "1.0", "0.5390", "0.5938", "0.6309"],
        ],
    )

    # ------------------------------ 6 结果与分析 ------------------------------
    add_h1(doc, "6  结果与分析")
    add_h2(doc, "6.1  SVM 基线")
    add_paragraph(
        doc,
        "SVM 的 dev Macro-F1 为 0.543±0.004，Accuracy 为 0.633，"
        "seed 42 的 Macro-F1 95% CI 为 [0.508, 0.589]。字符 n-gram 优于词级特征："
        "词级最佳配置的 dev Macro-F1 为 0.520，说明短文本上的分词稀疏和分词错误会损害线性模型。"
        "C=1.0 优于 C=0.1 和 C=10.0；class_weight=balanced 没有带来稳定提升，"
        "原因是平衡权重提高了中性类的召回，但同时把部分消极/积极样本推向中性，Macro-F1 没有净增。",
    )
    add_caption(doc, "表3  SVM seed 42 的各类别指标", bold=True)
    add_table(
        doc,
        ["类别", "Precision", "Recall", "F1", "Support"],
        [
            ["消极", "0.6494", "0.7799", "0.7087", "209"],
            ["中性", "0.4634", "0.1557", "0.2331", "122"],
            ["积极", "0.6473", "0.7626", "0.7002", "219"],
        ],
    )
    add_paragraph(
        doc,
        "表3和图2揭示了最关键的误差结构：中性类 122 条中只有 19 条被正确识别（Recall=0.156），"
        "48 条被判成消极、55 条被判成积极；消极和积极的 F1 都在 0.70 左右。"
        "也就是说，SVM 实际上更接近“正/负二分类器”，Macro-F1 主要被中性类拖低。"
        "这与短文本缺乏上下文、中性边界模糊以及中性样本只占 22.4% 都有关系。",
    )
    add_figure(doc, FIG_DIR / "03_svm_dev_confusion_matrix.png", "图2  SVM dev 混淆矩阵（seed 42）", width_cm=7.7)
    add_h2(doc, "6.2  BERT / FinBERT / Focal Loss 对照")
    add_paragraph(
        doc,
        "四组实验在本地 test=547 上各跑 3 个 seed，结果如表5所示。"
        "SVM 的 test Macro-F1 为 0.509±0.003；BERT-base 提升到 0.558±0.016，"
        "FinBERT 为 0.570±0.020，FinBERT+Focal 为 0.574±0.008。"
        "从②到③的领域预训练增益约 0.012（McNemar p=0.0346），"
        "从③到④的 Focal Loss 增益约 0.004（p=0.396）。",
    )
    add_caption(doc, "表4  四组受控实验设计", bold=True)
    add_table(
        doc,
        ["组", "模型", "损失", "对照目的"],
        [
            ["①", "SVM+TF-IDF", "hinge", "传统稀疏特征基线"],
            ["②", "BERT-base-chinese", "CE", "通用中文预训练基线"],
            ["③", "Mengzi-BERT-base-fin", "CE", "领域预训练增益"],
            ["④", "Mengzi-BERT-base-fin", "Focal", "损失函数对照"],
        ],
        font_size=7.0,
    )
    add_caption(doc, "表5  四组实验 test 结果（3 seeds，mean±std）", bold=True)
    add_table(
        doc,
        ["组", "Macro-F1", "W-F1", "Acc", "中性 F1"],
        [
            ["① SVM", "0.509±0.003", "0.565", "0.609", "0.168"],
            ["② BERT", "0.558±0.016", "0.600", "0.611", "0.305"],
            ["③ FinBERT", "0.570±0.020", "0.614", "0.623", "0.306"],
            ["④ +Focal", "0.574±0.008", "0.613", "0.621", "0.339"],
        ],
        font_size=7.0,
    )
    add_figure(doc, FIG_DIR / "07_test_macro_f1.png", "图3  四组实验 test Macro-F1（mean±std）", width_cm=7.7)
    add_paragraph(
        doc,
        "从表5看，Focal Loss 的主要作用集中在少数类：中性类 F1 从 FinBERT 的 0.306 "
        "提高到 0.339，中性召回从 0.273 提高到 0.306；但 Accuracy 从 0.623 略降到 0.621，"
        "说明它是用少量整体准确率换中性类识别。McNemar 检验显示，"
        "②→③的 p=0.0346，达到 0.05 显著水平；③→④的 p=0.396、①→②的 p=0.423，不显著。"
        "在 547 条本地 test 上，领域预训练的增益相对明确，Focal Loss 的边际增益仍有限。",
    )
    add_figure(doc, FIG_DIR / "10_train_eval_loss.png", "图4  ③④的训练/验证 loss 曲线", width_cm=7.7)
    add_paragraph(
        doc,
        "图4中验证 loss 在训练后期出现回升，而 dev Macro-F1 仍在波动上升，说明模型后半程更偏向拟合训练集；"
        "这也是 dev 与 test 存在约 0.01–0.04 差距的原因之一。FinBERT+Focal 的验证 loss 整体低于 FinBERT+CE，"
        "与其更高的中性 F1 一致，但 test 上的 Macro-F1 差异仍不显著。",
    )
    add_figure(doc, FIG_DIR / "09_test_confusion_matrices.png", "图5  四组实验 test 混淆矩阵（seed 42）", width_cm=7.7)
    add_h2(doc, "6.3  错例分析")
    add_paragraph(
        doc,
        "从最终 test 的错误中抽取三类典型情况。第一类是“操作描述/目标价”："
        "“精密比磨具好听有价值,目标15全年”和“炒股的艺术在潜伏,而不是追高,此股此时买入正当时”"
        "都被判为积极，但原标注是中性；模型把“有价值”“买入正当时”当成了情感表达。"
        "第二类是“负面词但非负面情感”：“大盘跌回四月末,这垃圾跌到了二月份”被判为消极，"
        "但原标注是中性，模型把“垃圾”“跌”直接当成负面情绪。"
        "第三类是“自嘲/反讽”：“我是雷达、该股挖坑专业户、不要给颗糖就忘了该股本质”"
        "被判为消极，原标注却是中性，模型没有理解自嘲和提醒的语气。",
    )
    add_paragraph(
        doc,
        "除模型能力外，标签噪声也需要单独考虑。数据清洗阶段发现 3 组“完全重复但标签冲突”的样本，"
        "例如同一句“什么情况？”分别被标为消极和中性，同一句“明天涨停”分别被标为中性和消极；"
        "这些组已被整组删除。剩余数据中仍可能存在语义近重复、反讽和主观边界差异，"
        "因此错例分析必须把“模型错”与“标注本身可争议”分开，不能把所有错误都归因于模型。",
    )
    add_paragraph(
        doc,
        "这些错误说明，剩余差距主要来自金融操作语境中的目标价、买入/卖出建议、自嘲和反讽，"
        "而不是简单的模型容量不足。短文本缺少上下文，模型更容易抓住“垃圾”“买入”“有价值”"
        "等局部词，忽略整句的操作语气；这也解释了为什么长度分层后中性类仍然是主要瓶颈。",
    )
    add_h2(doc, "6.4  讨论与局限")
    add_paragraph(
        doc,
        "最终结果说明，中文股吧短文本的情感分类并不是“中性多、准确率虚高”的简单问题；"
        "相反，中性类少而难，SVM 倾向把中性推向两极，test Macro-F1 只有 0.509，中性 F1 仅 0.168。"
        "BERT/FinBERT 把中性 F1 提升到 0.305/0.306，Focal Loss 进一步到 0.339，"
        "说明上下文表示和损失函数都能缓解“中性被忽略”；FinBERT 相对 BERT 的 Macro-F1 增益显著，"
        "但 Focal 的边际增益仍不显著。本文的局限包括：官方 test 未公开，本地 test 只有 547 条；"
        "中文子集是股吧短文本，结论不能直接外推到财报或新闻；标签噪声和近重复仍然存在；3 个 seed 的方差也较大。",
    )

    # ------------------------------ 7 结论 ------------------------------
    add_h1(doc, "7  结论与展望")
    add_paragraph(
        doc,
        "本文围绕 CCL 2026 MapFinBen/MapFinSA 中文子集，完成了数据过滤、标签规范化、"
        "长度分桶、完全重复与近重复组划分，构建了 3,675 条中文股吧短文本的可复现实验集，"
        "并在同一份“类别 × 长度桶”分层划分上比较了 SVM+TF-IDF、BERT-base、"
        "Mengzi-BERT-base-fin 和 Focal Loss 四组方法。"
        "本地 test 上，四组 Macro-F1 依次为 0.509±0.003、0.558±0.016、0.570±0.020、0.574±0.008；"
        "FinBERT 相对 BERT 的增益显著（McNemar p=0.0346），Focal Loss 对中性类最有效，"
        "把中性 F1 从 0.306 提升到 0.339、中性召回从 0.273 提升到 0.306，但整体增益不显著（p=0.396）。",
    )
    add_paragraph(
        doc,
        "后续可以扩大本地评估集或做交叉验证，增加 seed 数量，并尝试类别重采样、阈值调整、"
        "领域继续预训练和更强的中文金融预训练模型；同时需要更细致地标注反讽、隐含情感和中性边界，"
        "以降低标签噪声对结论的影响。",
    )
    add_paragraph(
        doc,
        "从工程角度看，本文的可复现流程包括：数据卡与 SHA-256、近重复组清单、"
        "类别 × 长度桶的 split 清单、每组每 seed 独立输出目录、dev-only 调参、test lock、"
        "统一指标与图表脚本。这些约束比单次指标更重要，因为它们保证结果可复核，"
        "也保证 test 不会被反复用于调参。",
    )

    # ------------------------------ 个人贡献 ------------------------------
    add_h1(doc, "个人贡献")
    add_paragraph(
        doc,
        "本人主要承担数据清洗与划分、SVM+TF-IDF 基线、评测与图表脚本、论文初稿撰写；"
        "具体分工与可核验产出见小组《成员贡献记录》。",
    )

    # ------------------------------ 参考文献 ------------------------------
    add_h1(doc, "参考文献：")
    refs = [
        "[1] HU G, LV S Q, WANG Q Q, et al. CroFinBen: a multilingual benchmark of large language models crossing mainstream and low-resource finance[J]. Journal of Computer Science and Technology, 2025. 数据集：https://github.com/HgITSE/MapFinBen.",
        "[2] DEVLIN J, CHANG M W, LEE K, et al. BERT: pre-training of deep bidirectional transformers for language understanding[C]//Proceedings of NAACL-HLT 2019. Minneapolis: ACL, 2019: 4171-4186.",
        "[3] HUANG A H, WANG H, YANG Y. FinBERT: a large language model for extracting information from financial text[J]. Contemporary Accounting Research, 2023, 40(2): 806-841.",
        "[4] ZHANG Z, HAN X, LIU Z, et al. Mengzi: towards lightweight yet ingenious pre-trained models for Chinese[J]. arXiv:2110.06696, 2021.",
        "[5] LIN T Y, GOYAL P, GIRSHICK R, et al. Focal loss for dense object detection[C]//Proceedings of ICCV 2017. Venice: IEEE, 2017: 2980-2988.",
        "[6] CORTES C, VAPNIK V. Support-vector networks[J]. Machine Learning, 1995, 20(3): 273-297.",
        "[7] PEDREGOSA F, VAROQUAUX G, GRAMFORT A, et al. Scikit-learn: machine learning in Python[J]. Journal of Machine Learning Research, 2011, 12: 2825-2830.",
        "[8] WOLF T, DEBUT L, SANH V, et al. Transformers: state-of-the-art natural language processing[C]//Proceedings of EMNLP 2020: System Demonstrations. Online: ACL, 2020: 38-45.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.first_line_indent = Cm(-0.55)
        p.paragraph_format.space_after = Pt(2)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(ref)
        set_run_font(run, size=9, east="宋体")

    return doc


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = build_doc()
    doc.save(OUT_DOCX)
    print(f"wrote {OUT_DOCX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
