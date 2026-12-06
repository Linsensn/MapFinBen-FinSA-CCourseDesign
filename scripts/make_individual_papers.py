"""配套 · 命令行入口
文件：scripts/make_individual_papers.py

按《郑州大学学报（工学版）》版式批量生成 5 份个人课程论文（DOCX）。
五篇共用小组的数据划分、方法框架和实验结果，但题目、摘要、结果分析、
个人贡献和配图按各人分工分别撰写。

用法：
  python scripts/make_individual_papers.py

输出（report/individual_papers/成品/ 下）：
  学号-姓名-论文主题.docx，共 5 份；PDF 由 Word 另存。
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from make_paper_docx import (  # noqa: E402
    FIG_DIR,
    add_caption,
    add_figure,
    add_formula,
    add_h1,
    add_h2,
    add_paragraph,
    add_table,
    set_run_font,
    set_two_columns,
)

OUT_DIR = REPO_ROOT / "report" / "individual_papers" / "成品"
AFFILIATION = "（郑州大学 计算机与人工智能学院，计算机1班，河南 郑州 450001）"
TEACHER = "指导教师：周丽娟"

PAPERS = [
    {
        "file": "202315000843-张晴-数据与预处理",
        "author": "张晴",
        "sid": "202315000843",
        "title": "面向中文金融情感分析的股吧短文本清洗与长度分层划分",
        "subtitle": "——以 MapFinSA 中文子集为例",
        "keywords": "中文金融情感分析；MapFinSA；数据清洗；近重复；长度分层",
        "abstract": (
            "针对中文金融情感分析中多语种混合、短文本多、近重复模板和长度分布不均等问题，"
            "本文基于 CCL 2026 MapFinBen/MapFinSA 的公开 train/valid 文件构建中文子集。"
            "先按“含汉字且不含假名、希腊字母、韩文”的规则过滤，得到 3,688 条候选；"
            "再做 NFKC、空白合并、完全重复删除和标签冲突组删除，最终保留 3,675 条。"
            "随后用字符 3-gram Jaccard≥0.8 且长度差≤8 建立近重复组，整组不跨 split；"
            "按短（≤10）、中（11–20）、长（≥21）三桶，在“类别 × 长度桶”每个单元格内按组累计样本量做 70/15/15。"
            "最终 train/dev/test 为 2,578/550/547，三类比例约 38.1%/22.4%/39.5%，"
            "三个 split 的短/中/长比例都接近 28.8%/36.8%/34.4%。"
        ),
        "focus": "data",
    },
    {
        "file": "202315000822-刘欣然-SVM基线",
        "author": "刘欣然",
        "sid": "202315000822",
        "title": "基于字符 n-gram 与线性 SVM 的中文金融情感基线",
        "subtitle": "——MapFinSA 股吧短文本上的调参与误差分析",
        "keywords": "SVM；TF-IDF；中文金融情感分析；中性类；误差分析",
        "abstract": (
            "本文以字符 n-gram TF-IDF 和 LinearSVC 建立中文金融情感分析的传统基线。"
            "在 dev 上比较 char(1,4) 与 word(1,2) 两种特征、C∈{0.1,1.0,10.0} 和 "
            "class_weight∈{None,balanced}，最终选中 char、C=1.0、class_weight=None。"
            "三个随机种子的 dev Macro-F1 为 0.5473/0.5418/0.5390，均值 0.543；"
            "本地 test 上 Macro-F1 为 0.509±0.003、Accuracy 0.609，中性 F1 只有 0.168。"
            "混淆矩阵显示中性类 122 条中仅 19 条被正确识别，说明线性模型在短文本上更接近“正/负二分类器”。"
        ),
        "focus": "svm",
    },
    {
        "file": "202315000847-赵佩瑶-BERT-base",
        "author": "赵佩瑶",
        "sid": "202315000847",
        "title": "中文 BERT 在股吧短文本情感分类中的微调与误差分析",
        "subtitle": "——通用预训练基线的训练 recipe 与中性类表现",
        "keywords": "BERT；中文金融情感分析；微调；中性类；误差分析",
        "abstract": (
            "本文在 MapFinSA 中文子集上微调 bert-base-chinese，建立通用中文预训练基线。"
            "固定 max_len=96、batch=32、4 epochs、warmup=0.1、weight decay=0.01 和早停，"
            "在 dev 上比较学习率 2e-5/3e-5/5e-5，选中 5e-5；三个 seed 的 dev Macro-F1 为 "
            "0.5978/0.6057/0.5957，均值 0.600。本地 test 上 Macro-F1 0.558±0.016、Accuracy 0.611，"
            "中性 F1 从 SVM 的 0.168 提升到 0.305，说明上下文表示明显缓解了中性类被忽略的问题。"
        ),
        "focus": "bert",
    },
    {
        "file": "202315000848-赵晓萱-FinBERT与FocalLoss",
        "author": "赵晓萱",
        "sid": "202315000848",
        "title": "金融领域预训练与 Focal Loss 对中文金融情感中性类的影响",
        "subtitle": "——Mengzi-BERT-base-fin 的受控替换与消融",
        "keywords": "FinBERT；领域预训练；Focal Loss；类别不平衡；中性类",
        "abstract": (
            "本文在保持 tokenizer、12 层/768 维结构和训练 recipe 不变的前提下，"
            "把 bert-base-chinese 替换为 Langboat/mengzi-bert-base-fin，检验金融领域预训练的增益；"
            "再固定 FinBERT，只替换损失函数为 Focal Loss。"
            "test 上 FinBERT 的 Macro-F1 为 0.570±0.020，比 BERT 高 0.012（McNemar p=0.0346）；"
            "Focal Loss 把中性 F1 从 0.306 提升到 0.339、中性召回从 0.273 提升到 0.306，"
            "但整体 Macro-F1 只高 0.004（p=0.396），说明少数类收益与整体显著性需要分开讨论。"
        ),
        "focus": "finbert",
    },
    {
        "file": "202315000835-席世佳-评测与系统",
        "author": "席世佳",
        "sid": "202315000835",
        "title": "中文金融情感分析的统一评测、统计检验与可复现系统",
        "subtitle": "——Macro-F1、Bootstrap、McNemar 与 Gradio Demo",
        "keywords": "评测协议；Macro-F1；Bootstrap；McNemar；可复现；Gradio",
        "abstract": (
            "本文负责四组中文金融情感实验的统一评测与系统实现。评测以 Macro-F1 为首要指标，"
            "同时报告 Weighted-F1、Accuracy、各类别 P/R/F1、混淆矩阵、MCC 和 balanced accuracy；"
            "对 Macro-F1 与 Accuracy 计算 1,000 次 bootstrap 95% 置信区间，对成对模型做 McNemar 检验。"
            "test 在全部调参结束后只评估一次，并用 TEST_LOCK 记录。"
            "四组 test Macro-F1 分别为 0.509±0.003、0.558±0.016、0.570±0.020、0.574±0.008；"
            "FinBERT 相对 BERT 显著（p=0.0346），Focal 相对 FinBERT 不显著（p=0.396）。"
        ),
        "focus": "eval",
    },
]


def new_doc(profile: dict) -> Document:
    doc = Document()
    doc.core_properties.title = profile["title"]
    doc.core_properties.author = profile["author"]
    doc.core_properties.subject = "自然语言处理课程设计（选题16）"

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

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(profile["title"])
    set_run_font(run, size=20, bold=True, east="黑体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(profile["subtitle"])
    set_run_font(run, size=13, bold=True, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(profile["author"])
    set_run_font(run, size=11, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(AFFILIATION)
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run(f"学号：{profile['sid']}    {TEACHER}")
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("摘  要：")
    set_run_font(run, size=9, bold=True, east="黑体")
    run = p.add_run(profile["abstract"])
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run("关键词：")
    set_run_font(run, size=9, bold=True, east="黑体")
    run = p.add_run(profile["keywords"])
    set_run_font(run, size=9, east="宋体")

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run("中图分类号：TP391    文献标志码：A")
    set_run_font(run, size=9, east="宋体")

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    set_two_columns(body)
    return doc


def add_common_sections(doc: Document) -> None:
    add_h1(doc, "1  引言")
    add_paragraph(
        doc,
        "金融文本情感分析用于判断新闻、公告、研报或投资者评论的情感倾向，是金融舆情监测、"
        "量化信号构建和投资者情绪研究的基础任务。与通用情感分析相比，金融文本的情感更依赖收益、"
        "利率、监管和行业景气等专业语境，同一句话在“业绩预增”和“利好出尽”下可能具有相反含义。",
    )
    add_paragraph(
        doc,
        "中文金融文本的形态差异很大：既有较长的年报和研报，也有股吧、论坛上的极短评论。"
        "后者常含口语、反讽、股票代码、表情和错别字，长度往往不足 20 字；"
        "同时“中性”边界模糊，短文本又缺少上下文，导致人工标注一致性下降。"
        "若直接套用通用情感分类模型，容易把中性判成积极或消极，或以多数类为主导牺牲少数类。",
    )
    add_paragraph(
        doc,
        "本文使用 CCL 2026 MapFinBen/MapFinSA 中文子集。该数据集本身是多语种金融情感基准，"
        "中文只占一部分；中文子集又主要来自股吧短文本，与财报、新闻的分布差异明显。"
        "因此，本文先解决“数据是什么、如何清洗、如何避免近重复泄漏”，"
        "再在同一份划分上比较 SVM、通用 BERT、金融领域 BERT 和 Focal Loss。",
    )

    add_h1(doc, "2  相关工作")
    add_h2(doc, "2.1  金融情感分析")
    add_paragraph(
        doc,
        "早期金融情感分析多采用词典、TF-IDF 和线性分类器，依靠情感词与 n-gram 特征建立基线。"
        "这类方法可解释性强、训练成本低，但对否定、反讽和领域新词不敏感。"
        "随着预训练语言模型的发展，BERT 及其金融变体成为主流；英文 FinBERT 在金融语料上继续预训练，"
        "在信息抽取和情感分类上取得稳定提升[2-3]。",
    )
    add_h2(doc, "2.2  中文金融预训练模型")
    add_paragraph(
        doc,
        "中文金融 BERT 的关键问题是“领域预训练是否真的带来增益”。如果对比模型使用不同的分词器、"
        "层数或超参数，性能差异就不能归因于领域语料。本文选择与 bert-base-chinese 具有相同词表、"
        "相同 12 层/768 维/12 头结构和相同 21128 词表大小的 Mengzi-BERT-base-fin，"
        "使“只替换预训练权重”这一对照尽量严格[1,4]。",
    )
    add_h2(doc, "2.3  类别不平衡与 Focal Loss")
    add_paragraph(
        doc,
        "Focal Loss 最初用于密集目标检测[5]，核心是给易分样本降权、把梯度集中到难分样本上。"
        "在文本分类中，它常用于类别不平衡或难例较多的场景。但中文股吧数据的中性类只占约 22.4%，"
        "短文本标注噪声较大；Focal Loss 既可能提升中性召回，也可能放大噪声，"
        "因此必须结合 per-class 指标和错例分析判断，不能预设它一定优于交叉熵。",
    )

    add_h1(doc, "3  数据与任务")
    add_h2(doc, "3.1  任务定义")
    add_paragraph(
        doc,
        "给定一条中文金融文本 x，模型输出情感标签 y∈{消极, 中性, 积极}，编码为 {0,1,2}。"
        "评价以 Macro-F1 为首要指标，同时报告 Weighted-F1、Accuracy、各类别 Precision/Recall/F1、"
        "混淆矩阵、MCC 与 balanced accuracy。Macro-F1 对三类等权，避免中性类较少时被多数类掩盖。",
    )
    add_h2(doc, "3.2  数据来源与中文子集")
    add_paragraph(
        doc,
        "MapFinSA 的公开文件包括 train（19,464 条）和 valid（1,200 条），官方 test（1,200 条）"
        "未在仓库中公开。原始数据混合中文、日语、希腊语和拉丁语系文本；"
        "按“含汉字且不含假名、希腊字母、韩文”的规则过滤后，得到 3,688 条中文候选。"
        "中文子集主要是股吧/论坛短文本，平均约 18 字，最长 65 字，与财报、新闻长文本差异明显。",
    )
    add_h2(doc, "3.3  数据清洗与划分")
    add_paragraph(
        doc,
        "数据清洗遵循“只记录、可复现、不接触 test”的原则：只读取 text 字段；valid 的标签取 answer，"
        "不使用 query/conversations，避免提示泄漏；做 NFKC、控制字符清理和空白合并；"
        "按脚本规则过滤非中文文本；把标签映射为消极=0、中性=1、积极=2；"
        "按去掉空白和标点后的内容键删除完全重复，对“完全重复但标签冲突”的组整组删除；"
        "用字符 3-gram Jaccard≥0.8 且长度差≤8 建立近重复组，整组不跨 split；"
        "按字符数分为短（≤10）、中（11–20）、长（≥21）三桶；"
        "在“类别 × 长度桶”的每个单元格内，按近重复组累计样本量做 70%/15%/15%，固定 seed=42。",
    )
    add_paragraph(
        doc,
        "最终得到 3,675 条中文样本：消极 1,401 条（38.12%）、中性 822 条（22.37%）、"
        "积极 1,452 条（39.51%）；划分为 train 2,578 条、dev 550 条、test 547 条。"
        "三个 split 的短/中/长比例约为 28.8%/36.8%/34.4%，类别与长度组成接近。"
        "近重复共 3,643 组，最大组 6 条，13 个多成员组；已检查没有组跨 split，"
        "也没有完全相同的文本跨 split。这里的 test 是本地构造的评估集，不是官方隐藏 test。",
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


def add_method_sections(doc: Document) -> None:
    add_h1(doc, "4  方法")
    add_h2(doc, "4.1  SVM + TF-IDF 基线")
    add_paragraph(
        doc,
        "SVM 基线使用字符 n-gram TF-IDF 特征。对短文本而言，字符 n-gram 不依赖分词器，"
        "能保留“涨停”“利好”“出货”等局部搭配；词级 jieba 特征则受分词错误和稀疏性影响。"
        "分类器使用 LinearSVC，并通过 sigmoid 校准输出三类概率。线性 SVM 的目标为：",
    )
    add_formula(doc, "min_w,b  1/2 ||w||^2 + C Σ_i max(0, 1 - y_i(w^T x_i + b))", "1")
    add_paragraph(
        doc,
        "其中 C 控制正则化强度：C 越小，间隔越大、正则化越强；C 越大，越倾向拟合训练集。"
        "本文在 dev 上比较 C∈{0.1,1.0,10.0} 与 class_weight∈{None,balanced}，"
        "并比较 char(1,4) 与 word(1,2) 两种特征。",
    )
    add_h2(doc, "4.2  BERT-base-chinese + 交叉熵")
    add_paragraph(
        doc,
        "BERT 使用 12 层 Transformer Encoder，将 [CLS] 位置的上下文表示送入线性分类头：",
    )
    add_formula(doc, "h = BERT(x)[CLS],    p = softmax(W h + b)", "2")
    add_paragraph(doc, "训练损失为三类交叉熵：")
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
        "因此可以在不改 tokenizer 和网络结构的前提下，只替换预训练权重。"
        "该模型在中文金融语料上继续做掩码语言建模，理论上更能覆盖财报、公告和金融新闻中的术语；"
        "但它是否适应股吧短文本和口语表达，需要实验验证。",
    )
    add_h2(doc, "4.4  Focal Loss")
    add_paragraph(doc, "Focal Loss 在交叉熵前乘以调制因子 (1-p)^γ，并可加入类别权重 α_c：")
    add_formula(doc, "L_FL = - (1/N) Σ_i Σ_c α_c (1-p_{i,c})^γ y_{i,c} log p_{i,c}", "4")
    add_paragraph(
        doc,
        "γ=0 且 α_c=1 时退化为普通交叉熵；γ 越大，易分样本被降权越明显。"
        "本文只在 dev 上搜索 γ∈{0.5,1,2} 与 α∈{None,inverse_freq}，不接触 test。"
        "由于中性类是少数类，Focal Loss 可能提升中性召回，也可能把标签噪声当成难例反复学习；"
        "因此必须同时报告三类 F1 和错例，而不能只看总体 Macro-F1。",
    )
    add_h2(doc, "4.5  受控设计")
    add_paragraph(
        doc,
        "四组实验分别为：① SVM+TF-IDF；② BERT-base-chinese+CE；③ Mengzi-BERT-base-fin+CE；"
        "④ 同③+Focal Loss。四组共用同一份“类别 × 长度桶”分层 split；②③④ 还共用同一 tokenizer、"
        "最大长度、batch size、学习率搜索空间、epoch、warmup 和 early stopping 规则；④只改变损失函数。"
        "这样，②→③的差异可归因于领域预训练权重，③→④的差异可归因于损失函数。",
    )


def add_setup(doc: Document) -> None:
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
        "SVM 在 train 上拟合，在 dev 上比较特征、C 与 class_weight；选中配置后，"
        "用同一配置在 seed 42/43/44 下重复校准与评估。BERT/FinBERT/Focal 使用 max_len=96、batch=32、"
        "warmup ratio 0.1、weight decay 0.01、early stopping patience 2；先在 BERT-base 的 dev 上"
        "比较学习率 {2e-5,3e-5,5e-5}，选中 5e-5、4 epochs 后冻结给③④。"
        "Focal Loss 只在 dev 上搜索 γ∈{0.5,1,2} 与 α∈{None,inverse_freq}，最终选中 γ=1.0、α=inverse_freq。",
    )
    add_h2(doc, "5.3  评价指标")
    add_paragraph(
        doc,
        "以 Macro-F1 为首要指标，同时报告 Weighted-F1、Accuracy、各类别 Precision/Recall/F1、"
        "混淆矩阵、MCC 和 balanced accuracy。对 Macro-F1 与 Accuracy 计算 1,000 次 bootstrap "
        "95% 置信区间；对成对模型使用 McNemar 检验。test 评估在全部调参结束后只执行一次，"
        "并由 TEST_LOCK 机制记录，防止反复查看 test。",
    )


def add_shared_results(doc: Document) -> None:
    add_caption(doc, "表2  四组实验 test 结果（3 seeds，mean±std）", bold=True)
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


def add_focus(doc: Document, kind: str) -> None:
    add_h1(doc, "6  结果与分析")
    add_shared_results(doc)
    if kind == "data":
        add_h2(doc, "6.1  中文子集的类别与长度组成")
        add_paragraph(
            doc,
            "图1和图2分别给出三个 split 的类别组成和长度桶组成。三个 split 的消极/中性/积极比例"
            "分别约为 38.1%/22.4%/39.5%、38.0%/22.2%/39.8%、38.2%/22.3%/39.5%；"
            "短/中/长比例都接近 28.8%/36.8%/34.4%。这说明按“类别 × 长度桶”分层确实让三个 split"
            "在两类边缘分布上保持一致，后续模型差异不能简单归因于 test 的类别或长度偏移。",
        )
        add_figure(doc, FIG_DIR / "12_split_composition.png", "图1  三个 split 的类别与长度组成", width_cm=7.7)
        add_paragraph(
            doc,
            "图3进一步显示，不同类别的文本长度分布并不相同：积极类的长文本更多，"
            "中性类的中短文本比例更高。若只按类别分层而不控制长度，test 可能恰好抽到更多长文本，"
            "从而高估模型在短文本上的表现。长度分桶参与划分后，这类偏差被明显压缩。",
        )
        add_figure(doc, FIG_DIR / "13_length_by_label.png", "图2  不同类别的文本长度分布", width_cm=7.7)
        add_caption(doc, "表3  各 split 的标签与长度桶数量", bold=True)
        add_table(
            doc,
            ["split", "消极", "中性", "积极", "短", "中", "长"],
            [
                ["train", "983", "578", "1,017", "742", "949", "887"],
                ["dev", "209", "122", "219", "159", "202", "189"],
                ["test", "209", "122", "216", "157", "202", "188"],
            ],
            font_size=7.5,
        )
        add_paragraph(
            doc,
            "近重复处理同样影响划分质量。图4显示 3,643 个近重复组中绝大多数只有 1 条，"
            "最大组 6 条，13 个多成员组。若按样本随机划分，同一模板的不同说法可能同时出现在 train 和 test，"
            "模型会通过“背模板”获得虚高分数；按组划分后，这种泄漏被阻断。",
        )
        add_figure(doc, FIG_DIR / "14_group_size_distribution.png", "图3  近重复组大小分布", width_cm=7.7)
    elif kind == "svm":
        add_h2(doc, "6.1  SVM 的 dev 调参与稳定性")
        add_paragraph(
            doc,
            "SVM 的 dev Macro-F1 为 0.543±0.004，Accuracy 为 0.633，seed 42 的 Macro-F1 95% CI 为 "
            "[0.508,0.589]。字符 n-gram 优于词级特征：词级最佳配置的 dev Macro-F1 为 0.520，"
            "说明短文本上的分词稀疏和分词错误会损害线性模型。C=1.0 优于 C=0.1 和 C=10.0；"
            "class_weight=balanced 没有带来稳定提升，原因是平衡权重提高了中性类召回，"
            "但同时把部分消极/积极样本推向中性，Macro-F1 没有净增。",
        )
        add_caption(doc, "表3  SVM 三个随机种子的 dev 结果", bold=True)
        add_table(
            doc,
            ["seed", "特征", "C", "Macro-F1", "Weighted-F1", "Accuracy"],
            [
                ["42", "char", "1.0", "0.5473", "0.5998", "0.6345"],
                ["43", "char", "1.0", "0.5418", "0.5968", "0.6345"],
                ["44", "char", "1.0", "0.5390", "0.5938", "0.6309"],
            ],
        )
        add_figure(doc, FIG_DIR / "06_svm_dev_tuning.png", "图1  SVM dev 调参结果", width_cm=7.7)
        add_figure(doc, FIG_DIR / "15_svm_tuning_heatmap.png", "图2  SVM 特征与 C 的调参热力图", width_cm=7.7)
        add_h2(doc, "6.2  中性类误差结构")
        add_paragraph(
            doc,
            "表4和图3揭示了最关键的误差结构：中性类 122 条中只有 19 条被正确识别（Recall=0.156），"
            "48 条被判成消极、55 条被判成积极；消极和积极的 F1 都在 0.70 左右。"
            "也就是说，SVM 实际上更接近“正/负二分类器”，Macro-F1 主要被中性类拖低。"
            "这与短文本缺乏上下文、中性边界模糊以及中性样本只占 22.4% 都有关系。",
        )
        add_caption(doc, "表4  SVM seed 42 的各类别指标", bold=True)
        add_table(
            doc,
            ["类别", "Precision", "Recall", "F1", "Support"],
            [
                ["消极", "0.6494", "0.7799", "0.7087", "209"],
                ["中性", "0.4634", "0.1557", "0.2331", "122"],
                ["积极", "0.6473", "0.7626", "0.7002", "219"],
            ],
        )
        add_figure(doc, FIG_DIR / "03_svm_dev_confusion_matrix.png", "图3  SVM dev 混淆矩阵（seed 42）", width_cm=7.7)
    elif kind == "bert":
        add_h2(doc, "6.1  BERT 的 dev 调参与稳定性")
        add_paragraph(
            doc,
            "BERT 的 dev Macro-F1 在 seed 42/43/44 上分别为 0.5978/0.6057/0.5957，均值 0.600；"
            "学习率 5e-5 明显优于 2e-5 和 3e-5。图1给出三条学习率曲线，5e-5 在 4 个 epoch 内"
            "稳定达到最高 dev Macro-F1，因此后续 FinBERT/Focal 共用该 recipe，避免重复调参。",
        )
        add_figure(doc, FIG_DIR / "16_bert_lr_tuning.png", "图1  BERT 学习率调参", width_cm=7.7)
        add_caption(doc, "表3  BERT 三个随机种子的 dev 结果", bold=True)
        add_table(
            doc,
            ["seed", "Macro-F1", "Weighted-F1", "Accuracy", "中性 F1"],
            [
                ["42", "0.5978", "0.6356", "0.6364", "0.3734"],
                ["43", "0.6057", "0.6500", "0.6709", "0.3422"],
                ["44", "0.5957", "0.6430", "0.6582", "0.3137"],
            ],
        )
        add_h2(doc, "6.2  与 SVM 的对比及误差结构")
        add_paragraph(
            doc,
            "test 上 BERT 的 Macro-F1 为 0.558±0.016，比 SVM 高约 0.049；中性 F1 从 0.168 提升到 0.305，"
            "说明上下文表示显著缓解了“中性被忽略”。但 BERT 的 Accuracy 只有 0.611，"
            "与 SVM 的 0.609 接近，说明提升主要来自三类更均衡，而不是单纯总体准确率。",
        )
        add_figure(doc, FIG_DIR / "17_bert_dev_confusion_matrix.png", "图2  BERT dev 混淆矩阵（seed 42）", width_cm=7.7)
        add_paragraph(
            doc,
            "图3的 loss 曲线显示，训练 loss 持续下降，但验证 loss 在 epoch 2 后开始回升；"
            "dev Macro-F1 仍在缓慢上升。这说明 4 epochs 已经出现一定过拟合，"
            "最终模型依靠 early stopping 和 best checkpoint 保留验证表现最好的 epoch，"
            "而不是最后一个 epoch。",
        )
        add_figure(doc, FIG_DIR / "10_train_eval_loss.png", "图3  训练与验证 loss 曲线", width_cm=7.7)
    elif kind == "finbert":
        add_h2(doc, "6.1  FinBERT 相对 BERT 的领域增益")
        add_paragraph(
            doc,
            "在 tokenizer、结构、数据划分和训练 recipe 完全一致的条件下，FinBERT 的 test Macro-F1 为 "
            "0.570±0.020，比 BERT 的 0.558±0.016 高 0.012；McNemar p=0.0346，在本 test 上达到显著。"
            "但 3 seeds 方差较大，中性 F1 基本持平（0.305→0.306），增益主要来自消极/积极类。"
            "这说明领域预训练有效，但幅度有限，不能夸大为“大幅提升”。",
        )
        add_figure(doc, FIG_DIR / "18_finbert_vs_bert_per_class_f1.png", "图1  BERT 与 FinBERT 各类别 F1", width_cm=7.7)
        add_h2(doc, "6.2  Focal Loss 的消融")
        add_paragraph(
            doc,
            "Focal Loss 在 dev 上选中 γ=1.0、α=inverse_freq。test 上 Macro-F1 为 0.574±0.008，"
            "中性 F1 从 0.306 提升到 0.339、中性召回从 0.273 提升到 0.306，但 Accuracy 从 0.623 "
            "略降到 0.621；McNemar p=0.396，整体增益不显著。图2给出 γ×α 的调参热力图，"
            "γ=1.0、α=inverse_freq 的组合在 dev 上最好，但优势并不大。",
        )
        add_figure(doc, FIG_DIR / "19_focal_tuning_heatmap.png", "图2  Focal Loss 的 γ×α 调参", width_cm=7.7)
        add_caption(doc, "表3  FinBERT 上 CE 与 Focal 的 test 对比", bold=True)
        add_table(
            doc,
            ["损失", "Macro-F1", "Accuracy", "中性 F1", "中性召回"],
            [
                ["CE", "0.570±0.020", "0.623", "0.306", "0.273"],
                ["Focal", "0.574±0.008", "0.621", "0.339", "0.306"],
            ],
        )
        add_paragraph(
            doc,
            "图3把中性类真实样本的预测方向拆开：SVM 把大量中性判成消极或积极；BERT/FinBERT 把更多"
            "中性留在中性，但仍有约三分之二被误判；Focal 的中性保留比例最高。"
            "这与 Focal 提升中性 F1、但整体 Macro-F1 提升有限的结论一致。",
        )
        add_figure(doc, FIG_DIR / "22_neutral_error_breakdown.png", "图3  中性类被误判的方向", width_cm=7.7)
    else:
        add_h2(doc, "6.1  四组指标对比")
        add_paragraph(
            doc,
            "图1给出四组 test Macro-F1 的均值和标准差，图2给出各类别 F1 热力图。"
            "SVM 的 Macro-F1 为 0.509±0.003，BERT 为 0.558±0.016，FinBERT 为 0.570±0.020，"
            "FinBERT+Focal 为 0.574±0.008。SVM 的中性 F1 只有 0.168，是 Macro-F1 偏低的主要原因；"
            "Transformer 组把中性 F1 提升到 0.30 以上，Focal 进一步到 0.339。",
        )
        add_figure(doc, FIG_DIR / "07_test_macro_f1.png", "图1  四组 test Macro-F1（mean±std）", width_cm=7.7)
        add_figure(doc, FIG_DIR / "08_test_per_class_f1.png", "图2  四组各类别 F1 热力图", width_cm=7.7)
        add_h2(doc, "6.2  统计检验与 dev/test 差距")
        add_paragraph(
            doc,
            "图3的雷达图把 Accuracy、Weighted-F1、Macro-F1 和中性 F1 放在同一尺度上："
            "SVM 在 Accuracy 上并不差，但中性 F1 明显凹陷；FinBERT+Focal 在 Macro-F1 和中性 F1 上最靠外。"
            "图4的 McNemar 矩阵显示，②→③的 p=0.0346 达到显著，③→④的 p=0.396、①→②的 p=0.423 不显著。",
        )
        add_figure(doc, FIG_DIR / "20_metric_radar.png", "图3  四组 test 指标雷达图", width_cm=7.7)
        add_figure(doc, FIG_DIR / "21_mcnemar_heatmap.png", "图4  McNemar 检验 p 值矩阵", width_cm=7.0)
        add_caption(doc, "表3  成对 McNemar 检验", bold=True)
        add_table(
            doc,
            ["模型对", "p 值", "结论"],
            [
                ["SVM vs BERT", "0.423", "不显著"],
                ["BERT vs FinBERT", "0.0346", "显著"],
                ["FinBERT vs Focal", "0.396", "不显著"],
            ],
        )
        add_paragraph(
            doc,
            "dev 与 test 的差距也需要注意：BERT 的 dev Macro-F1 0.600、test 0.558；"
            "FinBERT 为 0.588/0.570；Focal 为 0.605/0.574。dev 普遍高 0.01–0.04，"
            "说明 4 epochs 后存在一定过拟合，且 test 只有 547 条，波动会放大。"
            "因此本文不把单次 test 的小数点差异当作强结论，而是结合 3 seeds、bootstrap CI 和 McNemar 判断。",
        )
        add_figure(doc, FIG_DIR / "11_dev_vs_test.png", "图5  dev 与 test Macro-F1 对比", width_cm=7.7)


def add_contribution(doc: Document, kind: str) -> None:
    add_h1(doc, "7  个人贡献")
    texts = {
        "data": "本人负责数据获取与校验、中文过滤、标签映射、长度分桶、完全重复与近重复分组、"
                "按类别×长度桶的 70/15/15 划分，以及数据卡和统计表；数据从官方 GitHub 仓库"
                "（https://github.com/HgITSE/MapFinBen）的 MapFinSA train/valid 文件获取；"
                "对应脚本为 src/preprocess.py、src/prepare_data.py，产出 data/data_card.md、"
                "data/splits/zh_group_split_seed42.json 和长度分桶统计表。",
        "svm": "本人负责 SVM+TF-IDF 基线：char/word 特征比较、LinearSVC 与概率校准、C 与 class_weight "
               "的 dev 调参、3 seeds 训练，以及 SVM 混淆矩阵和中性类错误分析；对应 src/train_svm.py、"
               "configs/svm.yaml 和 results/svm/。",
        "bert": "本人负责 BERT-base 的共享 recipe、Trainer 训练、早停和 3 seeds 实验，"
                "并整理 loss 曲线和 BERT 错例；对应 src/train_transformer.py、configs/bert_ce.yaml、"
                "results/bert_ce/ 和 results/recipe.json。",
        "finbert": "本人负责 Mengzi-BERT-base-fin 的加载与受控替换、tokenizer/vocab/结构一致性检查、"
                   "FinBERT 与 BERT 的领域增益分析；同时实现多分类 Focal Loss、完成 γ/α 的 dev 搜索、"
                   "CE 与 Focal 消融及中性类分析；对应 configs/finbert_ce.yaml、configs/finbert_focal.yaml、"
                   "src/losses.py 和 results/finbert_ce/、results/finbert_focal/。",
        "eval": "本人负责统一指标、bootstrap 置信区间、McNemar 检验、test 锁定与一次性评估、"
                "一键图表和 Gradio Demo，并整合小组报告、课程论文、PPT 与提交包；"
                "对应 src/metrics.py、src/evaluate_test.py、src/make_figures.py、demo.py 和 report/。",
    }
    add_paragraph(doc, texts[kind] + "具体分工与可核验产出见小组《成员贡献记录》。")


def add_conclusion(doc: Document) -> None:
    add_h1(doc, "8  结论与展望")
    add_paragraph(
        doc,
        "本文围绕 CCL 2026 MapFinBen/MapFinSA 中文子集，完成了数据过滤、标签规范化、长度分桶、"
        "完全重复与近重复组划分，构建了 3,675 条中文股吧短文本的可复现实验集，"
        "并在同一份“类别 × 长度桶”分层划分上比较了 SVM+TF-IDF、BERT-base、"
        "Mengzi-BERT-base-fin 和 Focal Loss 四组方法。本地 test 上，四组 Macro-F1 依次为 "
        "0.509±0.003、0.558±0.016、0.570±0.020、0.574±0.008；FinBERT 相对 BERT 的增益显著"
        "（McNemar p=0.0346），Focal Loss 对中性类最有效，把中性 F1 从 0.306 提升到 0.339、"
        "中性召回从 0.273 提升到 0.306，但整体增益不显著（p=0.396）。",
    )
    add_paragraph(
        doc,
        "后续可以扩大本地评估集或做交叉验证，增加 seed 数量，并尝试类别重采样、阈值调整、"
        "领域继续预训练和更强的中文金融预训练模型；同时需要更细致地标注反讽、隐含情感和中性边界，"
        "以降低标签噪声对结论的影响。",
    )


def add_refs(doc: Document) -> None:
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


def build_paper(profile: dict) -> Document:
    doc = new_doc(profile)
    add_common_sections(doc)
    add_method_sections(doc)
    add_setup(doc)
    add_focus(doc, profile["focus"])
    add_contribution(doc, profile["focus"])
    add_conclusion(doc)
    add_refs(doc)
    return doc


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for profile in PAPERS:
        doc = build_paper(profile)
        path = OUT_DIR / f"{profile['file']}.docx"
        doc.save(path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
