# MapFinBen-FinSA-CCourseDesign

郑州大学《自然语言处理》课程设计（选题 16）：**中文金融情感分析**，基于 CCL 2026 MapFinBen / MapFinSA 中文子集，完成传统机器学习基线、中文 BERT、金融领域预训练 BERT 与 Focal Loss 的对照消融实验，并附带 Gradio 推理 Demo、评测/绘图脚本与课程设计报告。

> **当前状态：M1（评测骨架 + SVM 基线）已完成。** 数据、划分、环境与 SVM dev 结果已可复现；BERT/FinBERT/Focal 训练与最终 test 评估尚未开始。

## 1. 任务与数据（重要说明）

- 任务：三分类情感分析，标签为 `消极 / 中性 / 积极`，编码 `0 / 1 / 2`。
- 数据：MapFinSA（CroFinSA）是多语种金融情感基准；本课程设计只使用**中文子集**。
- 中文子集是**股吧/论坛短文本**，不是财报或新闻长文本：平均约 18 字，最长 64 字，含大量口语、反讽、股票代码和短碎片。
- 中文子集类别比例约为：积极 39.5%、消极 38.1%、中性 22.4%。**中性是少数类，不是“占绝大多数”**；Focal Loss 的假设会按真实分布重写。
- 官方 test（1,200 条）未公开。本项目合并公开 train+valid，按近重复组分层 70/15/15，得到本地 train/dev/test；这是**课程设计本地协议**，不与 CCL 2026 榜单直接比较。
- 数据卡与已知限制见 [`data/data_card.md`](data/data_card.md)（运行数据脚本后生成）和 [`data/README.md`](data/README.md)。

## 2. 环境

推荐 Windows + NVIDIA GPU（本机 RTX 4060 Laptop 8GB）。项目使用 Python 3.12，并复用已有的 CUDA 版 PyTorch：

```powershell
# 1) 在仓库根目录创建 venv，继承已有 torch（避免重复下载 2GB+）
D:\Anaconda\Anaconda3\envs\nlp-exp3\python.exe -m venv --system-site-packages .venv

# 2) 安装其余依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果 `torch` 没有继承成功，按需安装 CUDA 版本：

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## 3. M0：数据准备

```powershell
python data/download.py
python scripts/prepare_data.py --force
python -m pytest tests/test_data.py -q
```

生成：

```text
data/processed/zh_all.csv / zh_train.csv / zh_dev.csv / zh_test.csv
data/splits/zh_group_split_seed42.json
data/stats/*.csv
data/data_card.json / data_card.md
```

### M0 核对结果

- 公开原始数据：20,664 条（train 19,464 + valid 1,200），四语种混合；中文只占 3,688 条。
- 中文清洗：完全重复删除 6 条；3 组/7 行“完全重复但标签冲突”整组删除；最终 **3,675 条**。
- 最终类别：消极 1,401（38.12%）、中性 822（22.37%）、积极 1,452（39.51%）。
- 本地划分：train 2,574 / dev 551 / test 550；各组按近重复组隔离，test 只评一次。
- 近重复：3,643 组，最大组 6 条，13 个多成员组；已确认没有组跨 split。
- 测试：`python -m pytest tests/test_data.py -q` → **6 passed**。

## 4. M1：评测骨架 + SVM 基线

```powershell
python scripts/train_svm.py --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force
python scripts/make_figures.py --seed 42
```

M1 只读 train/dev，**没有读取 test**；最终 test 评估留到 M3。

SVM 调参结果（dev Macro-F1）：char n-gram 明显优于 jieba 词 n-gram；最佳配置为 `char(1,4)`、`C=1.0`、`class_weight=None`。三个 seeds 的 dev Macro-F1 约 0.550–0.565，Accuracy 约 0.646–0.657；主要错误是**中性类召回极低**（seed 42：Recall 0.139，F1 0.225），这是后续 BERT/FinBERT/Focal Loss 需要重点解释的现象。

![SVM dev 混淆矩阵](report/figures/03_svm_dev_confusion_matrix.png)

## 5. 计划中的实验（4 组，标准版）

| 组 | 模型 | 目的 |
|---|---|---|
| ① | SVM + TF-IDF | 传统稀疏特征基线；char/word n-gram 在 dev 上选一个 |
| ② | `bert-base-chinese` + CE | 通用中文 BERT 基线 |
| ③ | `Langboat/mengzi-bert-base-fin` + CE | 金融领域预训练增益；与②同 tokenizer/vocab/结构 |
| ④ | 同③ + Focal Loss | 少数类/难样本损失对照；gamma/alpha 仅在 dev 上调 |

- ②③④ 共用同一训练 recipe，避免“调参差异”混入消融；④只改损失。
- 3 个随机种子：42 / 43 / 44；报告 mean±std、bootstrap 95% CI、McNemar。
- test 只在全部调参结束后评一次，并由 `TEST_LOCK.json` 防重复评估。

## 6. 目录结构

```text
configs/        YAML 配置（base/svm/bert_ce/finbert_ce/finbert_focal/demo）
data/           下载、清洗、划分、数据卡；raw/processed 不入 Git
src/            预处理、模型、损失、指标、训练/推理（库代码）
scripts/        CLI 入口：prepare_data / train_svm / make_figures / make_paper_docx
tests/          单元测试（pytest），不是数据的 test split
results/        每组每 seed 的指标、预测、日志；模型权重不入 Git
demo.py         Gradio 单文件推理入口
report/         课程设计报告、课程论文、图表、6 份个人论文模板/分工
```

> **目录说明**：`tests/` 是代码单元测试，和 `data/processed/zh_test.csv` 的数据划分不是一回事；`scripts/` 是命令行入口，`src/` 是可复用库代码。课程提交时会把 `src/`、`configs/`、`results/` 放进 `源代码/`，`scripts/` 作为一键运行入口一并保留，`tests/` 作为开发自检目录；如果老师要求严格只保留 `src/ configs/ results/`，可以在提交包中删掉 `tests/` 和 `scripts/`（但 README 的命令需要相应改成 `python -m ...`）。

> **代码注释约定**：每个 `.py` 文件开头用中文说明这个文件做什么；只在关键步骤写一行中文注释，变量名和函数名保留英文，方便对应论文里的术语。

## 7. 课程要求对齐

- 课程文档要求每组不超过 5 人；本项目按用户确认的 **6 人已获批准** 执行，分工与个人贡献会写入 `report/分工与贡献.md`。
- 课程要求每人提交一篇按《郑州大学学报（工学版）》模板排版的 PDF 论文；本项目提供 1 份小组 Markdown 报告 + 6 份个人论文模板/共享结果，个人论文由成员独立撰写。
- 课程要求保存预测文件与评价结果；评测脚本会输出 `test_predictions.csv`、`metrics.json`、混淆矩阵和日志。
- 课程论文初稿：[202315000822-刘欣然-课程论文-初稿.docx](<report/202315000822-刘欣然-课程论文-初稿.docx>)
- 成员贡献记录（3 套分工方案）：[课程设计-第03组-成员贡献记录.xlsx](<submission/课程设计-第03组/课程设计-第03组-成员贡献记录.xlsx>)
- 阶段汇报 PPT（M1 版）：[课程设计-第03组-汇报PPT.pptx](<submission/课程设计-第03组/课程设计-第03组-汇报PPT.pptx>)

## 8. 引用

- MapFinBen / CroFinSA 数据集仓库：<https://github.com/HgITSE/MapFinBen>
- 具体论文引用在报告 `references` 中补齐；使用数据前请遵守仓库许可与 CCL 评测规范。

## 9. 免责声明

本项目仅用于课程设计与学术研究，不构成任何投资建议。论坛文本可能包含冒犯性内容，Demo 仅做情感分类演示。
