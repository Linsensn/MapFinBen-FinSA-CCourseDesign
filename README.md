# MapFinBen-FinSA-CCourseDesign

郑州大学《自然语言处理》课程设计（选题 16）：**中文金融情感分析**，基于 CCL 2026 MapFinBen / MapFinSA 中文子集，完成传统机器学习基线、中文 BERT、金融领域预训练 BERT 与 Focal Loss 的对照消融实验，并附带 Gradio 推理 Demo、评测/绘图脚本与课程设计报告。

> **当前状态：M4（Demo、报告、提交包）已完成。** 四组实验、最终 test、Gradio Demo、小组报告和 6 份个人论文模板均已产出；test 已加锁，不重复评估。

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
python -m src.prepare_data --force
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
python -m src.train_svm --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force
python -m src.make_figures --seed 42
```

M1 只读 train/dev，**没有读取 test**；最终 test 评估留到 M3。

SVM 调参结果（dev Macro-F1）：char n-gram 明显优于 jieba 词 n-gram；最佳配置为 `char(1,4)`、`C=1.0`、`class_weight=None`。三个 seeds 的 dev Macro-F1 约 0.550–0.565，Accuracy 约 0.646–0.657；主要错误是**中性类召回极低**（seed 42：Recall 0.139，F1 0.225），这是后续 BERT/FinBERT/Focal Loss 需要重点解释的现象。

![SVM dev 混淆矩阵](report/figures/03_svm_dev_confusion_matrix.png)

## 5. M2/M3：四组实验与最终 test

```powershell
# ② BERT-base：先选共享 recipe，再跑 3 seeds
python -m src.train_transformer --config configs/bert_ce.yaml --mode tune_recipe --force
python -m src.train_transformer --config configs/bert_ce.yaml --mode final --seeds 42 43 44 --force

# ③ FinBERT：复用 recipe
python -m src.train_transformer --config configs/finbert_ce.yaml --mode final --seeds 42 43 44 --force

# ④ FinBERT+Focal：先搜 gamma/alpha，再跑 3 seeds
python -m src.train_transformer --config configs/finbert_focal.yaml --mode tune_focal --force
python -m src.train_transformer --config configs/finbert_focal.yaml --mode final --seeds 42 43 44 --force

# 全部调参结束后，test 只评一次
python -m src.evaluate_test --seeds 42 43 44
```

最终 test（550 条，3 seeds mean±std）：

| 组 | 模型 | Macro-F1 | Weighted-F1 | Accuracy | 中性 F1 |
|---|---|---:|---:|---:|---:|
| ① | SVM+TF-IDF | 0.499±0.010 | 0.558 | 0.606 | 0.143 |
| ② | BERT-base-chinese+CE | 0.574±0.016 | 0.616 | 0.627 | 0.315 |
| ③ | Mengzi-BERT-base-fin+CE | 0.583±0.010 | 0.623 | 0.630 | 0.346 |
| ④ | Mengzi-BERT-base-fin+Focal | 0.591±0.007 | 0.624 | 0.624 | 0.393 |

- 共享 recipe：BERT-base dev 上选中 `lr=5e-5`、4 epochs，冻结给③④。
- Focal 只在 dev 上选：`γ=0.5`、`α=inverse_freq`。
- McNemar：②vs③ p=0.184，③vs④ p=0.500，①vs② p=0.712，均不显著；报告里按“方向一致但证据有限”写。
- test 结果在 `results/TEST_LOCK.json` 锁定后不再重评。

![四组 test Macro-F1](report/figures/07_test_macro_f1.png)

### M4：Demo、报告与提交包

```powershell
# Gradio 单文件 Demo（默认 FinBERT+Focal seed42）
python demo.py
```

- Demo：[`demo.py`](demo.py)
- 小组报告：[`report/课程设计报告.md`](report/课程设计报告.md)
- 6 份个人论文模板：[`report/individual_papers/`](report/individual_papers/README.md)
- 分工说明：[`report/分工与贡献.md`](report/分工与贡献.md)
- 提交包：[`submission/课程设计-第03组/`](submission/课程设计-第03组/README.md)

## 6. 目录结构

```text
configs/        YAML 配置（base/svm/bert_ce/finbert_ce/finbert_focal/demo）
data/           下载、清洗、划分、数据卡；raw/processed 不入 Git
src/            数据预处理、SVM/Transformer 训练、test 评估、画图、指标
scripts/        只放本地生成论文/PPT/贡献记录/提交包的工具，不随提交包
tests/          单元测试（pytest），不是数据的 test split
results/        每组每 seed 的指标、预测、日志；模型权重不入 Git
demo.py         Gradio 单文件推理入口（标签 + 三类置信度）
report/         课程设计报告、课程论文、图表、6 份个人论文模板/分工
```

> **目录说明**：运行项目只需要 `src/`、`configs/`、`data/`、`results/`、`demo.py`；`tests/` 和 `scripts/` 只留在 Git 仓库做开发自检和生成材料，不放进课程提交包。提交包里的 `源代码/` 保留 `src/`、`configs/`、`results/`、`demo.py`、`README.md`、`requirements.txt`、`data/README.md`（外加数据卡和 split 清单）。

> **代码注释约定**：每个 `.py` 文件开头用中文说明这个文件做什么；只在关键步骤写一行中文注释，变量名和函数名保留英文，方便对应论文里的术语。

## 7. 课程要求对齐

- 课程文档要求每组不超过 5 人；本项目按用户确认的 **6 人已获批准** 执行，分工与个人贡献会写入 `report/分工与贡献.md`。
- 课程要求每人提交一篇按《郑州大学学报（工学版）》模板排版的 PDF 论文；本项目提供 1 份小组 Markdown 报告 + 6 份个人论文模板/共享结果，个人论文由成员独立撰写。
- 课程要求保存预测文件与评价结果；评测脚本会输出 `test_predictions.csv`、`metrics.json`、混淆矩阵和日志。
- 课程论文（最终 PDF）：[202315000822-刘欣然-课程论文.pdf](<report/202315000822-刘欣然-课程论文.pdf>)；可编辑 DOCX：[202315000822-刘欣然-课程论文.docx](<report/202315000822-刘欣然-课程论文.docx>)
- 成员贡献记录（3 套分工方案）：[课程设计-第03组-成员贡献记录.xlsx](<submission/课程设计-第03组/课程设计-第03组-成员贡献记录.xlsx>)
- 汇报 PPT（M3/M4 版）：[课程设计-第03组-汇报PPT.pptx](<submission/课程设计-第03组/课程设计-第03组-汇报PPT.pptx>)

## 8. 引用

- MapFinBen / CroFinSA 数据集仓库：<https://github.com/HgITSE/MapFinBen>
- 具体论文引用在报告 `references` 中补齐；使用数据前请遵守仓库许可与 CCL 评测规范。

## 9. 免责声明

本项目仅用于课程设计与学术研究，不构成任何投资建议。论坛文本可能包含冒犯性内容，Demo 仅做情感分类演示。
