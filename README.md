# MapFinBen-FinSA-CCourseDesign

郑州大学《自然语言处理》课程设计（选题 16）：**中文金融情感分析**。基于 CCL 2026 MapFinBen / MapFinSA 中文子集，在**近重复组隔离 + 类别 × 长度桶联合分层**的本地划分上，比较 SVM、中文 BERT、金融领域 BERT 和 Focal Loss 四组方法，并提供评测、图表、Gradio Demo、课程论文和提交包。

## 1. 任务与数据

- 任务：三分类情感分析，标签为 `消极 / 中性 / 积极`，编码 `0 / 1 / 2`。
- 数据：MapFinSA（CroFinSA）中文子集；公开 train 19,464 条、valid 1,200 条，官方 test 未公开。
- 清洗后：**3,675 条**；消极 1,401（38.12%）、中性 822（22.37%）、积极 1,452（39.51%）。
- 本地划分：**train 2,578 / dev 550 / test 547**，固定 seed=42。
- 长度分桶：短 `≤10` 字、中 `11–20` 字、长 `≥21` 字；三个 split 的长度比例接近：

| split | 总数 | 短(≤10) | 中(11–20) | 长(≥21) |
|---|---:|---:|---:|---:|
| train | 2,578 | 742（28.78%） | 949（36.81%） | 887（34.41%） |
| dev | 550 | 159（28.91%） | 202（36.73%） | 189（34.36%） |
| test | 547 | 157（28.70%） | 202（36.93%） | 188（34.37%） |

划分规则：

1. 先按近重复关系把文本分成组，字符 3-gram Jaccard ≥0.8 且长度差 ≤8 的文本同组；整组不拆。
2. 组标签取组内多数标签；组内长度取中位字符数，映射到三个长度桶。
3. 在 `(label_id, length_bucket)` 的每个单元格内，按组累计样本量分 70/15/15。
4. 硬检查：组不跨 split、同一文本不跨 split、每个 split 三类齐全。

官方 test 未公开，本地 test 只是课程设计评估集，不与 CCL 2026 榜单直接比较。详见 [`data/data_card.md`](data/data_card.md) 和 [`data/README.md`](data/README.md)。

## 2. 环境

```powershell
D:\Anaconda\Anaconda3\envs\nlp-exp3\python.exe -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

主要版本：Python 3.12.16、PyTorch 2.5.1+cu121、Transformers 4.46.3、scikit-learn 1.9.1、Gradio 5.9.1。GPU 为 RTX 4060 Laptop 8GB。

## 3. 复现流程

```powershell
# 1) 从官方仓库获取原始数据（官方 test 未公开）
git clone https://github.com/HgITSE/MapFinBen.git
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_train.json data\raw\
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_valid.json data\raw\
python -m src.prepare_data --force

# 2) 数据完整性与长度分层检查
python -m pytest tests/test_data.py -q

# 3) SVM：dev 调参 + 3 seeds
python -m src.train_svm --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force

# 4) BERT：先选共享 recipe，再跑 3 seeds
python -m src.train_transformer --config configs/bert_ce.yaml --mode tune_recipe --force
python -m src.train_transformer --config configs/bert_ce.yaml --mode final --seeds 42 43 44 --force

# 5) FinBERT：复用 recipe
python -m src.train_transformer --config configs/finbert_ce.yaml --mode final --seeds 42 43 44 --force

# 6) Focal：dev 上选 gamma/alpha，再跑 3 seeds
python -m src.train_transformer --config configs/finbert_focal.yaml --mode tune_focal --force
python -m src.train_transformer --config configs/finbert_focal.yaml --mode final --seeds 42 43 44 --force

# 7) 全部调参结束后，test 只评一次并写 TEST_LOCK
python -m src.evaluate_test --seeds 42 43 44

# 8) 一键图表
python -m src.make_figures --seed 42
```

共享 recipe：`max_len=96`、batch=32、`lr=5e-5`、4 epochs、warmup=0.1、weight decay=0.01、early stopping patience=2。Focal 在 dev 上选中 `γ=1.0`、`α=inverse_freq`。

## 4. 四组实验与最终结果

| 组 | 模型 | 损失 | 作用 |
|---|---|---|---|
| ① | SVM+TF-IDF | hinge | 传统稀疏特征基线 |
| ② | BERT-base-chinese | CE | 通用中文预训练基线 |
| ③ | Mengzi-BERT-base-fin | CE | 金融领域预训练增益 |
| ④ | Mengzi-BERT-base-fin | Focal | 少数类/难例损失对照 |

最终 test（547 条，3 seeds mean±std）：

| 组 | Macro-F1 | Weighted-F1 | Accuracy | 中性 F1 |
|---|---:|---:|---:|---:|
| ① SVM | 0.509±0.003 | 0.565 | 0.609 | 0.168 |
| ② BERT-base | 0.558±0.016 | 0.600 | 0.611 | 0.305 |
| ③ FinBERT | 0.570±0.020 | 0.614 | 0.623 | 0.306 |
| ④ FinBERT+Focal | **0.574±0.008** | 0.613 | 0.621 | **0.339** |

- ②→③：Macro-F1 +0.012，McNemar `p=0.0346`，在本 test 上达到显著。
- ③→④：Macro-F1 +0.004，`p=0.396`，不显著；Focal 主要提升中性 F1（0.306→0.339）和中性召回（0.273→0.306），Accuracy 略降。
- ①→②：`p=0.423`，不显著。

![四组 test Macro-F1](report/figures/07_test_macro_f1.png)

## 5. Demo、报告与提交包

```powershell
python demo.py
```

- Gradio Demo：[`demo.py`](demo.py)，默认加载 `FinBERT+Focal seed42`，输出标签和三类置信度。
- 课程论文：[`report/202315000822-刘欣然-课程论文.pdf`](<report/202315000822-刘欣然-课程论文.pdf>)
- 小组报告：[`report/课程设计报告.md`](report/课程设计报告.md)
- 5 份个人论文（模板 + DOCX/PDF 成品）：[`report/individual_papers/`](report/individual_papers/README.md)
- 分工说明：[`report/分工与贡献.md`](report/分工与贡献.md)
- 提交包：[`submission/课程设计-第03组/`](submission/课程设计-第03组/README.md)

提交包不含原始数据、模型权重和 test 原始文本；`results/TEST_LOCK.json` 记录最终 test 只评一次。

## 6. 目录结构

```text
configs/        base / svm / bert_ce / finbert_ce / finbert_focal
data/           数据卡、split、统计；raw/processed 不入 Git
src/            prepare_data / preprocess / train_svm / train_transformer / evaluate_test / make_figures
scripts/        只放本地生成论文/PPT/贡献记录/提交包的工具，不随提交包
tests/          单元测试（pytest），不是数据的 test split
results/        每组每 seed 的指标、预测、日志；模型权重不入 Git
demo.py         Gradio 单文件推理入口
report/         课程论文、小组报告、图表、5 份个人论文（DOCX/PDF）
```

## 7. 课程要求对齐

- 课程文档要求每组不超过 5 人；本项目为 **5 人**，符合要求。
- 课程要求至少 1 种基线 + 1 种改进，并使用相同数据划分和评价指标；本项目四组实验都使用同一份长度分层 split。
- 课程要求保存预测文件与评价结果；评测脚本输出 `test_predictions.csv`、`metrics_test.json`、混淆矩阵和 `bad_cases_test.csv`。
- 课程要求每人提交一篇按《郑州大学学报（工学版）》模板排版的 PDF 论文；本项目提供小组报告 + 5 份个人论文模板，个人论文由成员独立撰写。

## 8. 引用与免责声明

- 数据集仓库：<https://github.com/HgITSE/MapFinBen>
- 具体论文引用见 `report/课程设计报告.md` 的参考文献。
- 本项目仅用于课程设计与学术研究，不构成投资建议；论坛文本可能包含冒犯性内容。
