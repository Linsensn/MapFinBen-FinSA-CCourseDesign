# 课程设计-第03组 提交包

题目：**中文金融情感分析（CCL 2026 MapFinBen / MapFinSA 中文子集）**

## 目录

```text
课程设计-第03组/
├── 源代码/
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   │   ├── README.md
│   │   ├── data_card.md / data_card.json
│   │   └── splits/zh_group_split_seed42.{json,csv}
│   ├── src/              # 数据预处理、SVM/Transformer、评估、画图、指标
│   ├── configs/
│   ├── results/          # 指标、预测、混淆矩阵、训练日志；不含模型权重
│   └── demo.py           # Gradio 单文件推理入口
├── 课程设计-第03组-汇报PPT.pptx
└── 课程设计-第03组-成员贡献记录.xlsx
```

## 当前状态

- 数据：3,675 条中文子集；train 2,578 / dev 550 / test 547。
- 划分：近重复组隔离，类别 × 长度桶（短≤10、中11–20、长≥21）联合分层。
- 四组实验均完成 3 seeds；最终 test 已评估并写入 `results/TEST_LOCK.json`。

最终 test（547 条，3 seeds mean±std）：

| 组 | Macro-F1 | Weighted-F1 | Accuracy | 中性 F1 |
|---|---:|---:|---:|---:|
| ① SVM | 0.509±0.003 | 0.565 | 0.609 | 0.168 |
| ② BERT-base | 0.558±0.016 | 0.600 | 0.611 | 0.305 |
| ③ FinBERT | 0.570±0.020 | 0.614 | 0.623 | 0.306 |
| ④ FinBERT+Focal | 0.574±0.008 | 0.613 | 0.621 | 0.339 |

McNemar：②vs③ p=0.0346（显著），③vs④ p=0.396（不显著）。

## 运行

```powershell
# 在“源代码”目录下
git clone https://github.com/HgITSE/MapFinBen.git
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_train.json data\raw\
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_valid.json data\raw\
python -m src.prepare_data --force
python -m src.train_svm --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force
python -m src.train_transformer --config configs/bert_ce.yaml --mode tune_recipe --force
python -m src.train_transformer --config configs/bert_ce.yaml --mode final --seeds 42 43 44 --force
python -m src.train_transformer --config configs/finbert_ce.yaml --mode final --seeds 42 43 44 --force
python -m src.train_transformer --config configs/finbert_focal.yaml --mode tune_focal --force
python -m src.train_transformer --config configs/finbert_focal.yaml --mode final --seeds 42 43 44 --force
python -m src.evaluate_test --seeds 42 43 44
python -m src.make_figures --seed 42
python demo.py
```

`tests/` 和论文/PPT/成员贡献记录的生成脚本只保留在 Git 仓库里，不放进提交包；提交包只放运行项目需要的 `src/`。

原始数据和模型权重不提交；`data/README.md` 给出下载地址与 SHA-256。详细说明见 `源代码/README.md`。

## 说明

- 官方 test 未公开；本项目使用类别 × 长度桶的组级分层 70/15/15，test=547，结论只在本协议内比较。
- 中文子集是股吧短文本，中性类只占 22.37%，不是“中性占绝大多数”。
- 5 人分工见 `课程设计-第03组-成员贡献记录.xlsx` 的“分工方案”工作表。
