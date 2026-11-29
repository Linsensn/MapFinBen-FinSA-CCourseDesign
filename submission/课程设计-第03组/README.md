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
│   ├── src/
│   ├── configs/
│   ├── results/          # 指标、预测、混淆矩阵、训练日志；不含模型权重
│   └── scripts/          # 只放运行脚本：check_env / prepare_data / train_svm / make_figures
├── 课程设计-第03组-汇报PPT.pptx
└── 课程设计-第03组-成员贡献记录.xlsx
```

## 当前状态

- M0：数据、划分、数据卡完成。
- M1：SVM+TF-IDF 基线、dev 调参、3 seeds、评测与图表完成；**test 尚未评估**。
- M2/M3：BERT-base、FinBERT、Focal Loss 与最终 test 评估待补；论文和 PPT 中对应数字标记为“待补”。

## 运行

```powershell
# 在“源代码”目录下
python data/download.py
python scripts/prepare_data.py --force
python scripts/train_svm.py --config configs/svm.yaml --seeds 42 43 44 --tune-seed 42 --force
python scripts/make_figures.py --seed 42
```

`tests/` 和论文/PPT/成员贡献记录的生成脚本只保留在 Git 仓库里，不放进提交包；提交包只放运行项目需要的 4 个脚本。

原始数据和模型权重不提交；`data/README.md` 给出下载地址与 SHA-256。详细说明见 `源代码/README.md`。

## 说明

- 官方 test 未公开，本项目使用本地近重复组分层 70/15/15 的 test=550，结论只在本协议内比较。
- 中文子集是股吧短文本，中性类只占 22.37%，不是“中性占绝大多数”。
- 6 人分工见 `课程设计-第03组-成员贡献记录.xlsx` 的“推荐方案（流水线）”工作表；另附两套备选方案。
