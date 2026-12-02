# 实验结果目录

本目录保存课程设计需要提交的结果，不保存模型权重。

```text
results/
├── svm/  bert_ce/  finbert_ce/  finbert_focal/
│   ├── summary_dev.csv
│   ├── seed42/ seed43/ seed44/
│   │   ├── metrics_dev.json
│   │   ├── train_log.csv（Transformer）
│   │   ├── metrics_test.json
│   │   ├── test_predictions.csv
│   │   ├── bad_cases_test.csv
│   │   └── classification_report_test.csv
├── recipe.json                  # BERT-base dev 选出的共享 recipe
├── finbert_focal/focal_recipe.json
├── test_summary.csv             # 每组每 seed 的 test 指标
├── test_summary_mean.csv        # 3 seeds mean±std
├── test_mcnemar.csv
├── TEST_LOCK.json               # test 只评一次的锁
├── figures/                     # 一键图表
└── tables/                      # 报告表格
```

- 四组实验都使用同一份“类别 × 长度桶”分层 split。
- 调参只读 dev；test 在全部调参结束后只评一次。
- `model.joblib`、Transformer checkpoint 等权重文件由 `.gitignore` 排除，不进入提交包。
- 最终提交前运行 `python scripts/make_submission.py`，会把本目录复制到 `submission/课程设计-第03组/源代码/results/`。
