# 实验结果目录

本目录保存课程设计需要提交的结果，不保存模型权重。

```text
results/
├── svm/
│   ├── summary_dev.csv / summary_dev.json
│   ├── train_svm.log
│   ├── tuning_seed42/
│   │   ├── tuning_dev.csv
│   │   ├── best_config.json
│   │   └── run_meta.json
│   └── seed42/ seed43/ seed44/
│       ├── metrics_dev.json
│       ├── predictions_dev.csv
│       ├── classification_report_dev.csv
│       ├── confusion_matrix_dev.csv
│       └── run_meta.json
├── figures/        # 一键图表输出（提交包中会复制到 results/figures）
└── tables/         # 报告表格（提交包中会复制到 results/tables）
```

- 当前只有 SVM 的 **dev** 结果；test 在 M3 才评估。
- `model.joblib`、Transformer checkpoint 等权重文件由 `.gitignore` 排除，不进入提交包。
- 最终提交前运行 `python scripts/make_submission.py`，会把本目录复制到 `submission/课程设计-第03组/源代码/results/`。
