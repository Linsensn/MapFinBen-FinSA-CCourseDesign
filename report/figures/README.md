# 图表清单与分工建议

本目录的 `01–22` 由 `python -m src.make_figures --seed 42` 自动生成；`23–25` 需要手动截 Demo 页面。

## 自动生成图

| 文件 | 内容 | 建议使用人 | 对应章节 |
|---|---|---|---|
| `01_dataset_class_distribution.png` | 三类样本数量分布 | 数据 | 数据统计 |
| `02_dataset_length_hist.png` | 文本长度直方图与分桶线 | 数据 | 数据统计 |
| `03_svm_dev_confusion_matrix.png` | SVM dev 混淆矩阵 | SVM | SVM 结果 |
| `04_svm_dev_per_class_f1.png` | SVM dev 各类别 F1 | SVM | SVM 结果 |
| `05_svm_dev_confidence.png` | SVM dev 置信度分布 | SVM | SVM 错例分析 |
| `06_svm_dev_tuning.png` | SVM 调参柱状图 | SVM | 超参数选择 |
| `07_test_macro_f1.png` | 四组 test Macro-F1 | 评测 | 主结果 |
| `08_test_per_class_f1.png` | 四组各类别 F1 热力图 | 评测 | 主结果 |
| `09_test_confusion_matrices.png` | 四组 test 混淆矩阵 | FinBERT+Focal | 主结果/错例 |
| `10_train_eval_loss.png` | 训练/验证 loss 曲线 | BERT | 训练过程 |
| `11_dev_vs_test.png` | dev 与 test Macro-F1 对比 | 评测 | 结果讨论 |
| `12_split_composition.png` | 三个 split 的类别/长度组成 | 数据 | 划分协议 |
| `13_length_by_label.png` | 不同类别的文本长度箱线图 | 数据 | 数据统计 |
| `14_group_size_distribution.png` | 近重复组大小分布 | 数据 | 近重复处理 |
| `15_svm_tuning_heatmap.png` | SVM 特征×C 调参热力图 | SVM | 超参数选择 |
| `16_bert_lr_tuning.png` | BERT 学习率调参曲线 | BERT | 超参数选择 |
| `17_bert_dev_confusion_matrix.png` | BERT dev 混淆矩阵 | BERT | BERT 结果 |
| `18_finbert_vs_bert_per_class_f1.png` | BERT 与 FinBERT 各类别 F1 对比 | FinBERT+Focal | 领域预训练 |
| `19_focal_tuning_heatmap.png` | Focal γ×α 调参热力图 | FinBERT+Focal | Focal 调参 |
| `20_metric_radar.png` | 四组 test 指标雷达图 | 评测 | 主结果 |
| `21_mcnemar_heatmap.png` | McNemar 检验 p 值矩阵 | 评测 | 显著性检验 |
| `22_neutral_error_breakdown.png` | 中性类被误判的方向 | FinBERT+Focal | 中性类分析 |

## 需要手动截的 Demo 图

先启动：

```powershell
python demo.py
```

浏览器打开 `http://127.0.0.1:7860`，截三张图，保存到本目录：

| 文件名 | 截图内容 | 建议 |
|---|---|---|
| `23_demo_interface.png` | Demo 初始界面，含输入框、按钮、右侧输出区 | 浏览器窗口 1280×800 左右，不要带书签栏 |
| `24_demo_positive.png` | 输入积极示例并点击“开始分析”后的结果 | 示例：`公司预计上半年净利润同比增长30%～50%，业绩超出市场预期` |
| `25_demo_negative_or_neutral.png` | 输入消极或中性示例后的结果 | 示例：`这只股票明天肯定大跌，赶紧跑` 或 `公司公告称董事会换届，具体经营计划尚未披露` |

截图要求：

- 保留页面标题、输入文本、预测标签和三类置信度；
- 不要出现任务栏、浏览器收藏夹、个人信息；
- 用 PNG，文件名严格按上表，放在 `report/figures/`；
- 如果只截一张，至少保留 `23_demo_interface.png`。

## 按 5 人分工的建议

| 成员 | 主要图 | 数量 |
|---|---|---:|
| 数据与预处理 | 01、02、12、13、14 | 5 |
| SVM 基线 | 03、04、05、06、15 | 5 |
| BERT-base | 10、16、17 | 3 |
| FinBERT + Focal | 09、18、19、22 | 4 |
| 评测与文档 | 07、08、11、20、21 + Demo 23–25 | 8 |

数据与评测的图最多，符合这两块工作量较大的实际；BERT 的图少但训练与调参耗时，个人论文可结合 loss 曲线和错例展开。
