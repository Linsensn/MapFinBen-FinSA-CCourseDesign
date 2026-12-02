# 基于 TF-IDF 与 SVM 的中文金融情感基线

> 个人论文模板（成员B）；最终按《郑州大学学报（工学版）》模板排版。

## 摘要

在 MapFinSA 中文股吧短文本上构建 char/word TF-IDF + LinearSVC 基线，在 dev 上选择 C、class_weight 和特征类型，并用 3 个 seed 报告 test 结果。重点分析 SVM 为什么把中性类推向两极。

**关键词：** SVM；TF-IDF；中文金融情感；概率校准；基线

## 1 引言

- 传统稀疏特征基线的意义。
- 短文本上 char n-gram 与词级特征的差异。

## 2 方法

- 字符 n-gram（1,4）与 jieba 词 n-gram（1,2）。
- LinearSVC 目标与 C 的作用。
- sigmoid 概率校准；`class_weight` 的作用。

## 3 实验设置

- train 2,578 / dev 550 / test 547；类别 × 长度桶联合分层。
- C∈{0.1,1,10}；class_weight∈{None,balanced}；seed 42/43/44。
- 只在 dev 上选参，test 在全部调参结束后只评一次。

## 4 结果

test（3 seeds）：Macro-F1 **0.509±0.003**，Weighted-F1 0.565，Accuracy 0.609，中性 F1 0.168。

- char n-gram 优于词级特征。
- C=1.0 最稳；class_weight 没有带来稳定净增益。
- 中性类几乎被放弃：test 中性召回 0.104。

可复用图表：`../figures/03_svm_dev_confusion_matrix.png`、`07_test_macro_f1.png`。

## 5 错例分析

【从 `results/svm/seed42/bad_cases_test.csv` 中选 3–5 条，分析中性/反讽/超短文本错误。】

## 6 个人贡献

【写清本人承担的 SVM 代码、调参、校准、结果和错例分析。】

## 7 结论

【总结 SVM 的强项和局限，以及它对后续 BERT 对照的意义。】

## 参考文献

【SVM、TF-IDF、scikit-learn 相关文献。】
