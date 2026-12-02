# 金融领域预训练 BERT 在中文股吧情感分析中的增益

> 个人论文模板（成员D）；最终按《郑州大学学报（工学版）》模板排版。

## 摘要

在保持 tokenizer、12 层/768 维结构和训练 recipe 不变的前提下，把 `bert-base-chinese` 换成 `Langboat/mengzi-bert-base-fin`，检验金融领域预训练的增益。test Macro-F1 从 0.558 提到 0.570，McNemar p=0.0346，说明领域预训练在本 test 上有显著但幅度不大的增益。

**关键词：** FinBERT；领域预训练；Mengzi-BERT；受控对照

## 1 引言

- 金融领域预训练模型的动机。
- 现有对比常见的混淆变量：tokenizer、层数、超参数。

## 2 方法

- `mengzi-bert-base-fin` 与 `bert-base-chinese` 的 vocab/config 相同：21128 词表、12 层、768 维、12 头、3072 前馈。
- 只替换预训练权重；②③共用同一 recipe。
- 这样②→③的差异才能归因于领域权重，而不是调参。

## 3 实验设置

- 同一 train/dev/test；3 seeds。
- 评价：Macro-F1、Weighted-F1、Accuracy、中性 F1、McNemar。

## 4 结果

test（3 seeds）：Macro-F1 **0.570±0.020**，Weighted-F1 0.614，Accuracy 0.623，中性 F1 0.306。

- 相比 BERT-base，Macro-F1 +0.012，中性 F1 基本持平（0.305→0.306）。
- McNemar p=0.0346，在本 test 上显著；但 3 seeds 方差较大，仍需谨慎。
- 可能原因：股吧短文本与正式金融语料存在域差异；中性标签本身边界模糊。

可复用图表：`../figures/07_test_macro_f1.png`、`09_test_confusion_matrices.png`。

## 5 错例分析

【对比 BERT 与 FinBERT 在同一批 test 样本上的预测差异。】

## 6 个人贡献

【写清本人承担的模型加载、受控变量检查、训练、结果和领域分析。】

## 7 结论

【总结领域预训练的收益边界，以及“同结构对照”的重要性。】

## 参考文献

【FinBERT、Mengzi、领域预训练相关文献。】
