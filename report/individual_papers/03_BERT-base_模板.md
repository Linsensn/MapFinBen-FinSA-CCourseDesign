# BERT-base-chinese 微调与中文金融情感基线

> 个人论文模板（成员C）；最终按《郑州大学学报（工学版）》模板排版。

## 摘要

使用 `bert-base-chinese` 在 MapFinSA 中文子集上做三分类微调，说明 12 层 Transformer、`[CLS]` 分类头、交叉熵和共享训练 recipe。报告 3 个 seed 的 dev/test 结果，并与 SVM、FinBERT 对照。

**关键词：** BERT；中文预训练；文本分类；微调；Macro-F1

## 1 引言

- 预训练语言模型相对于稀疏特征的优势。
- 本文关注“通用中文 BERT 能否改善中性类”。

## 2 方法

- BERT 12 层 Encoder；`[CLS]` → 线性层 → softmax。
- 交叉熵损失。
- max_len=96、batch=32、lr=5e-5、4 epochs、warmup=0.1、early stopping=2。

## 3 实验设置

- 数据划分与 SVM 完全一致。
- 在 dev 上比较 lr {2e-5,3e-5,5e-5}，选中 5e-5；冻结给 FinBERT/Focal。
- seed 42/43/44。

## 4 结果

test（3 seeds）：Macro-F1 **0.558±0.016**，Weighted-F1 0.600，Accuracy 0.611，中性 F1 0.305。

- 相比 SVM，中性 F1 从 0.168 提升到 0.305。
- dev 0.600 → test 0.558，存在一定过拟合。
- 与 FinBERT 的差异显著（McNemar p=0.0346，FinBERT 更好）。

可复用图表：`../figures/10_train_eval_loss.png`、`11_dev_vs_test.png`。

## 5 错例分析

【从 `results/bert_ce/seed42/bad_cases_test.csv` 中选样本，分析反讽、转折、中性边界。】

## 6 个人贡献

【写清本人承担的 BERT 训练代码、recipe 选择、3 seeds、loss 曲线和错例。】

## 7 结论

【总结 BERT 的收益和局限，以及共享 recipe 对消融的意义。】

## 参考文献

【BERT、Transformers、中文预训练相关文献。】
