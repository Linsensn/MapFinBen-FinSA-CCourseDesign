# Focal Loss 对中文金融情感少数类的影响

> 个人论文模板（成员E）；最终按《郑州大学学报（工学版）》模板排版。

## 摘要

在 FinBERT 上只替换损失函数，比较交叉熵与 Focal Loss。Focal Loss 在 dev 上选中 γ=1.0、α=inverse_freq；test 上 Macro-F1 从 0.570 提到 0.574，中性 F1 从 0.306 提到 0.339、中性召回从 0.273 提到 0.306，但 Accuracy 从 0.623 略降到 0.621，McNemar 不显著。

**关键词：** Focal Loss；类别不平衡；中性类；消融实验

## 1 引言

- 中性类只占 22.4%，是少数类；SVM 几乎放弃中性。
- Focal Loss 的动机：降低易分样本权重，聚焦难例/少数类。
- 但短文本标签噪声大，Focal Loss 也可能放大噪声。

## 2 方法

```
L_FL = -(1/N) Σ_i Σ_c α_c (1-p_{i,c})^γ y_{i,c} log p_{i,c}
```

- γ=0、α=1 退化为 CE。
- α 用 inverse frequency，按训练集类别频率计算并归一化。
- 只替换损失，其他 recipe 与 FinBERT 完全一致。

## 3 实验设置

- dev 上搜索 γ∈{0.5,1,2}、α∈{None,inverse_freq}，选中 γ=1.0、α=inverse_freq。
- test 3 seeds；报告 Macro/Weighted/Accuracy/中性 F1/召回。

## 4 结果

| 模型 | Macro-F1 | Accuracy | 中性 F1 | 中性召回 |
|---|---:|---:|---:|---:|
| FinBERT+CE | 0.570±0.020 | 0.623 | 0.306 | 0.273 |
| FinBERT+Focal | 0.574±0.008 | 0.621 | 0.339 | 0.306 |

- Focal 主要改善中性类，代价是少量整体准确率。
- McNemar p=0.396，不能声称显著。
- 3 seeds 方差较大，说明对初始化和数据顺序敏感。

可复用图表：`../figures/08_test_per_class_f1.png`、`10_train_eval_loss.png`。

## 5 错例分析

【从 `results/finbert_focal/seed42/bad_cases_test.csv` 中选样本，分析中性/反讽/操作语境。】

## 6 个人贡献

【写清本人承担的 Focal Loss 实现、数值检查、γ/α 调参、per-class 分析和消融表。】

## 7 结论

【总结 Focal Loss 的收益与代价，以及“少数类提升不等于整体显著提升”。】

## 参考文献

【Focal Loss、类别不平衡、中文金融情感相关文献。】
