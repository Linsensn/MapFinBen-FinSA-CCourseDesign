# 金融领域预训练与 Focal Loss 在中文股吧情感分析中的作用

> 个人论文模板（成员D）；最终按《郑州大学学报（工学版）》模板排版。

## 摘要

在保持 tokenizer、12 层/768 维结构和训练 recipe 不变的前提下，把 `bert-base-chinese` 换成 `Langboat/mengzi-bert-base-fin`，检验金融领域预训练的增益；再固定 FinBERT，只替换损失函数，比较交叉熵与 Focal Loss。test 上 FinBERT 比 BERT-base 的 Macro-F1 高 0.012（McNemar p=0.0346）；Focal Loss 把中性 F1 从 0.306 提到 0.339、中性召回从 0.273 提到 0.306，但 Macro-F1 只高 0.004（p=0.396），整体增益不显著。

**关键词：** FinBERT；领域预训练；Focal Loss；类别不平衡；消融实验

## 1 引言

- 金融领域预训练模型的动机：通用中文 BERT 未必覆盖“涨停、利好、出货”等金融语境。
- 现有对比常见的混淆变量：tokenizer、层数、超参数；本文做同结构受控替换。
- 中性类只占 22.4%，是少数类；Focal Loss 的动机是降低易分样本权重，聚焦难例/少数类。
- 但短文本标签噪声大，Focal Loss 也可能放大噪声，需要同时看 Macro-F1 和中性 F1。

## 2 方法

### 2.1 FinBERT 受控替换

- `mengzi-bert-base-fin` 与 `bert-base-chinese` 的 vocab/config 相同：21128 词表、12 层、768 维、12 头、3072 前馈。
- 只替换预训练权重；②③共用同一 recipe，②→③的差异才能归因于领域权重。

### 2.2 Focal Loss

```
L_FL = -(1/N) Σ_i Σ_c α_c (1-p_{i,c})^γ y_{i,c} log p_{i,c}
```

- γ=0、α=1 退化为 CE。
- α 用 inverse frequency，按训练集类别频率计算并归一化。
- 只替换损失，其他 recipe 与 FinBERT 完全一致。

## 3 实验设置

- 同一 train/dev/test（2,578/550/547）；3 seeds。
- FinBERT 调参：dev 上选学习率 5e-5、4 epochs；Focal 调参：γ∈{0.5,1,2}、α∈{None,inverse_freq}，选中 γ=1.0、α=inverse_freq。
- 评价：Macro-F1、Weighted-F1、Accuracy、中性 F1/召回、McNemar。

## 4 结果

### 4.1 FinBERT vs BERT-base（test，3 seeds）

| 模型 | Macro-F1 | Weighted-F1 | Accuracy | 中性 F1 |
|---|---:|---:|---:|---:|
| BERT-base | 0.558±0.016 | 0.600 | 0.611 | 0.305 |
| FinBERT | **0.570±0.020** | **0.614** | **0.623** | 0.306 |

- Macro-F1 +0.012，McNemar p=0.0346，在本 test 上显著；但 3 seeds 方差较大。
- 中性 F1 基本持平（0.305→0.306），增益主要来自消极/积极类。
- 可能原因：股吧短文本与正式金融语料存在域差异；中性标签本身边界模糊。

### 4.2 CE vs Focal（FinBERT，test，3 seeds）

| 损失 | Macro-F1 | Accuracy | 中性 F1 | 中性召回 |
|---|---:|---:|---:|---:|
| CE | 0.570±0.020 | 0.623 | 0.306 | 0.273 |
| Focal | **0.574±0.008** | 0.621 | **0.339** | **0.306** |

- Focal 主要改善中性类，代价是少量整体准确率。
- McNemar p=0.396，不能声称显著；3 seeds 方差较大，说明对初始化和数据顺序敏感。

可复用图表：`../figures/07_test_macro_f1.png`、`08_test_per_class_f1.png`、`09_test_confusion_matrices.png`、`10_train_eval_loss.png`。

## 5 错例分析

【对比 BERT 与 FinBERT 在同一批 test 样本上的预测差异；从 `results/finbert_focal/seed42/bad_cases_test.csv` 中选样本，分析中性/反讽/操作语境。】

## 6 个人贡献

【写清本人承担的模型加载、受控变量检查、FinBERT 训练、Focal Loss 实现、γ/α 调参、per-class 分析、消融表和领域分析。】

## 7 结论

【总结领域预训练的收益边界、Focal Loss 的收益与代价，以及“少数类提升不等于整体显著提升”。】

## 参考文献

【FinBERT、Mengzi、领域预训练、Focal Loss、类别不平衡、中文金融情感相关文献。】
