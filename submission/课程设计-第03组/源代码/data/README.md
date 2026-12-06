# 数据说明（MapFinSA 中文子集）

## 来源与许可

- 数据集：CCL 2026 MapFinBen / MapFinSA（CroFinSA）中的中文子集。
- 仓库：[HgITSE/MapFinBen](https://github.com/HgITSE/MapFinBen)
- 数据目录：[data/MapFinSA](https://github.com/HgITSE/MapFinBen/tree/main/data/MapFinSA)
- 许可：MapFinBen 仓库为 MIT License；使用时请同时引用数据集论文与仓库。
- 公开文件：`MapFinSA_train.json`（19,464 条）、`MapFinSA_valid.json`（1,200 条）。
- **官方 test 未公开**：数据 README 明确说明 test 不进入 Git，评测结束后才统一公开。本项目不伪造 test，也不使用任何外部 API。

## 原始格式

`MapFinSA_train.json` 是 JSON 数组，字段：

| 字段 | 说明 |
|---|---|
| `id` | 数据集内编号；train/valid 会重复，不能当全局唯一键 |
| `conversations` | 原始对话/提示，含任务说明与文本；本项目不使用，避免提示泄漏 |
| `text` | 待分类文本（本项目唯一输入） |
| `label` | 原始标签，语言随文本语种变化 |

`MapFinSA_valid.json` 字段：

| 字段 | 说明 |
|---|---|
| `id` | 编号，和 train 有重叠 |
| `query` | 含提示的查询；不使用 |
| `answer` | 正确答案字符串；本项目用这个字段 |
| `choices` | 选项列表，顺序有两种，不能固定下标 |
| `gold` | 正确选项下标 |
| `text` | 待分类文本 |

原始数据是多语种混合：中文、日语、希腊语、拉丁语系（英/西/葡/印尼语）。中文子集是**股吧/论坛短文本**，不是财报或新闻长文本。

## 数据来源与处理

原始数据来自官方仓库 <https://github.com/HgITSE/MapFinBen> 的 `data/MapFinSA/`，只包含公开的 `MapFinSA_train.json` 和 `MapFinSA_valid.json`；官方 test（1,200 条）不在仓库中公开。把这两个文件放到 `data/raw/` 后，由 `src/prepare_data.py` 负责中文过滤、标签映射、完全重复/近重复分组和 70/15/15 划分，生成 `data/processed/`、`data/splits/`、`data/stats/` 和 `data/data_card.*`。

所以“拆分 train/dev/test”是在代码里做的；原始 JSON 不会被改写。

## 中文子集处理

1. 只保留含汉字、且不含假名/希腊字母/韩文的文本；拉丁字母允许出现（股票代码、指标名）。
2. 标签映射：`消极=0`、`中性=1`、`积极=2`。
3. 规范化：NFKC、去控制字符、合并空白；保留标点、表情、股票代码等情感线索。
4. 完全重复：按去掉空白/标点后的内容键去重。
5. 近重复：字符 3-gram Jaccard ≥ 0.8 且长度差 ≤ 8 的文本归为同一组；整组不跨 train/dev/test。
6. 长度分桶：短 ≤10 字、中 11–20 字、长 ≥21 字；组内长度取中位字符数，整组不拆。
7. 划分：合并公开 train+valid 后，在 `(label_id, length_bucket)` 的每个单元格内按近重复组做 70/15/15，固定 seed=42；这是**本地课程设计协议**，不与 CCL 2026 榜单直接比较。清洗后最终 3,675 条：train 2,578 / dev 550 / test 547；短/中/长比例约为 28.8% / 36.8% / 34.4%，三个 split 接近。

## 获取与重建

```powershell
# 在仓库根目录
git clone https://github.com/HgITSE/MapFinBen.git
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_train.json data\raw\
Copy-Item MapFinBen\data\MapFinSA\MapFinSA_valid.json data\raw\
python -m src.prepare_data --force
```

`src/prepare_data.py` 会生成：

```text
data/processed/zh_all.csv
data/processed/zh_train.csv
data/processed/zh_dev.csv
data/processed/zh_test.csv
data/splits/zh_group_split_seed42.json
data/splits/zh_group_split_seed42.csv
data/stats/*.csv
data/data_card.json
data/data_card.md
```

`data/raw/`、`data/processed/`、`data/stats/` 不进入 Git；`data/data_card.*` 与 `data/splits/` 进入 Git，保证划分可复现。

## 已知限制

- 官方 test 不可得，本地 test 只是课程设计评估集。
- 中文子集中性类约占 22.4%，是少数类，不是多数类。
- 文本短（均值约 18 字）、口语化、含反讽/脏话/股票代码/纯数字碎片，标签噪声需要单独分析。
- 近重复模板较多，随机切分会泄漏；本项目按组切分。
- 数据集可能涉及论坛用户言论，Demo 仅用于课程演示，不构成投资建议。
