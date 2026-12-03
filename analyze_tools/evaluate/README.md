# evaluate 结果分析

专门分析 `python -m evaluate` 写出的逐条明细
（`<模型>_step<N>_<时间>.details.jsonl`），并可与 `annotate` 结果对账。
四个入口都只读输入，不读模型配置，不调用模型，不导入 LTP/torch；
汇总入口复用 `evaluate/metrics.py` 的纯函数，其余只依赖 Python 标准库。

| 入口 | 用途 |
| --- | --- |
| [`export_evaluate_details_csv.py`](export_evaluate_details_csv.py) | 把 details JSONL 拍平成一行一条记录的审查 CSV |
| [`summarize_evaluate_metrics.py`](summarize_evaluate_metrics.py) | 统计每个模型 / 参考标签的 P/R/F1 与有向替换词对的总体/same/different 正确率 |
| [`compare_evaluate_details.py`](compare_evaluate_details.py) | 多份 evaluate details 之间逐条标注一致性 |
| [`compare_evaluate_annotate.py`](compare_evaluate_annotate.py) | evaluate details vs annotate 总结果 / voting 各模型票 |

可直接执行脚本，也可用 `python -m analyze_tools.evaluate.<模块名>`。

## 导出：export_evaluate_details_csv.py

把逐条明细拍平成一行一条记录的 CSV，供 Excel/人工审查。保持输入顺序，不去重，
不展开 `features` / `schema` / `history` 等大字段。

```bash
# 默认输出 <模型>_step<N>_<时间>.evaluate_details.csv
python analyze_tools/evaluate/export_evaluate_details_csv.py \
    results/evaluate/model-a_step0_20261123.details.jsonl

# 只导出前 100 条记录（按非空 JSONL 记录计；一条记录一行）
python analyze_tools/evaluate/export_evaluate_details_csv.py \
    results/evaluate/model-a_step0_20261123.details.jsonl --limit 100
```

默认输出为输入文件旁的 `<输入名>.evaluate_details.csv`：
`.details.jsonl` 后缀会被替换；普通 `.jsonl` 则直接替换后缀。
`--limit X` 按非空 JSONL 记录计数，空行不计数；达到上限后不再解析或处理后续行，
`--limit 0` 只写表头。限额之外的内容不再读取或校验，因此混合 route、重复身份、
后续损坏等不会被发现；需要全量校验时不要加 `--limit`。

### CSV 列

```text
JSONL行号, 记录类型, 输入文件, 输入行号, 记录ID, 原始行号, 候选身份,
步骤, 标注图, 允许查表, 语料类型,
原句, 替换句, 关注词a, 关注词b,
参考标签, 参考来源, 参考模型, 原标注状态, 原投票状态,
预测标签, 同义判定, 预测来源, 是否正确,
状态, 理由, 错误, 错误类型
```

字段口径：

- `候选身份` 使用 details 的稳定身份
  `cand|line_no|candidate.index|focus_index|replacement`；没有 `candidate` 时
  退回 `id|...`，不伪造 annotate 的 `candidate_key`。
- `预测标签=null` 和 `是否正确=null` 写空串，不伪装成 false；失败原因看
  `状态` / `错误` / `错误类型`。
- 普通记录缺失 / `null` / 非 `same`/`different` 的 `reference` 按「无法评分」导出：
  `参考标签` 与 `是否正确` 均写空串，不沿用可能陈旧的 `correct`。比较工具仍严格校验。
- `同义判定` 是三态布尔，写 `true`/`false`/空串。
- `evaluate.rerun` 对原始损坏行补写的占位记录标记为 `记录类型=rerun占位`，
  route 字段（步骤/标注图/允许查表/语料类型）留空，不伪造默认值。
- details 不记录被测模型名，本脚本不会从记录内容猜模型名，只能由输入文件名辨认。

### 参数

| 参数 | 说明 |
| --- | --- |
| `input` | 必填，evaluate details JSONL；不自动发现文件 |
| `-o, --out PATH` | 输出 CSV；默认 `<输入名>.evaluate_details.csv` |
| `--overwrite` | 允许覆盖已存在的输出文件 |
| `--limit X` | 只导出前 X 条非空记录；`0` 只写表头；默认全部 |
| `--progress-every N` | 每读取多少条记录打印进度，默认 50000；`0` 关闭 |

成功返回 0；输入/输出错误、格式不符或记录损坏返回 2。
输出先写同目录临时文件，成功后再原子发布；默认拒绝覆盖，后续行损坏也不会
破坏已有 CSV。

## 汇总：summarize_evaluate_metrics.py

统计每个模型、每个参考标签（`same` / `different`）的精确率、召回率和 F1，
并额外统计每个**有向替换词对**（`原词 → 替换词`）的正确率。所有指标同时给出
计数与百分比，方便核对分母。

```bash
# 单份 details
python analyze_tools/evaluate/summarize_evaluate_metrics.py \
    results/new_eval_result_ds/result-20261122/qwen4-max_step0_20261122T070545Z.details.jsonl

# 多份 details：每份独立统计，不跨文件合并（示例文件名可推断模型名）
python analyze_tools/evaluate/summarize_evaluate_metrics.py \
    model-a_step0_20261123.details.jsonl \
    model-b_step0_20261123.details.jsonl \
    --output-dir analyze_results/evaluate_metrics_check

# 没有同名 JSON 报告、也不是标准文件名时，单文件显式指定模型名
python analyze_tools/evaluate/summarize_evaluate_metrics.py \
    custom.details.jsonl --model my-model
```

### 指标口径

- 分类指标复用 `evaluate/metrics.py::compute_metrics`：
  `prediction=null` 计入 `total` / `failed`，并计入对应参考类的 `support` 和
  `false_negative`；因此失败不会被“只算成功项”抬高。
- 主正确率 `= 正确 / 可评分数`；成功项正确率 `= 正确 / 成功数`；
  覆盖率 `= 成功数 / 可评分数`。
- `support / predicted / TP / FP / FN / 失败数` 均写入 CSV；P/R/F1 同时保留
  原始比率和百分比。
- `evaluate.rerun` 对原始损坏行补写的占位记录，以及普通记录中缺失 / `null` /
  非 `same`/`different` 的 `reference`，都记为「无法评分」，不进入 support、
  分类指标或词对正确率。比较工具仍保持严格口径，遇到非法 reference 会报错。

### 替换词对口径

- 词对取 details 的 `focus_word.word → focus_word_b.word`，是**有向**的：
  `上→下` 与 `下→上` 分开统计。
- 同一有向词对即使来自不同 `candidate.group` / `source` 也会合并；
  `group` / `source` 只代表替换规则来源，不参与分组。
- 每个词对同时给出总体统计，以及按**参考标签** `same` / `different` 拆分的
  样本数、正确/错误/失败数和正确率；`same` / `different` 是参考答案分组，
  不是模型预测分组。
- 两侧关注词不齐时分别计入「缺原词」「缺替换词」「两侧都缺」，
  不伪造空词对。
- 每份 details 独立统计；同一模型的不同批次或 rerun 不会自动合并。

### 模型名来源

details 本身不记录模型名。本工具按以下顺序确定：

1. 单文件时显式传入 `--model`（与同名报告的 `model.config_key` 冲突会报错）；
2. 同名 JSON 报告的 `model.config_key`；
3. 标准文件名 `_step<N>_` 前缀（如 `qwen4-max_step0_...`）。

多文件时不允许 `--model`，避免把同一个名字贴到多份运行上；请保留同名报告或
使用可推断模型名的标准文件名。同名报告损坏或无法读取时只警告并继续使用
`--model` 或文件名回退；若同名报告的 `total / success / failed / correct` 与按
details 重算不一致，也会警告并以 details 为准。

### 输出

默认目录：`analyze_results/summarize_evaluate_metrics/<YYYYmmdd_HHMMSS>/`。
显式 `--output-dir` 也必须是尚不存在的目录。

```text
<输出目录>/
  summary.md
  per_label_metrics.csv
  replacement_pair_accuracy.csv
```

- `summary.md`：输入概览、总体指标、`same` / `different` 分类指标、
  按模型汇总的词对总体正确率、按参考标签拆分的词对正确率、总体/`same`/
  `different` 三张逐词对矩阵、失败/不可评分和口径说明。
- `per_label_metrics.csv`：每个模型、每个参考标签一行，含
  `support / predicted / TP / FP / FN / 失败数` 与 P/R/F1 的数值和百分比。
- `replacement_pair_accuracy.csv`：每个模型、每个有向词对一行，含总体
  `样本数 / 成功数 / 失败数 / 正确数 / 错误数` 与主正确率、成功项正确率、
  覆盖率；同一行还有 `same_*` / `different_*` 列，给出按参考标签拆分的
  同样计数和比率（数值 + 百分比）。

CSV 使用 UTF-8 BOM；`summary.md` 最后发布，输出目录不会静默覆盖。

## 对齐口径

evaluate details 没有写 `candidate_key`，但保留了 `line_no` 与 `candidate`。
本工具用同一套候选身份对齐：

```text
(line_no, candidate.index, candidate.focus_index, replacement)
```

这与 `annotate.voting.record_identity` 同口径。没有 `candidate` 时退回 `id`
（外部导入的句对只有 id）。具体规则：

- 两份 details 之间：身份 + details 的 `input_file`。JSONL 行号、记录出现顺序
  和单看 `id` 都不参与对齐；`--offset`、抽样、文件行序变化不影响结果。
- details 对 annotate：只用身份 join。annotate 侧身份由 `line_no + candidate`
  重算，不依赖 `id`；只有双方身份相同、句对内容（`sentence_a` / `sentence_b`
  去首尾空白后）一致才算对齐。
- 同一文件内身份重复直接报错，不按出现顺序取第一条。
- details↔details 与 details↔annotate 都核对句对内容；身份相同但句对内容不同记
  「身份内容冲突」，单独计数，不进入共同项分母，也不强行配对。
- 同一份 details 里身份不唯一（例如一次 `--corpus` 目录包含多个语料、行号/候选
  恰好重叠）时，这些行在 details↔annotate 比较中计为「左侧身份不唯一」，
  不参与共同项；details↔details 仍按 `input_file + 身份` 正常比较。
- 没有候选也没有 `id` 的记录无法对齐，单独计入「无身份」，不参与分母。

## 比较口径

evaluate 侧主字段是 `prediction`：

- `same` / `different` / 无结论（`null`，模型调用失败或未形成结论）。

annotate 侧：

- **总结果**：只取 `voting.status=accepted` 的 `voting.winner_label`；
  `tie` / `no_valid_votes` 记无结论，**不退回**代表模型继承的
  `judgement.same_meaning`。
- **各模型结果**：直接取 `voting.ballots[model].label`，不重新投票。
  这是本次投票实际采用的票，不需要另外传 `.models/*.jsonl`。
- `missing_models` 中的模型记**缺票**，不计入共同项分母；有 ballot 但
  `label=null` 记**弃权/无效票**，仍计入共同项并按无结论统计。
- 单模型 annotate 结果（没有 `voting` 块）允许作为「总结果」比较，
  模型列不适用。

每项比较同时给出三种口径：

| 口径 | 分母 | 说明 |
| --- | --- | --- |
| 结论一致率（含未判定） | 共同身份 | null/null 计为相同状态 |
| 有效结论一致率 | 双方标签都非 null | `not_spatial` / `not_fluent_*` 也算有效标签 |
| 同义二分类一致率 | 双方都是 `same`/`different` | evaluate 只预测二分类，主看这一列 |

零分母统一写 `N/A (0/0)`。差异本身不是错误；工具只报告一致性，不改写输入。

## 用法

```bash
# 单份 details：分类指标 + 替换词对正确率
python analyze_tools/evaluate/summarize_evaluate_metrics.py \
    results/evaluate/model-a_step0_20261123.details.jsonl

# 两份 details 直接比较
python analyze_tools/evaluate/compare_evaluate_details.py \
    results/evaluate/model-a_step0_20261123.details.jsonl \
    results/evaluate/model-b_step0_20261123.details.jsonl

# 三份 details → 三份两两明细 + 一份总体报告
python analyze_tools/evaluate/compare_evaluate_details.py \
    a.details.jsonl b.details.jsonl c.details.jsonl \
    --output-dir analyze_results/evaluate_details_check

# details vs annotate 投票总结果 + 各模型票
python analyze_tools/evaluate/compare_evaluate_annotate.py \
    model-a.details.jsonl model-b.details.jsonl \
    --annotate results/spatial_pairs/vote.jsonl \
    --output-dir analyze_results/evaluate_annotate_check
```

`summarize_evaluate_metrics.py` 与两个比较工具都支持 `--max-files N`
（默认 20，0 不限制）和 `--progress-every N`（默认 50000，0 关闭）；
`summarize_evaluate_metrics.py` 还支持单文件 `--model NAME`。
`compare_evaluate_annotate.py` 的 `--max-files` 只限制 details 文件数；
annotate 文件固定一份。新导出器的 CSV 是审查视图，汇总/比较工具仍只接受 JSONL，
不能把 CSV 作为输入。

## 输出

默认目录分别是：
`analyze_results/summarize_evaluate_metrics/<YYYYmmdd_HHMMSS>/`、
`analyze_results/compare_evaluate_details/<YYYYmmdd_HHMMSS>/`、
`analyze_results/compare_evaluate_annotate/<YYYYmmdd_HHMMSS>/`。
显式 `--output-dir` 也必须是尚不存在的目录。

```text
<输出目录>/
  summary.md
  01_a__vs__02_b.csv
  01_a__vs__annotate_total.csv
  01_a__vs__model_01_model-a.csv
  ...
```

- CSV 为 UTF-8 BOM；共同身份按左文件顺序，随后仅左、仅右。
  列含对齐身份、变化字段、句对/关注词、左右标签、同义字段、参考标签、
  状态、投票状态、route、物理行号、理由与失败原因。
- `summary.md`：输入清单（route、记录数、prediction 分布、无结论原因）、
  两两/跨层汇总、一致性矩阵、逐项标签转移。
- 使用同目录暂存区，独占创建目标目录后移动文件，`summary.md` 最后作为完成标志。
  可捕获的写入错误会清理本次输出；强制终止可能留下无 `summary.md` 的不完整目录。

## 退出码

- `0`：汇总成功，或所有比较都有共同身份；
- `1`：至少一项比较没有共同身份（报告仍生成；汇总工具不使用该退出码）；
- `2`：输入/输出错误（格式不符、重复身份、损坏 JSON、输出目录已存在等）。

## 输入保护与限制

以下情况会报错，并带文件名与物理行号：

- 误把 annotate 结果传给 details 位置参数、把 details 传给 `--annotate`；
- replace 句对 / extract 原句 / 诊断图结果、运行汇总 `.summary.json`、CSV
  （包括本目录导出的 `.evaluate_details.csv`）、目录或重复路径；
- details 缺少 `prediction` / route 字段，`prediction` 不是
  `same`/`different`/null，`status` 与 `prediction` 矛盾；
- 同一文件内身份重复、损坏 JSON、非对象行、同一 details 文件混 route。

需要知道的限制：

- **details 不记录被评测的模型名**，文件身份只能靠 `input_file`、文件名或
  同名 JSON 报告。请保留 `evaluate` 生成的
  `<模型>_step<N>_<时间>.details.jsonl` 命名；自定义文件名请用单文件 `--model`。
- evaluate 只评测参考标签为 `same` / `different` 的样本，因此这里比较/汇总的是
  **已进入 evaluate 的样本**，不是整份 annotate 语料的一致率。
- `evaluate.rerun` 对原始损坏行的补齐记录没有 route / 句对；比较工具按「无身份」
  错误行计数，汇总工具按「无法评分」计数，都不进入指标分母，也不会让整份文件失败。
- 汇总工具的替换词对取 `focus_word.word → focus_word_b.word`；外部导入句对若没有
  关注词，会进入整体分类指标但不会进入词对统计。
- 同名 JSON 报告损坏或无法读取时，汇总工具会警告并继续使用 `--model` 或
  文件名回退；报告与 details 重算结果不一致时也会警告并以 details 为准。
  警告不代表 details 一定正确，需人工确认是否截断、修改或报告过期。
- 跨 annotate 源比较依赖 `line_no + candidate` 身份。若生产侧更换规则表、
  重新编号或对语料重排，身份可能漂移；本工具不会按句子文本或 `id` 猜配。
- 首版只用 `voting.ballots` 取各模型票，不读取旁路 `.models/*.jsonl`；
  若需要核对模型原始记录里的 `same_meaning` / 图式等字段，请用
  `analyze_tools/annotate/compare_annotate_results.py`。
- 理由、参考标签、`same_meaning` 只展示/审计，不进入一致率。

## 测试

```bash
python -m unittest discover -s tests -p "test_export_evaluate_details_csv.py" -v
python -m unittest discover -s tests -p "test_summarize_evaluate_metrics.py" -v
```

专项测试只用临时文件和离线构造记录，不依赖实际大结果文件或模型配置。
