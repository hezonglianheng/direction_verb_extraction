#!/usr/bin/env python3
# encoding: utf8

"""统计 evaluate details 的 same/different 分类指标与替换词对正确率。

输入是 ``python -m evaluate`` 写出的 ``<模型>_step<N>_<时间>.details.jsonl``。
本脚本只读 details，不调用模型；每个 details 文件视为一次独立运行，不跨文件
合并同一模型。分类指标复用 ``evaluate.metrics.compute_metrics``，因此失败样本
会计入 ``total`` / ``failed``、对应参考类别的 ``support`` 和 ``false_negative``，
不会被静默排除。

“替换词对”定义为有向的 ``原词 → 替换词``：

- 生产数据优先取 ``focus_word.word`` 与 ``focus_word_b.word``；
- 同一有向词对的不同 ``candidate.group`` / ``source`` 会合并；
- ``上→下`` 与 ``下→上`` 分开统计；
- 两侧关注词不齐时记为“缺替换词对”，不伪造空词对。

用法::

    python analyze_tools/evaluate/summarize_evaluate_metrics.py \
        model-a_step0_20261123.details.jsonl
    python analyze_tools/evaluate/summarize_evaluate_metrics.py \
        model-a_step0_20261123.details.jsonl model-b_step0_20261123.details.jsonl \
        --output-dir analyze_results/evaluate_metrics
    python analyze_tools/evaluate/summarize_evaluate_metrics.py \
        custom.details.jsonl --model my-model --progress-every 0

默认输出到 ``analyze_results/summarize_evaluate_metrics/<时间戳>/``，包含：

- ``summary.md``：中文说明与汇总表；
- ``per_label_metrics.csv``：每个模型、每个参考标签的计数与 P/R/F1；
- ``replacement_pair_accuracy.csv``：每个模型、每个有向替换词对的总体正确率，
  以及按参考标签 ``same`` / ``different`` 拆分的正确率明细。
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Iterable

if __package__:
    from . import _common as common
    from . import _details as details_mod
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _common as common  # type: ignore
    import _details as details_mod  # type: ignore

if str(common.ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(common.ROOT_DIR))

from evaluate.metrics import compute_metrics  # noqa: E402

SUMMARY_DIR_NAME = "summarize_evaluate_metrics"
PER_LABEL_FILENAME = "per_label_metrics.csv"
PAIR_FILENAME = "replacement_pair_accuracy.csv"


@dataclass
class CountStats:
    """一组可评分样本的计数与正确率。"""

    total: int = 0
    success: int = 0
    failed: int = 0
    correct: int = 0

    @property
    def wrong(self) -> int:
        return self.success - self.correct

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.total if self.total else None

    @property
    def accuracy_on_success(self) -> float | None:
        return self.correct / self.success if self.success else None

    @property
    def coverage(self) -> float | None:
        return self.success / self.total if self.total else None

    def add(self, reference: str, prediction: str | None) -> None:
        self.total += 1
        if prediction is None:
            self.failed += 1
            return
        self.success += 1
        if prediction == reference:
            self.correct += 1

    def merge(self, other: "CountStats") -> None:
        self.total += other.total
        self.success += other.success
        self.failed += other.failed
        self.correct += other.correct


@dataclass
class PairStats:
    """一个有向替换词对在单次运行里的计数。

    ``overall`` 合并全部参考标签；``by_label`` 按参考标签 ``same`` /
    ``different`` 拆分，便于看同一词对在不同参考情况下的表现。
    """

    word: str
    replacement: str
    overall: CountStats = field(default_factory=CountStats)
    by_label: dict[str, CountStats] = field(default_factory=dict)

    def add(self, reference: str, prediction: str | None) -> None:
        self.overall.add(reference, prediction)
        self.by_label.setdefault(reference, CountStats()).add(reference, prediction)

    @property
    def total(self) -> int:
        return self.overall.total

    @property
    def success(self) -> int:
        return self.overall.success

    @property
    def failed(self) -> int:
        return self.overall.failed

    @property
    def correct(self) -> int:
        return self.overall.correct

    @property
    def wrong(self) -> int:
        return self.overall.wrong

    @property
    def accuracy(self) -> float | None:
        return self.overall.accuracy

    @property
    def accuracy_on_success(self) -> float | None:
        return self.overall.accuracy_on_success

    @property
    def coverage(self) -> float | None:
        return self.overall.coverage


@dataclass
class RunStats:
    """一份 evaluate details 的统计结果。"""

    index: int
    path: Path
    label: str
    model: str
    display_name: str
    details: details_mod.LoadedDetails
    metrics: dict[str, Any]
    scorable: int
    unscorable: int
    no_pair_a: int = 0
    no_pair_b: int = 0
    no_pair_both: int = 0
    pairs: dict[tuple[str, str], PairStats] = field(default_factory=dict)
    report_metrics: dict[str, Any] | None = None
    report_warning: str = ""

    @property
    def total_records(self) -> int:
        return len(self.details.rows)

    @property
    def pair_count(self) -> int:
        return len(self.pairs)

    @property
    def pair_total(self) -> int:
        return sum(item.total for item in self.pairs.values())

    @property
    def pair_success(self) -> int:
        return sum(item.success for item in self.pairs.values())

    @property
    def pair_failed(self) -> int:
        return sum(item.failed for item in self.pairs.values())

    @property
    def pair_correct(self) -> int:
        return sum(item.correct for item in self.pairs.values())

    @property
    def pair_wrong(self) -> int:
        return self.pair_success - self.pair_correct

    @property
    def pair_accuracy(self) -> float | None:
        return self.pair_correct / self.pair_total if self.pair_total else None

    @property
    def pair_accuracy_on_success(self) -> float | None:
        return self.pair_correct / self.pair_success if self.pair_success else None

    @property
    def pair_coverage(self) -> float | None:
        return self.pair_success / self.pair_total if self.pair_total else None

    @property
    def pair_macro_accuracy(self) -> float | None:
        values = [
            item.accuracy
            for item in self.pairs.values()
            if item.accuracy is not None
        ]
        return sum(values) / len(values) if values else None

    @property
    def no_pair(self) -> int:
        return self.no_pair_a + self.no_pair_b + self.no_pair_both

    @property
    def wrong(self) -> int:
        return self.metrics["success"] - self.metrics["correct"]


def _route_text(details: details_mod.LoadedDetails) -> str:
    return details.route_text


def _rate_text(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


def _metric_text(value: float | None, numerator: int, denominator: int) -> str:
    if value is None:
        return "N/A (0/0)"
    return f"{value * 100:.2f}% ({numerator}/{denominator})"


def _raw_rate(value: float | None) -> str:
    return "" if value is None else f"{value:.6f}"


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.2f}%"


def _details_stem(path: Path) -> str:
    name = path.name
    lower = name.lower()
    if lower.endswith(".details.jsonl"):
        return name[: -len(".details.jsonl")]
    if lower.endswith(".jsonl"):
        return name[: -len(".jsonl")]
    return name


def report_path_for(path: Path) -> Path:
    """返回 details 对应的同名 JSON 报告路径（不保证存在）。"""
    return path.with_name(_details_stem(path) + ".json")


def infer_model_from_filename(path: Path) -> str:
    # 贪婪匹配到最后一个 ``_step<N>_``，避免模型名本身含 ``_step1_`` 时被截断。
    match = re.match(r"^(.+)_step\d+_", _details_stem(path))
    return match.group(1) if match else ""


def _report_metrics(report: dict[str, Any]) -> dict[str, Any] | None:
    if report.get("kind") == "evaluate_rerun":
        total = report.get("total")
        if isinstance(total, dict) and isinstance(total.get("metrics"), dict):
            return total["metrics"]
        return None
    metrics = report.get("metrics")
    return metrics if isinstance(metrics, dict) else None


def _load_report_info(path: Path) -> tuple[Path | None, str, dict[str, Any] | None, str]:
    report_path = report_path_for(path)
    if not report_path.is_file():
        return None, "", None, ""
    try:
        text = report_path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return (
            report_path,
            "",
            None,
            f"同名报告无法读取，已忽略其模型名和指标：{report_path}：{exc}",
        )
    try:
        report = json.loads(text)
    except json.JSONDecodeError as exc:
        return (
            report_path,
            "",
            None,
            f"同名报告不是合法 JSON，已忽略其模型名和指标：{report_path}：{exc}",
        )
    if not isinstance(report, dict):
        return (
            report_path,
            "",
            None,
            f"同名报告必须是 JSON 对象，已忽略其模型名和指标：{report_path}",
        )
    model = report.get("model")
    model_name = ""
    if isinstance(model, dict):
        value = model.get("config_key")
        if isinstance(value, str):
            model_name = value.strip()
    return report_path, model_name, _report_metrics(report), ""


def resolve_models(
    paths: list[Path], explicit_model: str | None
) -> list[tuple[dict[str, Any] | None, str, str]]:
    """确定每个 details 的模型名。

    单文件 ``--model`` 优先；未提供时依次使用同名报告 ``model.config_key``、
    标准文件名前缀。多文件时不允许 ``--model``，避免把同一个名字贴到多份运行上。
    同名报告损坏或无法读取只影响辅助命名/核对，不阻断 ``--model`` 或文件名回退。
    """
    if explicit_model is not None and len(paths) != 1:
        raise ValueError("--model 只能与单个 details 文件一起使用；多文件请依赖同名报告或标准文件名")
    explicit = explicit_model.strip() if explicit_model is not None else None
    if explicit_model is not None and not explicit:
        raise ValueError("--model 不能为空")

    resolved: list[tuple[dict[str, Any] | None, str, str]] = []
    missing: list[Path] = []
    for path in paths:
        _, report_model, report_metrics, report_warning = _load_report_info(path)
        if explicit is not None:
            if report_model and report_model != explicit:
                raise ValueError(
                    f"{path} 的同名报告模型是 {report_model!r}，"
                    f"与 --model {explicit!r} 不一致"
                )
            model = explicit
        else:
            model = report_model or infer_model_from_filename(path)
        if not model:
            missing.append(path)
        resolved.append((report_metrics, report_warning, model))

    if missing:
        names = "、".join(str(path) for path in missing)
        raise ValueError(
            f"无法确定模型名：{names}；请使用标准文件名、保留同名 JSON 报告，"
            "或对单个文件显式传入 --model"
        )
    return resolved


def _assign_display_names(runs: list[RunStats]) -> None:
    counts = Counter(run.model for run in runs)
    for run in runs:
        run.display_name = (
            run.model
            if counts[run.model] == 1
            else f"{run.model} [{run.label}]"
        )


def _compare_report_metrics(run: RunStats) -> str:
    report_metrics = run.report_metrics
    if not report_metrics:
        return ""
    keys = ("total", "success", "failed", "correct")
    mismatches = []
    for key in keys:
        expected = report_metrics.get(key)
        actual = run.metrics.get(key)
        if expected != actual:
            mismatches.append(f"{key} 报告={expected!r}，details={actual!r}")
    if not mismatches:
        return ""
    return "同名报告指标与按 details 重算不一致；本报告以 details 为准（" + "；".join(mismatches) + "）"


def summarize_run(
    path: Path,
    *,
    index: int,
    label: str,
    model: str,
    details: details_mod.LoadedDetails,
    report_metrics: dict[str, Any] | None,
    report_warning: str,
) -> RunStats:
    metric_pairs: list[tuple[str, str | None]] = []
    pairs: dict[tuple[str, str], PairStats] = {}
    unscorable = 0
    no_pair_a = no_pair_b = no_pair_both = 0

    for row in details.rows:
        if row.reference not in common.BINARY_LABELS:
            unscorable += 1
            continue
        metric_pairs.append((row.reference, row.prediction))

        word = row.focus_a.strip()
        replacement = row.focus_b.strip()
        if not word and not replacement:
            no_pair_both += 1
            continue
        if not word:
            no_pair_a += 1
            continue
        if not replacement:
            no_pair_b += 1
            continue

        item = pairs.setdefault(
            (word, replacement), PairStats(word=word, replacement=replacement)
        )
        item.add(row.reference, row.prediction)

    metrics = compute_metrics(metric_pairs)
    run = RunStats(
        index=index,
        path=path,
        label=label,
        model=model,
        display_name=model,
        details=details,
        metrics=metrics,
        scorable=metrics["total"],
        unscorable=unscorable,
        no_pair_a=no_pair_a,
        no_pair_b=no_pair_b,
        no_pair_both=no_pair_both,
        pairs=pairs,
        report_metrics=report_metrics,
    )
    warnings = [report_warning] if report_warning else []
    metrics_warning = _compare_report_metrics(run)
    if metrics_warning:
        warnings.append(metrics_warning)
    run.report_warning = "；".join(warnings)
    return run


def _run_overview_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        metrics = run.metrics
        rows.append(
            [
                f"{run.index:02d}",
                run.display_name,
                run.path,
                _route_text(run.details),
                run.total_records,
                run.scorable,
                run.unscorable,
                metrics["success"],
                metrics["failed"],
                common.agreement_text(metrics["success"], metrics["total"]),
                common.distribution(run.details.reference_counts),
                common.distribution(run.details.error_counts),
            ]
        )
    return rows


def _overall_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        metrics = run.metrics
        rows.append(
            [
                f"{run.index:02d}",
                run.display_name,
                metrics["total"],
                metrics["success"],
                metrics["failed"],
                metrics["correct"],
                run.wrong,
                common.agreement_text(metrics["correct"], metrics["total"]),
                common.agreement_text(metrics["correct"], metrics["success"]),
                common.agreement_text(metrics["success"], metrics["total"]),
                _rate_text(metrics["macro_f1"]),
                _rate_text(metrics["weighted_f1"]),
            ]
        )
    return rows


def _per_label_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        metrics = run.metrics
        for label in common.BINARY_LABELS:
            item = metrics["per_label"][label]
            failed = metrics["failed_by_reference"][label]
            rows.append(
                [
                    f"{run.index:02d}",
                    run.display_name,
                    label,
                    item["support"],
                    item["predicted"],
                    item["true_positive"],
                    item["false_positive"],
                    item["false_negative"],
                    failed,
                    _metric_text(
                        item["precision"],
                        item["true_positive"],
                        item["true_positive"] + item["false_positive"],
                    ),
                    _metric_text(
                        item["recall"],
                        item["true_positive"],
                        item["true_positive"] + item["false_negative"],
                    ),
                    _rate_text(item["f1"]),
                ]
            )
    return rows


def _pair_summary_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        rows.append(
            [
                f"{run.index:02d}",
                run.display_name,
                run.pair_count,
                run.pair_total,
                run.pair_correct,
                run.pair_wrong,
                run.pair_failed,
                common.agreement_text(run.pair_correct, run.pair_total),
                common.agreement_text(run.pair_correct, run.pair_success),
                common.agreement_text(run.pair_success, run.pair_total),
                _rate_text(run.pair_macro_accuracy),
            ]
        )
    return rows


def _pair_names(
    runs: list[RunStats], label: str | None = None
) -> list[tuple[str, str]]:
    totals: Counter[tuple[str, str]] = Counter()
    for run in runs:
        for key, item in run.pairs.items():
            if label is None:
                count = item.total
            else:
                sub = item.by_label.get(label)
                count = sub.total if sub is not None else 0
            if count:
                totals[key] += count
    return sorted(
        totals,
        key=lambda key: (-totals[key], key[0], key[1]),
    )


def _pair_matrix_rows(
    runs: list[RunStats],
    pair_names: list[tuple[str, str]],
    label: str | None = None,
) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for word, replacement in pair_names:
        cells: list[Any] = [word, replacement]
        for run in runs:
            item = run.pairs.get((word, replacement))
            stats = None
            if item is not None:
                stats = item.overall if label is None else item.by_label.get(label)
            if stats is None:
                cells.append("N/A (0/0)")
            else:
                text = common.agreement_text(stats.correct, stats.total)
                if stats.failed:
                    text += f"；失败 {stats.failed}"
                cells.append(text)
        rows.append(cells)
    return rows


def _pair_label_summary(
    run: RunStats, label: str
) -> tuple[int, CountStats]:
    """汇总一份运行中某个参考标签下的词对统计。"""
    pair_count = 0
    aggregate = CountStats()
    for item in run.pairs.values():
        sub = item.by_label.get(label)
        if sub is None:
            continue
        pair_count += 1
        aggregate.merge(sub)
    return pair_count, aggregate


def _pair_label_summary_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        for label in common.BINARY_LABELS:
            pair_count, aggregate = _pair_label_summary(run, label)
            rows.append(
                [
                    f"{run.index:02d}",
                    run.display_name,
                    label,
                    pair_count,
                    aggregate.total,
                    aggregate.correct,
                    aggregate.wrong,
                    aggregate.failed,
                    common.agreement_text(aggregate.correct, aggregate.total),
                    common.agreement_text(aggregate.correct, aggregate.success),
                    common.agreement_text(aggregate.success, aggregate.total),
                ]
            )
    return rows


def _failure_rows(runs: Iterable[RunStats]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for run in runs:
        rows.append(
            [
                f"{run.index:02d}",
                run.display_name,
                run.scorable,
                run.unscorable,
                run.no_pair_a,
                run.no_pair_b,
                run.no_pair_both,
                common.distribution(run.details.error_counts),
            ]
        )
    return rows


def format_summary(runs: list[RunStats]) -> str:
    pair_names = _pair_names(runs)
    pair_same_names = _pair_names(runs, "same")
    pair_different_names = _pair_names(runs, "different")
    lines = [
        "# evaluate 分类指标与替换词对正确率报告",
        "",
        "这份报告用来统计**多份「评测明细（evaluate `.details.jsonl`）」**中，"
        "模型与参考标签 `same` / `different` 的一致情况，以及**每个有向替换词对**"
        "的答对情况。它只读 details 和同名 JSON 报告，不调用模型、不改写结果。",
        "",
        "> 参考标签来自 `annotate` 的既有标注/投票，不是人工金标准；"
        "本报告衡量的是**与参考标注的一致率**。如果被测模型参与过参考标注或投票，"
        "指标可能偏乐观。",
        "",
        "## 一分钟看懂这份报告",
        "",
        "### 1. 推荐阅读顺序",
        "",
        "1. 先看 **「输入文件概览」**：确认每份 details 的模型、route、记录数、"
        "可评分/无法评分数量，以及无结论原因。",
        "2. 再看 **「总体指标」**：看准确率、成功项准确率、覆盖率和 `macro_f1`，"
        "并确认失败样本没有把结果抬高。",
        "3. 再看 **「same / different 分类指标」**：逐类看 `support`、`predicted`、"
        "`TP/FP/FN` 和 P/R/F1，判断短板在 `same` 还是 `different`。",
        "4. 最后看 **「替换词对正确率」**：先看总体，再看参考标签 `same` / "
        "`different` 的拆分，定位哪些 `原词 → 替换词` 词对在哪种参考情况下更容易判错。"
        "完整的逐词对总体/分标签计数在同目录 CSV 里。",
        "",
        "### 2. 看数字前先避开这 4 个坑",
        "",
        "- **失败样本按“没答对”计分**：`prediction=null` 会计入 `total`、`failed`、"
        "对应参考类的 `support` 和 `false_negative`，不会从分母里消失。"
        "因此 `accuracy` 与 `accuracy_on_success` 可能差很多。",
        "- **主正确率的分母是全部可评分样本**：`主正确率 = 正确 / 总数`；"
        "`成功项正确率 = 正确 / 成功数`；`覆盖率 = 成功数 / 总数`。"
        "比较模型时不要只看成功项正确率而忽略覆盖率。",
        "- **替换词对是有向的**：`上 → 下` 与 `下 → 上` 分开统计；"
        "同一有向词对即使来自不同 `candidate.group` / `source` 也会合并。",
        "- **每份 details 独立统计**：本报告不跨文件合并同一模型的不同批次或 rerun；"
        "多份文件会分别列出。",
        "",
        "## 白话名词对照表",
        "",
    ]
    lines.extend(
        common._table(
            ["报告里的说法", "对应的代码/原字段", "大白话解释"],
            [
                [
                    "参考标签",
                    "details 的 `reference`",
                    "`same` / `different`；本脚本只统计这两种可评分标签。",
                ],
                [
                    "预测标签",
                    "details 的 `prediction`",
                    "模型给出的 `same` / `different`；`null` 表示没有形成有效结论。",
                ],
                [
                    "可评分 / 无法评分",
                    "`reference` 是否为 `same` / `different`",
                    "rerun 占位记录或普通记录中缺失/`null`/非法的 reference "
                    "记为无法评分，不进入 support、分类指标或词对正确率。",
                ],
                [
                    "替换词对",
                    "`focus_word.word → focus_word_b.word`",
                    "有向的“原词 → 替换词”；两侧关注词不齐时单独计为缺词对。",
                ],
                [
                    "词对的 same / different 拆分",
                    "`reference` 分组",
                    "同一词对按参考答案是 `same` 还是 `different` 分别统计，"
                    "不是按模型预测分组。",
                ],
                [
                    "主正确率",
                    "`correct / total`",
                    "失败也算没答对，分母包含全部可评分样本。",
                ],
                [
                    "成功项正确率",
                    "`correct / success`",
                    "只在模型真正给出预测的样本里计算。",
                ],
                [
                    "覆盖率",
                    "`success / total`",
                    "模型成功给出预测的比例。",
                ],
                [
                    "macro F1",
                    "`same` 与 `different` 两个 F1 的简单平均",
                    "两类等权；数据不平衡时比单看准确率更能暴露短板。",
                ],
                [
                    "weighted F1",
                    "按各类 support 加权的 F1",
                    "样本多的类别权重更大。",
                ],
            ],
        )
    )
    lines.extend(
        [
            "",
            "## 输入文件概览",
            "",
            "- **这张表看什么**：确认每份 details 属于哪个模型、跑的是哪条 route，"
            "以及记录数、可评分数量和失败原因分布。",
            "- **怎么读**：`记录数 = 可评分 + 无法评分`；"
            "`无结论原因` 里如果 `timeout` / `model_error` 很多，应先补跑再比较。",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "文件路径",
                "评测路径 (route)",
                "记录数",
                "可评分",
                "无法评分",
                "成功",
                "失败",
                "覆盖率",
                "参考标签分布",
                "无结论原因",
            ],
            _run_overview_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "## 总体指标",
            "",
            "- **这张表看什么**：每份 details 的整体成绩。",
            "- **怎么读**：`准确率 = 正确 / 可评分数`，失败算没答对；"
            "`成功项准确率 = 正确 / 成功数`；`覆盖率 = 成功数 / 可评分数`。"
            "`错误 = 成功数 - 正确数`，满足 `可评分数 = 正确 + 错误 + 失败`。",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "可评分数",
                "成功",
                "失败",
                "正确",
                "错误",
                "准确率",
                "成功项准确率",
                "覆盖率",
                "macro F1",
                "weighted F1",
            ],
            _overall_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "## same / different 分类指标",
            "",
            "- **这张表看什么**：每个参考类别的单类精确率、召回率和 F1，"
            "以及对应的计数来源。",
            "- **怎么读**：`support` 是该类真实样本数；`predicted` 是模型预测为该类的次数；"
            "`TP/FP/FN` 是判卷四格的计数；`失败` 是该类里没有形成有效预测的条数。"
            "零分母时 P/R 在 `evaluate.metrics` 里按 `0.0` 存储，表中写成 "
            "`0.00% (0/0)`；F1 同样按 `0.0` 存储并显示为 `0.00%`。",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "参考标签",
                "support",
                "predicted",
                "TP",
                "FP",
                "FN",
                "失败",
                "精确率",
                "召回率",
                "F1",
            ],
            _per_label_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "## 替换词对正确率",
            "",
            "- **这张表看什么**：按**有向替换词对**（`原词 → 替换词`）统计答对比例，"
            "并按参考标签 `same` / `different` 再拆一层，用于定位哪些词对在哪种"
            "参考情况下更容易出错。",
            "- **怎么读**：`主正确率 = 正确 / 样本数`，失败计入样本数但不算正确；"
            "`成功项正确率 = 正确 / 成功数`；`覆盖率 = 成功数 / 样本数`。"
            "`same` / `different` 是按**参考答案**分组，不是按模型预测分组。"
            "矩阵单元格是 `正确率 (正确/样本数)`，有失败时额外标注失败数；"
            "完整的逐词对总体/分标签计数见同目录 `replacement_pair_accuracy.csv`。",
            "",
            "### 按模型汇总（总体）",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "词对数",
                "样本数",
                "正确",
                "错误",
                "失败",
                "主正确率",
                "成功项正确率",
                "覆盖率",
                "平均词对正确率 (macro)",
            ],
            _pair_summary_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "### 按参考标签汇总",
            "",
            "- **这张表看什么**：把每个模型的词对样本按参考标签 `same` / `different` 拆开，"
            "看两类样本上的词对正确率是否均衡。",
            "- **怎么读**：`词对数` 是该标签下至少有一条样本的有向词对数；"
            "其余计数和正确率口径与总体表一致。",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "参考标签",
                "词对数",
                "样本数",
                "正确",
                "错误",
                "失败",
                "主正确率",
                "成功项正确率",
                "覆盖率",
            ],
            _pair_label_summary_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "### 替换词对明细矩阵（总体）",
            "",
            "- **怎么读**：行是一个有向词对，列是一份 details；"
            "单元格为 `正确率 (正确/样本数)`，`N/A (0/0)` 表示该运行没有这个词对。",
            "- **排序**：按所有运行的样本总数从多到少排列，便于先看高频词对。",
            "",
        ]
    )
    if pair_names:
        lines.extend(
            common._table(
                ["原词", "替换词", *[run.display_name for run in runs]],
                _pair_matrix_rows(runs, pair_names),
            )
        )
    else:
        lines.append("没有可统计的替换词对。")
    for label, label_names in (
        ("same", pair_same_names),
        ("different", pair_different_names),
    ):
        lines.extend(
            [
                "",
                f"### 仅参考 {label} 的替换词对矩阵",
                "",
                f"- **怎么读**：只统计参考标签为 `{label}` 的样本；"
                "单元格为 `正确率 (正确/样本数)`，`N/A (0/0)` 表示该运行在该标签下"
                "没有这个词对。",
                "",
            ]
        )
        if label_names:
            lines.extend(
                common._table(
                    ["原词", "替换词", *[run.display_name for run in runs]],
                    _pair_matrix_rows(runs, label_names, label),
                )
            )
        else:
            lines.append(f"没有参考标签为 `{label}` 的可统计替换词对。")
    lines.extend(
        [
            "",
            "## 失败与不可评分",
            "",
            "- **这张表看什么**：把不能进入指标分母的记录单独列出来，"
            "避免把“没判出来”误认为“判错”。",
            "- **怎么读**：`无法评分` 主要是 rerun 占位或缺失/非法参考标签；"
            "`缺原词` / `缺替换词` / `两侧都缺` 是替换词对两侧关注词不齐的情况。"
            "它们仍可能进入整体分类指标（只要参考标签存在），只是不进入词对统计。",
            "",
        ]
    )
    lines.extend(
        common._table(
            [
                "编号",
                "模型/运行",
                "可评分",
                "无法评分",
                "缺原词",
                "缺替换词",
                "两侧都缺",
                "无结论原因",
            ],
            _failure_rows(runs),
        )
    )
    lines.extend(
        [
            "",
            "## 口径与限制",
            "",
            "- **统计源是 details**：分类指标按 `(reference, prediction)` 重新计算，"
            "不使用 details 里可能陈旧的 `correct` 字段；同名 JSON 报告只用于识别模型名"
            "和交叉核对。",
            "- **模型名来源**：单文件显式 `--model` 优先；未提供时读同名 JSON 的"
            " `model.config_key`，再退回标准文件名 `_step<N>_` 前缀。"
            "显式模型名与同名报告冲突会报错；同名报告损坏或无法读取只警告并继续回退。"
            "details 本身不记录模型名。",
            "- **失败口径与 `evaluate.metrics` 一致**：失败样本计入 `total` 和对应类别的"
            " `support` / `false_negative`，因此不会被“只算成功项”抬高。",
            "- **不跨文件合并**：同一模型的多份 details（例如原始运行和 rerun）分别统计；"
            "需要合计时请先明确合并口径，避免把不同 route 或不同样本混在一起。",
            "- **替换词对不含 group/source**：`candidate.group` / `source` 是替换规则来源，"
            "同一有向词对跨来源合并；`上→下` 与 `下→上` 不合并。",
            "",
            "## 输出文件",
            "",
            "```text",
            f"summary.md",
            f"{PER_LABEL_FILENAME}",
            f"{PAIR_FILENAME}",
            "```",
            "",
            f"- `{PER_LABEL_FILENAME}`：每个模型、每个参考标签一行，包含 support / "
            "predicted / TP / FP / FN / 失败数，以及 P/R/F1 的原始比率和百分比。",
            f"- `{PAIR_FILENAME}`：每个模型、每个有向替换词对一行，包含总体样本数 / "
            "成功数 / 失败数 / 正确数 / 错误数，以及主正确率、成功项正确率和覆盖率；"
            "同一行另有 `same_*` / `different_*` 列，给出按参考标签拆分的同样计数和比率"
            "（数值 + 百分比）。",
            "",
        ]
    )

    warnings = [
        f"- {run.display_name}：{run.report_warning}"
        for run in runs
        if run.report_warning
    ]
    if warnings:
        lines.extend(
            [
                "## 同名报告警告",
                "",
                "以下运行的同名 JSON 报告存在读取或核对问题。"
                "本报告仍以 details 为准；请确认报告是否损坏/无法读取/过期，"
                "以及 details 是否被截断或修改。",
                "",
                *warnings,
                "",
            ]
        )
    return "\n".join(lines)


def write_per_label_csv(runs: Iterable[RunStats], path: Path) -> None:
    columns = [
        "编号",
        "模型",
        "文件标签",
        "文件路径",
        "评测路径",
        "参考标签",
        "support",
        "predicted",
        "TP",
        "FP",
        "FN",
        "失败数",
        "精确率",
        "精确率(%)",
        "召回率",
        "召回率(%)",
        "F1",
        "F1(%)",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for run in runs:
            metrics = run.metrics
            for label in common.BINARY_LABELS:
                item = metrics["per_label"][label]
                failed = metrics["failed_by_reference"][label]
                writer.writerow(
                    {
                        "编号": f"{run.index:02d}",
                        "模型": run.model,
                        "文件标签": run.label,
                        "文件路径": str(run.path),
                        "评测路径": _route_text(run.details),
                        "参考标签": label,
                        "support": item["support"],
                        "predicted": item["predicted"],
                        "TP": item["true_positive"],
                        "FP": item["false_positive"],
                        "FN": item["false_negative"],
                        "失败数": failed,
                        "精确率": _raw_rate(item["precision"]),
                        "精确率(%)": _pct(item["precision"]),
                        "召回率": _raw_rate(item["recall"]),
                        "召回率(%)": _pct(item["recall"]),
                        "F1": _raw_rate(item["f1"]),
                        "F1(%)": _pct(item["f1"]),
                    }
                )


def write_pair_csv(runs: Iterable[RunStats], path: Path) -> None:
    columns = [
        "编号",
        "模型",
        "文件标签",
        "文件路径",
        "评测路径",
        "原词",
        "替换词",
        "词对",
        "样本数",
        "成功数",
        "失败数",
        "正确数",
        "错误数",
        "主正确率",
        "主正确率(%)",
        "成功项正确率",
        "成功项正确率(%)",
        "覆盖率",
        "覆盖率(%)",
        "same_样本数",
        "same_成功数",
        "same_失败数",
        "same_正确数",
        "same_错误数",
        "same_主正确率",
        "same_主正确率(%)",
        "same_成功项正确率",
        "same_成功项正确率(%)",
        "same_覆盖率",
        "same_覆盖率(%)",
        "different_样本数",
        "different_成功数",
        "different_失败数",
        "different_正确数",
        "different_错误数",
        "different_主正确率",
        "different_主正确率(%)",
        "different_成功项正确率",
        "different_成功项正确率(%)",
        "different_覆盖率",
        "different_覆盖率(%)",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for run in runs:
            for key in sorted(run.pairs, key=lambda item: (item[0], item[1])):
                item = run.pairs[key]
                row = {
                    "编号": f"{run.index:02d}",
                    "模型": run.model,
                    "文件标签": run.label,
                    "文件路径": str(run.path),
                    "评测路径": _route_text(run.details),
                    "原词": item.word,
                    "替换词": item.replacement,
                    "词对": f"{item.word}→{item.replacement}",
                    "样本数": item.total,
                    "成功数": item.success,
                    "失败数": item.failed,
                    "正确数": item.correct,
                    "错误数": item.wrong,
                    "主正确率": _raw_rate(item.accuracy),
                    "主正确率(%)": _pct(item.accuracy),
                    "成功项正确率": _raw_rate(item.accuracy_on_success),
                    "成功项正确率(%)": _pct(item.accuracy_on_success),
                    "覆盖率": _raw_rate(item.coverage),
                    "覆盖率(%)": _pct(item.coverage),
                }
                for label in common.BINARY_LABELS:
                    stats = item.by_label.get(label, CountStats())
                    row.update(
                        {
                            f"{label}_样本数": stats.total,
                            f"{label}_成功数": stats.success,
                            f"{label}_失败数": stats.failed,
                            f"{label}_正确数": stats.correct,
                            f"{label}_错误数": stats.wrong,
                            f"{label}_主正确率": _raw_rate(stats.accuracy),
                            f"{label}_主正确率(%)": _pct(stats.accuracy),
                            f"{label}_成功项正确率": _raw_rate(
                                stats.accuracy_on_success
                            ),
                            f"{label}_成功项正确率(%)": _pct(
                                stats.accuracy_on_success
                            ),
                            f"{label}_覆盖率": _raw_rate(stats.coverage),
                            f"{label}_覆盖率(%)": _pct(stats.coverage),
                        }
                    )
                writer.writerow(row)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="统计 evaluate details 的 same/different 指标与替换词对正确率",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法::")[-1],
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help="一个或多个 evaluate details JSONL（不接受目录）",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        help=f"输出目录（必须尚不存在；默认 analyze_results/"
        f"{SUMMARY_DIR_NAME}/<时间戳>）",
    )
    parser.add_argument(
        "--model",
        help="单文件时显式指定模型名（多文件请依赖同名报告或标准文件名）",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=common.DEFAULT_MAX_FILES,
        help=f"最多输入文件数（默认 {common.DEFAULT_MAX_FILES}；0 表示不限制）",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50_000,
        help="每读取多少条记录打印一次进度（默认 50000；0 关闭）",
    )
    return parser.parse_args(argv)


def _print_terminal(runs: list[RunStats], target: Path) -> None:
    print(f"已分析 {len(runs)} 份 details")
    print()
    print("| 编号 | 模型/运行 | 可评分 | 准确率 | macro F1 | 词对数 | 词对主正确率 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for run in runs:
        metrics = run.metrics
        print(
            f"| {run.index:02d} | {run.display_name} | {metrics['total']} | "
            f"{common.agreement_text(metrics['correct'], metrics['total'])} | "
            f"{_rate_text(metrics['macro_f1'])} | {run.pair_count} | "
            f"{common.agreement_text(run.pair_correct, run.pair_total)} |"
        )
    print()
    print(f"输出目录：{target}")
    print(f"总体报告：{target / common.SUMMARY_FILENAME}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        paths = common.input_paths(
            args.inputs,
            args.max_files,
            minimum=1,
            kind="evaluate details JSONL",
        )
        resolved = resolve_models(paths, args.model)
        target = common.plan_output_dir(args.output_dir, SUMMARY_DIR_NAME)
        runs: list[RunStats] = []
        for index, path in enumerate(paths, 1):
            report_metrics, report_warning, model = resolved[index - 1]
            label = common.file_label(path, index)
            details = details_mod.load_details(
                path,
                index=index,
                label=label,
                progress_every=max(0, args.progress_every),
                allow_unscorable_reference=True,
            )
            runs.append(
                summarize_run(
                    path,
                    index=index,
                    label=label,
                    model=model,
                    details=details,
                    report_metrics=report_metrics,
                    report_warning=report_warning,
                )
            )
        _assign_display_names(runs)

        staging = common.make_staging_dir(target)
        try:
            write_per_label_csv(runs, staging / PER_LABEL_FILENAME)
            write_pair_csv(runs, staging / PAIR_FILENAME)
            (staging / common.SUMMARY_FILENAME).write_text(
                format_summary(runs), encoding="utf-8"
            )
            common.publish_output_dir(staging, target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    for run in runs:
        if run.report_warning:
            print(f"警告：{run.display_name}：{run.report_warning}", file=sys.stderr)
    _print_terminal(runs, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
