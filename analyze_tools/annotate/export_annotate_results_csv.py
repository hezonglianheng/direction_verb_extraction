#!/usr/bin/env python3
# encoding: utf8

"""把 annotate 正式图结果 JSONL 导出为逐条审查 CSV。

只支持 ``schema_version="1.3"`` 的 ``pair`` / ``synonym`` / ``all_in_one``
结果；单模型结果（无 ``voting`` 块）与投票汇总结果（有 ``voting`` 块）都可以
导出。一行对应一条非空 JSONL 记录，保持输入顺序；不展开 ``ballots`` /
``features`` / ``history`` 等大字段，也不去重。

最终结论口径与比较工具一致：投票结果取 ``voting.winner_label``；单模型结果
按生产 ``annotate.voting.ballot_label`` 的同一套口径还原。``judgement`` 中的
``same_meaning`` 只是原始字段，采纳 ``not_spatial`` / ``not_fluent_*`` 时可能
为空，**不能**当作投票共识。

本脚本是供人工审查的轻量拍平视图，不加载 LTP/torch；比较工具仍只接受
JSONL，不能把本 CSV 当作比较输入。

用法：
    python analyze_tools/annotate/export_annotate_results_csv.py <annotate.jsonl>
    python analyze_tools/annotate/export_annotate_results_csv.py <annotate.jsonl> \
        --limit 100
    python analyze_tools/annotate/export_annotate_results_csv.py <annotate.jsonl> \
        --out analyze_results/annotate.csv --overwrite

``--limit X`` 只导出输入中的前 X 条非空记录（按 JSONL 记录计，空行不计数）；
达到上限后不再解析或处理后续行；``--limit 0`` 只写表头。

默认输出到输入文件旁：
    <输入名>.annotate_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

if __package__:
    from . import _records
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _records  # type: ignore  # noqa: E402


CSV_COLUMNS = [
    "JSONL行号",
    "candidate_key",
    "句子ID",
    "源文件",
    "原始行号",
    "记录类型",
    "模型",
    "标注图",
    "原句",
    "替换句",
    "关注词a",
    "关注词b",
    "最终结论",
    "同义判定",
    "判定理由",
    "最终状态",
    "失败原因",
    "a图式",
    "b图式",
    "是否准入",
    "需复核",
    "复核原因",
    "投票状态",
    "获胜标签",
    "获胜模型",
    "投票不完整",
    "缺票模型",
    "无效票模型",
]


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"需要整数，收到 {value!r}") from None
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"不能为负数，收到 {parsed}")
    return parsed


def default_output_path(input_path: str | Path) -> Path:
    """与输入同目录、同名加 ``.annotate_results.csv``。"""
    return Path(input_path).with_suffix(".annotate_results.csv")


def _cell(value: Any) -> str:
    """CSV 空值统一为空串，不写 None/null。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _bool_text(value: Any) -> str:
    """布尔字段写小写 true/false；None 写空串，不伪装成 false。"""
    if value is True:
        return "true"
    if value is False:
        return "false"
    return ""


def _same_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except (FileNotFoundError, OSError):
        return False


def _row_to_csv(row: _records.RecordRow, line_no: int) -> dict[str, str]:
    voting = row.voting
    return {
        "JSONL行号": str(line_no),
        "candidate_key": _cell(row.key),
        "句子ID": _cell(row.sentence_id),
        "源文件": _cell(row.source_file),
        "原始行号": _cell(row.line_no),
        "记录类型": "投票汇总" if row.is_voting else "单模型",
        "模型": _cell(row.model_name),
        "标注图": _cell(row.mode),
        "原句": row.sentence_a,
        "替换句": row.sentence_b,
        "关注词a": row.focus_a,
        "关注词b": row.focus_b,
        "最终结论": _records.label_text(row.label),
        "同义判定": _records.boolean_text(row.same_meaning),
        "判定理由": row.judgement_reason,
        "最终状态": row.status,
        "失败原因": row.status_reason,
        "a图式": row.schema_a,
        "b图式": row.schema_b,
        "是否准入": _records.boolean_text(row.admitted),
        "需复核": _records.boolean_text(row.review_required),
        "复核原因": ", ".join(row.reasons),
        "投票状态": voting.status if voting is not None else "",
        "获胜标签": row.winner_label_text,
        "获胜模型": row.winner_model_text,
        "投票不完整": row.incomplete_text,
        "缺票模型": row.missing_text,
        "无效票模型": row.invalid_text,
    }


def export_jsonl_to_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
    limit: int | None = None,
    progress_every: int = 50_000,
    progress_stream=None,
) -> dict[str, Any]:
    """流式读取 annotate JSONL 并写出 CSV，返回统计信息。

    ``limit`` 限制处理的记录条数（空行不计数）；``None`` 表示全部，``0`` 只写
    表头。大文件不整体读入内存；输出先写同目录临时文件，成功后再原子发布，
    异常时不会留下半份 CSV，也不会破坏已有输出。
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit 不能为负数，收到 {limit}")
    source = Path(input_path)
    target = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入文件：{source}")
    if source.suffix.lower() != ".jsonl":
        raise ValueError(f"只支持 annotate 结果 JSONL：{source}")
    if _same_file(source, target):
        raise ValueError(f"输出路径 {target} 与输入文件 {source} 是同一文件，请指定其他输出路径")
    if (target.exists() or target.is_symlink()) and not overwrite:
        raise FileExistsError(f"输出文件 {target} 已存在；如需覆盖请显式加 --overwrite")

    target.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {
        "records": 0,
        "rows_written": 0,
        "blank_lines": 0,
        "single_model": 0,
        "voting": 0,
        "unresolved": 0,
    }
    seen_keys: dict[str, int] = {}
    modes: set[str] = set()
    voting_flags: set[bool] = set()

    fd, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            with source.open("r", encoding="utf-8-sig") as source_handle:
                for line_no, line in enumerate(source_handle, 1):
                    if limit is not None and stats["records"] >= limit:
                        break
                    if not line.strip():
                        stats["blank_lines"] += 1
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"{source} 第 {line_no} 行不是合法 JSON：{exc}"
                        ) from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"{source} 第 {line_no} 行不是 JSON 对象")

                    row = _records.record_row(record, source=source, line_no=line_no)
                    if row.key is not None:
                        if row.key in seen_keys:
                            raise ValueError(
                                f"{source} 第 {line_no} 行 candidate_key 重复：{row.key!r}"
                                f"（首次位于第 {seen_keys[row.key]} 行）；不能按出现顺序导出"
                            )
                        seen_keys[row.key] = line_no

                    stats["records"] += 1
                    stats["voting" if row.is_voting else "single_model"] += 1
                    if row.label is None:
                        stats["unresolved"] += 1
                    modes.add(row.mode)
                    voting_flags.add(row.is_voting)

                    writer.writerow(_row_to_csv(row, line_no))
                    stats["rows_written"] += 1

                    if progress_every and stats["records"] % progress_every == 0:
                        print(
                            f"已读取 {stats['records']} 条记录，写出 {stats['rows_written']} 行",
                            file=progress_stream or sys.stderr,
                            flush=True,
                        )

        if len(modes) > 1:
            raise ValueError(
                f"{source} 混有多个 annotation_mode：{', '.join(sorted(modes))}；"
                "一次跑批只会写一张正式图，请先确认文件是否被拼接"
            )
        if len(voting_flags) > 1:
            raise ValueError(
                f"{source} 同时含投票与非投票记录；投票汇总文件应每条都带 voting 块，"
                "疑似中断后拼接或被改动"
            )

        if overwrite:
            os.replace(temp_path, target)
        else:
            # link 在目标已存在时原子失败，保证「默认不覆盖」在提交阶段仍然成立。
            try:
                os.link(temp_path, target)
            except FileExistsError:
                raise FileExistsError(
                    f"输出文件 {target} 在导出期间已存在；如需覆盖请显式加 --overwrite"
                ) from None
            temp_path.unlink()
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    stats["input_bytes"] = source.stat().st_size
    stats["output_bytes"] = target.stat().st_size
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="把 annotate 正式图结果 JSONL 导出为逐条审查 CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法：")[-1],
    )
    parser.add_argument("input", help="annotate 结果 JSONL（必须显式指定）")
    parser.add_argument(
        "-o",
        "--out",
        help="输出 CSV 路径（默认与输入同目录，名为 <输入名>.annotate_results.csv）",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的输出 CSV")
    parser.add_argument(
        "--limit",
        type=_non_negative_int,
        default=None,
        metavar="X",
        help="只导出前 X 条记录（按 JSONL 记录计，空行不计数）；0 表示只写表头（默认全部）",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50_000,
        help="每读取多少条记录打印一次进度；0 表示关闭（默认 50000）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    target = Path(args.out) if args.out else default_output_path(args.input)
    try:
        stats = export_jsonl_to_csv(
            args.input,
            target,
            overwrite=args.overwrite,
            limit=args.limit,
            progress_every=max(0, args.progress_every),
        )
    except (OSError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(
        f"已写出 {target}：{stats['rows_written']} 行；"
        f"读取 {stats['records']} 条记录"
        f"（单模型={stats['single_model']}，投票={stats['voting']}，"
        f"无结论={stats['unresolved']}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
