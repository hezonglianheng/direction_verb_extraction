#!/usr/bin/env python3
# encoding: utf8

"""把 evaluate 逐条明细 JSONL 导出为审查 CSV。

只支持 ``python -m evaluate`` 写出的 ``<模型>_step<N>_<时间>.details.jsonl``。
一行对应一条非空 JSONL 记录，保持输入顺序；不展开 ``features`` / ``schema`` /
``history`` 等大字段，也不去重。``evaluate.rerun`` 对原始损坏行补写的占位
记录会单独标记为“rerun占位”，route 字段留空，不伪造 ``step`` / ``mode`` /
``allow_lookup`` / ``corpus_type``。

``prediction=null`` 和 ``correct=null`` 写空串，不伪装成 false；失败原因保留在
``状态`` / ``错误`` / ``错误类型`` 列。普通记录缺失 / ``null`` / 非二分类的
``reference`` 按「无法评分」导出，``参考标签`` 与 ``是否正确`` 都留空，不沿用可能
陈旧的 ``correct``；比较工具仍保持严格校验。details 不记录被测模型名，本脚本不会
从记录内容猜模型名，只能由输入文件名辨认。

本脚本是供人工审查的轻量拍平视图，不加载模型配置，不调用模型；比较工具仍
只接受 JSONL。

用法：
    python analyze_tools/evaluate/export_evaluate_details_csv.py <details.jsonl>
    python analyze_tools/evaluate/export_evaluate_details_csv.py <details.jsonl> \
        --limit 100
    python analyze_tools/evaluate/export_evaluate_details_csv.py <details.jsonl> \
        --out analyze_results/evaluate.csv --overwrite

``--limit X`` 只导出输入中的前 X 条非空记录（按 JSONL 记录计，空行不计数）；
达到上限后不再解析或处理后续行；``--limit 0`` 只写表头。

默认输出到输入文件旁：
    <输入名>.details.jsonl  ->  <输入名>.evaluate_details.csv
    <输入名>.jsonl          ->  <输入名>.evaluate_details.csv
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
    from . import _details
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import _details  # type: ignore  # noqa: E402


CSV_COLUMNS = [
    "JSONL行号",
    "记录类型",
    "输入文件",
    "输入行号",
    "记录ID",
    "原始行号",
    "候选身份",
    "步骤",
    "标注图",
    "允许查表",
    "语料类型",
    "原句",
    "替换句",
    "关注词a",
    "关注词b",
    "参考标签",
    "参考来源",
    "参考模型",
    "原标注状态",
    "原投票状态",
    "预测标签",
    "同义判定",
    "预测来源",
    "是否正确",
    "状态",
    "理由",
    "错误",
    "错误类型",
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
    """与输入同目录；``.details.jsonl`` 后缀替换为 ``.evaluate_details.csv``。"""
    path = Path(input_path)
    suffix = ".details.jsonl"
    if path.name.lower().endswith(suffix):
        return path.with_name(path.name[: -len(suffix)] + ".evaluate_details.csv")
    return path.with_suffix(".evaluate_details.csv")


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


def _row_to_csv(
    row: _details.DetailRow, line_no: int, *, rerun_placeholder: bool
) -> dict[str, str]:
    return {
        "JSONL行号": str(line_no),
        "记录类型": "rerun占位" if rerun_placeholder else "逐条明细",
        "输入文件": _cell(row.input_file),
        "输入行号": str(row.input_line_no),
        "记录ID": _cell(row.record_id),
        "原始行号": "" if row.line_no is None else str(row.line_no),
        "候选身份": _cell(row.inner_key),
        "步骤": "" if rerun_placeholder else str(row.step),
        "标注图": "" if rerun_placeholder else row.mode,
        "允许查表": "" if rerun_placeholder else _bool_text(row.allow_lookup),
        "语料类型": "" if rerun_placeholder else row.corpus_type,
        "原句": row.sentence_a,
        "替换句": row.sentence_b,
        "关注词a": row.focus_a,
        "关注词b": row.focus_b,
        "参考标签": _cell(row.reference),
        "参考来源": _cell(row.reference_source),
        "参考模型": _cell(row.reference_model),
        "原标注状态": _cell(row.annotation_status),
        "原投票状态": _cell(row.voting_status),
        "预测标签": _cell(row.prediction),
        "同义判定": _bool_text(row.same_meaning),
        "预测来源": _cell(row.source),
        "是否正确": _bool_text(row.correct) if row.reference else "",
        "状态": row.status,
        "理由": row.reason,
        "错误": row.error,
        "错误类型": row.error_kind,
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
    """流式读取 evaluate details JSONL 并写出 CSV，返回统计信息。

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
        raise ValueError(f"只支持 evaluate details JSONL：{source}")
    if _same_file(source, target):
        raise ValueError(f"输出路径 {target} 与输入文件 {source} 是同一文件，请指定其他输出路径")
    if (target.exists() or target.is_symlink()) and not overwrite:
        raise FileExistsError(f"输出文件 {target} 已存在；如需覆盖请显式加 --overwrite")

    target.parent.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {
        "records": 0,
        "rows_written": 0,
        "blank_lines": 0,
        "rerun_placeholder": 0,
        "pred_same": 0,
        "pred_different": 0,
        "pred_null": 0,
    }
    seen_keys: dict[str, int] = {}
    route: tuple[int, str, bool, str] | None = None
    route_line = 0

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

                    if "rerun" in record and "step" not in record:
                        if not _details._is_rerun_placeholder(record):
                            raise ValueError(
                                f"{source} 第 {line_no} 行：含有 rerun 但不符合 "
                                "evaluate.rerun 损坏行补齐记录格式"
                                "（缺少 route/句对，或 prediction/status 不符）；无法导出"
                            )
                        row = _details._rerun_placeholder(record, source=source, line_no=line_no)
                        rerun_placeholder = True
                    else:
                        row = _details.detail_row(
                            record,
                            source=source,
                            line_no=line_no,
                            allow_unscorable_reference=True,
                        )
                        rerun_placeholder = False
                        current_route = (row.step, row.mode, row.allow_lookup, row.corpus_type)
                        if route is None:
                            route = current_route
                            route_line = line_no
                        elif current_route != route:
                            raise ValueError(
                                f"{source} 第 {line_no} 行的 route（step/mode/"
                                f"allow_lookup/corpus_type）与第 {route_line} 行不一致；"
                                "一次 evaluate 跑批只会写一套 route"
                            )

                    if row.key is not None:
                        if row.key in seen_keys:
                            raise ValueError(
                                f"{source} 第 {line_no} 行身份重复：{row.inner_key!r}"
                                f"（首次位于第 {seen_keys[row.key]} 行）；不能按出现顺序导出"
                            )
                        seen_keys[row.key] = line_no

                    stats["records"] += 1
                    if rerun_placeholder:
                        stats["rerun_placeholder"] += 1
                    if row.prediction == "same":
                        stats["pred_same"] += 1
                    elif row.prediction == "different":
                        stats["pred_different"] += 1
                    else:
                        stats["pred_null"] += 1

                    writer.writerow(_row_to_csv(row, line_no, rerun_placeholder=rerun_placeholder))
                    stats["rows_written"] += 1

                    if progress_every and stats["records"] % progress_every == 0:
                        print(
                            f"已读取 {stats['records']} 条记录，写出 {stats['rows_written']} 行",
                            file=progress_stream or sys.stderr,
                            flush=True,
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
        description="把 evaluate details JSONL 导出为逐条审查 CSV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法：")[-1],
    )
    parser.add_argument("input", help="evaluate details JSONL（必须显式指定）")
    parser.add_argument(
        "-o",
        "--out",
        help=(
            "输出 CSV 路径（默认与输入同目录；.details.jsonl 替换为 "
            ".evaluate_details.csv）"
        ),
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
        f"（rerun占位={stats['rerun_placeholder']}，"
        f"预测 same={stats['pred_same']}，different={stats['pred_different']}，"
        f"无结论={stats['pred_null']}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
