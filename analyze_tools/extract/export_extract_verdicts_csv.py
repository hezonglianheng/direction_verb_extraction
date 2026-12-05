#!/usr/bin/env python3
# encoding: utf8

"""把 extract 模块的方位词筛选结果导出为逐词判定 CSV。

输入是 ``python extract`` / ``pipeline.py`` 落盘的原句 JSONL。模型的逐词判定在
``screening.verdicts[]`` 里：``extractable`` 为 ``True``/``False`` 表示模型判定过；
实际存在的 verdict 中 ``None``（典型为 limit/error）导出为 ``unknown``。真实
``no_llm`` 记录是记录级状态，``screening.verdicts`` 为空，只计入读取记录数，不产生
CSV 行。CSV 同时写出方位词在拼接原句中的字符偏移，供比较脚本稳定对齐（不受重新分词
影响）。

目标物、参照物、动词来自 ``localization_grounding.candidates[]``，按
``verdict.index == candidate.index`` 对应。新语料取 ``figure/ground/event``，
旧语料回退 ``target/reference/verb``；``event`` 允许为合法 null。除旧展示列外，
另导出 ``figure/ground/event``、``requirements``、``requirements_source``、
``roles_complete``、``required_complete``、``extract_schema_version``，把“三项齐全”
和“满足该规则 required”分开。混合判定的整句里，被判 false 的候选会被前序流程裁掉，
或 grounding 本身失败（``candidates=[]``），此时角色留空，不猜测补全。

除兼容列外，另导出可复算严格判定的字段：``extractable``、``grammatical``、
``spatial_coherent``、``逐词判定来源``、``严格状态``、``整句准入``。``模型判定`` 保持
原始 extractable 三态；``严格状态`` 是生产 ``verdict_status`` 的五态
（true/false/error/limit/no_llm），error/limit/no_llm 分别独立。比较脚本不信任
``严格状态`` 的文本，而是从四个原始字段复算；这四列缺任意一列都会被比较脚本拒绝
（四列全无则按旧版 CSV 降级为“严格指标 N/A”）。

一行对应一个方位词判定，因此同一句可能有多行。输出为 UTF-8 BOM 的 CSV，方便 Excel
直接打开；不按句子或词形去重，保持输入顺序。

只支持 extract 原句；replace 句对请使用
``analyze_tools/replace/export_replace_pairs_csv.py``，本脚本会拒绝句对输入。

用法（不传输入时自动选 results/extract_result 下最新的
``location_corpus_with_locative_split_*.jsonl``）：
    .venv/bin/python analyze_tools/extract/export_extract_verdicts_csv.py
    .venv/bin/python analyze_tools/extract/export_extract_verdicts_csv.py \
        results/extract_result/location_corpus_with_locative_split_20261031.jsonl
    .venv/bin/python analyze_tools/extract/export_extract_verdicts_csv.py --limit 100
    ./analyze_tools/extract/export_extract_verdicts_csv.py

``--limit X`` 只导出输入中的前 X 条语料（按 JSONL 记录计，不按 CSV 行计；一条语料
可能写出多行判定）。空行不计入 X，达到上限后不再读取后续行；``--limit 0`` 只写表头。

默认输出到输入文件旁：
    results/extract_result/location_corpus_with_locative_split_20261031.screening_verdicts.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path
import sys
import tempfile
from typing import Any, Iterator

if __package__:
    from .grounding_fields import (
        required_complete as required_complete_value,
        requirements as role_requirements,
        requirements_json,
        role_words,
        roles_complete,
        schema_version,
        selected_candidates,
    )
    from .verdict_status import (
        judgement_eligible,
        record_screening_status,
        strict_verdict_state,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from grounding_fields import (  # noqa: E402
        required_complete as required_complete_value,
        requirements as role_requirements,
        requirements_json,
        role_words,
        roles_complete,
        schema_version,
        selected_candidates,
    )
    from verdict_status import (  # noqa: E402
        judgement_eligible,
        record_screening_status,
        strict_verdict_state,
    )

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results" / "extract_result"
CORPUS_GLOB = "location_corpus_with_locative_split_*.jsonl"

CSV_COLUMNS = [
    "JSONL行号",
    "原句",
    "源文件",
    "方位词",
    "方位词下标",
    "方位词字符偏移",
    "目标物",
    "参照物",
    "动词",
    "模型判定",
    "判定理由",
    "判定来源",
    "整句筛选状态",
    # 以下六列让比较脚本能复算严格状态；缺这四列（或只出现一部分）的旧 CSV
    # 不能反推严格判定，比较时会明确降级/报错。
    "extractable",
    "grammatical",
    "spatial_coherent",
    "逐词判定来源",
    "严格状态",
    "整句准入",
    # 以下为 v2 角色迁移追加列；旧列顺序不变，旧 CSV 不含这些列时按旧口径降级。
    "figure",
    "ground",
    "event",
    "requirements",
    "requirements_source",
    "roles_complete",
    "required_complete",
    "extract_schema_version",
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
    """与输入同目录、同名加 ``.screening_verdicts.csv``，避免覆盖已有结果。"""
    path = Path(input_path)
    return path.with_suffix(".screening_verdicts.csv")


def latest_corpus_path(results_dir: str | Path | None = None) -> Path:
    """返回结果目录下最新的 ``location_corpus_with_locative_split_*.jsonl``。

    直接运行脚本且不传输入时使用；按修改时间排序，时间相同再按文件名兜底，避免依赖
    当前工作目录。
    """
    directory = Path(results_dir) if results_dir is not None else RESULTS_DIR
    candidates = sorted(
        directory.glob(CORPUS_GLOB),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
    )
    if not candidates:
        raise FileNotFoundError(
            f"在 {directory} 下找不到 {CORPUS_GLOB}；请显式传入输入 JSONL 路径"
        )
    return candidates[-1]


def sentence_text(value: Any) -> str:
    """还原原句：新结果存 token 列表，旧结果可能直接存字符串。"""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(token for token in value if isinstance(token, str))
    if value is None:
        return ""
    return str(value)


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


def _node_word(node: Any) -> str:
    if isinstance(node, dict):
        return _cell(node.get("word"))
    return ""


def _locative_offset(
    sentence: Any, index: Any, word: Any, source_file: Any, line_no: int
) -> str:
    """方位词在拼接原句中的字符偏移；无法唯一确定时直接报错。"""
    needle = _cell(word)
    where = f"{_cell(source_file) or '<未知源文件>'} 第 {line_no} 行"
    if isinstance(sentence, list):
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(sentence)
        ):
            raise ValueError(f"{where} verdict index 非法：{index!r}")
        token = sentence[index]
        if not isinstance(token, str):
            raise ValueError(f"{where} index={index} 的 token 不是字符串：{token!r}")
        if token != needle:
            raise ValueError(
                f"{where} index={index} 的 token={token!r} 与 word={needle!r} 不一致"
            )
        return str(
            sum(len(item) for item in sentence[:index] if isinstance(item, str))
        )
    if isinstance(sentence, str):
        positions = []
        start = 0
        while needle:
            found = sentence.find(needle, start)
            if found < 0:
                break
            positions.append(found)
            start = found + 1
        if len(positions) == 1:
            return str(positions[0])
        raise ValueError(
            f"{where} 无法从字符串原句确定方位词字符偏移："
            f"word={needle!r} 出现 {len(positions)} 次；请提供 token 列表"
        )
    raise ValueError(f"{where} sentence 类型非法：{type(sentence).__name__}")


def _verdict_rows(
    record: dict[str, Any], line_no: int, source: Path
) -> Iterator[dict[str, str]]:
    """产出一条记录里所有逐词判定行（true/false/unknown）。"""
    screening = record.get("screening")
    if not isinstance(screening, dict):
        return
    verdicts = screening.get("verdicts")
    if not isinstance(verdicts, list):
        return

    try:
        selected = selected_candidates(
            record, where=f"{source} 第 {line_no} 行 "
        )
    except ValueError as exc:
        raise ValueError(f"{exc}") from exc
    candidates_by_index = {candidate["index"]: candidate for candidate in selected}
    record_schema = schema_version(record)

    sentence = sentence_text(record.get("sentence"))
    source_file = _cell(record.get("source_file"))
    status = record_screening_status(record)
    eligible = judgement_eligible(record)

    for verdict in verdicts:
        if not isinstance(verdict, dict):
            continue
        extractable = verdict.get("extractable")
        # true/false 是模型判定；实际 verdict 里的 None（典型为 limit/error）是 unknown。
        # 真实 no_llm 记录没有逐词 verdict，不会走到这里，也不会被补造成 unknown 行。
        if extractable is True:
            verdict_text = "true"
        elif extractable is False:
            verdict_text = "false"
        elif extractable is None:
            verdict_text = "unknown"
        else:
            # 静默跳过会让“严格状态统计”与真正写出的行数不一致；比较脚本对同一
            # 输入也会报错。导出与比较保持同一口径：非法 extractable 直接失败。
            raise ValueError(
                f"{source} 第 {line_no} 行 verdict extractable 非法："
                f"{extractable!r}（只接受 true/false/None）"
            )
        index = verdict.get("index")
        try:
            candidate = candidates_by_index.get(index)
        except TypeError:
            candidate = None
        if not isinstance(candidate, dict):
            candidate = {}
        roles = role_words(candidate)
        reqs, req_source = role_requirements(candidate, schema_version=record_schema)
        role_complete = roles_complete(roles)
        required_ok = required_complete_value(roles, reqs)

        yield {
            "JSONL行号": str(line_no),
            "原句": sentence,
            "源文件": source_file,
            "方位词": _cell(verdict.get("word")),
            "方位词下标": _cell(index),
            "方位词字符偏移": _locative_offset(
                record.get("sentence"),
                index,
                verdict.get("word"),
                record.get("source_file"),
                line_no,
            ),
            "目标物": roles["figure"],
            "参照物": roles["ground"],
            "动词": roles["event"],
            "模型判定": verdict_text,
            "判定理由": _cell(verdict.get("reason")),
            "判定来源": _cell(verdict.get("source") or screening.get("source")),
            "整句筛选状态": status,
            "extractable": _bool_text(extractable),
            "grammatical": _bool_text(verdict.get("grammatical")),
            "spatial_coherent": _bool_text(verdict.get("spatial_coherent")),
            # 不 strip：生产按精确来源字符串判断 limit/error/no_llm，往返必须保真。
            "逐词判定来源": _cell(verdict.get("source")),
            "严格状态": strict_verdict_state(verdict),
            "整句准入": "true" if eligible else "false",
            "figure": roles["figure"],
            "ground": roles["ground"],
            "event": roles["event"],
            "requirements": requirements_json(reqs),
            "requirements_source": _cell(req_source),
            "roles_complete": _bool_text(role_complete),
            "required_complete": _bool_text(required_ok),
            "extract_schema_version": record_schema,
        }


def _same_file(left: Path, right: Path) -> bool:
    if left.resolve() == right.resolve():
        return True
    try:
        return left.samefile(right)
    except (FileNotFoundError, OSError):
        return False


def export_jsonl_to_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    overwrite: bool = False,
    limit: int | None = None,
    progress_every: int = 50_000,
    progress_stream=None,
) -> dict[str, Any]:
    """流式读取 JSONL 并写出 CSV，返回统计信息。

    ``limit`` 限制处理的语料条数（按 JSONL 记录计，空行不计数）；``None`` 表示全部，
    ``0`` 只写表头。达到上限后立即停止读取，不再校验后续行。

    大文件不整体读入内存；输出先写同目录临时文件，成功后再原子替换，异常时不会留下
    半份 CSV，也不会破坏已有输出。
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit 不能为负数，收到 {limit}")
    source = Path(input_path)
    target = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"找不到输入文件：{source}")
    if _same_file(source, target):
        raise ValueError(f"输出路径 {target} 与输入文件 {source} 是同一文件，请指定其他输出路径")
    if target.exists() and not overwrite:
        raise FileExistsError(f"输出文件 {target} 已存在；如需覆盖请显式加 --overwrite")

    target.parent.mkdir(parents=True, exist_ok=True)
    # 即使一条判定都没写出、甚至输入为空，返回的普通 dict 也始终带这两个键；
    # main 才能安全打印零行统计，而不是在写完 header-only CSV 后抛 KeyError。
    stats: Counter[str] = Counter(records=0, rows_written=0)
    fd, temp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    temp_path = Path(temp_name)
    try:
        with open(fd, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
            writer.writeheader()
            with source.open("r", encoding="utf-8") as source_handle:
                for line_no, line in enumerate(source_handle, 1):
                    if limit is not None and stats["records"] >= limit:
                        break
                    if not line.strip():
                        stats["blank_lines"] += 1
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{source} 第 {line_no} 行不是合法 JSON：{exc}") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"{source} 第 {line_no} 行不是 JSON 对象")
                    if "pair_schema_version" in record or "pair_screening" in record:
                        raise ValueError(
                            f"{source} 第 {line_no} 行是 replace 句对，不能按 extract 原句导出；"
                            "请使用 analyze_tools/replace/export_replace_pairs_csv.py"
                        )
                    stats["records"] += 1

                    screening = record.get("screening")
                    status = record_screening_status(record)
                    stats[f"record_status_{status}"] += 1
                    stats["record_eligible" if judgement_eligible(record) else "record_ineligible"] += 1
                    verdicts = screening.get("verdicts") if isinstance(screening, dict) else None
                    if not isinstance(verdicts, list) or not verdicts:
                        stats["record_no_verdicts"] += 1

                    # 统计只从真正写出的行累加：非法 verdict 会直接报错，
                    # 不会再出现“打印严格 false=1、实际写出 0 行”的错位。
                    for row in _verdict_rows(record, line_no, source):
                        if not row["目标物"] or not row["参照物"]:
                            stats["rows_missing_role"] += 1
                        if row["模型判定"] == "unknown":
                            stats["verdict_null"] += 1
                            stats["rows_unknown"] += 1
                        else:
                            stats[f"verdict_{row['模型判定']}"] += 1
                        if row["roles_complete"] == "true":
                            stats["rows_roles_complete"] += 1
                        if row["required_complete"] == "true":
                            stats["rows_required_complete"] += 1
                        elif row["required_complete"] == "false":
                            stats["rows_required_incomplete"] += 1
                        else:
                            stats["rows_required_unknown"] += 1
                        stats[f"strict_{row['严格状态']}"] += 1
                        writer.writerow(row)
                        stats["rows_written"] += 1

                    if progress_every and line_no % progress_every == 0:
                        print(
                            f"已读取 {line_no} 行，导出 {stats['rows_written']} 行判定",
                            file=progress_stream or sys.stderr,
                            flush=True,
                        )
        if overwrite:
            os.replace(temp_path, target)
        else:
            # os.replace 会静默替换导出期间才出现的同名文件；link 在目标已存在时原子失败，
            # 保证「默认不覆盖」在提交阶段仍然成立（也能识别悬空符号链接）。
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
    return dict(stats)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="导出 extract 原句的逐词 true/false 判定（不支持 replace 句对）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("用法：")[-1],
    )
    parser.add_argument(
        "input",
        nargs="?",
        help=(
            "筛选结果 JSONL；省略时自动选 "
            f"{RESULTS_DIR}/{CORPUS_GLOB} 中最新的文件"
        ),
    )
    parser.add_argument(
        "-o",
        "--out",
        help="输出 CSV 路径（默认与输入同目录，名为 <输入名>.screening_verdicts.csv）",
    )
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的输出 CSV")
    parser.add_argument(
        "--limit",
        type=_non_negative_int,
        default=None,
        metavar="X",
        help="只导出前 X 条语料（按 JSONL 记录计，空行不计数）；0 表示只写表头（默认全部）",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=50_000,
        help="每读取多少行打印一次进度；0 表示关闭（默认 50000）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        source = Path(args.input) if args.input else latest_corpus_path()
        target = Path(args.out) if args.out else default_output_path(source)
        stats = export_jsonl_to_csv(
            source,
            target,
            overwrite=args.overwrite,
            limit=args.limit,
            progress_every=max(0, args.progress_every),
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(
        f"已写出 {target}：{stats['rows_written']} 行 "
        f"(原始 true={stats.get('verdict_true', 0)}, false={stats.get('verdict_false', 0)}, "
        f"unknown={stats.get('rows_unknown', 0)}；"
        f"严格 true={stats.get('strict_true', 0)}, false={stats.get('strict_false', 0)}, "
        f"error={stats.get('strict_error', 0)}, limit={stats.get('strict_limit', 0)}, "
        f"no_llm={stats.get('strict_no_llm', 0)})；"
        f"读取 {stats['records']} 条记录，准入 {stats.get('record_eligible', 0)} 条"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
