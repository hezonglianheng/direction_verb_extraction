"""用 Stanza 对中文做分词、词性标注和依存句法分析，输出文本、CSV 与 SVG。

输入为单个句子（``--sentence``）或文本文件（``--input-file``，UTF-8，每行一句）。
输出目录默认 ``analyze_results/grammar_analysis/<时间戳>/``；显式指定时沿用
``analyze_tools`` 其他板块的约定：目标目录必须尚不存在，成功后再整体发布。

本工具只做离线句法分析，不调用任何 LLM。推理固定使用 CPU（参见
``config.LTP_DEVICE`` 的同类设定），既不会因为机器有 GPU 而自动上卡，也不读取
``LTP_DEVICE`` 环境变量。

示例：
    python analyze_tools/stanza_analysis/analyze_stanza.py --sentence "他从屋里走出来。"
    python analyze_tools/stanza_analysis/analyze_stanza.py --input-file sentences.txt
    python analyze_tools/stanza_analysis/analyze_stanza.py --download-model
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import errno
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
ANALYZE_RESULT_DIR = ROOT_DIR / "analyze_results"
DEFAULT_MODEL_HINT = str(ROOT_DIR / "stanza_models")
PROJECT_CONFIG = None
BOARD_DIR_NAME = "grammar_analysis"
DEFAULT_LANG = "zh-hans"
PROCESSORS = ("tokenize", "pos", "lemma", "depparse")
"""depparse 在 Stanza 中显式依赖 lemma，缺少它会在 Pipeline 构建时报错。"""
DEVICE = "cpu"
"""与 config.LTP_DEVICE 保持一致：本工具固定使用 CPU。"""

TEXT_FILENAME = "analysis.txt"
JSONL_FILENAME = "analysis.jsonl"
CSV_FILENAME = "tokens.csv"
METADATA_FILENAME = "metadata.json"
POS_PLOT_FILENAME = "pos_distribution.svg"
DEPREL_PLOT_FILENAME = "deprel_distribution.svg"
SENTENCE_PLOT_DIR = "sentences"


@dataclass(frozen=True)
class InputSentence:
    text: str
    line_no: int | None = None


@dataclass
class Token:
    id: int
    text: str
    lemma: str
    upos: str
    xpos: str
    head: int
    deprel: str


@dataclass
class SentenceResult:
    index: int
    line_no: int | None
    text: str
    tokens: list[Token]
    part: int | None = None


def _local_now() -> datetime:
    return datetime.now(UTC).astimezone()


def _now_stamp() -> str:
    return _local_now().strftime("%Y%m%d_%H%M%S")


def _unique_default_output_dir() -> Path:
    base = ANALYZE_RESULT_DIR / BOARD_DIR_NAME
    stamp = _now_stamp()
    target = base / stamp
    suffix = 1
    while target.exists() or target.is_symlink():
        target = base / f"{stamp}_{suffix:02d}"
        suffix += 1
    return target


def plan_output_dir(value: str | None) -> Path:
    """显式指定时拒绝已存在的目录；默认在 analyze_results 下取时间戳目录。"""
    target = Path(value).expanduser() if value else _unique_default_output_dir()
    if target.exists() or target.is_symlink():
        raise ValueError(f"输出目录已存在：{target}；请换一个新目录或删除旧目录")
    return target


def read_sentences(
    *,
    sentence: str | None = None,
    input_file: str | None = None,
    limit: int = 0,
) -> list[InputSentence]:
    """读取输入；文本文件按物理行号记录，空行跳过。"""
    if (sentence is None) == (input_file is None):
        raise ValueError("--sentence 与 --input-file 必须且只能指定一个")
    if limit < 0:
        raise ValueError("--limit 不能为负数")

    if sentence is not None:
        text = sentence.strip()
        if not text:
            raise ValueError("--sentence 不能为空")
        return [InputSentence(text=text)]

    path = Path(input_file).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到输入文件：{path}")

    items: list[InputSentence] = []
    with path.open("r", encoding="utf-8-sig", newline=None) as handle:
        for line_no, raw in enumerate(handle, 1):
            text = raw.strip()
            if not text:
                continue
            items.append(InputSentence(text=text, line_no=line_no))
            if limit and len(items) >= limit:
                break
    if not items:
        raise ValueError(f"输入文件没有非空句子：{path}")
    return items


def extract_tokens(sentence) -> list[Token]:
    """把 Stanza 的 Sentence 转成稳定字段；非法 head 归 0 并在终端提示。"""
    words = list(getattr(sentence, "words", ()) or ())
    tokens: list[Token] = []
    for index, word in enumerate(words, 1):
        head = int(getattr(word, "head", 0) or 0)
        tokens.append(
            Token(
                id=int(getattr(word, "id", index) or index),
                text=str(getattr(word, "text", "") or ""),
                lemma=str(getattr(word, "lemma", "") or ""),
                upos=str(getattr(word, "upos", "") or ""),
                xpos=str(getattr(word, "xpos", "") or ""),
                head=head,
                deprel=str(getattr(word, "deprel", "") or ""),
            )
        )

    valid_ids = {token.id for token in tokens}
    for token in tokens:
        if token.head and token.head not in valid_ids:
            print(
                f"警告：词 {token.id} 的 head={token.head} 不在 1..{len(tokens)} 内，"
                "按 ROOT 处理",
                file=sys.stderr,
            )
            token.head = 0
    return tokens


def sentence_to_result(
    sentence,
    *,
    index: int,
    fallback_text: str,
    line_no: int | None,
    part: int | None = None,
) -> SentenceResult | None:
    tokens = extract_tokens(sentence)
    if not tokens:
        return None
    text = str(getattr(sentence, "text", "") or fallback_text)
    return SentenceResult(index=index, line_no=line_no, text=text, tokens=tokens, part=part)


def document_to_results(doc, item: InputSentence, *, index_start: int) -> list[SentenceResult]:
    """一个输入行通常只产生一句；若模型仍切出多句，按出现顺序全部保留。"""
    sentences = list(getattr(doc, "sentences", ()) or ())
    results: list[SentenceResult] = []
    for part, sentence in enumerate(sentences, 1):
        result = sentence_to_result(
            sentence,
            index=index_start + len(results),
            fallback_text=item.text,
            line_no=item.line_no,
            part=part if len(sentences) > 1 else None,
        )
        if result is not None:
            results.append(result)
    return results


def analyze_inputs(pipeline, items: Sequence[InputSentence]) -> list[SentenceResult]:
    results: list[SentenceResult] = []
    for item in items:
        doc = pipeline(item.text)
        produced = document_to_results(doc, item, index_start=len(results) + 1)
        if not produced:
            print(f"警告：句子没有产生词：{item.text}", file=sys.stderr)
            continue
        results.extend(produced)
    return results


def _pipeline_kwargs(lang: str, model_dir: str | None) -> dict:
    """构造 Stanza Pipeline 参数；未显式给目录时也回落到 config 默认目录。"""
    kwargs = {
        "lang": lang,
        "processors": ",".join(PROCESSORS),
        "device": DEVICE,
        "use_gpu": False,
        "download_method": None,
        "tokenize_no_ssplit": True,
        "verbose": False,
        "dir": str(Path(model_dir or _default_model_dir()).expanduser()),
    }
    return kwargs


def _project_config():
    """延迟导入项目 config；``--help`` 不触发任何 config/外部库加载。"""
    global PROJECT_CONFIG
    if PROJECT_CONFIG is None:
        if str(ROOT_DIR) not in sys.path:
            # 直接执行脚本时 sys.path[0] 是板块目录，需要把仓库根目录加入。
            sys.path.insert(0, str(ROOT_DIR))
        import config

        PROJECT_CONFIG = config
    return PROJECT_CONFIG


def _default_model_dir() -> str:
    """返回 config.STANZA_MODEL_DIR 解析后的模型目录。"""
    return str(Path(_project_config().STANZA_MODEL_DIR).expanduser())


def build_pipeline(lang: str, model_dir: str | None):
    try:
        import stanza
    except ImportError as exc:  # pragma: no cover - 依赖缺失时给出可操作提示
        raise RuntimeError(
            "未安装 stanza；请先在项目环境中执行 "
            "`uv sync --locked --extra llm` 或 `pip install stanza`"
        ) from exc

    kwargs = _pipeline_kwargs(lang, model_dir)
    try:
        pipeline = stanza.Pipeline(**kwargs)
    except Exception as exc:  # 统一转成带下载提示的错误
        actual_dir = kwargs.get("dir") or _default_model_dir()
        raise RuntimeError(
            f"无法加载 Stanza 中文模型（{lang}）。\n"
            f"模型目录：{actual_dir}\n"
            f"原始错误：{type(exc).__name__}: {exc}\n"
            "首次使用请先下载模型：\n"
            f"  python {Path(__file__).relative_to(ROOT_DIR)} --download-model"
            + (f" --model-dir \"{model_dir}\"" if model_dir else "")
        ) from exc

    print(f"[stanza] 推理设备：{DEVICE}；语言：{lang}；处理器：{', '.join(PROCESSORS)}")
    return pipeline


def download_model(
    lang: str,
    model_dir: str | None,
    *,
    refresh_resources: bool = False,
) -> str:
    try:
        import stanza
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "未安装 stanza；请先在项目环境中执行 "
            "`uv sync --locked --extra llm` 或 `pip install stanza`"
        ) from exc

    # download_json=False：resources.json 已存在时不再重复拉取（Stanza 的
    # request_file 对无 md5 的 resources.json 每次都会重下）。文件缺失时
    # stanza.download 仍会自动补下载，行为不变。显式刷新时传递 True，先更新
    # 整个模型目录共享的索引，再下载/校验当前语言的模型。
    effective_dir = Path(model_dir or _default_model_dir()).expanduser()
    kwargs: dict = {
        "lang": lang,
        "processors": ",".join(PROCESSORS),
        "download_json": refresh_resources,
        "model_dir": str(effective_dir),
    }
    try:
        stanza.download(**kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"下载 Stanza 模型失败：{type(exc).__name__}: {exc}\n"
            "若无法访问 huggingface.co，可先设置 HF_ENDPOINT=https://hf-mirror.com 后重试。"
        ) from exc
    return str(effective_dir)


def _write_text_report(
    path: Path,
    results: Sequence[SentenceResult],
    *,
    lang: str,
    model_dir: str,
    input_kind: str,
    input_value: str,
) -> None:
    lines = [
        "Stanza 句法分析报告",
        f"生成时间：{_local_now().isoformat(timespec='seconds')}",
        f"语言：{lang}",
        f"处理器：{', '.join(PROCESSORS)}",
        f"推理设备：{DEVICE}",
        f"模型目录：{model_dir}",
        f"输入方式：{input_kind}",
        f"输入：{input_value}",
        f"句子数：{len(results)}",
        f"词数：{sum(len(result.tokens) for result in results)}",
        "",
        "字段说明：ID=词编号；HEAD=支配词编号（0 表示 ROOT）；DEPREL=依存关系。",
        f"逐词 CSV：{CSV_FILENAME}",
        "图片：sentences/sentence_001.svg 起按句子编号保存。",
    ]
    for result in results:
        lines.append("")
        lines.append("=" * 78)
        label = f"句子 {result.index:03d}"
        if result.part:
            label += f"（同一输入行第 {result.part} 句）"
        if result.line_no is not None:
            label += f"（输入行 {result.line_no}）"
        lines.append(label)
        lines.append(f"原句：{result.text}")
        lines.append(f"词数：{len(result.tokens)}")
        lines.append("ID\tTOKEN\tLEMMA\tUPOS\tXPOS\tHEAD\tDEPREL")
        for token in result.tokens:
            lines.append(
                "\t".join(
                    (
                        str(token.id),
                        token.text,
                        token.lemma,
                        token.upos,
                        token.xpos,
                        str(token.head),
                        token.deprel,
                    )
                )
            )
        lines.append(f"图片：{SENTENCE_PLOT_DIR}/sentence_{result.index:03d}.svg")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, results: Sequence[SentenceResult]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            payload = {
                "sentence_index": result.index,
                "line_no": result.line_no,
                "part": result.part,
                "text": result.text,
                "tokens": [asdict(token) for token in result.tokens],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _write_csv(path: Path, results: Sequence[SentenceResult]) -> None:
    columns = [
        "句子序号",
        "输入行号",
        "词编号",
        "词形",
        "词元",
        "UPOS",
        "XPOS",
        "支配词编号",
        "依存关系",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=",", lineterminator="\n")
        writer.writerow(columns)
        for result in results:
            for token in result.tokens:
                writer.writerow(
                    [
                        result.index,
                        "" if result.line_no is None else result.line_no,
                        token.id,
                        token.text,
                        token.lemma,
                        token.upos,
                        token.xpos,
                        token.head,
                        token.deprel,
                    ]
                )


def _write_metadata(
    path: Path,
    results: Sequence[SentenceResult],
    *,
    lang: str,
    model_dir: str,
    input_kind: str,
    input_value: str,
) -> None:
    payload = {
        "tool": "analyze_tools/stanza_analysis/analyze_stanza.py",
        "generated_at": _local_now().isoformat(timespec="seconds"),
        "lang": lang,
        "processors": list(PROCESSORS),
        "device": DEVICE,
        "model_dir": model_dir,
        "input": {"type": input_kind, "value": input_value},
        "sentence_count": len(results),
        "token_count": sum(len(result.tokens) for result in results),
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _load_plot_module():
    """延迟导入 matplotlib；``--help`` 和参数错误不加载绘图栈。"""
    if __package__:
        from . import _plot
    else:
        import _plot

    return _plot


def write_outputs(
    staging: Path,
    results: Sequence[SentenceResult],
    *,
    lang: str,
    model_dir: str,
    input_kind: str,
    input_value: str,
    font_path: str | None,
) -> None:
    plot = _load_plot_module()
    font = plot.resolve_cjk_font(font_path)
    if font is None:
        print(
            "警告：未找到可绘制中文的字体，SVG 中的中文可能显示为方框；"
            "可用 --font 指定 .ttf/.ttc 字体文件。",
            file=sys.stderr,
        )

    (staging / SENTENCE_PLOT_DIR).mkdir(parents=True, exist_ok=True)
    for result in results:
        plot.render_dependency_tree(
            result,
            staging / SENTENCE_PLOT_DIR / f"sentence_{result.index:03d}.svg",
            title=f"#{result.index:03d} {result.text}",
            font=font,
        )

    if results:
        plot.render_pos_distribution(results, staging / POS_PLOT_FILENAME, font=font)
        plot.render_deprel_distribution(
            results, staging / DEPREL_PLOT_FILENAME, font=font
        )

    _write_text_report(
        staging / TEXT_FILENAME,
        results,
        lang=lang,
        model_dir=model_dir,
        input_kind=input_kind,
        input_value=input_value,
    )
    _write_jsonl(staging / JSONL_FILENAME, results)
    _write_csv(staging / CSV_FILENAME, results)
    _write_metadata(
        staging / METADATA_FILENAME,
        results,
        lang=lang,
        model_dir=model_dir,
        input_kind=input_kind,
        input_value=input_value,
    )


_AT_FDCWD = -100
_RENAME_NOREPLACE = 1
_RENAME_EXCL = 0x00000004


def _rename_noreplace(source: Path, target: Path) -> None:
    """原子地把目录重命名为 target，且绝不覆盖已存在的 target。

    - Windows：``os.rename`` 对已存在目标直接失败；
    - Linux：``renameat2(..., RENAME_NOREPLACE)``；
    - macOS：``renamex_np(..., RENAME_EXCL)``；
    - 其他平台，或 Linux/macOS 缺少对应 libc 符号时，退回“检查后 rename”
      （存在极小竞态窗口，但仍是单次目录重命名）。
    """
    if os.name == "nt":
        os.rename(source, target)
        return

    source_bytes = os.fsencode(source)
    target_bytes = os.fsencode(target)
    libc = ctypes.CDLL(None, use_errno=True)

    if sys.platform.startswith("linux"):
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is not None:
            renameat2.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renameat2.restype = ctypes.c_int
            if (
                renameat2(
                    _AT_FDCWD,
                    source_bytes,
                    _AT_FDCWD,
                    target_bytes,
                    _RENAME_NOREPLACE,
                )
                == 0
            ):
                return
            error = ctypes.get_errno()
            if error in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(error, os.strerror(error), str(target))
            raise OSError(error, os.strerror(error), str(target))
    elif sys.platform == "darwin":
        renamex_np = getattr(libc, "renamex_np", None)
        if renamex_np is not None:
            renamex_np.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            renamex_np.restype = ctypes.c_int
            if renamex_np(source_bytes, target_bytes, _RENAME_EXCL) == 0:
                return
            error = ctypes.get_errno()
            if error in (errno.EEXIST, errno.ENOTEMPTY):
                raise FileExistsError(error, os.strerror(error), str(target))
            raise OSError(error, os.strerror(error), str(target))

    if target.exists() or target.is_symlink():
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target))
    os.rename(source, target)


def publish_output_dir(staging: Path, target: Path) -> None:
    """把完整 staging 目录单次重命名到 target，避免暴露半成品。

    staging 建在 target 的父目录中，保证同一文件系统；成功时 target 一次性出现，
    失败时保留 staging 供外层清理。目标已存在时由 ``_rename_noreplace`` 原子拒绝，
    不依赖“先检查再重命名”的竞态窗口。
    """
    if target.exists() or target.is_symlink():
        raise ValueError(f"输出目录已存在：{target}；请换一个新目录或删除旧目录")
    try:
        _rename_noreplace(staging, target)
    except FileExistsError as exc:
        raise ValueError(
            f"输出目录已存在：{target}；请换一个新目录或删除旧目录"
        ) from exc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sentence", help="单个句子，例如：他从屋里走出来。")
    parser.add_argument("--input-file", help="UTF-8 文本文件，每行一个句子；空行跳过")
    parser.add_argument(
        "-o",
        "--output-dir",
        help="尚不存在的输出目录；默认 analyze_results/grammar_analysis/<时间戳>",
    )
    parser.add_argument(
        "--lang",
        default=os.environ.get("STANZA_LANG") or DEFAULT_LANG,
        help=f"Stanza 语言模型，默认 {DEFAULT_LANG}（也可用 STANZA_LANG 环境变量）",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help=(
            "Stanza 模型目录；默认 config.STANZA_MODEL_DIR"
            f"（{DEFAULT_MODEL_HINT}）"
        ),
    )
    parser.add_argument(
        "--font",
        help="SVG 中文使用的 .ttf/.ttc 字体文件；默认自动探测系统中文字体",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="只下载/检查当前语言的模型，然后退出（不分析句子）",
    )
    parser.add_argument(
        "--refresh-resources",
        action="store_true",
        help=(
            "下载前刷新模型目录共享的 resources.json；"
            "需与 --download-model 一起使用"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="只处理文本文件的前 N 个非空句子；0 表示不限制",
    )
    args = parser.parse_args(argv)
    if args.refresh_resources and not args.download_model:
        parser.error("--refresh-resources 只能与 --download-model 一起使用")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.model_dir is None:
        try:
            args.model_dir = _default_model_dir()
        except (ImportError, AttributeError, OSError, ValueError) as exc:
            print(f"错误：无法读取 config.STANZA_MODEL_DIR：{exc}", file=sys.stderr)
            return 2

    if args.download_model:
        try:
            directory = download_model(
                args.lang,
                args.model_dir,
                refresh_resources=args.refresh_resources,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"错误：{exc}", file=sys.stderr)
            return 2
        print(f"Stanza 模型已就绪：{directory}")
        return 0

    try:
        items = read_sentences(
            sentence=args.sentence,
            input_file=args.input_file,
            limit=args.limit,
        )
        target = plan_output_dir(args.output_dir)
        pipeline = build_pipeline(args.lang, args.model_dir)
        results = analyze_inputs(pipeline, items)
        if not results:
            raise ValueError("没有可分析的非空句子")

        model_dir = (
            str(Path(args.model_dir).expanduser())
            if args.model_dir
            else _default_model_dir()
        )
        input_kind = "sentence" if args.sentence is not None else "file"
        input_value = args.sentence if args.sentence is not None else str(Path(args.input_file))

        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{target.name}."))
        try:
            write_outputs(
                staging,
                results,
                lang=args.lang,
                model_dir=model_dir,
                input_kind=input_kind,
                input_value=input_value,
                font_path=args.font,
            )
            publish_output_dir(staging, target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2

    print(f"输出目录：{target}")
    print(f"文本报告：{target / TEXT_FILENAME}")
    print(f"结构化结果：{target / JSONL_FILENAME}")
    print(f"依存树图片：{target / SENTENCE_PLOT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
