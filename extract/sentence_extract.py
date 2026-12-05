# encoding: utf8

from pathlib import Path
from typing import Any

import sys
import time

if __name__ == "__main__":
    # 直接运行实现模块时也先走轻量 CLI，--help 不会触发下面的 LTP/torch 导入。
    from extract import cli
    raise SystemExit(cli.main())

import config
from extract import extraction_log
from extract import local_model_service
from extract import sentenceFilters
from extract import sentence_screening
from extract.cli_constants import DEFAULT_FILTER_CONFIG, LEGACY_OUTPUT_NAME
from extract.entry_in_linux import run_linux_entry
from extract.entry_in_win import run_windows_entry


def _normalize_paths(value: Any) -> list[str]:
    """把命令行参数统一成路径列表

    支持三种写法：单个字符串、逗号分隔的字符串、以及列表（argparse 的 append 动作会给出列表）。
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        for item in value:
            result.extend(_normalize_paths(item))
        return result
    return [p.strip() for p in str(value).split(",") if p.strip()]


def _resolve_screen_vocab(generators: list[sentenceFilters.FilterGenerator], vocab_config_paths: list[str]) -> list[str]:
    """确定筛选前的初筛词表（子串匹配）

    优先用 -v 指定的词表；未指定时从筛选配置自动推导（见 FilterGenerator.collect_rule_screens）。
    自动推导的好处是词表只有一处真源：换了规则/词表配置文件，初筛自动跟着变，不会因为忘改 -v 而静默漏召。

    Args:
        generators (list[FilterGenerator]): 各套规则的生成器
        vocab_config_paths (list[str]): -v 指定的词表文件路径

    Returns:
        list[str]: 初筛词表；返回空列表表示不做初筛（最慢，但不会漏召）
    """
    if vocab_config_paths:
        given: set[str] = set()
        for path in vocab_config_paths:
            words = sentenceFilters.load_vocab_file(path)
            given |= words
            print(f"从词表配置文件 {path} 中加载了 {len(words)} 个词语", "（" + ", ".join(sorted(words)) + "）" if len(words) <= 20 else "")

        # 校验：某条规则的可用初筛词若与给定词表毫无交集，该规则的句子可能被初筛静默滤掉
        for generator in generators:
            for name, screen in generator.collect_rule_screens():
                if screen and not (screen & given):
                    print(
                        f"[警告] 配置 {generator.config_path} 的规则 {name} 的最小可用初筛词是 "
                        f"{''.join(sorted(screen))}，与 -v 词表无交集，该规则可能被初筛漏掉；"
                        f"建议去掉 -v 改用自动推导"
                    )
        return sorted(given)

    all_words: set[str] = set()
    unscreenable: list[tuple[str, str]] = []
    for generator in generators:
        for name, screen in generator.collect_rule_screens():
            if screen is None:
                unscreenable.append((generator.family_name, name))
            else:
                all_words |= screen

    if unscreenable:
        print("[警告] 下列规则的判定条件里没有任何词表，无法安全推导初筛词表；")
        print("       本次不使用初筛（速度较慢，但不会漏掉任何符合条件的句子）：")
        for family, name in unscreenable:
            print(f"         {family} :: {name}")
        return []

    words = sorted(sentenceFilters.substring_minimize(all_words))
    print(
        f"从筛选配置自动推导出初筛词表：{len(words)} 个词语",
        "（" + "".join(words) + "）" if len(words) <= 40 else "",
    )
    return words


def _resolve_output_paths(tgt_path: str, families: list[str], out_name: str | None) -> list[Path]:
    """按“每套规则一个输出文件”的规则确定输出路径

    - 单套规则且未传 -o：沿用历史文件名 filtered_sentences.jsonl（保证既有流程不受影响）
    - 多套规则且未传 -o：filtered_sentences_<规则文件名>.jsonl
    - 传了 -o：单套规则即该文件名；多套规则以它作为前缀，拼上规则文件名

    Args:
        tgt_path (str): 输出目录
        families (list[str]): 各套规则的名称（取配置文件名）
        out_name (str | None): -o 指定的输出文件名

    Returns:
        list[Path]: 与 families 一一对应的输出文件路径
    """
    tgt = Path(tgt_path)
    if not tgt.exists():
        raise NotADirectoryError(f"输出目录 {tgt} 不存在，请先创建（程序不会自动创建目录）")
    if not tgt.is_dir():
        raise NotADirectoryError(f"输出路径 {tgt} 是一个文件，-t/--tgt_path 需要的是目录")

    if out_name:
        name = out_name if out_name.endswith(".jsonl") else out_name + ".jsonl"
        if len(families) == 1:
            return [tgt / name]
        stem = Path(name).stem
        return [tgt / f"{stem}_{family}.jsonl" for family in families]

    if len(families) == 1:
        return [tgt / LEGACY_OUTPUT_NAME]

    return [tgt / f"filtered_sentences_{family}.jsonl" for family in families]


def _run_new_backend(
    src_path: str,
    tgt_path: str,
    filter_configs: list[str],
    vocab_configs: list[str],
    out_name: str | None,
    *,
    screen_llm: bool,
    screen_model: str,
    screen_workers: int | None,
    screen_batch_size: int | None,
    screen_kind: str | None,
    sentence_dedup_window: int | None,
    nlp_device: str | None,
    split_config: str | None,
    input_max_chars: int | None,
    spacy_model: str | None,
    stanza_model_dir: str | None,
    stanza_lang: str | None,
):
    """新链路：外部依赖规则 + Stanza/spaCy 后端。"""
    from dataclasses import replace

    from extract import runner
    from extract.rule_config import RuleConfigError, load_rule_set

    rule_sets = [load_rule_set(path) for path in filter_configs]
    families: list[str] = []
    for rule_set, path in zip(rule_sets, filter_configs):
        families.append(rule_set.kind)
    if len(set(families)) != len(families):
        raise RuleConfigError(
            f"多套规则产生重复 family 名 {families}；新链路下请只运行一类或分别指定输出"
        )

    if vocab_configs:
        vocabs = sorted(
            {word for path in vocab_configs for word in sentenceFilters.load_vocab_file(path)}
        )
    else:
        vocabs = sorted({word for rule_set in rule_sets for word in rule_set.anchors.words})

    output_paths = _resolve_output_paths(tgt_path, families, out_name)
    screeners: dict[str, Any] = {}
    for rule_set, path, family in zip(rule_sets, filter_configs, families):
        kind = screen_kind or (
            "方位词" if rule_set.kind == "localization" else "趋向动词"
        )
        screeners[family] = sentence_screening.SentenceScreener(
            family=family,
            config_path=path,
            model_key=screen_model,
            llm=screen_llm,
            workers=screen_workers,
            batch_size=screen_batch_size,
            kind=kind,
        )
        screeners[family].warm()

    settings = runner._settings_from_config(
        {
            "device": nlp_device,
            "model_name": spacy_model,
            "model_dir": stanza_model_dir,
            "language": stanza_lang,
        }
    )
    split_path = split_config or config.TOKEN_SPLIT_CONFIG
    split_cfg = runner.load_split_config(split_path)
    print(f"[句法后端] {settings.backend} / {settings.device}")
    stats = runner.run_extraction(
        src_path,
        filter_configs,
        [str(path) for path in output_paths],
        vocabs,
        settings=settings,
        split_cfg=split_cfg,
        screeners=screeners,
        dedup_window=sentence_dedup_window,
        input_max_chars=input_max_chars,
    )
    print(
        f"[提取漏斗] 句子 {stats.get('sentences', 0)}，锚点 {stats.get('anchors', 0)}，"
        f"选中 {stats.get('selected_anchors', 0)}，拒绝 {stats.get('rejected_anchors', 0)}，"
        f"写出 {stats.get('written_sentences', 0)}"
    )
    return stats


def main(
    src_path: str,
    tgt_path: str = ".",
    filter_config_path: str | list[str] = DEFAULT_FILTER_CONFIG,
    vocab_config_path: str | list[str] | None = None,
    out_name: str | None = None,
    *,
    screen_llm: bool = True,
    screen_model: str = config.SCREEN_MODEL,
    screen_workers: int | None = None,
    screen_batch_size: int | None = None,
    screen_kind: str | None = None,
    extract_workers: int = config.EXTRACT_WORKERS,
    filter_workers: int = config.FILTER_WORKERS,
    sentence_dedup_window: int | None = None,
    log_dir: str | None = None,
    nlp_backend: str | None = None,
    nlp_device: str | None = None,
    split_config: str | None = None,
    input_max_chars: int | None = None,
    spacy_model: str | None = None,
    stanza_model_dir: str | None = None,
    stanza_lang: str | None = None,
):
    """提取语料中包含指定语言现象的句子

    Args:
        src_path (str): 输入文件或目录（目录则取其中的 *.jsonl）
        tgt_path (str): 输出目录，必须已存在
        filter_config_path (str | list[str]): 一套或多套筛选规则配置文件
        vocab_config_path (str | list[str] | None): 初筛词表文件，None 表示从筛选配置自动推导
        out_name (str | None): 输出文件名（多套规则时作为前缀）
        screen_llm (bool): 是否启用规则命中后的 LLM 筛选；提示语为空时自动跳过（不发请求）
        screen_model (str): LLM 筛选使用的模型配置名
        screen_workers (int | None): LLM 筛选的并发线程数；None = 模型配置 screen_workers 或全局默认
        screen_batch_size (int | None): 每次 LLM 请求的判定项数；None = 模型配置或全局默认
        screen_kind (str | None): 强制指定词类型（方位词/趋向动词）；None = 按规则配置名推断。
            只能用于单套规则——多套规则各有各的词类型，不能共用一个强制值
        extract_workers (int): 文本切句的并发线程数
        filter_workers (int): 规则筛选的进程数（0 = 自动，1 = 串行）
        sentence_dedup_window (int | None): 跨文件句子去重窗口；None 取
            config.SENTENCE_DEDUP_WINDOW，0 表示关闭
        log_dir (str | None): 筛选日志目录；None = 项目根下的 log/（不存在会自动创建）
    """
    filter_configs = _normalize_paths(filter_config_path) or ([DEFAULT_FILTER_CONFIG] if DEFAULT_FILTER_CONFIG else [])
    vocab_configs = _normalize_paths(vocab_config_path)

    if not filter_configs:
        # 默认值为空是刻意的（见 DEFAULT_FILTER_CONFIG）：这里把可选项直接列出来，
        # 免得「按默认跑」变成一次必然失败、却看不出该选哪个的 FileNotFoundError（E2）
        candidates = sorted(
            p.relative_to(Path(config._PROJECT_ROOT) / "config_files").as_posix()
            for p in (Path(config._PROJECT_ROOT) / "config_files").glob("*/dependency_rules.json5")
        )
        raise ValueError(
            "必须用 -f/--filter_config_path 指定筛选配置（方位词与趋向动词是两套不同的规则）："
            f"config_files 下有 {'、'.join(candidates) or '（无）'}"
        )

    for path in filter_configs:
        if not Path(path).is_file():
            candidates = sorted(
                p.relative_to(Path(config._PROJECT_ROOT) / "config_files").as_posix()
                for p in (Path(config._PROJECT_ROOT) / "config_files").glob("*/*.json5")
            )
            raise FileNotFoundError(f"找不到筛选配置文件 {path}；config_files 下有：{candidates}")

    if sentence_dedup_window is None:
        sentence_dedup_window = config.SENTENCE_DEDUP_WINDOW
    sentence_dedup_window = int(sentence_dedup_window)
    if sentence_dedup_window < 0:
        raise ValueError("--sentence-dedup-window 不能为负数；0 表示关闭句子去重")

    backend = str(nlp_backend or config.NLP_BACKEND or "stanza").lower()
    if backend not in {"stanza", "spacy", "ltp"}:
        raise ValueError(f"未知 --nlp-backend {backend!r}；可选 stanza、spacy、ltp")

    if backend == "ltp":
        # 显式旧链路：让当前进程与 spawn 子进程都用旧缓存实现。
        import os

        os.environ["EXTRACT_NLP_BACKEND"] = "ltp"
        sentenceFilters.cache = sentenceFilters.SentenceTaskCache(legacy_ltp=True)
        print("[弃用提示] --nlp-backend ltp 使用旧 LTP/SDP 链路；新语料请使用 stanza/spacy。")
    else:
        _run_new_backend(
            src_path,
            tgt_path,
            filter_configs,
            vocab_configs,
            out_name,
            screen_llm=screen_llm,
            screen_model=screen_model,
            screen_workers=screen_workers,
            screen_batch_size=screen_batch_size,
            screen_kind=screen_kind,
            sentence_dedup_window=sentence_dedup_window,
            nlp_device=nlp_device,
            split_config=split_config,
            input_max_chars=input_max_chars,
            spacy_model=spacy_model,
            stanza_model_dir=stanza_model_dir,
            stanza_lang=stanza_lang,
        )
        return None

    generators = [sentenceFilters.FilterGenerator(path) for path in filter_configs]
    families = [generator.family_name for generator in generators]
    if len(set(families)) != len(families):
        raise ValueError(f"多个筛选配置的文件名（不含扩展名）重复，无法区分输出文件：{families}")

    vocabs = _resolve_screen_vocab(generators, vocab_configs)
    output_paths = _resolve_output_paths(tgt_path, families, out_name)

    if screen_kind and len(filter_configs) > 1:
        raise ValueError("--screen-kind 只能用于单套规则；多套规则请让程序按各自的配置文件名推断词类型")

    screeners = sentence_screening.build_screeners(
        generators,
        model_key=screen_model,
        llm=screen_llm,
        workers=screen_workers,
        batch_size=screen_batch_size,
        kind=screen_kind,
    )
    for family, screener in screeners.items():
        print(f"[LLM 筛选计划] {family}：{screener.describe()}")

    # 本地小模型（api_keys.json 里该模型带 local_service 块）在这里拉起服务；
    # 远程模型或筛选器整体未启用时是空上下文，不会碰任何进程。
    # 范围一直包到漏斗日志写盘之后，保证正常结束、异常与 Ctrl-C 都会走到 stop()。
    screen_active = screen_llm and any(screener.enabled for screener in screeners.values())
    with local_model_service.for_model(screen_model, enabled=screen_active):
        for family, screener in screeners.items():
            # 提示语已填时提前建模型：模型配置错在启动时暴露，不留给筛选线程
            screener.warm()

        print(f"[筛选计划] 共 {len(filter_configs)} 套规则：")
        for config_path, output_path in zip(filter_configs, output_paths):
            print(f"    {config_path}  ->  {output_path}")
        if vocabs:
            print(f"[筛选计划] 初筛词表 {len(vocabs)} 个词语，未通过初筛的句子不会送入 LTP")
        else:
            print("[筛选计划] 未使用初筛")
        if sentence_dedup_window:
            print(
                f"[筛选计划] 句子去重窗口 {sentence_dedup_window}"
                "（原句精确匹配，仅保留窗口内首次出现；0=关闭）"
            )
        else:
            print("[筛选计划] 句子去重已关闭")

        started_at = time.time()
        if sys.platform.startswith("win"):
            stats = run_windows_entry(
                src_path,
                filter_configs,
                output_paths,
                vocabs,
                screeners=screeners,
                extract_workers=extract_workers,
                filter_workers=filter_workers,
                screen_kind=screen_kind,
                sentence_dedup_window=sentence_dedup_window,
            )
        else:
            stats = run_linux_entry(
                src_path,
                filter_configs,
                output_paths,
                vocabs,
                screeners=screeners,
                extract_workers=extract_workers,
                filter_workers=filter_workers,
                screen_kind=screen_kind,
                sentence_dedup_window=sentence_dedup_window,
            )

        # 两个平台共用同一个成功出口：语料文件已原子替换后才写漏斗日志。
        # 运行中途抛错不会走到这里，避免留下一份“看起来完整”的统计。
        extraction_log.write_extract_log(
            stats,
            src_path=src_path,
            filter_configs=filter_configs,
            output_paths=output_paths,
            vocab_count=len(vocabs),
            screening_stats={family: screener.stats() for family, screener in screeners.items()},
            log_dir=log_dir,
            started_at=started_at,
            finished_at=time.time(),
        )

