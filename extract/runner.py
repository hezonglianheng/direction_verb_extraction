# encoding: utf8
"""extract 新链路调度：预分块 → 后端分析 → 规则选择 → 拒绝/主文件发布。"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

import jsonlines

import config
from extract.dependency_rules import DependencyRuleEngine
from extract.localization_grounding import HowNetUnavailable, PhysicalGate
from extract.rejection_report import (
    JsonlTempWriter,
    RejectedEvent,
    TextTempWriter,
    file_sha256,
    new_run_id,
    plan_extract_artifacts,
)
from extract.rule_config import RuleConfigError, RuleSet, SplitConfig, load_rule_set, load_split_config
from extract.spatial_selection import select_for_anchor
from file_paths import collect_jsonl_inputs
from syntax_backend.cache import SyntaxService
from syntax_backend.spacy_bridge import to_spacy_doc
from syntax_backend.types import BackendSettings, ParsedSentence, TextBlock, TokenizedSentence


def _settings_from_config(overrides: dict[str, Any] | None = None) -> BackendSettings:
    values = {
        "backend": config.NLP_BACKEND,
        "device": config.NLP_DEVICE,
        "language": config.STANZA_LANG,
        "model_dir": config.STANZA_MODEL_DIR,
        "model_name": config.SPACY_MODEL,
        "package": config.STANZA_PACKAGE,
        "split_config_path": config.TOKEN_SPLIT_CONFIG,
        "batch_size": config.NLP_BATCH_SIZE,
    }
    if overrides:
        values.update({key: value for key, value in overrides.items() if value is not None})
    return BackendSettings(**values)


def _has_new_rules(path: Path) -> bool:
    return path.name.endswith("dependency_rules.json5")


def _family_names(rule_sets: list[RuleSet], paths: list[Path], kind: str | None) -> list[str]:
    if kind:
        if len(rule_sets) != 1:
            raise RuleConfigError("--nlp-kind 只能用于单套规则")
        return [kind]
    names: list[str] = []
    for rule_set, path in zip(rule_sets, paths):
        names.append(rule_set.kind)
    if len(set(names)) != len(names):
        raise RuleConfigError(
            f"多套规则产生重复 family 名 {names}；请分别指定不同 --out-name 或只运行一类"
        )
    return names


def _default_gate(kind: str):
    if kind == "localization":
        return PhysicalGate()
    if kind == "direction":
        from extract.direction_grounding import DirectionGate

        return DirectionGate()
    raise ValueError(f"未知语料类型：{kind!r}")


def _jsonable_event(payload: dict) -> dict:
    """把预分块拒绝事件里的 SourceRef 转成可写 JSON 的字典。"""
    result = dict(payload)
    source = result.get("source")
    if not isinstance(source, (dict, type(None))):
        from dataclasses import asdict

        result["source"] = asdict(source)
    return result


def _role_record(role, index_map: dict[int, int] | None = None) -> dict | None:
    if role is None:
        return None
    indices = list(role.token_indices)
    head = role.head_index
    if index_map is not None:
        indices = [index_map[index] for index in indices]
        head = index_map[head]
    return {
        "index": head,
        "head_index": head,
        "word": role.word,
        "token_indices": indices,
        "char_spans": [list(span) for span in role.char_spans],
        "phrase": role.phrase,
    }


def _candidate_record(candidate, index_map: dict[int, int] | None = None) -> dict:
    event_optional = candidate.requirements.get("event") is False
    anchor_index = candidate.anchor.index
    if index_map is not None:
        anchor_index = index_map[anchor_index]
    return {
        "index": anchor_index,
        "word": candidate.anchor.word,
        "keep": True,
        "status": "selected",
        "figure": _role_record(candidate.figure, index_map),
        "ground": _role_record(candidate.ground, index_map),
        "event": _role_record(candidate.event, index_map),
        "verb_optional": event_optional,
        "requirements": dict(candidate.requirements),
        "selected_rule": candidate.rule_id,
        "selected_variant": candidate.variant_id,
        "candidate_id": candidate.candidate_id,
    }


def _selected_record(
    unit: TokenizedSentence,
    parsed: ParsedSentence,
    rule_set: RuleSet,
    selections,
    gate_used: bool,
) -> dict:
    anchor_nodes = []
    candidates = []
    filter_methods: list[str] = []
    attempts = []
    lexical = [token for token in parsed.tokens if not token.is_space]
    index_map = {token.i: index for index, token in enumerate(lexical)}
    for result in selections:
        attempts.extend(result.attempts)
        if result.status != "selected" or result.selected is None:
            continue
        anchor_nodes.append(
            {
                "index": index_map[result.anchor.index],
                "word": result.anchor.word,
                "children": [],
                "char_spans": [
                    [
                        parsed.tokens[result.anchor.index].start,
                        parsed.tokens[result.anchor.index].end,
                    ]
                ],
            }
        )
        candidates.append(_candidate_record(result.selected, index_map))
        if result.selected.rule_id not in filter_methods:
            filter_methods.append(result.selected.rule_id)
    block_key = (
        "direction_grounding"
        if rule_set.kind == "direction"
        else "localization_grounding"
    )
    record = {
        "extract_schema_version": config.EXTRACT_SCHEMA_VERSION,
        "sentence": [token.text for token in lexical],
        "raw_sentence": unit.text,
        "source_file": unit.source.source_file,
        "source_line_no": unit.source.source_line_no,
        "source_document_no": unit.source.source_document_no,
        "sentence_span": list(unit.article_span),
        "filter_methods": filter_methods,
        "match_tree": anchor_nodes,
        block_key: {
            "source": "hownet" if gate_used else "structural",
            "valid": True,
            "candidates": candidates,
        },
        "extraction": {
            "schema_version": config.EXTRACT_SCHEMA_VERSION,
            "attempts": attempts,
            "anchors": len(selections),
            "selected": len(candidates),
        },
    }
    return record


def _sentence_rejection(unit: TokenizedSentence, attempts: list[dict], reason: str) -> dict:
    return RejectedEvent(
        scope="sentence",
        status="rejected",
        reason=reason,
        source=unit.source,
        article_span=unit.article_span,
        sentence_no=unit.sentence_no,
        attempts=attempts,
        detail="所有锚点均未通过规则/HowNet 检查",
    ).to_dict()


def run_extraction(
    src_path: str,
    filter_config_paths: list[str],
    output_paths: list[str],
    vocabs: Iterable[str] | None = None,
    *,
    settings: BackendSettings | None = None,
    split_cfg: SplitConfig | None = None,
    service: SyntaxService | None = None,
    gates: dict[str, Any] | None = None,
    screeners: dict[str, Any] | None = None,
    kind: str | None = None,
    dedup_window: int | None = None,
    input_max_chars: int | None = None,
    length_lower: int | None = None,
    length_upper: int | None = None,
    stats: dict[str, Any] | None = None,
) -> dict:
    """运行新链路；调用方负责 LLM 筛选器与 HowNet 闸门注入。"""
    if len(filter_config_paths) != len(output_paths):
        raise ValueError("规则配置数与输出路径数不一致")
    paths = [Path(path) for path in filter_config_paths]
    for path in paths:
        if not _has_new_rules(path):
            raise RuleConfigError(
                f"{path} 是旧 LTP/SDP 规则文件；新链路需要 dependency_rules.json5。"
                "若确实要跑旧链路，请显式使用 --nlp-backend ltp。"
            )
    rule_sets = [load_rule_set(path) for path in paths]
    families = _family_names(rule_sets, paths, kind)

    settings = settings or _settings_from_config()
    split_cfg = split_cfg or load_split_config(config.TOKEN_SPLIT_CONFIG)
    service = service or SyntaxService(settings, split_cfg)

    artifact_plans = [plan_extract_artifacts(path) for path in output_paths]
    all_outputs = [item for plan in artifact_plans for item in plan]
    input_files = collect_jsonl_inputs(src_path, all_outputs)
    from file_paths import validate_output_paths

    validate_output_paths(
        list(input_files)
        + paths
        + [Path(p) for p in _referenced_inputs(rule_sets)]
        + ([split_cfg.path] if split_cfg.path is not None else []),
        all_outputs,
    )

    stats = stats if stats is not None else {}
    for key, default in {
        "input_blocks": 0,
        "oversized_blocks": 0,
        "sentences": 0,
        "anchors": 0,
        "rules_attempted": 0,
        "candidates_checked": 0,
        "selected_anchors": 0,
        "rejected_anchors": 0,
        "error_units": 0,
        "written_sentences": 0,
        "program_selected": 0,
        "duplicate_sentences": 0,
        "filtered_sentences": 0,
    }.items():
        stats.setdefault(key, default)

    main_writers = [JsonlTempWriter(plan[0]) for plan in artifact_plans]
    rejected_writers = [JsonlTempWriter(plan[1]) for plan in artifact_plans]
    manifest_writers = [TextTempWriter(plan[2]) for plan in artifact_plans]
    run_id = new_run_id()
    gate_cache: dict[str, Any] = {}

    try:
        engines = []
        for rule_set in rule_sets:
            try:
                import spacy

                vocab = spacy.blank("zh").vocab
            except Exception:
                from spacy.vocab import Vocab

                vocab = Vocab()
            engines.append(DependencyRuleEngine(rule_set, settings.backend, vocab))

        dedup: OrderedDict[str, None] = OrderedDict()
        window = (
            int(config.SENTENCE_DEDUP_WINDOW if dedup_window is None else dedup_window)
        )
        batch: list[TextBlock] = []

        def gate_for(rule_set: RuleSet):
            if gates is not None and rule_set.kind in gates:
                return gates[rule_set.kind]
            if rule_set.kind not in gate_cache:
                gate_cache[rule_set.kind] = _default_gate(rule_set.kind)
            return gate_cache[rule_set.kind]

        def emit_rejection(payload: dict, family_index: int | None = None) -> None:
            if family_index is not None:
                rejected_writers[family_index].write(payload)
                return
            for writer in rejected_writers:
                writer.write(payload)

        def flush_blocks(blocks: list[TextBlock]) -> None:
            if not blocks:
                return
            from extract.sentence_split import sentence_allowed

            units = service.backend.segment(blocks)
            allowed_units: list[TokenizedSentence] = []
            for unit in units:
                allowed, length_reason = sentence_allowed(
                    unit.text,
                    int(config.SENTENCE_LEN_LOWER_BOUND if length_lower is None else length_lower),
                    int(config.SENTENCE_LEN_UPPER_BOUND if length_upper is None else length_upper),
                )
                if not allowed:
                    stats["filtered_sentences"] += 1
                    emit_rejection(
                        RejectedEvent(
                            scope="sentence",
                            status="rejected",
                            reason=str(length_reason or "sentence_filtered"),
                            source=unit.source,
                            article_span=unit.article_span,
                            sentence_no=unit.sentence_no,
                            detail=f"最终句长/字符过滤未通过：{length_reason}",
                        ).to_dict()
                    )
                    continue
                allowed_units.append(unit)
            parsed_list = service.analyze_units(allowed_units)
            for unit, parsed in zip(allowed_units, parsed_list):
                if window > 0:
                    if unit.text in dedup:
                        stats["duplicate_sentences"] += 1
                        dedup.move_to_end(unit.text)
                        continue
                    dedup[unit.text] = None
                    while len(dedup) > window:
                        dedup.popitem(last=False)
                stats["sentences"] += 1
                for family_index, (rule_set, engine, family) in enumerate(
                    zip(rule_sets, engines, families)
                ):
                    try:
                        doc = to_spacy_doc(parsed, engine.vocab)
                        anchors = engine.find_anchors(doc)
                        stats["anchors"] += len(anchors)
                        selections = []
                        for anchor in anchors:
                            result = select_for_anchor(
                                anchor,
                                engine,
                                doc,
                                gate_for(rule_set),
                                kind=rule_set.kind,
                            )
                            selections.append(result)
                            stats["rules_attempted"] += len(result.attempts)
                            stats["candidates_checked"] += sum(
                                1 for attempt in result.attempts if "candidate_id" in attempt
                            )
                    except HowNetUnavailable:
                        raise
                    except Exception as exc:  # noqa: BLE001 —— 工程错误单独审计
                        stats["error_units"] += 1
                        emit_rejection(
                            RejectedEvent(
                                scope="sentence",
                                status="error",
                                reason="analysis_error",
                                source=unit.source,
                                article_span=unit.article_span,
                                sentence_no=unit.sentence_no,
                                detail=repr(exc),
                            ).to_dict(),
                            family_index,
                        )
                        continue

                    selected = [item for item in selections if item.status == "selected"]
                    failed = [item for item in selections if item.status != "selected"]
                    stats["selected_anchors"] += len(selected)
                    stats["rejected_anchors"] += len(failed)
                    if not selected:
                        emit_rejection(
                            _sentence_rejection(
                                unit,
                                [attempt for item in selections for attempt in item.attempts],
                                "no_selected_anchor",
                            ),
                            family_index,
                        )
                        continue
                    record = _selected_record(
                        unit,
                        parsed,
                        rule_set,
                        selections,
                        gate_used=rule_set.kind in gate_cache
                        or (gates is not None and rule_set.kind in gates),
                    )
                    for result in failed:
                        emit_rejection(
                            RejectedEvent(
                                scope="anchor",
                                status="rejected",
                                reason="no_candidate_passed",
                                source=unit.source,
                                article_span=unit.article_span,
                                sentence_no=unit.sentence_no,
                                anchor={
                                    "index": result.anchor.index,
                                    "word": result.anchor.word,
                                    "kind": result.anchor.kind,
                                },
                                attempts=list(result.attempts),
                            ).to_dict(),
                            family_index,
                        )
                    stats["program_selected"] += 1
                    screener = screeners.get(family) if screeners else None
                    if screener is None:
                        from extract import sentence_screening

                        rows = sentence_screening.annotate_no_llm([record])
                    else:
                        rows = screener.screen_rows([record])
                    for row in rows:
                        main_writers[family_index].write(row)
                        stats["written_sentences"] += 1

        for input_file in input_files:
            with jsonlines.open(input_file) as reader:
                for line_no, obj in enumerate(reader, start=1):
                    content = obj.get("content", "") if isinstance(obj, dict) else ""
                    from syntax_backend.types import SourceRef

                    source = SourceRef(
                        source_file=str(input_file),
                        source_line_no=line_no,
                        source_document_no=None,
                    )
                    from extract.sentence_split import iter_preblocks

                    for block in iter_preblocks(content, source, max_chars=input_max_chars):
                        stats["input_blocks"] += 1
                        if isinstance(block, dict):
                            stats["oversized_blocks"] += 1
                            emit_rejection(_jsonable_event(block))
                            continue
                        if vocabs and not any(vocab in block.text for vocab in vocabs):
                            continue
                        batch.append(block)
                        if len(batch) >= max(1, int(config.FILTER_BATCH_SIZE)):
                            flush_blocks(batch)
                            batch = []
        flush_blocks(batch)

        for writer in main_writers + rejected_writers:
            writer.close()

        # 先发布主文件与拒绝明细，manifest 最后发布并记录哈希。
        for main_writer, rejected_writer in zip(main_writers, rejected_writers):
            main_writer.publish()
            rejected_writer.publish()

        for index, (plan, main_writer, rejected_writer, manifest_writer) in enumerate(
            zip(artifact_plans, main_writers, rejected_writers, manifest_writers)
        ):
            manifest = {
                "run_id": run_id,
                "schema_version": config.EXTRACT_SCHEMA_VERSION,
                "backend": settings.backend,
                "settings": settings.fingerprint_payload(),
                "analysis_signature": service.namespace,
                "family": families[index],
                "rules": [
                    {
                        "path": str(path),
                        "kind": rule_set.kind,
                        "hash": rule_set.rule_hash,
                    }
                    for path, rule_set in zip(paths, rule_sets)
                ],
                "split_hash": split_cfg.split_hash,
                "stats": dict(stats),
                "main": str(plan[0]),
                "main_sha256": file_sha256(plan[0]),
                "rejected": str(plan[1]),
                "rejected_sha256": file_sha256(plan[1]),
            }
            manifest_writer.write(json.dumps(manifest, ensure_ascii=False, indent=2))
            manifest_writer.publish()
        stats["manifest_paths"] = [str(plan[2]) for plan in artifact_plans]
        stats["run_id"] = run_id
        return stats
    except Exception:
        for writer in main_writers + rejected_writers:
            writer.abort()
        for writer in manifest_writers:
            writer.abort()
        raise


def _referenced_inputs(rule_sets: list[RuleSet]) -> list[Path]:
    result: list[Path] = []
    for rule_set in rule_sets:
        result.extend(rule_set.referenced_paths)
    return result
