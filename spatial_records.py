# encoding: utf8
"""新旧语料角色读取与归一化。

只做纯字典操作：旧语料不重新分词、不改旧 index；发生冲突时明确报 schema 错误。
"""

from __future__ import annotations

import copy
from typing import Any

GROUNDING_BLOCK_KEYS = ("direction_grounding", "localization_grounding")
_LEGACY_TO_NEW = {
    "target": "figure",
    "reference": "ground",
    "verb": "event",
}


class SchemaConflictError(ValueError):
    """同一记录同时存在冲突的新旧角色字段。"""


def extract_schema_version(record: dict) -> str | None:
    value = record.get("extract_schema_version")
    return str(value) if value is not None else None


def _normalize_role_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    normalized = copy.deepcopy(value)
    if "head_index" not in normalized:
        if isinstance(normalized.get("index"), int):
            normalized["head_index"] = normalized["index"]
    if "word" not in normalized and normalized.get("text") is not None:
        normalized["word"] = normalized["text"]
    return normalized


def normalize_grounding(candidate: dict, schema_version: str | None = None) -> dict:
    """把旧角色名归一化到 figure/ground/event。

    - 输入字典不被原地修改；
    - 旧字段保留，便于下游渐进迁移；
    - 同一记录新旧字段并存且内容冲突时报错。
    """
    if not isinstance(candidate, dict):
        raise TypeError("grounding candidate 必须是字典")
    normalized = copy.deepcopy(candidate)
    for legacy, new in _LEGACY_TO_NEW.items():
        if legacy not in normalized:
            continue
        if new in normalized and normalized[new] != normalized[legacy]:
            raise SchemaConflictError(
                f"同一候选同时含冲突的 {legacy!r} 与 {new!r} 字段"
            )
        if new not in normalized:
            normalized[new] = _normalize_role_value(normalized[legacy])
    for role in ("figure", "ground", "event"):
        if role in normalized:
            normalized[role] = _normalize_role_value(normalized[role])
    return normalized


def iter_grounding_candidates(record: dict):
    for block_key in GROUNDING_BLOCK_KEYS:
        block = record.get(block_key)
        if not isinstance(block, dict):
            continue
        candidates = block.get("candidates")
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            if isinstance(candidate, dict):
                yield block_key, candidate


def selected_anchors(record: dict) -> list[dict]:
    """返回该记录中真正进入后续步骤的锚点。

    v2 的 candidates 只放选中项；旧语料按 keep=False 排除。
    """
    result: list[dict] = []
    for block_key, candidate in iter_grounding_candidates(record):
        normalized = normalize_grounding(candidate, extract_schema_version(record))
        if normalized.get("status") == "rejected":
            continue
        if normalized.get("keep") is False:
            continue
        index = normalized.get("index")
        if index is None and isinstance(normalized.get("anchor"), dict):
            index = normalized["anchor"].get("index")
        result.append(
            {
                "index": index,
                "word": normalized.get("word"),
                "kind": "direction" if block_key == "direction_grounding" else "localization",
                "grounding": normalized,
            }
        )
    result.sort(key=lambda item: (item.get("index") is None, item.get("index")))
    return result


def selected_grounding(
    record: dict, index: int, kind: str | None = None
) -> dict | None:
    """按 index 精确取选中项；找不到返回 None，不回落第一个候选。"""
    for block_key, candidate in iter_grounding_candidates(record):
        if kind is not None:
            expected = "direction_grounding" if kind in {"direction", "趋向动词"} else "localization_grounding"
            if block_key != expected:
                continue
        normalized = normalize_grounding(candidate, extract_schema_version(record))
        if normalized.get("status") == "rejected" or normalized.get("keep") is False:
            continue
        candidate_index = normalized.get("index")
        if candidate_index is None and isinstance(normalized.get("anchor"), dict):
            candidate_index = normalized["anchor"].get("index")
        if candidate_index == index:
            return normalized
    return None
