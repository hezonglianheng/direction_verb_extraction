# encoding: utf8

"""extract 分析工具的角色与 required 归一化（仅标准库）。

新语料使用 ``figure/ground/event``，旧语料仍可能使用
``target/reference/verb``。本模块只做只读投影：

- 保留旧字段作为兼容读取；不修改输入；
- 新角色字段存在时优先，显式 ``None`` 不会被旧字段回填；
- 新旧字段同时存在且词形冲突时报错；
- 区分“三项齐全”和“满足该规则 requirements”；
- 不重新分词、不重新解释 token index。
"""

from __future__ import annotations

import json
from typing import Any

ROLE_NAMES = ("figure", "ground", "event")
LEGACY_ROLE_NAMES = {"figure": "target", "ground": "reference", "event": "verb"}


class GroundingFieldError(ValueError):
    """分析输入中的角色/requirements 形状非法。"""


def _word(node: Any) -> str:
    if isinstance(node, dict):
        value = node.get("word")
        return value if isinstance(value, str) else ""
    if isinstance(node, str):
        return node
    return ""


def _candidate_role_node(candidate: dict[str, Any], role: str) -> Any:
    """新角色优先；只有新键完全不存在时才使用旧角色。"""
    legacy = LEGACY_ROLE_NAMES[role]
    if role in candidate:
        if legacy in candidate:
            new_word = _word(candidate.get(role))
            old_word = _word(candidate.get(legacy))
            if new_word and old_word and new_word != old_word:
                raise GroundingFieldError(
                    f"candidate 同时含冲突的 {role}={new_word!r} 与 {legacy}={old_word!r}"
                )
        return candidate.get(role)
    return candidate.get(legacy)


def role_words(candidate: dict[str, Any] | None) -> dict[str, str]:
    """返回规范角色词形；显式 null 保留为空串。"""
    if not isinstance(candidate, dict):
        return {name: "" for name in ROLE_NAMES}
    return {name: _word(_candidate_role_node(candidate, name)) for name in ROLE_NAMES}


def roles_complete(roles: dict[str, str] | None) -> bool:
    """三项角色文本是否都非空（旧口径的“完整三元组”）。"""
    if not roles:
        return False
    return all(roles.get(name, "") for name in ROLE_NAMES)


def _normalize_requirements(value: Any) -> dict[str, bool]:
    if not isinstance(value, dict):
        raise GroundingFieldError(
            f"candidate.requirements 必须是对象，实际是 {type(value).__name__}"
        )
    result: dict[str, bool] = {}
    for key, flag in value.items():
        if key not in ROLE_NAMES:
            raise GroundingFieldError(f"candidate.requirements 含未知角色：{key!r}")
        if not isinstance(flag, bool):
            raise GroundingFieldError(
                f"candidate.requirements.{key} 必须是布尔值，实际是 {flag!r}"
            )
        result[key] = flag
    return result


def requirements(
    candidate: dict[str, Any] | None,
    *,
    schema_version: str = "",
) -> tuple[dict[str, bool] | None, str | None]:
    """返回 ``(requirements, source)``。

    - 显式 ``requirements``：source=``explicit``；空对象也是显式“无必填项”；
    - 纯旧 candidate（没有新角色键、不是 v2 schema）：source=``legacy``，
      按历史 target/reference 必填，event 是否必填看 ``verb_optional``；
    - v2 或同时出现新角色键但没有 requirements：``(None, None)``，表示无法确定，
      不能用旧规则替代。
    """
    if not isinstance(candidate, dict):
        return None, None
    if "requirements" in candidate:
        return _normalize_requirements(candidate.get("requirements")), "explicit"
    has_new_role = any(name in candidate for name in ROLE_NAMES)
    version = str(schema_version or "")
    if has_new_role or version.startswith("2."):
        return None, None
    has_legacy = any(
        LEGACY_ROLE_NAMES[name] in candidate for name in ROLE_NAMES
    )
    if not has_legacy:
        return None, None
    optional = candidate.get("verb_optional")
    if optional is not None and not isinstance(optional, bool):
        raise GroundingFieldError(
            f"candidate.verb_optional 必须是布尔值，实际是 {optional!r}"
        )
    return {
        "figure": True,
        "ground": True,
        "event": not bool(optional),
    }, "legacy"


def required_complete(
    roles: dict[str, str] | None,
    reqs: dict[str, bool] | None,
) -> bool | None:
    """按 requirements 判断必填角色是否齐全；无法确定时返回 None。"""
    if reqs is None:
        return None
    current = roles or {}
    required = [name for name, flag in reqs.items() if flag]
    return all(bool(current.get(name)) for name in required)


def requirements_json(reqs: dict[str, bool] | None) -> str:
    if reqs is None:
        return ""
    return json.dumps(reqs, ensure_ascii=False, sort_keys=True)


def parse_requirements_json(text: Any) -> dict[str, bool] | None:
    """解析 CSV 中的 requirements 列；空串表示无法确定。"""
    value = str(text or "").strip()
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise GroundingFieldError(f"requirements 不是合法 JSON：{exc}") from exc
    return _normalize_requirements(parsed)


def schema_version(record: dict[str, Any]) -> str:
    value = record.get("extract_schema_version") if isinstance(record, dict) else None
    return value if isinstance(value, str) else ""


def _selected(candidate: dict[str, Any]) -> bool:
    if candidate.get("status") in {"rejected", "error"}:
        return False
    if candidate.get("keep") is False:
        return False
    return True


def selected_candidates(
    record: dict[str, Any],
    *,
    block_key: str = "localization_grounding",
    where: str = "",
) -> list[dict[str, Any]]:
    """按 index 返回选中候选；重复 index / 非法 index 直接报错。"""
    block = record.get(block_key)
    if not isinstance(block, dict):
        return []
    raw = block.get("candidates")
    if not isinstance(raw, list):
        return []
    result: list[dict[str, Any]] = []
    seen: set[int] = set()
    for candidate in raw:
        if not isinstance(candidate, dict) or not _selected(candidate):
            continue
        index = candidate.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise GroundingFieldError(
                f"{where}candidate index 必须是整数，实际是 {index!r}"
            )
        if index in seen:
            raise GroundingFieldError(f"{where}candidate index 重复：{index}")
        seen.add(index)
        result.append(candidate)
    return result


def candidate_by_index(
    record: dict[str, Any],
    index: Any,
    *,
    block_key: str = "localization_grounding",
    where: str = "",
) -> dict[str, Any] | None:
    if isinstance(index, bool) or not isinstance(index, int):
        return None
    for candidate in selected_candidates(record, block_key=block_key, where=where):
        if candidate.get("index") == index:
            return candidate
    return None
