# encoding: utf8
"""原文坐标、空白 SPACE 节点与 head 重映射。

本模块不调用任何模型，可以在纯单元测试中执行。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Sequence

from syntax_backend.types import (
    BackendSettings,
    ParsedSentence,
    TokenAnnotation,
)


def _as_mapping(token: Any) -> dict[str, Any]:
    if isinstance(token, dict):
        return token
    return {
        "text": getattr(token, "text"),
        "start": getattr(token, "start"),
        "end": getattr(token, "end"),
        "upos": getattr(token, "upos", "X"),
        "xpos": getattr(token, "xpos", ""),
        "lemma": getattr(token, "lemma", getattr(token, "text", "")),
        "head": getattr(token, "head", -1),
        "dep": getattr(token, "dep", "dep"),
    }


def canonicalize_tokens(
    text: str, lexical: Sequence[Any], *, source: str = "model"
) -> tuple[TokenAnnotation, ...]:
    """把只覆盖非空白词的模型结果补成可无损重建原文的 canonical token 序列。

    - 原文中模型没有覆盖的空白区间用显式 SPACE token 承载；
    - SPACE 的 head 接最近的左侧 lexical token，前导 gap 接右侧 lexical token；
    - lexical token 的 ``head`` 输入按 lexical 列表 0-based 解释，``-1`` 表示 ROOT；
    - 输出的 head 为 canonical 0-based，ROOT 指向自身。
    """
    raw = [_as_mapping(token) for token in lexical]
    if not raw:
        if text:
            return (
                TokenAnnotation(
                    i=0,
                    text=text,
                    start=0,
                    end=len(text),
                    upos="X",
                    xpos="SPACE",
                    lemma=text,
                    head=0,
                    dep="dep",
                    is_space=True,
                    annotation_source="whitespace_adapter",
                ),
            )
        return ()

    previous_end = 0
    gap_count = 0
    for index, token in enumerate(raw):
        start = int(token["start"])
        end = int(token["end"])
        if not (0 <= start <= end <= len(text)):
            raise ValueError(f"token {index} 的坐标 [{start},{end}) 越出原文长度 {len(text)}")
        if start < previous_end:
            raise ValueError(
                f"token {index} 与前一个 token 重叠：start={start} < previous_end={previous_end}"
            )
        previous_end = end
        if gap_count == 0 and text[start:end] != token.get("text", text[start:end]):
            raise ValueError(f"token {index} 文本 {token.get('text')!r} 与坐标文本不一致")
        gap_count += 1

    annotations: list[TokenAnnotation] = []
    lexical_canonical: list[int] = []
    cursor = 0
    for token_index, token in enumerate(raw):
        start = int(token["start"])
        end = int(token["end"])
        if start > cursor:
            gap_text = text[cursor:start]
            if not gap_text.isspace():
                raise ValueError(
                    f"token {token_index} 之前存在非空白字符被模型漏掉：{gap_text!r}"
                )
            annotations.append(
                TokenAnnotation(
                    i=len(annotations),
                    text=gap_text,
                    start=cursor,
                    end=start,
                    upos="X",
                    xpos="SPACE",
                    lemma=gap_text,
                    head=len(annotations),
                    dep="dep",
                    is_space=True,
                    annotation_source="whitespace_adapter",
                )
            )
            cursor = start
        lexical_canonical.append(len(annotations))
        annotations.append(
            TokenAnnotation(
                i=len(annotations),
                text=text[start:end],
                start=start,
                end=end,
                upos=str(token.get("upos") or "X"),
                xpos=str(token.get("xpos") or ""),
                lemma=str(token.get("lemma") or text[start:end]),
                head=len(annotations),
                dep=str(token.get("dep") or "dep"),
                is_space=False,
                annotation_source=str(token.get("annotation_source") or source),
            )
        )
        cursor = end

    if cursor < len(text):
        trailing = text[cursor:]
        if not trailing.isspace():
            raise ValueError(f"最后一个 token 之后存在非空白字符被模型漏掉：{trailing!r}")
        annotations.append(
            TokenAnnotation(
                i=len(annotations),
                text=text[cursor:],
                start=cursor,
                end=len(text),
                upos="X",
                xpos="SPACE",
                lemma=text[cursor:],
                head=len(annotations),
                dep="dep",
                is_space=True,
                annotation_source="whitespace_adapter",
            )
        )

    # 重映射 lexical head；ROOT 指向自身。
    results: list[TokenAnnotation] = list(annotations)
    for lex_index, canonical_index in enumerate(lexical_canonical):
        token = results[canonical_index]
        old_head = raw[lex_index].get("head", -1)
        if old_head is None or int(old_head) < 0:
            new_head = canonical_index
        else:
            head_index = int(old_head)
            if head_index >= len(lexical_canonical):
                raise ValueError(
                    f"token {lex_index} 的 head={head_index} 超出 lexical token 数 {len(lexical_canonical)}"
                )
            new_head = lexical_canonical[head_index]
        results[canonical_index] = TokenAnnotation(
            i=token.i,
            text=token.text,
            start=token.start,
            end=token.end,
            upos=token.upos,
            xpos=token.xpos,
            lemma=token.lemma,
            head=new_head,
            dep=token.dep,
            is_space=token.is_space,
            annotation_source=token.annotation_source,
        )

    # SPACE 的 head 接最近左侧 lexical；前导 gap 接右侧第一个 lexical。
    lexical_positions = [index for index, token in enumerate(results) if not token.is_space]
    if not lexical_positions:
        return tuple(results)
    first_lexical = lexical_positions[0]
    previous_lexical: int | None = None
    for index, token in enumerate(results):
        if token.is_space:
            head = previous_lexical if previous_lexical is not None else first_lexical
            results[index] = TokenAnnotation(
                i=token.i,
                text=token.text,
                start=token.start,
                end=token.end,
                upos=token.upos,
                xpos=token.xpos,
                lemma=token.lemma,
                head=head,
                dep=token.dep,
                is_space=True,
                annotation_source=token.annotation_source,
            )
        else:
            previous_lexical = index

    return tuple(results)


def analysis_fingerprint(settings: BackendSettings, split_hash: str, *, extra: Any = None) -> str:
    """后端/模型/拆词内容共同构成的指纹；内容变化必须让缓存失效。"""
    payload = {
        "settings": settings.fingerprint_payload(),
        "split_hash": split_hash,
        "extra": extra,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def legacy_dep_view(parsed: ParsedSentence) -> dict[str, list[Any]]:
    """把 canonical DEP 转成旧接口的 ``head``（0=ROOT，否则 1-based）/``label`` 视图。"""
    lexical = [token for token in parsed.tokens if not token.is_space]
    canonical_to_legacy = {token.i: index for index, token in enumerate(lexical)}
    heads: list[int] = []
    labels: list[str] = []
    for token in lexical:
        if token.head == token.i:
            heads.append(0)
        else:
            legacy_head = canonical_to_legacy.get(token.head)
            heads.append(0 if legacy_head is None else legacy_head + 1)
        labels.append(token.dep)
    return {"head": heads, "label": labels}


def iter_lexical(parsed: ParsedSentence) -> Iterable[TokenAnnotation]:
    return (token for token in parsed.tokens if not token.is_space)
