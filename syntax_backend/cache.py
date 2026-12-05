# encoding: utf8
"""分析服务：分词修正、最终 POS/lemma/DEP、签名与有界缓存。

只缓存 source-free 的 ``ParsedSentence``；来源由调用方另外配对。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import replace
from typing import Iterable, Sequence

import config
from extract.rule_config import SplitConfig, apply_token_splits
from syntax_backend.alignment import analysis_fingerprint
from syntax_backend.factory import build_backend
from syntax_backend.types import (
    BackendSettings,
    ParsedSentence,
    SourceRef,
    TaggedSentence,
    TextBlock,
    TokenizedSentence,
)


class SyntaxService:
    """单模型、单推理执行者的分析服务。"""

    def __init__(
        self,
        settings: BackendSettings,
        split_cfg: SplitConfig | None = None,
        *,
        backend=None,
        max_cache_size: int | None = None,
    ):
        self.settings = settings
        self.split_cfg = split_cfg or SplitConfig.empty()
        self._backend = backend
        self._lock = threading.RLock()
        self._cache: OrderedDict[str, ParsedSentence] = OrderedDict()
        self.max_cache_size = int(
            config.CACHE_MAX_SIZE if max_cache_size is None else max_cache_size
        )
        self._namespace: str | None = None

    @property
    def backend(self):
        if self._backend is None:
            self._backend = build_backend(self.settings)
        return self._backend

    @property
    def namespace(self) -> str:
        if self._namespace is None:
            self._namespace = analysis_fingerprint(
                self.settings,
                self.split_cfg.split_hash,
                extra=self.backend.signature_payload(),
            )
        return self._namespace

    # ------------------------------------------------------------------
    # 缓存
    # ------------------------------------------------------------------

    def _touch(self, text: str) -> None:
        self._cache.move_to_end(text)
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    def get_cached(self, text: str) -> ParsedSentence | None:
        """只读缓存；绝不触发推理。"""
        with self._lock:
            parsed = self._cache.get(text)
            if parsed is None:
                return None
            self._touch(text)
            return parsed

    def _store(self, parsed: ParsedSentence) -> ParsedSentence:
        signed = replace(
            parsed,
            analysis_signature=self.namespace,
        )
        self._cache[parsed.text] = signed
        self._touch(parsed.text)
        return signed

    # ------------------------------------------------------------------
    # 分析
    # ------------------------------------------------------------------

    def analyze_units(self, units: Sequence[TokenizedSentence]) -> list[ParsedSentence]:
        """按输入顺序分析；批内按文本去重，修正分词后只重跑 POS/lemma/DEP。"""
        if not units:
            return []
        with self._lock:
            unique: list[TokenizedSentence] = []
            by_text: dict[str, TokenizedSentence] = {}
            for unit in units:
                if unit.text in self._cache:
                    continue
                if unit.text not in by_text:
                    by_text[unit.text] = unit
                    unique.append(unit)

            fresh: dict[str, ParsedSentence] = {}
            if unique:
                tagged = self.backend.tag(unique)
                corrected: list[TokenizedSentence] = []
                changed_indices: list[int] = []
                for index, item in enumerate(tagged):
                    new_unit, changed = apply_token_splits(
                        item, self.split_cfg, self.settings.backend
                    )
                    if changed:
                        corrected.append(new_unit)
                        changed_indices.append(index)

                final_tagged: list[TaggedSentence] = list(tagged)
                if corrected:
                    retagged = self.backend.tag(corrected)
                    if len(retagged) != len(corrected):
                        raise RuntimeError("修正分词后 POS 结果数量不一致")
                    for index, item in zip(changed_indices, retagged):
                        final_tagged[index] = item

                parsed = self.backend.parse(final_tagged)
                if len(parsed) != len(unique):
                    raise RuntimeError("分析结果数量与输入句子数不一致")
                for item in parsed:
                    fresh[item.text] = self._store(item)

            result: list[ParsedSentence] = []
            for unit in units:
                cached = fresh.get(unit.text)
                if cached is None:
                    cached = self._cache.get(unit.text)
                    if cached is not None:
                        self._touch(unit.text)
                if cached is None:
                    raise RuntimeError(f"分析缓存缺失：{unit.text!r}")
                result.append(cached)
            return result

    def analyze_texts(self, texts: Iterable[str]) -> list[ParsedSentence]:
        unique_texts: list[str] = []
        seen: set[str] = set()
        for text in texts:
            if not text or text in seen:
                continue
            seen.add(text)
            unique_texts.append(text)
        if not unique_texts:
            return []
        blocks = [
            TextBlock(
                source=SourceRef(source_file="<memory>", source_line_no=0),
                text=text,
                article_span=(0, len(text)),
                block_no=index,
            )
            for index, text in enumerate(unique_texts)
        ]
        units = self.backend.segment(blocks)
        return self.analyze_units(units)

    def prefill(self, texts: Iterable[str]) -> int:
        """预填充；返回实际送去分析的不同文本数。"""
        pending: list[str] = []
        seen: set[str] = set()
        for text in texts:
            if not text or text in seen:
                continue
            seen.add(text)
            if self.get_cached(text) is None:
                pending.append(text)
        if not pending:
            return 0
        self.analyze_texts(pending)
        return len(pending)


# 兼容旧名：旧代码只认 SentenceTaskCache（见 extract/sentenceTable.py）。
SyntaxServiceCache = SyntaxService
