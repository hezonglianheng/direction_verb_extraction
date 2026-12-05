# encoding: utf8
"""兼容层：旧 ``SentenceTaskCache`` 外观，默认由新 SyntaxService 实现。

普通 import 不再加载 LTP/torch。显式 ``legacy_ltp=True`` 时才委托给
``extract.ltp_sentence_table``，供旧 LTP 链路回退使用。
"""

from __future__ import annotations

import threading
from typing import Any, Iterable

import config
from syntax_backend.types import BackendSettings


def _default_settings() -> BackendSettings:
    return BackendSettings(
        backend=config.NLP_BACKEND,
        device=config.NLP_DEVICE,
        language=config.STANZA_LANG,
        model_dir=config.STANZA_MODEL_DIR,
        model_name=config.SPACY_MODEL,
        package=config.STANZA_PACKAGE,
        split_config_path=config.TOKEN_SPLIT_CONFIG,
    )


class SentenceTaskCache:
    """旧接口：``get_task_value/get_cached/prefill/has_base_tasks``。"""

    BASE_TASKS = (config.CWS, config.POS, config.DEP)

    def __init__(
        self,
        max_size: int = 10000,
        *,
        service: Any | None = None,
        legacy_ltp: bool | None = None,
    ):
        self.max_size = max_size
        self._lock = threading.Lock()
        self._legacy = None
        if legacy_ltp is None:
            legacy_ltp = str(config.NLP_BACKEND).lower() == "ltp"
        if legacy_ltp:
            from extract.ltp_sentence_table import SentenceTaskCache as LegacyCache

            self._legacy = LegacyCache(max_size=max_size)
            return
        if service is None:
            from extract.rule_config import load_split_config
            from syntax_backend.cache import SyntaxService

            split_cfg = load_split_config(config.TOKEN_SPLIT_CONFIG)
            service = SyntaxService(
                _default_settings(), split_cfg, max_cache_size=max_size
            )
        self._service = service

    # ------------------------------------------------------------------
    # 旧接口
    # ------------------------------------------------------------------

    def _parsed(self, sentence: str):
        parsed = self._service.get_cached(sentence)
        if parsed is not None:
            return parsed
        results = self._service.analyze_texts([sentence])
        if len(results) != 1:
            raise ValueError(
                f"输入 {sentence!r} 被后端分成 {len(results)} 句；旧接口只接受单句"
            )
        return results[0]

    def _view(self, parsed, task: str):
        if task == config.CWS:
            return [token.text for token in parsed.tokens if not token.is_space]
        if task == config.POS:
            return [token.xpos or token.upos for token in parsed.tokens if not token.is_space]
        if task == config.DEP:
            from syntax_backend.alignment import legacy_dep_view

            return legacy_dep_view(parsed)
        if task == config.SDP:
            raise NotImplementedError(
                "新链路不提供 SDP；旧 LTP 链路请显式使用 --nlp-backend ltp"
            )
        raise NotImplementedError(f"新链路不提供任务 {task!r}")

    def get_task_value(self, sentence: str, task: str):
        if self._legacy is not None:
            return self._legacy.get_task_value(sentence, task)
        if task not in self.BASE_TASKS:
            # 保持旧接口的错误语义：未知任务明确报错，不触发模型推理。
            return self._view(self._parsed(sentence), task)
        return self._view(self._parsed(sentence), task)

    def get_cached(self, sentence: str, task: str):
        if self._legacy is not None:
            return self._legacy.get_cached(sentence, task)
        parsed = self._service.get_cached(sentence)
        if parsed is None:
            return None
        return self._view(parsed, task)

    def has_base_tasks(self, sentence: str) -> bool:
        if self._legacy is not None:
            return self._legacy.has_base_tasks(sentence)
        return self._service.get_cached(sentence) is not None

    def prefill(self, sentences: Iterable[str], chunk_size: int | None = None) -> int:
        if self._legacy is not None:
            return self._legacy.prefill(sentences, chunk_size=chunk_size)
        return self._service.prefill(sentences)
