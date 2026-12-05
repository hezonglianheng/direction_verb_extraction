# encoding: utf8
"""后端工厂：轻量导入，真正加载模型发生在后端对象的首次调用。"""

from __future__ import annotations

from syntax_backend.types import BackendSettings, SyntaxBackend


def build_backend(settings: BackendSettings, **kwargs) -> SyntaxBackend:
    backend = (settings.backend or "").strip().lower()
    if backend == "stanza":
        from syntax_backend.stanza_backend import StanzaBackend

        return StanzaBackend(settings, **kwargs)
    if backend == "spacy":
        from syntax_backend.spacy_backend import SpacyBackend

        return SpacyBackend(settings, **kwargs)
    raise ValueError(
        f"未知的 NLP 后端 {settings.backend!r}；可选 stanza、spacy（旧链路需显式 --nlp-backend ltp）"
    )
