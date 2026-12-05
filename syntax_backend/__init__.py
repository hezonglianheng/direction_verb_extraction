# encoding: utf8
"""句法分析后端公共层。

本包刻意保持轻量：``import syntax_backend`` 不导入 Stanza、spaCy 或 torch。
需要具体后端的调用方通过 :func:`syntax_backend.factory.build_backend` 显式加载。
"""

from syntax_backend.types import (
    Anchor,
    BackendSettings,
    Candidate,
    LexicalToken,
    ParsedSentence,
    RoleValue,
    SelectionResult,
    SourceRef,
    TaggedSentence,
    TextBlock,
    TokenAnnotation,
    TokenizedSentence,
)

__all__ = [
    "Anchor",
    "BackendSettings",
    "Candidate",
    "LexicalToken",
    "ParsedSentence",
    "RoleValue",
    "SelectionResult",
    "SourceRef",
    "TaggedSentence",
    "TextBlock",
    "TokenAnnotation",
    "TokenizedSentence",
]
