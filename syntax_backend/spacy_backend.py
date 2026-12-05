# encoding: utf8
"""可选 spaCy 后端。

真实中文模型默认 ``zh_core_web_sm``；仓库不自动下载模型。senter 用于分句，
最终分析复用已分词 Doc，不再次调用 tokenizer。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from syntax_backend.alignment import canonicalize_tokens
from syntax_backend.types import (
    BackendSettings,
    LexicalToken,
    ParsedSentence,
    TaggedSentence,
    TextBlock,
    TokenizedSentence,
)

_SEGMENT_COMPONENTS = ("tok2vec", "senter")


class SpacyBackend:
    def __init__(self, settings: BackendSettings, *, nlp: Any | None = None):
        self.settings = settings
        self._nlp = nlp

    @property
    def nlp(self) -> Any:
        if self._nlp is None:
            try:
                import spacy
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError("无法导入 spacy；请先安装 spacy>=3.8,<3.9") from exc
            model = self.settings.model_name or "zh_core_web_sm"
            try:
                self._nlp = spacy.load(model, disable=["ner"])
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"加载 spaCy 模型 {model!r} 失败；请先安装该模型（不会自动联网下载）：{exc}"
                ) from exc
        return self._nlp

    def signature_payload(self) -> dict[str, Any]:
        try:
            import spacy

            version = spacy.__version__
        except Exception:  # noqa: BLE001
            version = "unavailable"
        return {
            "backend": "spacy",
            "spacy_version": version,
            "model": self.settings.model_name,
        }

    def _run(self, doc: Any, names: Sequence[str]) -> Any:
        nlp = self.nlp
        for name in names:
            component = nlp.get_pipe(name)
            doc = component(doc)
        return doc

    def segment(self, blocks: Sequence[TextBlock]) -> list[TokenizedSentence]:
        nlp = self.nlp
        if not _has_pipe(nlp, "senter"):
            raise RuntimeError(
                "spaCy 模型没有 senter，无法可靠分句；请显式配置带 senter 的模型或独立 sentencizer"
            )
        units: list[TokenizedSentence] = []
        for block in blocks:
            doc = nlp.make_doc(block.text)
            doc = self._run(doc, [name for name in _SEGMENT_COMPONENTS if _has_pipe(nlp, name)])
            if not doc.has_annotation("SENT_START"):
                raise RuntimeError("spaCy senter 未产生句界")
            for sentence_no, sent in enumerate(doc.sents):
                raw_tokens = [
                    token
                    for token in sent
                    if not token.is_space and len(token.text) > 0
                ]
                if not raw_tokens:
                    continue
                sentence_start = raw_tokens[0].idx
                sentence_end = raw_tokens[-1].idx + len(raw_tokens[-1].text)
                tokens = tuple(
                    LexicalToken(
                        text=token.text,
                        start=token.idx - sentence_start,
                        end=token.idx + len(token.text) - sentence_start,
                    )
                    for token in raw_tokens
                )
                units.append(
                    TokenizedSentence(
                        source=block.source,
                        text=block.text[sentence_start:sentence_end],
                        article_span=(
                            block.article_span[0] + sentence_start,
                            block.article_span[0] + sentence_end,
                        ),
                        tokens=tokens,
                        sentence_no=sentence_no,
                    )
                )
        return units

    def tag(self, units: Sequence[TokenizedSentence]) -> list[TaggedSentence]:
        result: list[TaggedSentence] = []
        nlp = self.nlp
        for unit in units:
            doc = self._document(unit)
            names = [
                name
                for name in ("tok2vec", "tagger", "attribute_ruler")
                if _has_pipe(nlp, name)
            ]
            doc = self._run(doc, names)
            if not doc.has_annotation("TAG"):
                raise RuntimeError("spaCy 模型没有 tagger，无法提供初次 POS")
            result.append(
                TaggedSentence(
                    unit=unit,
                    upos=tuple(token.pos_ or "X" for token in doc),
                    xpos=tuple(token.tag_ or "" for token in doc),
                )
            )
        return result

    def parse(self, units: Sequence[TaggedSentence]) -> list[ParsedSentence]:
        result: list[ParsedSentence] = []
        nlp = self.nlp
        for tagged in units:
            doc = self._document(tagged.unit, tagged=tagged)
            names = [
                name
                for name in ("tok2vec", "attribute_ruler", "lemmatizer", "parser")
                if _has_pipe(nlp, name)
            ]
            doc = self._run(doc, names)
            if not doc.has_annotation("DEP"):
                raise RuntimeError("spaCy 模型没有 parser，无法提供依存分析")
            words = [token for token in doc]
            if len(words) != len(tagged.unit.tokens):
                raise RuntimeError("spaCy 分析结果长度与 token 数不一致")
            lexical = []
            for index, (token, lexical_token) in enumerate(zip(words, tagged.unit.tokens)):
                lexical.append(
                    {
                        "text": lexical_token.text,
                        "start": lexical_token.start,
                        "end": lexical_token.end,
                        "upos": token.pos_ or "X",
                        "xpos": token.tag_ or "",
                        "lemma": token.lemma_ or lexical_token.text,
                        "head": token.head.i,
                        "dep": token.dep_ or "dep",
                        "annotation_source": "spacy",
                    }
                )
            tokens = canonicalize_tokens(tagged.unit.text, lexical, source="spacy")
            result.append(
                ParsedSentence(text=tagged.unit.text, tokens=tokens, analysis_signature="")
            )
        return result

    def _document(self, unit: TokenizedSentence, *, tagged: TaggedSentence | None = None) -> Any:
        from spacy.attrs import POS, TAG
        from spacy.tokens import Doc

        words = [token.text for token in unit.tokens]
        doc = Doc(self.nlp.vocab, words=words, spaces=[""] * len(words))
        if tagged is not None:
            array = np.zeros((len(words), 2), dtype="uint64")
            for row, (upos, xpos) in enumerate(zip(tagged.upos, tagged.xpos)):
                array[row, 0] = doc.vocab.strings.add(upos)
                array[row, 1] = doc.vocab.strings.add(xpos)
            doc.from_array([POS, TAG], array)
        return doc


def _has_pipe(nlp: Any, name: str) -> bool:
    try:
        nlp.get_pipe(name)
    except Exception:  # noqa: BLE001
        return False
    return True
