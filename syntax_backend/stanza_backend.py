# encoding: utf8
"""Stanza 分阶段后端。

Stanza 只在首次真正需要时加载；``segment`` / ``tag`` / ``parse`` 分别只运行
tokenize / pos / lemma+depparse，避免在修正分词后重新自动分词。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from syntax_backend.alignment import canonicalize_tokens
from syntax_backend.types import (
    BackendSettings,
    LexicalToken,
    ParsedSentence,
    TaggedSentence,
    TextBlock,
    TokenizedSentence,
)

_PROCESSORS = ("tokenize", "pos", "lemma", "depparse")


class StanzaBackend:
    """默认后端；``pipeline`` 参数仅用于测试注入。"""

    def __init__(self, settings: BackendSettings, *, pipeline: Any | None = None):
        self.settings = settings
        self._pipeline = pipeline
        self._resources_signature: str | None = None

    @property
    def pipeline(self) -> Any:
        if self._pipeline is None:
            self._pipeline = self._build_pipeline()
        return self._pipeline

    def _build_pipeline(self) -> Any:
        try:
            import stanza
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "无法导入 stanza；请先安装 stanza>=1.14,<1.15"
            ) from exc

        device = str(self.settings.device or "cpu").lower()
        use_gpu = device not in {"cpu", ""}
        kwargs = {
            "lang": self.settings.language,
            "processors": ",".join(_PROCESSORS),
            "dir": self.settings.model_dir or None,
            "package": self.settings.package or "default",
            "download_method": None,
            "use_gpu": use_gpu,
            "verbose": False,
        }
        try:
            return stanza.Pipeline(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"加载 Stanza 模型失败（lang={self.settings.language!r}, "
                f"dir={self.settings.model_dir!r}, package={self.settings.package!r}）：{exc}"
            ) from exc

    def signature_payload(self) -> dict[str, Any]:
        try:
            import stanza

            version = stanza.__version__
        except Exception:  # noqa: BLE001
            version = "unavailable"
        return {
            "backend": "stanza",
            "stanza_version": version,
            "language": self.settings.language,
            "model_dir": self.settings.model_dir,
            "package": self.settings.package,
            "processors": list(_PROCESSORS),
            "resources": self._resource_fingerprint(),
        }

    def _resource_fingerprint(self) -> str | None:
        if self._resources_signature is not None:
            return self._resources_signature
        if not self.settings.model_dir:
            return None
        root = Path(self.settings.model_dir) / str(self.settings.language)
        if not root.is_dir():
            return None
        digest = hashlib.sha256()
        for path in sorted(root.rglob("*.pt")):
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(str(path.stat().st_size).encode())
        self._resources_signature = digest.hexdigest()[:16]
        return self._resources_signature

    # ------------------------------------------------------------------
    # 分阶段接口
    # ------------------------------------------------------------------

    def segment(self, blocks: Sequence[TextBlock]) -> list[TokenizedSentence]:
        units: list[TokenizedSentence] = []
        for block in blocks:
            document = self.pipeline.process(block.text, processors=["tokenize"])
            for sentence_no, sentence in enumerate(document.sentences):
                raw_tokens = [
                    token
                    for token in sentence.tokens
                    if token.end_char > token.start_char
                ]
                if not raw_tokens:
                    continue
                sentence_start = int(raw_tokens[0].start_char)
                sentence_end = int(raw_tokens[-1].end_char)
                tokens = tuple(
                    LexicalToken(
                        text=block.text[token.start_char : token.end_char],
                        start=int(token.start_char) - sentence_start,
                        end=int(token.end_char) - sentence_start,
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
        return [self._tag_one(unit) for unit in units]

    def _tag_one(self, unit: TokenizedSentence) -> TaggedSentence:
        document = self._document(unit, with_pos=False)
        processed = self.pipeline.process(document, processors=["pos"])
        words = [word for sentence in processed.sentences for word in sentence.words]
        if len(words) != len(unit.tokens):
            raise RuntimeError(
                f"Stanza POS 结果长度 {len(words)} 与 token 数 {len(unit.tokens)} 不一致："
                f"{unit.text!r}"
            )
        return TaggedSentence(
            unit=unit,
            upos=tuple(str(word.upos or "X") for word in words),
            xpos=tuple(str(word.xpos or "") for word in words),
        )

    def parse(self, units: Sequence[TaggedSentence]) -> list[ParsedSentence]:
        return [self._parse_one(tagged) for tagged in units]

    def _parse_one(self, tagged: TaggedSentence) -> ParsedSentence:
        document = self._document(tagged.unit, with_pos=True, tagged=tagged)
        processed = self.pipeline.process(document, processors=["lemma", "depparse"])
        sentence = processed.sentences[0]
        words = sentence.words
        if len(words) != len(tagged.unit.tokens):
            raise RuntimeError(
                f"Stanza 依存结果长度 {len(words)} 与 token 数 {len(tagged.unit.tokens)} 不一致："
                f"{tagged.unit.text!r}"
            )
        lexical = []
        id_to_index = {int(word.id): index for index, word in enumerate(words)}
        for index, (word, token) in enumerate(zip(words, tagged.unit.tokens)):
            head_id = int(word.head or 0)
            head_index = -1 if head_id == 0 else id_to_index.get(head_id, -1)
            if head_id != 0 and head_index < 0:
                raise RuntimeError(f"Stanza head={head_id} 在句子 {tagged.unit.text!r} 中不存在")
            lexical.append(
                {
                    "text": token.text,
                    "start": token.start,
                    "end": token.end,
                    "upos": word.upos or "X",
                    "xpos": word.xpos or "",
                    "lemma": word.lemma or token.text,
                    "head": head_index,
                    "dep": word.deprel or "dep",
                    "annotation_source": "stanza",
                }
            )
        tokens = canonicalize_tokens(tagged.unit.text, lexical, source="stanza")
        return ParsedSentence(
            text=tagged.unit.text,
            tokens=tokens,
            analysis_signature="",
        )

    def _document(
        self,
        unit: TokenizedSentence,
        *,
        with_pos: bool,
        tagged: TaggedSentence | None = None,
    ) -> Any:
        try:
            from stanza.models.common.doc import Document
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("无法导入 stanza Document") from exc
        entries = []
        for index, token in enumerate(unit.tokens):
            entry = {
                "id": index + 1,
                "text": token.text,
                "start_char": token.start,
                "end_char": token.end,
            }
            if with_pos and tagged is not None:
                entry["upos"] = tagged.upos[index]
                entry["xpos"] = tagged.xpos[index]
            entries.append(entry)
        return Document([entries], text=unit.text)
