# encoding: utf8
"""跨后端共享的轻量数据约定。

设计约束：

- 只依赖标准库，导入本模块不会加载任何 NLP 模型；
- ``ParsedSentence`` 不含来源，允许在不同文章的同文句子之间复用缓存；
- 来源（文件、行号、文章坐标）由调用方另行配对，不能随缓存串到别篇文章；
- canonical 下标一律 0-based；ROOT 的 ``head`` 指向自身。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class SourceRef:
    """一条文本来自哪里。"""

    source_file: str
    source_line_no: int
    source_document_no: int | None = None


@dataclass(frozen=True)
class TextBlock:
    """预分块结果；``article_span`` 是原文中的半开区间。"""

    source: SourceRef
    text: str
    article_span: tuple[int, int]
    block_no: int


@dataclass(frozen=True)
class LexicalToken:
    """句内半开区间的词；不修改原文。"""

    text: str
    start: int
    end: int


@dataclass(frozen=True)
class TokenizedSentence:
    """一次分词结果。"""

    source: SourceRef
    text: str
    article_span: tuple[int, int]
    tokens: tuple[LexicalToken, ...]
    sentence_no: int


@dataclass(frozen=True)
class TaggedSentence:
    """初次或最终词性；与 lexical tokens 等长。"""

    unit: TokenizedSentence
    upos: tuple[str, ...]
    xpos: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.upos) != len(self.unit.tokens):
            raise ValueError(
                f"upos 长度 {len(self.upos)} 与 token 数 {len(self.unit.tokens)} 不一致"
            )
        if len(self.xpos) != len(self.unit.tokens):
            raise ValueError(
                f"xpos 长度 {len(self.xpos)} 与 token 数 {len(self.unit.tokens)} 不一致"
            )


@dataclass(frozen=True)
class TokenAnnotation:
    """最终分析中的单个 token。

    ``head`` 为 canonical 0-based 下标；ROOT 指向自身。
    ``annotation_source`` 区分模型结果与为承载空白而插入的 SPACE 节点。
    """

    i: int
    text: str
    start: int
    end: int
    upos: str
    xpos: str
    lemma: str
    head: int
    dep: str
    is_space: bool = False
    annotation_source: str = "model"


@dataclass(frozen=True)
class ParsedSentence:
    """source-free 的最终分析；相同原文可跨文章复用。"""

    text: str
    tokens: tuple[TokenAnnotation, ...]
    analysis_signature: str

    def lexical_tokens(self) -> tuple[TokenAnnotation, ...]:
        return tuple(token for token in self.tokens if not token.is_space)

    def assert_round_trip(self) -> None:
        rebuilt = "".join(token.text for token in self.tokens)
        if rebuilt != self.text:
            raise ValueError(f"token 拼回文本与原文不一致：{rebuilt!r} != {self.text!r}")


@dataclass(frozen=True)
class BackendSettings:
    """后端选择与模型参数；相同设置可复用分析缓存。"""

    backend: str = "stanza"
    device: str = "cpu"
    language: str = "zh-hans"
    model_dir: str | None = None
    model_name: str | None = None
    package: str = "default"
    split_config_path: str | None = None
    batch_size: int = 32

    def fingerprint_payload(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "device": self.device,
            "language": self.language,
            "model_dir": self.model_dir,
            "model_name": self.model_name,
            "package": self.package,
            "batch_size": self.batch_size,
        }


@dataclass(frozen=True)
class Anchor:
    """最终分词中真实命中的锚点；同句同形词按 index 区分。"""

    index: int
    word: str
    kind: str
    token_indices: tuple[int, ...]


@dataclass(frozen=True)
class RoleValue:
    """一个语义角色的取值。"""

    head_index: int
    word: str
    token_indices: tuple[int, ...]
    char_spans: tuple[tuple[int, int], ...]
    phrase: str


@dataclass(frozen=True)
class Candidate:
    """一次合法结构匹配产生的三元组。

    只能来自同一变体的同一次匹配；失败尝试不构造 Candidate。
    """

    anchor: Anchor
    rule_id: str
    rule_order: int
    variant_id: str
    variant_order: int
    figure: RoleValue | None
    ground: RoleValue | None
    event: RoleValue | None
    requirements: dict[str, bool] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def candidate_id(self) -> str:
        return f"{self.rule_id}#{self.variant_id}#{self.anchor.index}"

    def role(self, name: str) -> RoleValue | None:
        return {"figure": self.figure, "ground": self.ground, "event": self.event}.get(name)


@dataclass(frozen=True)
class SelectionResult:
    """单个锚点的选择结果；每锚点最多一个 selected。"""

    anchor: Anchor
    status: str
    selected: Candidate | None = None
    attempts: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.status not in {"selected", "rejected", "error"}:
            raise ValueError(f"未知 SelectionResult.status：{self.status!r}")


class SyntaxBackend(Protocol):
    """分阶段分析协议；实现方不得在 parse 阶段重新分词。"""

    settings: BackendSettings

    def segment(self, blocks: Sequence[TextBlock]) -> list[TokenizedSentence]: ...

    def tag(self, units: Sequence[TokenizedSentence]) -> list[TaggedSentence]: ...

    def parse(self, units: Sequence[TaggedSentence]) -> list[ParsedSentence]: ...

    def signature_payload(self) -> dict[str, Any]: ...


def with_source(parsed: ParsedSentence, source: SourceRef) -> ParsedSentence:
    """``ParsedSentence`` 本身没有来源；该函数只用于提醒调用方来源要单独配对。"""
    return replace(parsed)
