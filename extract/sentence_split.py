# encoding: utf8

"""文本 → 预分块 → 句子候选。

这一层只做纯文本工作，不导入 LTP/Stanza/spaCy/torch：

1. 先按换行（CRLF/CR/LF/U+2028/U+2029）划段；
2. 段内按句号、叹号、问号、省略号预分块；
3. 终止符后的连续右引号/闭合括号附在前一块；
4. 5000 字符上限只作用于预分块结果，超限块产生拒绝事件，不硬切；
5. 后端分句后的独立句长过滤仍由 :func:`sentence_allowed` 负责。

``split_sentences`` 保留旧的字符串列表外观，供历史调用方与 spawn 测试使用。
"""

from __future__ import annotations

import re
from typing import Iterable, Iterator

import config
from syntax_backend.types import SourceRef, TextBlock

WHITESPACE_RE = re.compile(
    "["
    r"\s"
    "\u00a0"
    "\u1680"
    "\u180e"
    "\u2000-\u200a"
    "\u2028\u2029"
    "\u202f"
    "\u205f"
    "\u2060"
    "\u3000"
    "\u200b-\u200d"
    "\ufeff"
    "]+"
)
"""旧的空白集合，仅保留给需要同一口径的调用方；新预分块不再按空白切句。"""

_LINE_BREAK_RE = re.compile(r"\r\n|\r|\n|\u2028|\u2029")
_TERMINATORS = frozenset("。！？!?")
_CLOSERS = frozenset(
    "\"'”’）)】》」』〕］｝}]〉"
)
_MISSING_MARKER = "【【【缺文】】】"


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _split_line(text: str, line_start: int, line_end: int) -> Iterator[tuple[int, int]]:
    """把一段没有换行的文本按终止符切开，返回半开区间。"""
    cursor = line_start
    index = line_start
    while index < line_end:
        char = text[index]
        end: int | None = None
        if char in _TERMINATORS:
            end = index + 1
            # 连续的终止符（？！、？！？等）作为同一个边界。
            while end < line_end and text[end] in _TERMINATORS:
                end += 1
        elif char == "…":
            end = index + 1
            while end < line_end and text[end] == "…":
                end += 1
        elif char == ".":
            run_end = index
            while run_end < line_end and text[run_end] == ".":
                run_end += 1
            if run_end - index >= 3:
                end = run_end
        if end is None:
            index += 1
            continue

        # 终止符后的连续闭引号/闭合括号属于前一块。
        while end < line_end and text[end] in _CLOSERS:
            end += 1
        yield cursor, end
        cursor = end
        index = end

    if cursor < line_end:
        yield cursor, line_end


def iter_preblocks(
    text: str,
    source: SourceRef,
    max_chars: int | None = None,
) -> Iterator[TextBlock | dict]:
    """产出 ``TextBlock`` 或 ``scope='preblock'`` 的拒绝事件。

    超限判断在附加终止符/闭合字符并 strip 之后进行；超限块不送神经分句，
    也不连带丢弃其他块。
    """
    limit = int(config.NLP_INPUT_MAX_CHARS if max_chars is None else max_chars)
    article = text or ""
    block_no = 0

    # 用 split 保留每段起点，避免重复正文时用 find() 定位错位。
    line_start = 0
    lines: list[tuple[int, int]] = []
    for match in _LINE_BREAK_RE.finditer(article):
        lines.append((line_start, match.start()))
        line_start = match.end()
    lines.append((line_start, len(article)))

    for raw_start, raw_end in lines:
        for start, end in _split_line(article, raw_start, raw_end):
            start, end = _strip_span(article, start, end)
            if start >= end:
                continue
            piece = article[start:end]
            if limit > 0 and len(piece) > limit:
                yield {
                    "scope": "preblock",
                    "status": "rejected",
                    "reason": "oversized_preblock",
                    "source": source,
                    "article_span": (start, end),
                    "block_no": block_no,
                    "length": len(piece),
                    "preview": piece[:256],
                }
                block_no += 1
                continue
            yield TextBlock(
                source=source,
                text=piece,
                article_span=(start, end),
                block_no=block_no,
            )
            block_no += 1


def preblock_texts(text: str) -> list[str]:
    """测试/调试用包装：只返回块文本。"""
    source = SourceRef(source_file="<memory>", source_line_no=0)
    return [block.text for block in iter_preblocks(text, source) if isinstance(block, TextBlock)]


def sentence_allowed(text: str, lower: int, upper: int) -> tuple[bool, str | None]:
    """独立于 5000 预分块上限的最终句长/字符过滤。"""
    sentence = (text or "").strip()
    if not sentence:
        return False, "empty"
    if len(sentence) < lower:
        return False, "too_short"
    if len(sentence) > upper:
        return False, "too_long"
    if not (sentence.isascii() or re.search(r"[\u4e00-\u9fff]", sentence)):
        return False, "no_chinese"
    if _MISSING_MARKER in sentence:
        return False, "missing_text"
    return True, None


def filter_by_vocab(sentences: Iterable[str], vocabs: Iterable[str] | None) -> list[str]:
    """按初筛词表做子串筛选；词表为空/None 时原样返回。"""
    vocab_list = list(vocabs or ())
    if not vocab_list:
        return list(sentences)
    return [sentence for sentence in sentences if any(vocab in sentence for vocab in vocab_list)]


def split_sentences(
    article: str,
    vocabs: Iterable[str] | None = None,
    *,
    lower_bound: int | None = None,
    upper_bound: int | None = None,
) -> list[str]:
    """兼容外观：预分块 + 最终句长过滤 + 词表初筛。

    与旧实现不同，普通空格/制表符不再一律切开；它们由后端作为句子内部空白处理。
    """
    lower = config.SENTENCE_LEN_LOWER_BOUND if lower_bound is None else lower_bound
    upper = config.SENTENCE_LEN_UPPER_BOUND if upper_bound is None else upper_bound
    source = SourceRef(source_file="<memory>", source_line_no=0)
    sentences: list[str] = []
    for block in iter_preblocks(article or "", source):
        if not isinstance(block, TextBlock):
            continue
        allowed, _reason = sentence_allowed(block.text, lower, upper)
        if allowed:
            sentences.append(block.text)
    return filter_by_vocab(sentences, vocabs)
