# encoding: utf8
"""把后端无关的 ``ParsedSentence`` 转成共享 Vocab 的 spaCy ``Doc``。

转换过程不调用任何模型；用于 DependencyMatcher 与规则编译。
"""

from __future__ import annotations

import numpy as np
from spacy.attrs import DEP, HEAD, LEMMA, POS, TAG
from spacy.tokens import Doc

from syntax_backend.types import ParsedSentence


def to_spacy_doc(parsed: ParsedSentence, vocab) -> Doc:
    """构造 ``doc.text == parsed.text`` 的 Doc，并写入词性/lemma/head/dep。"""
    parsed.assert_round_trip()
    words = [token.text for token in parsed.tokens]
    doc = Doc(vocab, words=words, spaces=[""] * len(words))
    if doc.text != parsed.text:
        raise ValueError(f"spaCy Doc 文本与原文不一致：{doc.text!r} != {parsed.text!r}")

    attrs = [HEAD, DEP, TAG, POS, LEMMA]
    array = np.zeros((len(parsed.tokens), len(attrs)), dtype="uint64")
    for row, token in enumerate(parsed.tokens):
        array[row, 0] = (token.head - token.i) & 0xFFFFFFFFFFFFFFFF
        array[row, 1] = doc.vocab.strings.add(token.dep)
        array[row, 2] = doc.vocab.strings.add(token.xpos)
        array[row, 3] = doc.vocab.strings.add(token.upos)
        array[row, 4] = doc.vocab.strings.add(token.lemma)
    doc.from_array(attrs, array)
    return doc
