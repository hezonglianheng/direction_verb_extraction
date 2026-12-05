# encoding: utf8
"""把外部 JSON5 规则编译成 spaCy DependencyMatcher 并产出 Candidate。"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from spacy.matcher import DependencyMatcher
from spacy.tokens import Doc, Token

from extract.rule_config import RuleSet, RuleSpec, RoleSpec, VariantSpec
from syntax_backend.types import Anchor, Candidate, RoleValue

_SPACE_BIG = 1 << 30


def _span_tokens(token: Token, spec: RoleSpec) -> list[Token]:
    if spec.span_mode == "head":
        return [token]
    if spec.span_mode == "subtree":
        return list(token.subtree)
    if spec.span_mode == "filtered_subtree":
        allowed = set(spec.allow_deps)
        result: list[Token] = []

        def walk(current: Token) -> None:
            result.append(current)
            for child in current.children:
                if child.dep_ in allowed:
                    walk(child)

        walk(token)
        return result
    raise ValueError(f"未知 span_mode：{spec.span_mode!r}")


def _role_value(doc: Doc, token: Token, spec: RoleSpec) -> RoleValue | None:
    tokens = [item for item in _span_tokens(token, spec) if not item.is_space]
    if not tokens:
        return None
    tokens.sort(key=lambda item: item.i)
    indices = tuple(item.i for item in tokens)
    spans = tuple((item.idx, item.idx + len(item.text)) for item in tokens)
    contiguous = indices == tuple(range(indices[0], indices[-1] + 1))
    if contiguous:
        phrase = doc.text[spans[0][0] : spans[-1][1]]
    else:
        phrase = "".join(item.text for item in tokens)
    return RoleValue(
        head_index=token.i,
        word=token.text,
        token_indices=indices,
        char_spans=spans,
        phrase=phrase,
    )


def _sort_key(candidate: Candidate) -> tuple[Any, ...]:
    def head(role: RoleValue | None) -> int:
        return _SPACE_BIG if role is None else role.head_index

    return (
        candidate.rule_order,
        candidate.variant_order,
        head(candidate.figure),
        head(candidate.ground),
        head(candidate.event),
        candidate.anchor.index,
        candidate.anchor.token_indices,
    )


class DependencyRuleEngine:
    """一个后端规则集对应一个引擎；规则/变体按配置顺序编译一次。"""

    def __init__(self, rule_set: RuleSet, backend: str, vocab):
        self.rule_set = rule_set
        self.backend = backend
        self.vocab = vocab
        self._matcher = DependencyMatcher(vocab, validate=True)
        self._variants: dict[str, tuple[RuleSpec, VariantSpec]] = {}
        self._rules: dict[str, RuleSpec] = {}
        self._compile()

    def _compile(self) -> None:
        for rule in self.rule_set.rules_for(self.backend):
            self._rules[rule.id] = rule
            for variant in rule.variants:
                match_id = f"{self.backend}\x1f{rule.id}\x1f{variant.id}"
                self._variants[match_id] = (rule, variant)
                self._matcher.add(match_id, [self._compile_pattern(variant)])

    def _compile_pattern(self, variant: VariantSpec) -> list[dict[str, Any]]:
        pattern: list[dict[str, Any]] = []
        for node in variant.pattern:
            copied = dict(node)
            attrs = dict(copied.get("RIGHT_ATTRS") or {})
            if copied["RIGHT_ID"] == "anchor":
                attrs["ORTH"] = {"IN": sorted(self.rule_set.anchors.words)}
            copied["RIGHT_ATTRS"] = attrs
            pattern.append(copied)
        return pattern

    def find_anchors(self, doc: Doc, rule_set: RuleSet | None = None) -> tuple[Anchor, ...]:
        anchor_set = (rule_set or self.rule_set).anchors
        result: list[Anchor] = []
        for token in doc:
            if token.is_space or token.text not in anchor_set.words:
                continue
            if anchor_set.upos and token.pos_ not in anchor_set.upos:
                continue
            if anchor_set.xpos and token.tag_ not in anchor_set.xpos:
                continue
            result.append(
                Anchor(
                    index=token.i,
                    word=token.text,
                    kind=self.rule_set.kind,
                    token_indices=(token.i,),
                )
            )
        return tuple(result)

    def candidates_for_rule(
        self,
        doc: Doc,
        rule_id: str,
        *,
        anchor_index: int | None = None,
    ) -> tuple[Candidate, ...]:
        rule = self._rules.get(rule_id)
        if rule is None:
            raise KeyError(f"规则集 {self.rule_set.path} 中没有规则 {rule_id!r}")
        matches = self._matcher(doc)
        candidates: list[Candidate] = []
        for match_id, token_ids in matches:
            rule_spec, variant = self._variants[self._matcher.vocab.strings[match_id]]
            if rule_spec.id != rule_id:
                continue
            node_to_token: dict[str, int] = {
                node["RIGHT_ID"]: token_index
                for node, token_index in zip(variant.pattern, token_ids, strict=True)
            }
            anchor_token_index = node_to_token.get("anchor")
            if anchor_token_index is None:
                continue
            if anchor_index is not None and anchor_token_index != anchor_index:
                continue
            token = doc[anchor_token_index]
            if token.is_space or token.text not in self.rule_set.anchors.words:
                continue
            roles: dict[str, RoleValue | None] = {}
            requirements: dict[str, bool] = {}
            for role_name, spec in variant.roles.items():
                requirements[role_name] = spec.required
                node_name = spec.node
                if node_name is None:
                    roles[role_name] = None
                    continue
                role_token = doc[node_to_token[node_name]]
                roles[role_name] = _role_value(doc, role_token, spec)
                if spec.required and roles[role_name] is None:
                    roles[role_name] = None
            if any(
                spec.required and roles.get(role_name) is None
                for role_name, spec in variant.roles.items()
            ):
                continue
            anchor = Anchor(
                index=anchor_token_index,
                word=token.text,
                kind=self.rule_set.kind,
                token_indices=(anchor_token_index,),
            )
            candidates.append(
                Candidate(
                    anchor=anchor,
                    rule_id=rule.id,
                    rule_order=rule.order,
                    variant_id=variant.id,
                    variant_order=variant.order,
                    figure=roles.get("figure"),
                    ground=roles.get("ground"),
                    event=roles.get("event"),
                    requirements=requirements,
                    evidence={
                        "match_id": f"{rule.id}#{variant.id}",
                        "tokens": list(token_ids),
                    },
                )
            )
        candidates.sort(key=_sort_key)
        return tuple(candidates)

    def all_candidates_for_anchor(
        self, doc: Doc, anchor: Anchor
    ) -> Iterable[tuple[RuleSpec, tuple[Candidate, ...]]]:
        for rule in self.rule_set.rules_for(self.backend):
            yield rule, self.candidates_for_rule(doc, rule.id, anchor_index=anchor.index)
