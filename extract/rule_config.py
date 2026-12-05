# encoding: utf8
"""外部 JSON5 规则、词表与分词修正配置。

本模块只做解析/校验/编译前的数据整理，不导入 NLP 模型。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import json5

import config
from extract.vocab_paths import resolve_vocab_path
from syntax_backend.types import LexicalToken, TaggedSentence, TokenizedSentence

ROLE_NAMES = ("figure", "ground", "event")
SPAN_MODES = ("head", "subtree", "filtered_subtree")
SUPPORTED_BACKENDS = ("stanza", "spacy")


class RuleConfigError(ValueError):
    """配置/规则非法；启动或当前批直接失败，不静默降级。"""


def _reject_constant(value: str) -> Any:
    raise RuleConfigError(f"配置中不允许 NaN/Infinity：{value}")


def _load_json5(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuleConfigError(f"无法读取配置文件 {path}：{exc}") from exc
    try:
        return json5.loads(
            text,
            allow_duplicate_keys=False,
            parse_constant=_reject_constant,
        )
    except RuleConfigError:
        raise
    except Exception as exc:  # noqa: BLE001 —— 统一转成配置错误，附路径
        raise RuleConfigError(f"解析 JSON5 失败 {path}：{exc}") from exc


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuleConfigError(f"{where} 必须是对象，实际是 {type(value).__name__}")
    return value


def _require_list(value: Any, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise RuleConfigError(f"{where} 必须是数组，实际是 {type(value).__name__}")
    return value


def _str_list(value: Any, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (list, tuple)):
        raise RuleConfigError(f"{where} 必须是字符串或字符串数组")
    result = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise RuleConfigError(f"{where} 的每一项必须是非空字符串")
        result.append(item)
    return tuple(result)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def _resolve_vocab(rule_path: Path, vocab_file: str) -> Path:
    base_dir = rule_path.parent
    try:
        return resolve_vocab_path(
            vocab_file,
            project_root=config._PROJECT_ROOT,
            base_dir=base_dir,
        )
    except FileNotFoundError as exc:
        raise RuleConfigError(f"规则 {rule_path} 引用的词表不存在：{vocab_file}") from exc


def _load_word_list(path: Path) -> tuple[str, ...]:
    value = _load_json5(path)
    if not isinstance(value, list):
        raise RuleConfigError(f"词表 {path} 必须是 JSON5 数组")
    words: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise RuleConfigError(f"词表 {path} 的每一项必须是非空字符串")
        words.append(item)
    return tuple(dict.fromkeys(words))


@dataclass(frozen=True)
class RoleSpec:
    node: str | None
    required: bool = True
    span_mode: str = "head"
    allow_deps: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "required": self.required,
            "span_mode": self.span_mode,
            "allow_deps": list(self.allow_deps),
        }


@dataclass(frozen=True)
class VariantSpec:
    id: str
    order: int
    pattern: tuple[dict[str, Any], ...]
    roles: dict[str, RoleSpec]


@dataclass(frozen=True)
class RuleSpec:
    id: str
    order: int
    variants: tuple[VariantSpec, ...]


@dataclass(frozen=True)
class AnchorSpec:
    vocab_file: str
    words: frozenset[str]
    upos: tuple[str, ...] = ()
    xpos: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuleSet:
    schema_version: str
    kind: str
    anchors: AnchorSpec
    backends: dict[str, tuple[RuleSpec, ...]]
    path: Path
    rule_hash: str
    referenced_paths: tuple[Path, ...] = ()

    def rules_for(self, backend: str) -> tuple[RuleSpec, ...]:
        try:
            return self.backends[backend]
        except KeyError:
            raise RuleConfigError(
                f"规则 {self.path} 没有为后端 {backend!r} 配置规则；"
                f"已配置：{sorted(self.backends)}"
            ) from None

    def to_hash_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "kind": self.kind,
            "anchors": {
                "vocab_file": self.anchors.vocab_file,
                "words": sorted(self.anchors.words),
                "upos": list(self.anchors.upos),
                "xpos": list(self.anchors.xpos),
            },
            "backends": {
                name: [
                    {
                        "id": rule.id,
                        "variants": [
                            {
                                "id": variant.id,
                                "pattern": list(variant.pattern),
                                "roles": {
                                    role: spec.as_dict()
                                    for role, spec in variant.roles.items()
                                },
                            }
                            for variant in rule.variants
                        ],
                    }
                    for rule in rules
                ]
                for name, rules in self.backends.items()
            },
        }


def _validate_role(
    name: str,
    value: Any,
    *,
    node_ids: set[str],
    kind: str,
    where: str,
) -> RoleSpec:
    if name not in ROLE_NAMES:
        raise RuleConfigError(f"{where} 的角色名非法：{name!r}；只允许 {ROLE_NAMES}")
    role = _require_mapping(value, f"{where}.roles.{name}")
    node = role.get("node")
    required = role.get("required", True)
    if not isinstance(required, bool):
        raise RuleConfigError(f"{where}.roles.{name}.required 必须是布尔值")
    if kind == "direction" and name == "figure" and not required:
        raise RuleConfigError(f"{where}.roles.figure 与 HowNet 必检政策冲突")
    if kind == "localization" and name in {"figure", "ground"} and not required:
        raise RuleConfigError(f"{where}.roles.{name} 与 HowNet 必检政策冲突")
    if node is None:
        if required:
            raise RuleConfigError(f"{where}.roles.{name} 使用 null node 时必须 required=false")
        return RoleSpec(node=None, required=False)
    if not isinstance(node, str) or not node:
        raise RuleConfigError(f"{where}.roles.{name}.node 必须是非空字符串或 null")
    if node not in node_ids:
        raise RuleConfigError(f"{where}.roles.{name}.node={node!r} 在 pattern 中不存在")
    span_mode = role.get("span_mode", "head")
    if span_mode not in SPAN_MODES:
        raise RuleConfigError(f"{where}.roles.{name}.span_mode 非法：{span_mode!r}")
    allow_deps = _str_list(role.get("allow_deps"), f"{where}.roles.{name}.allow_deps")
    if span_mode == "filtered_subtree" and not allow_deps:
        raise RuleConfigError(
            f"{where}.roles.{name} 使用 filtered_subtree 时必须提供 allow_deps"
        )
    if span_mode != "filtered_subtree" and allow_deps:
        raise RuleConfigError(
            f"{where}.roles.{name} 只有 filtered_subtree 才允许 allow_deps"
        )
    return RoleSpec(
        node=node,
        required=required,
        span_mode=span_mode,
        allow_deps=allow_deps,
    )


def load_rule_set(path: str | Path) -> RuleSet:
    """读取并严格校验一份 ``dependency_rules.json5``。"""
    rule_path = Path(path)
    data = _require_mapping(_load_json5(rule_path), str(rule_path))
    schema_version = data.get("schema_version")
    if schema_version != config.EXTRACT_SCHEMA_VERSION:
        raise RuleConfigError(
            f"{rule_path} 的 schema_version 必须是 {config.EXTRACT_SCHEMA_VERSION!r}，"
            f"实际是 {schema_version!r}"
        )
    kind = data.get("kind")
    if kind not in {"localization", "direction"}:
        raise RuleConfigError(f"{rule_path} 的 kind 必须是 localization/direction")

    anchors_raw = _require_mapping(data.get("anchors"), f"{rule_path}.anchors")
    vocab_file = anchors_raw.get("vocab_file")
    if not isinstance(vocab_file, str) or not vocab_file:
        raise RuleConfigError(f"{rule_path}.anchors.vocab_file 必须是非空字符串")
    vocab_path = _resolve_vocab(rule_path, vocab_file)
    anchors = AnchorSpec(
        vocab_file=vocab_file,
        words=frozenset(_load_word_list(vocab_path)),
        upos=_str_list(anchors_raw.get("upos"), f"{rule_path}.anchors.upos"),
        xpos=_str_list(anchors_raw.get("xpos"), f"{rule_path}.anchors.xpos"),
    )
    if not anchors.words:
        raise RuleConfigError(f"{rule_path} 的锚点词表为空：{vocab_path}")

    backends_raw = _require_mapping(data.get("backends"), f"{rule_path}.backends")
    if not backends_raw:
        raise RuleConfigError(f"{rule_path} 至少需要配置一个后端")
    backends: dict[str, tuple[RuleSpec, ...]] = {}
    for backend, backend_raw in backends_raw.items():
        if backend not in SUPPORTED_BACKENDS:
            raise RuleConfigError(f"{rule_path} 含未知后端：{backend!r}")
        backend_obj = _require_mapping(backend_raw, f"{rule_path}.backends.{backend}")
        rules_raw = _require_list(backend_obj.get("rules"), f"{rule_path}.backends.{backend}.rules")
        if not rules_raw:
            raise RuleConfigError(f"{rule_path}.backends.{backend}.rules 不能为空")
        seen_rules: set[str] = set()
        rules: list[RuleSpec] = []
        for rule_index, rule_raw in enumerate(rules_raw):
            rule_obj = _require_mapping(
                rule_raw, f"{rule_path}.backends.{backend}.rules[{rule_index}]"
            )
            rule_id = rule_obj.get("id")
            if not isinstance(rule_id, str) or not rule_id:
                raise RuleConfigError(f"{rule_path} 的规则缺少非空 id")
            if rule_id in seen_rules:
                raise RuleConfigError(f"{rule_path} 的规则 id 重复：{rule_id}")
            seen_rules.add(rule_id)
            variants_raw = _require_list(
                rule_obj.get("variants"),
                f"{rule_path}.backends.{backend}.rules[{rule_id}].variants",
            )
            if not variants_raw:
                raise RuleConfigError(f"规则 {rule_id} 至少需要一个 variant")
            seen_variants: set[str] = set()
            variants: list[VariantSpec] = []
            for variant_index, variant_raw in enumerate(variants_raw):
                where = f"{rule_path}.backends.{backend}.rules[{rule_id}].variants[{variant_index}]"
                variant_obj = _require_mapping(variant_raw, where)
                variant_id = variant_obj.get("id")
                if not isinstance(variant_id, str) or not variant_id:
                    raise RuleConfigError(f"{where} 缺少非空 id")
                if variant_id in seen_variants:
                    raise RuleConfigError(f"{where} variant id 重复：{variant_id}")
                seen_variants.add(variant_id)
                pattern_raw = _require_list(variant_obj.get("pattern"), f"{where}.pattern")
                if not pattern_raw:
                    raise RuleConfigError(f"{where}.pattern 不能为空")
                pattern: list[dict[str, Any]] = []
                node_ids: set[str] = set()
                anchor_count = 0
                for node_index, node_raw in enumerate(pattern_raw):
                    node = dict(_require_mapping(node_raw, f"{where}.pattern[{node_index}]"))
                    right_id = node.get("RIGHT_ID")
                    if not isinstance(right_id, str) or not right_id:
                        raise RuleConfigError(f"{where}.pattern[{node_index}] 缺少 RIGHT_ID")
                    if right_id in node_ids:
                        raise RuleConfigError(f"{where} pattern 的 RIGHT_ID 重复：{right_id}")
                    node_ids.add(right_id)
                    if right_id == "anchor":
                        anchor_count += 1
                    attrs = node.get("RIGHT_ATTRS", {})
                    if attrs is None:
                        attrs = {}
                    node["RIGHT_ATTRS"] = dict(_require_mapping(attrs, f"{where}.{right_id}.RIGHT_ATTRS"))
                    pattern.append(node)
                if anchor_count != 1:
                    raise RuleConfigError(
                        f"{where}.pattern 必须恰好有一个 RIGHT_ID='anchor'，实际 {anchor_count}"
                    )
                roles_raw = _require_mapping(variant_obj.get("roles"), f"{where}.roles")
                roles: dict[str, RoleSpec] = {}
                for role_name, role_value in roles_raw.items():
                    roles[role_name] = _validate_role(
                        role_name,
                        role_value,
                        node_ids=node_ids,
                        kind=kind,
                        where=where,
                    )
                if "figure" not in roles:
                    raise RuleConfigError(f"{where}.roles 必须声明 figure")
                if kind == "localization" and "ground" not in roles:
                    raise RuleConfigError(
                        f"{where}.roles 必须声明 ground；方位词的 figure/ground 都是 HowNet 必检项"
                    )
                variants.append(
                    VariantSpec(
                        id=variant_id,
                        order=variant_index,
                        pattern=tuple(pattern),
                        roles=roles,
                    )
                )
            rules.append(RuleSpec(id=rule_id, order=rule_index, variants=tuple(variants)))
        backends[backend] = tuple(rules)

    rule_set = RuleSet(
        schema_version=schema_version,
        kind=kind,
        anchors=anchors,
        backends=backends,
        path=rule_path,
        rule_hash="",
        referenced_paths=(vocab_path,),
    )
    payload = json.dumps(rule_set.to_hash_payload(), ensure_ascii=False, sort_keys=True)
    return RuleSet(
        schema_version=rule_set.schema_version,
        kind=rule_set.kind,
        anchors=rule_set.anchors,
        backends=rule_set.backends,
        path=rule_set.path,
        rule_hash=_sha256_text(payload + _file_sha256(vocab_path)),
        referenced_paths=rule_set.referenced_paths,
    )


# ---------------------------------------------------------------------------
# 分词修正配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SplitAction:
    source: str
    to: tuple[str, ...]
    backends: tuple[str, ...] = ()
    upos: tuple[str, ...] = ()
    xpos: tuple[str, ...] = ()


@dataclass(frozen=True)
class SuffixRule:
    suffix: str
    keep_prefix: bool = True
    backends: tuple[str, ...] = ()
    upos: tuple[str, ...] = ()
    xpos: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitConfig:
    enabled: bool
    exact_splits: tuple[SplitAction, ...]
    suffix_rules: tuple[SuffixRule, ...]
    protected_words: frozenset[str]
    suffix_exclude: frozenset[str]
    path: Path | None
    split_hash: str

    @classmethod
    def empty(cls) -> "SplitConfig":
        return cls(
            enabled=False,
            exact_splits=(),
            suffix_rules=(),
            protected_words=frozenset(),
            suffix_exclude=frozenset(),
            path=None,
            split_hash=_sha256_text("{}"),
        )


def _pos_conditions(value: dict[str, Any], where: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    upos = _str_list(value.get("upos"), f"{where}.upos")
    xpos = _str_list(value.get("xpos"), f"{where}.xpos")
    return upos, xpos


def load_split_config(path: str | Path | None) -> SplitConfig:
    """读取分词修正配置；路径为 None 时返回空配置。"""
    if path is None:
        return SplitConfig.empty()
    split_path = Path(path)
    data = _require_mapping(_load_json5(split_path), str(split_path))
    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise RuleConfigError(f"{split_path}.enabled 必须是布尔值")
    protected = frozenset(_str_list(data.get("protected_words"), f"{split_path}.protected_words"))
    suffix_exclude = frozenset(
        _str_list(data.get("suffix_exclude"), f"{split_path}.suffix_exclude")
    )

    actions: list[SplitAction] = []
    for index, raw in enumerate(
        _require_list(data.get("exact_splits", []), f"{split_path}.exact_splits")
    ):
        where = f"{split_path}.exact_splits[{index}]"
        obj = _require_mapping(raw, where)
        source = obj.get("source")
        if not isinstance(source, str) or not source:
            raise RuleConfigError(f"{where}.source 必须是非空字符串")
        to = _str_list(obj.get("to"), f"{where}.to")
        if len(to) < 2:
            raise RuleConfigError(f"{where}.to 至少需要两个非空片段")
        if "".join(to) != source:
            raise RuleConfigError(f"{where} 拆分前后字符不一致：{source!r} != {to!r}")
        if source in protected:
            raise RuleConfigError(f"{where} 与 protected_words 冲突：{source!r}")
        backends = _str_list(obj.get("backends"), f"{where}.backends")
        upos, xpos = _pos_conditions(obj, where)
        actions.append(
            SplitAction(source=source, to=to, backends=backends, upos=upos, xpos=xpos)
        )

    suffix_rules: list[SuffixRule] = []
    for index, raw in enumerate(
        _require_list(data.get("suffix_rules", []), f"{split_path}.suffix_rules")
    ):
        where = f"{split_path}.suffix_rules[{index}]"
        obj = _require_mapping(raw, where)
        suffix = obj.get("suffix")
        if not isinstance(suffix, str) or not suffix:
            raise RuleConfigError(f"{where}.suffix 必须是非空字符串")
        if suffix in suffix_exclude:
            raise RuleConfigError(f"{where}.suffix 出现在 suffix_exclude 中：{suffix!r}")
        keep_prefix = obj.get("keep_prefix", True)
        if not isinstance(keep_prefix, bool):
            raise RuleConfigError(f"{where}.keep_prefix 必须是布尔值")
        backends = _str_list(obj.get("backends"), f"{where}.backends")
        upos, xpos = _pos_conditions(obj, where)
        suffix_rules.append(
            SuffixRule(
                suffix=suffix,
                keep_prefix=keep_prefix,
                backends=backends,
                upos=upos,
                xpos=xpos,
            )
        )
    suffix_rules.sort(key=lambda rule: (-len(rule.suffix), rule.suffix))

    payload = {
        "enabled": enabled,
        "exact_splits": [
            {
                "source": action.source,
                "to": list(action.to),
                "backends": list(action.backends),
                "upos": list(action.upos),
                "xpos": list(action.xpos),
            }
            for action in actions
        ],
        "suffix_rules": [
            {
                "suffix": rule.suffix,
                "keep_prefix": rule.keep_prefix,
                "backends": list(rule.backends),
                "upos": list(rule.upos),
                "xpos": list(rule.xpos),
            }
            for rule in suffix_rules
        ],
        "protected_words": sorted(protected),
        "suffix_exclude": sorted(suffix_exclude),
    }
    split_hash = _sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return SplitConfig(
        enabled=enabled,
        exact_splits=tuple(actions),
        suffix_rules=tuple(suffix_rules),
        protected_words=protected,
        suffix_exclude=suffix_exclude,
        path=split_path,
        split_hash=split_hash,
    )


def referenced_inputs(path: str | Path) -> tuple[Path, ...]:
    """返回规则文件实际读取的全部输入路径（含引用词表）。"""
    rule_set = load_rule_set(path)
    return rule_set.referenced_paths


def _conditions_match(
    upos: tuple[str, ...], xpos: tuple[str, ...], actual_upos: str, actual_xpos: str
) -> bool:
    if upos and actual_upos not in upos:
        return False
    if xpos and actual_xpos not in xpos:
        return False
    return True


def _backend_match(backends: tuple[str, ...], backend: str) -> bool:
    return not backends or backend in backends


def apply_token_splits(
    tagged: TaggedSentence, cfg: SplitConfig, backend: str
) -> tuple[TokenizedSentence, bool]:
    """按外部配置修正分词；只改切分，不改字符序列。"""
    unit = tagged.unit
    if not cfg.enabled:
        return unit, False

    new_tokens: list[LexicalToken] = []
    changed = False
    for token, upos, xpos in zip(unit.tokens, tagged.upos, tagged.xpos):
        text = token.text
        if text in cfg.protected_words:
            new_tokens.append(token)
            continue
        action = next(
            (
                item
                for item in cfg.exact_splits
                if item.source == text
                and _backend_match(item.backends, backend)
                and _conditions_match(item.upos, item.xpos, upos, xpos)
            ),
            None,
        )
        pieces: tuple[str, ...] | None = None
        if action is not None:
            pieces = action.to
        else:
            for rule in cfg.suffix_rules:
                if (
                    len(rule.suffix) < len(text)
                    and text.endswith(rule.suffix)
                    and _backend_match(rule.backends, backend)
                    and _conditions_match(rule.upos, rule.xpos, upos, xpos)
                ):
                    prefix = text[: len(text) - len(rule.suffix)]
                    pieces = (prefix, rule.suffix) if rule.keep_prefix else (rule.suffix,)
                    break
        if not pieces:
            new_tokens.append(token)
            continue

        offset = token.start
        for piece in pieces:
            if not piece:
                raise RuleConfigError(f"拆分 {text!r} 得到空片段")
            new_tokens.append(LexicalToken(text=piece, start=offset, end=offset + len(piece)))
            offset += len(piece)
        if offset != token.end:
            raise RuleConfigError(f"拆分 {text!r} 后字符数不一致")
        changed = True

    if not changed:
        return unit, False
    return (
        TokenizedSentence(
            source=unit.source,
            text=unit.text,
            article_span=unit.article_span,
            tokens=tuple(new_tokens),
            sentence_no=unit.sentence_no,
        ),
        True,
    )
