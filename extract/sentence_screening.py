# encoding: utf8

"""语料构造阶段的 LLM 筛选：判断「这个句子 + 这个方位词/趋向动词」是否值得被提取。

分工：
    sentence_extract.py / entry_in_linux.py / entry_in_win.py
        规则筛选命中后调用本模块；命中记录在落盘前按批送模型筛选。
    sentence_screening.py（本文件）
        提示语映射、user message 拼装、结构化输出、并发与失败降级。

为什么按词类型分两份提示语：
    方位词（上/里/旁/东…）要看的是「是不是在说一处位置、是不是方位短语/处所成分」；
    趋向动词（上/下/进/出来…）要看的是「是不是真的表示位移方向，还是时体/结果/引申用法」。
    两类判据不同，所以正文分别放在
        system_prompt/extract/screen_localization.txt   （方位词）
        system_prompt/extract/screen_direction.txt      （趋向动词）
    里，由用户填写。两份模板都用两个共享判据占位符拼装：
        {{judgement_criteria}}  ← system_prompt/extract/judgement_criteria.txt（语法 + 空间自洽）
        {{spatial_criteria}}    ← config_files/<类型>/reality.txt（本类语料的空间判据片段）
    all_in_one 注入的是同两个文件，因此筛选、agent 与一次性调用不会各写一套判据。文件为空时本模块**不建模型、不发请求**，记录原样通过——这样默认行为
    与加筛选之前完全一致，填好提示语后自动生效。

输出的形式化：
    每个目标词一条判定：``{"index", "word", "extractable": True/False,
    "grammatical": True/False/None, "spatial_coherent": True/False/None,
    "reason", "grammar_reason", "spatial_reason", "source"}``；
    一条记录汇总在 ``record["screening"]`` 里：
        status       true = LLM 判真（进入判定工作流）
                     false = LLM 判假（落盘，但不进入判定）
                     error = LLM 调用/输出异常（落盘，不进入判定）
                     limit = 超出 LLM 发送上限、未判（落盘，不进入判定）
                     no_llm = 未使用 LLM 筛选（落盘，进入判定；旧语料也归入这一类）
        extractable  true/false 时给布尔值；error/limit/no_llm 时为 None
        verdicts     逐词判定明细。
    所有记录都会落盘；判定工作流按 ``screening_status`` 只取 true/no_llm。

与 agent 判定的关系：
    ``extractable`` / ``grammatical`` / ``spatial_coherent`` 是**同一份实现**给 agent 链路用的三项
    判定。``spatial_tools.pick_focus_words`` 会把本位置的 verdict 挂到关注词上（``screening``），
    ``RealityAgent`` 据此给 ``is_spatial_scene``，``SemanticAgent`` 据此给 ``grammar_ok`` /
    ``spatial_ok``，不再各自维护一套提示语与判据。旧语料没有 screening 时，两者才回退到
    ``build_item_content`` + 本模块的提示语（与筛选逐字同一实现）。

批量请求：
    一次 LLM 请求最多放入 ``config.SCREEN_BATCH_SIZE`` 条「句子 + 目标词」判定项，模型按
    ``item_id`` 返回同样数量、同样顺序无关的结果；单条的判据与逐条请求时完全一致。
    累计发送条数受 ``config.SCREEN_MAX_ITEMS`` 限制（<=0 不限）；达到上限后不再发新请求，
    未发送项按 ``source="limit"`` / ``extractable=None`` 保留，语料继续落盘。

并发与缓存：
    多个批请求由 ``screen_rows`` 用线程池并发；线程数由 ``--screen-workers`` /
    ``config.SCREEN_WORKERS`` 控制。``SCREEN_ADAPTIVE_BATCHING`` 开启时，请求数不足线程数
    的小批任务会均匀拆小，利用空闲并发；代价是请求数与重复提示词开销增加。
    相同 (句子, 词, 相关成分) 的判定按**单条**规范内容缓存
    （上限见 ``config.SCREEN_CACHE_MAX``），因此批组合方式不会影响缓存命中。模型请求的
    超时/重试沿用 agents.request_policy 与 retry.call_with_retry。
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

from pydantic import Field

from structured_schema import ClosedModel

import config
import utils
from corpus_metadata import SCREEN_PROMPT_FILES
from extract import screening_metrics
from pipeline_utils import prune_tree

SCREENING_TRUE = "true"
"""LLM 明确判为可提取"""
SCREENING_FALSE = "false"
"""LLM 明确判为不可提取（仍落盘，但不进入判定工作流）"""
SCREENING_ERROR = "error"
"""LLM 调用/输出异常（仍落盘，但不进入判定工作流）"""
SCREENING_LIMIT = "limit"
"""达到 LLM 发送条数上限、未送模型（仍落盘，但不进入判定工作流）"""
SCREENING_NO_LLM = "no_llm"
"""未使用 LLM 筛选（提示语为空、--no-llm-screen，或旧语料无 screening 字段）"""

SCREENING_STATUSES = frozenset(
    {SCREENING_TRUE, SCREENING_FALSE, SCREENING_ERROR, SCREENING_LIMIT, SCREENING_NO_LLM}
)
JUDGEMENT_SCREENING_STATUSES = frozenset({SCREENING_TRUE, SCREENING_NO_LLM})
"""判定工作流只接受这两类语料"""


def verdict_status(verdict: dict | None) -> str:
    """逐位置严格准入：空间义、语法、空间自洽均明确为真才通过。"""
    verdict = verdict or {}
    source = verdict.get("source")
    if source in (SCREENING_ERROR, SCREENING_LIMIT, SCREENING_NO_LLM):
        return source
    values = [verdict.get(key) for key in ("extractable", "grammatical", "spatial_coherent")]
    if any(value is False for value in values):
        return SCREENING_FALSE
    if all(value is True for value in values):
        return SCREENING_TRUE
    return SCREENING_ERROR


def verdict_passes(verdict: dict | None) -> bool:
    return verdict_status(verdict) == SCREENING_TRUE

_TARGET_PREFIXES: dict[str, tuple[str, ...] | None] = {
    # 与 word_sampler.CORPUS_SPECS 的口径一致：
    # 方位词取顶层规则自己的词表；趋向动词只取 direction_verb_ 前缀的规则词表，
    # 避免把 accompany_/cause_/manner_ 里的搭配动词（搬/带/送…）当成目标词。
    "方位词": None,
    "趋向动词": ("direction_verb_",),
}

_FAMILY_HINTS: tuple[tuple[str, str], ...] = (
    ("direction", "趋向动词"),
    ("趋向", "趋向动词"),
    ("local", "方位词"),
    ("location", "方位词"),
    ("方位", "方位词"),
)

_PROGRESS_LOCK = threading.Lock()
"""LLM 批次进度行的输出锁：多套规则、多个筛选线程同时完成批次时，保证整行不交错。

计时/计数仍在各线程内完成；锁只覆盖“累加完成数 + 打印这一行”这一小段，
不包住模型调用，因此不会把并发筛选串行化。
"""


class ExtractionVerdict(ClosedModel):
    """单条判定结果：空间可提取性、语法、空间自洽三项分开判（批处理里的每个 item 仍是这个形状）

    三项在**同一次调用**里给出，agent 链路直接读这份结果，不再各问一遍：
        extractable      这个句子里的这个待提取词是否表达了本类语料认定空间信息、是否值得提取
                         （即原筛选的 true/false，RealityAgent 用它当 is_spatial_scene）
        grammatical      语法是否通顺、语义是否完整（SemanticAgent 用它当 grammar_ok）
        spatial_coherent 句中的空间关系是否自洽（SemanticAgent 用它当 spatial_ok）
    后两项允许为 None：旧提示语/旧模型没给时按“未判出”处理，不默认成 true。
    """

    extractable: bool = Field(
        description="这个句子里的这个待提取词是否能够被提取：能提取为 true，不能为 false"
    )
    grammatical: bool | None = Field(
        default=None,
        description="该句语法是否通顺、语义是否完整：成分残缺、搭配不当、语序错乱、虚词误用、"
        "结构杂糅等为 false；这一项只看语法，与空间关系合不合理无关",
    )
    spatial_coherent: bool | None = Field(
        default=None,
        description="该句描述的空间关系、方向、位置、位移是否自洽：搭配矛盾、多个空间信息互相冲突"
        "（如“桌子外的咖啡杯”“她回头看着身前的男人”）为 false；这一项只看空间自洽，"
        "与句子是不是空间用法无关",
    )
    reason: str = Field(description="判断依据，需结合句子中该词的用法与前序步骤提取到的相关成分")
    grammar_reason: str = Field(default="", description="语法这一项的判断依据")
    spatial_reason: str = Field(default="", description="空间自洽这一项的判断依据")


class BatchExtractionItem(ExtractionVerdict):
    """批量结果中的一条：item_id 对应 user message 里“### 语料 <id>”的编号"""

    item_id: int = Field(
        description="输入里该条语料的 item_id，原样照抄；每个输入 item_id 恰好返回一条"
    )


class BatchExtractionVerdict(ClosedModel):
    """一次请求返回多条判定；条数与 item_id 必须和输入对得上"""

    results: list[BatchExtractionItem] = Field(
        description="逐条判定结果；每条输入语料一个 item，item_id 必须原样对应，不能漏项或重复"
    )


class ScreenItemBudget:
    """LLM 筛选的累计发送额度（多套规则共用一份）

    只在**首次发送**缓存未命中的判定项时扣减；缓存命中与失败重试不重复扣。
    ``max_items`` 为 None 表示不限。
    """

    def __init__(self, max_items: int | None = None):
        self.max_items = None if not max_items or int(max_items) <= 0 else int(max_items)
        self.sent = 0
        self._lock = threading.Lock()

    def reserve(self, count: int) -> int:
        """占 count 个名额，返回实际允许发送的数量（可能被剩余额度截短）"""
        count = max(0, int(count))
        with self._lock:
            if self.max_items is None:
                self.sent += count
                return count
            allowed = min(count, max(0, self.max_items - self.sent))
            self.sent += allowed
            return allowed

    def stats(self) -> dict:
        with self._lock:
            return {"max_items": self.max_items, "items_sent": self.sent}


def _positive_int_setting(value: Any, field: str) -> int:
    """校验模型配置里的 screen_batch_size / screen_workers。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} 必须是正整数，收到 {value!r}")
    return value


def classify_family(family: str) -> str | None:
    """按规则配置文件名判断词类型；判断不出返回 None（调用方可要求显式指定）

    ``family`` 是配置文件名去扩展名（sentenceFilters.FilterGenerator.family_name），
    默认两份配置分别是 ``localization_expressions`` 与 ``direction_expressions``。
    自定义文件名只要带 direction/趋向 或 local/location/方位 也能认出来。
    """
    name = str(family).lower()
    for marker, kind in _FAMILY_HINTS:
        if marker in name:
            return kind
    return None


def prompt_name(kind: str) -> str:
    try:
        return SCREEN_PROMPT_FILES[kind]
    except KeyError:
        raise ValueError(f"没有为词类型 {kind!r} 配置筛选提示语；可用：{'、'.join(SCREEN_PROMPT_FILES)}") from None


_CONFIG_DIRS = {"方位词": "localization", "趋向动词": "direction"}
"""词类型 -> config_files/ 下的目录名（只用于取 spatial 判据片段）"""


def prompt_path(kind: str) -> Path:
    """该类语料的筛选/判定提示语路径（agent 的 a 侧回退也读这一份）

    ``prompt_name`` 自带模块子目录（extract/，见 corpus_metadata.SCREEN_PROMPT_FILES），
    所以直接交给 utils.prompt_path 拼接即可。
    """
    return utils.prompt_path(prompt_name(kind))


def spatial_criteria_path(kind: str) -> Path:
    """该类语料的空间判据片段（config_files/<类型>/reality.txt）

    screen_<类型>.txt 与 reality/semantic 诊断 agent 共用这份空间判据；
    正式 pair/synonym/all_in_one 读取合格句对，不再注入判据或重新筛选。
    """
    directory = _CONFIG_DIRS.get(kind)
    if directory is None:
        raise ValueError(f"没有为词类型 {kind!r} 配置空间判据目录；可用：{'、'.join(_CONFIG_DIRS)}")
    return Path(config._PROJECT_ROOT) / "config_files" / directory / "reality.txt"


def load_system_prompt(kind: str) -> str:
    """读该类语料的共享提示语并渲染两个判据占位符；空文件返回空串

    占位符：
        ``{{judgement_criteria}}``  语法 + 空间自洽（system_prompt/extract/judgement_criteria.txt）
        ``{{spatial_criteria}}``    本类语料的空间判据片段（config_files/<类型>/reality.txt）
    两个占位符是“同一份正文只写一次”的落点：语料筛选与诊断回退读取同一份筛选模板。
    """
    template = utils.read_prompt_path(prompt_path(kind))
    if not template.strip():
        return ""
    return utils.render_prompt(
        template,
        {
            "judgement_criteria": utils.read_prompt("extract/judgement_criteria"),
            "spatial_criteria": utils.read_prompt_path(spatial_criteria_path(kind)),
        },
        source=f"{prompt_name(kind)}.txt",
    )


def build_item_content(
    kind: str,
    sentence: str,
    target: dict,
    *,
    tree: Any = None,
    filter_methods: Iterable[str] = (),
    grounding: Any = None,
    index_note: str | None = None,
) -> str:
    """单条「句子 + 目标词」的完整判据文本（筛选与 agent 回退共用这一处）

    ``index_note`` 用来改写「分词结果里的下标」那句：改写句是重新分词的，下标属于原句，
    这时传一句说明，不让模型拿旧下标去数改写句的 token。
    """
    word = (target or {}).get("word", "")
    index = (target or {}).get("index")
    related = json.dumps(tree if tree is not None else [], ensure_ascii=False, sort_keys=True)
    methods = "、".join(str(item) for item in filter_methods or ()) or "（无）"
    index_text = f"（分词结果里的下标 {index}）" if index_note is None else f"（{index_note}）"
    role_line = ""
    if isinstance(grounding, dict):
        # 只把与当前待提取词同下标的那一条整理结果交给模型，避免同句其他词的
        # 角色信息干扰判定（多目标句子里这一点尤其重要）。
        candidates = [
            candidate
            for candidate in grounding.get("candidates") or []
            if isinstance(candidate, dict) and candidate.get("index") == index
        ]
        if not candidates and grounding.get("index") == index:
            candidates = [grounding]
        if candidates:
            role_label = "前序步骤整理的空间角色"
            if index_note is not None:
                # b 侧（改写句）没有重新做三元组整理，a 侧标注只能当参考，不能当已确认事实。
                role_label += "（属于原句；改写后未重新验证）"
            role_line = (
                f"{role_label}（JSON；新语料使用 figure/ground/event，"
                f"旧语料兼容 target/reference/verb；趋向动词的 event 允许为空）："
                + json.dumps(candidates, ensure_ascii=False, sort_keys=True)
                + "\n"
            )
    return (
        f"本次语料类型：{kind}。\n"
        f"待提取的句子：{sentence}\n"
        f"待提取的词：{word}{index_text}\n"
        f"前序步骤命中的规则：{methods}\n"
        f"前序步骤提取出的匹配树（JSON，含该词及其修饰/搭配成分）：{related}\n"
        f"{role_line}"
        "请分别判断：grammatical（语法是否通顺、语义是否完整）、"
        "spatial_coherent（句中的空间关系是否自洽）、"
        "extractable（这个句子里的这个待提取词是否能够被提取）；"
        "只按结构化输出的字段作答，reason/grammar_reason/spatial_reason 说明各自依据。"
    )


def verdict_for_target(record: dict, index, word: str | None = None) -> dict | None:
    """从记录里取**本目标位置**的 screening 判定（没有就返回 None）

    只按 index（给了 word 时再核对词形）精确匹配，不回落：同一句里同一个词可能出现两次，
    拿另一个位置的判定当自己的会把 agent 闸门带偏。
    """
    block = record.get("screening")
    if not isinstance(block, dict):
        return None
    verdicts = block.get("verdicts")
    if not isinstance(verdicts, list):
        return None
    for verdict in verdicts:
        if not isinstance(verdict, dict):
            continue
        if verdict.get("index") != index:
            continue
        if word and verdict.get("word") and verdict.get("word") != word:
            continue
        return {
            "index": verdict.get("index"),
            "word": verdict.get("word"),
            "extractable": verdict.get("extractable"),
            "grammatical": verdict.get("grammatical"),
            "spatial_coherent": verdict.get("spatial_coherent"),
            "reason": verdict.get("reason") or "",
            "grammar_reason": verdict.get("grammar_reason") or "",
            "spatial_reason": verdict.get("spatial_reason") or "",
            "source": verdict.get("source") or "screening",
        }
    return None


def _sentence_text(record: dict) -> str:
    sentence = record.get("sentence")
    if isinstance(sentence, (list, tuple)):
        return "".join(str(token) for token in sentence)
    return str(sentence or "")


def screening_status(record: dict) -> str:
    """一条语料的筛选状态（五类之一），兼容没有 screening 的旧语料

    新记录以 ``screening.status`` 为准；旧记录（本轮改造前产出）没有 status，
    按 ``extractable`` 与 ``source`` 推导。只有**完全没有 screening 字段**的旧语料才视为
    no_llm；screening 存在但形状/状态无法识别时一律按 error，避免把元数据损坏的语料放进
    判定工作流。
    """
    if "screening" not in record:
        return SCREENING_NO_LLM
    block = record.get("screening")
    if not isinstance(block, dict):
        return SCREENING_ERROR
    if "status" in block:
        status = block.get("status")
        if isinstance(status, str) and status in SCREENING_STATUSES:
            return status
        return SCREENING_ERROR
    extractable = block.get("extractable")
    if extractable is True:
        return SCREENING_TRUE
    if extractable is False:
        return SCREENING_FALSE
    source = block.get("source")
    if source in ("no_llm", "unfilled_prompt"):
        return SCREENING_NO_LLM
    if source == "limit":
        return SCREENING_LIMIT
    if source in ("error", "no_target"):
        return SCREENING_ERROR
    return SCREENING_ERROR


def is_judgement_eligible(record: dict) -> bool:
    """判定工作流是否可以使用这条语料：只接受 true 与 no_llm"""
    return screening_status(record) in JUDGEMENT_SCREENING_STATUSES


def annotate_no_llm(
    rows: Iterable[dict],
    *,
    kind: str | None = None,
    reason: str = "未使用 LLM 筛选（--no-llm-screen、提示语为空或未提供筛选器）",
) -> list[dict]:
    """给未经过 LLM 的语料补上 no_llm 标注（原地修改并返回同一批对象）"""
    rows = list(rows)
    reason = reason or "未使用 LLM 筛选（--no-llm-screen、提示语为空或未提供筛选器）"
    for row in rows:
        row["screening"] = {
            "kind": kind,
            "source": "no_llm",
            "status": SCREENING_NO_LLM,
            "extractable": None,
            "verdicts": [],
            "reason": reason,
        }
    return rows


def _status_from_verdicts(verdicts: list[dict], aggregate: bool | None) -> str:
    """行级状态优先级：error > limit > true > false

    多目标句里只要有一个词的调用/输出出错，整条记录不进入判定工作流；有词因额度未判，
    同样不进入。true 与 false 混合时按 true 处理（false 的节点会被裁掉）。
    """
    sources = {verdict.get("source") for verdict in verdicts}
    if "error" in sources:
        return SCREENING_ERROR
    if "limit" in sources:
        return SCREENING_LIMIT
    if aggregate is True:
        return SCREENING_TRUE
    if aggregate is False:
        return SCREENING_FALSE
    return SCREENING_ERROR


def _target_nodes(record: dict, vocab: set[str]) -> list[dict]:
    """这条记录里真正被规则提取出来的目标词节点（口径见 word_sampler.target_nodes）"""
    try:
        # 延迟 import：入口模块的轻量测试会把 sentenceFilters 换成桩，顶层 import 会连带失败
        from extract import word_sampler

        return word_sampler.target_nodes(record, vocab)
    except Exception:  # noqa: BLE001 —— 单条记录形状异常只降级，不带走整批
        return []


def _prune_tree(tree: Iterable[dict], false_indices: set[int], keep_indices: set[int]) -> list[dict]:
    """把被明确判为不可提取的目标词从 match_tree 里摘掉

    实现已收归 pipeline_utils.prune_tree：两个 grounding 模块与本模块共用同一份递归语义。
    保留这个私有名作为薄包装，避免外部测试/旧调用方按名字导入时断掉。
    """
    return prune_tree(tree, false_indices, keep_indices)


class SentenceScreener:
    """一条规则族（一套筛选配置）对应的 LLM 筛选器。

    构造期只读提示语、推导目标词表；**不建模型**。提示语为空或 ``llm=False`` 时
    ``enabled`` 为 False，``screen_rows`` 原样返回输入，连模型配置都不会读。
    """

    def __init__(
        self,
        *,
        family: str,
        config_path: str,
        model_key: str,
        llm: bool = True,
        workers: int | None = None,
        batch_size: int | None = None,
        kind: str | None = None,
        budget: ScreenItemBudget | None = None,
        retry_policy_overrides: dict[str, Any] | None = None,
    ):
        self.family = family
        self.config_path = str(config_path)
        self.model_key = model_key
        self.llm = bool(llm)
        # 只覆盖显式给出的传输层策略项（目前补判入口用于 --max-retries）；
        # 其余 timeout/backoff 仍以模型配置为唯一真源。
        self._retry_policy_overrides = dict(retry_policy_overrides or {})
        # CLI 显式值 > 模型配置 screen_workers/screen_batch_size > config.py 全局默认。
        # 模型配置只在筛选器真正启用后才读，提示语为空时不会触发模型配置检查。
        self._explicit_workers = workers is not None
        self._explicit_batch_size = batch_size is not None
        self.workers = max(1, int(config.SCREEN_WORKERS if workers is None else workers))
        self.batch_size = max(1, int(config.SCREEN_BATCH_SIZE if batch_size is None else batch_size))
        self.adaptive_batching = bool(config.SCREEN_ADAPTIVE_BATCHING)
        self.budget = budget if budget is not None else ScreenItemBudget(config.SCREEN_MAX_ITEMS)
        self.kind = kind or classify_family(family)
        self.prompt_path: Path | None = None
        self.system_prompt = ""
        self._vocab: set[str] = set()
        self._agent = None
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self._cache_lock = threading.Lock()
        self._schedule_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._usage_local = threading.local()
        self._latencies = screening_metrics.LatencyTracker()
        self._wall_started: float | None = None
        self._wall_finished: float | None = None
        self._stats = {
            "records": 0,
            "targets": 0,
            "extractable": 0,
            "not_extractable": 0,
            "failed": 0,
            "true_records": 0,
            "false_records": 0,
            "error_records": 0,
            "limit_records": 0,
            "no_llm_records": 0,
            "cache_hits": 0,
            "requests": 0,
            "batches": 0,
            "items_sent": 0,
            "limit_skipped": 0,
            "invalid_items": 0,
            "failed_requests": 0,
            "invalid_batches": 0,
            "error_items": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "usage_reported_requests": 0,
            "usage_missing_requests": 0,
            "output_usage_reported_requests": 0,
            "output_usage_missing_requests": 0,
        }
        self._limit_warned = False
        self._disabled_reason = ""

        if not self.llm:
            self._disabled_reason = "未启用 LLM 筛选（--no-llm-screen）"
            return
        if self.kind is None:
            self._disabled_reason = (
                f"无法从规则配置名 {family!r} 判断词类型（方位词/趋向动词），LLM 筛选已跳过；"
                "请用 --screen-kind 指定"
            )
            return

        name = prompt_name(self.kind)
        self.prompt_path = utils.prompt_path(name)
        self.system_prompt = load_system_prompt(self.kind)
        if not self.system_prompt.strip():
            self._disabled_reason = f"提示语尚未填写：{self.prompt_path}，LLM 筛选已跳过"
            return

        try:
            # 延迟 import 的理由同 _target_nodes：提示语为空时本模块不该拖入 sentenceFilters/torch
            from extract import word_sampler

            self._vocab = word_sampler.derive_vocab(self.config_path, _TARGET_PREFIXES[self.kind])[0]
        except Exception as exc:  # noqa: BLE001 —— 提示语填了但词表推不出来：说清原因后跳过，不阻断语料构造
            self._disabled_reason = f"无法从 {self.config_path} 推导目标词表：{exc!r}，LLM 筛选已跳过"
            return
        if not self._vocab:
            self._disabled_reason = f"从 {self.config_path} 推导出的目标词表为空，LLM 筛选已跳过"
            return
        self._apply_model_screen_overrides()

    def _apply_model_screen_overrides(self) -> None:
        """读取模型条目里的批处理覆盖项（CLI 已显式给出的不覆盖）。

        远程/本地模型都适用；不按 provider 猜，因为本地 vLLM 也常写 provider=openai。
        写错时在启动期报错，不把一次无效调参留到跑批中段。
        """
        if self._explicit_workers and self._explicit_batch_size:
            return
        import agents as agent_factory

        cfg = agent_factory.load_model_config(self.model_key)
        if not self._explicit_workers and "screen_workers" in cfg:
            self.workers = _positive_int_setting(
                cfg["screen_workers"], f"模型 {self.model_key!r} 的 screen_workers"
            )
        if not self._explicit_batch_size and "screen_batch_size" in cfg:
            self.batch_size = _positive_int_setting(
                cfg["screen_batch_size"], f"模型 {self.model_key!r} 的 screen_batch_size"
            )

    @property
    def enabled(self) -> bool:
        return self.llm and self.kind is not None and bool(self.system_prompt.strip()) and bool(self._vocab)

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    def describe(self) -> str:
        if self.enabled:
            limit = self.budget.max_items if self.budget.max_items is not None else "不限"
            return (
                f"{self.family}（{self.kind}）：LLM 筛选已启用，提示语 {self.prompt_path}，"
                f"{self.workers} 线程，每批最多 {self.batch_size} 条，"
                f"{'自适应小批并发' if self.adaptive_batching else '固定组批'}，累计上限 {limit}"
            )
        return f"{self.family}：{self._disabled_reason}"

    # -- 模型 --------------------------------------------------------------
    def _model(self):
        if self._agent is None:
            with self._lock:
                if self._agent is None:
                    # 延迟 import：提示语为空时连 langchain 都不需要加载
                    from langchain.agents.structured_output import ToolStrategy

                    import agents as agent_factory

                    self._retry_policy = agent_factory.request_policy(self.model_key)
                    if self._retry_policy_overrides:
                        self._retry_policy = {
                            **self._retry_policy,
                            **self._retry_policy_overrides,
                        }
                    self._agent = agent_factory.get_agent(
                        self.model_key,
                        [],
                        self.system_prompt,
                        response_format=ToolStrategy(BatchExtractionVerdict),
                    )
        return self._agent

    def warm(self) -> None:
        """提示语已填时提前建模型，让配置错误在启动时暴露"""
        if self.enabled:
            self._model()

    def _item_content(
        self,
        sentence: str,
        target: dict,
        tree: Any,
        filter_methods: list[str],
        grounding: Any = None,
    ) -> str:
        """单条「句子 + 目标词」的完整判据文本（同时用作缓存键，与批组合无关）"""
        return build_item_content(
            self.kind,
            sentence,
            target,
            tree=tree,
            filter_methods=filter_methods,
            grounding=grounding,
        )

    def _content_batch(self, tasks: list[tuple[int, str, dict, Any, list[str], Any]]) -> str:
        """把多条判定项拼成一次请求；每条用 item_id 标注，便于按 id 映射结果"""
        lines = [
            f"本次语料类型：{self.kind}。",
            f"本次共 {len(tasks)} 条待判断语料。每条只判断自己的“待提取的词”，相互独立。",
            "返回结果必须为每条输入各一条：item_id 原样照抄，不能漏项、重复或新增 id。",
        ]
        for item_id, (_, sentence, target, tree, methods, grounding) in enumerate(tasks):
            lines.append("")
            lines.append(f"### 语料 {item_id}（item_id={item_id}）")
            lines.append(self._item_content(sentence, target, tree, methods, grounding))
        lines.append("")
        lines.append(
            "请把上述每条语料的判断结果放进 results：每个 item_id 恰好一条；"
            "extractable、grammatical、spatial_coherent 都要给布尔值，"
            "reason / grammar_reason / spatial_reason 分别说明依据。"
        )
        return "\n".join(lines)

    def _task_key(self, task: tuple[int, str, dict, Any, list[str], Any]) -> str:
        """单条判定的缓存键：不含 batch 编号，批组合变化不会降低命中率"""
        _, sentence, target, tree, methods, grounding = task
        return self._item_content(sentence, target, tree, methods, grounding)

    def _invoke(self, content: str):
        import agents as agent_factory

        agent = self._model()
        attempt_usages: list[dict[str, int]] = []

        def invoke_once():
            result = agent.invoke({"messages": [{"role": "user", "content": content}]})
            # 在检查 structured_response 之前先记账：结构非法但模型确实产出了 token，
            # 这些 token 也必须计入输出吞吐。threading.local 避免并发批之间互相覆盖。
            # 指标提取是附属逻辑，形状异常时不能把一次有效响应判成失败。
            try:
                usage = screening_metrics.usage_from_result(result)
            except Exception:  # noqa: BLE001 —— usage 字段形状不合法时按 missing 处理
                usage = None
            if usage:
                attempt_usages.append(usage)
            return result

        try:
            result = agent_factory.call_with_retry(
                invoke_once,
                policy=self._retry_policy,
            )
        finally:
            # 重试时每次尝试都可能消耗 token；合并所有已返回尝试的 usage，而不是
            # 只保留最后一次。若最后一次在返回前抛错，这里仍会保留此前尝试的用量。
            self._usage_local.last_usage = screening_metrics.merge_usage(*attempt_usages)
        verdict = result.get("structured_response")
        if verdict is None:
            raise RuntimeError("模型没有返回结构化筛选结果（structured_response 为空）")
        return verdict

    def _record_request_locked(self, elapsed_s: float, usage: dict[str, int] | None, *, failed: bool) -> None:
        """记录一次逻辑请求的延迟与 token；调用方必须持有 _stats_lock。"""
        self._latencies.add(elapsed_s)
        if failed:
            self._stats["failed_requests"] += 1
        if usage is None:
            self._stats["usage_missing_requests"] += 1
            self._stats["output_usage_missing_requests"] += 1
            return
        self._stats["usage_reported_requests"] += 1
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = usage.get(key)
            if value is not None:
                self._stats[key] += int(value)
        if usage.get("completion_tokens") is None:
            self._stats["output_usage_missing_requests"] += 1
        else:
            self._stats["output_usage_reported_requests"] += 1

    def _ask_batch(self, tasks: list[tuple[int, str, dict, Any, list[str], Any]]) -> list[dict]:
        """发一次批量请求，按 item_id 映射回每条任务；缺项/重复/越界按 error 记

        同时记录本次逻辑请求的 elapsed_s 和 token usage。计时范围包含重试、退避和
        结构化结果解析；失败请求也进入延迟分布。
        """
        started = time.perf_counter()
        self._usage_local.last_usage = None
        try:
            verdict: BatchExtractionVerdict = self._invoke(self._content_batch(tasks))
            items = list(verdict.results)
        except Exception as exc:  # noqa: BLE001 —— 整批失败不带走语料，逐条保留落盘、不进入判定
            elapsed = time.perf_counter() - started
            usage = getattr(self._usage_local, "last_usage", None)
            with self._stats_lock:
                self._stats["failed"] += len(tasks)
                self._stats["error_items"] += len(tasks)
                self._record_request_locked(elapsed, usage, failed=True)
            return [
                {"extractable": None, "reason": f"调用失败：{exc!r}", "source": "error"}
                for _ in tasks
            ]

        usage = getattr(self._usage_local, "last_usage", None)
        by_id: dict[int, dict] = {}
        invalid = 0
        for item in items:
            item_id = item.item_id
            if not isinstance(item_id, int) or isinstance(item_id, bool) or not 0 <= item_id < len(tasks) or item_id in by_id:
                invalid += 1
                continue
            by_id[item_id] = {
                "extractable": bool(item.extractable),
                "grammatical": item.grammatical,
                "spatial_coherent": item.spatial_coherent,
                "reason": item.reason,
                "grammar_reason": item.grammar_reason,
                "spatial_reason": item.spatial_reason,
                "source": "llm",
            }
            if item.grammatical is None or item.spatial_coherent is None:
                by_id[item_id]["source"] = "error"
                by_id[item_id]["reason"] = "模型未完整给出语法和空间自洽判定；" + item.reason

        missing = [item_id for item_id in range(len(tasks)) if item_id not in by_id]
        # 延迟包含响应解析与 item_id 校验；失败/非法批也进入分布。
        elapsed = time.perf_counter() - started
        if invalid or missing:
            # 重复/越界/缺项都说明这份批量响应不可信：整批转 error、保留落盘、不进入判定，
            # 不能拿“第一个重复 id”的结果去丢弃语料，也不能把可疑结果写进缓存。
            with self._stats_lock:
                self._stats["invalid_items"] += invalid + len(missing)
                self._stats["invalid_batches"] += 1
                self._stats["error_items"] += len(tasks)
                # 非法批不重复计入 failed_requests：request_failure_rate 会把
                # failed_requests 与 invalid_batches 相加，两者口径分开。
                self._record_request_locked(elapsed, usage, failed=False)
            detail = []
            if invalid:
                detail.append(f"重复/越界 item_id {invalid} 条")
            if missing:
                detail.append(f"缺少 item_id {missing}")
            reason = "批量响应不完整（" + "；".join(detail) + "），整批保留落盘、不进入判定"
            return [{"extractable": None, "reason": reason, "source": "error"} for _ in tasks]

        incomplete = sum(1 for value in by_id.values() if value.get("source") == "error")
        with self._stats_lock:
            if incomplete:
                self._stats["error_items"] += incomplete
            self._record_request_locked(elapsed, usage, failed=False)
        return [by_id[item_id] for item_id in range(len(tasks))]

    def _cache_get(self, key: str) -> dict | None:
        with self._cache_lock:
            hit = self._cache.get(key)
        return dict(hit) if hit is not None else None

    def _cache_put(self, key: str, result: dict) -> None:
        if result.get("source") != "llm":
            return
        limit = max(1, int(config.SCREEN_CACHE_MAX))
        with self._cache_lock:
            if len(self._cache) >= limit:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = dict(result)

    def _resolve_tasks(self, tasks: list[tuple[int, str, dict, Any, list[str], Any]]) -> list[dict]:
        """查缓存 → 预占发送额度 → 组批并发请求 → 按任务顺序还原结果

        额度在**请求发出前**按批占用，且多套规则共用一份（见 ScreenItemBudget），
        因此并发时也不会超过 config.SCREEN_MAX_ITEMS。
        """
        if not tasks:
            return []
        with self._schedule_lock:
            keys = [self._task_key(task) for task in tasks]
            first_task: dict[str, tuple[int, str, dict, Any, list[str], Any]] = {}
            pending: list[str] = []
            resolved: dict[str, dict] = {}
            for key, task in zip(keys, tasks):
                if key in first_task:
                    continue
                first_task[key] = task
                hit = self._cache_get(key)
                if hit is not None:
                    resolved[key] = hit
                else:
                    pending.append(key)

            cache_hits = sum(1 for key in keys if key in resolved)
            if cache_hits:
                with self._stats_lock:
                    self._stats["cache_hits"] += cache_hits

            allowed_count = self.budget.reserve(len(pending))
            allowed = pending[:allowed_count]
            skipped = pending[allowed_count:]
            if allowed:
                with self._stats_lock:
                    self._stats["items_sent"] += len(allowed)
            if skipped:
                with self._stats_lock:
                    self._stats["limit_skipped"] += len(skipped)
                if not self._limit_warned:
                    self._limit_warned = True
                    print(
                        f"[LLM 筛选] {self.family}：累计发送已达上限 "
                        f"{self.budget.max_items} 条，后续语料不再送 LLM，保留落盘、不进入判定"
                    )

            batches = [allowed[start : start + self.batch_size] for start in range(0, len(allowed), self.batch_size)]
            if self.adaptive_batching and 0 < len(batches) < self.workers:
                # 一轮请求不足时，固定组批会让部分线程空闲，等待少数长请求。
                # 仅在此时均匀拆成一轮非空请求；充足请求保留原分组，避免放大请求开销。
                # allowed 已完成去重/缓存/额度处理，分组不改变发送条数与任务顺序。
                batch_count = min(self.workers, len(allowed))
                size, extra = divmod(len(allowed), batch_count)
                batches = []
                start = 0
                for index in range(batch_count):
                    end = start + size + (index < extra)
                    batches.append(allowed[start:end])
                    start = end
            if batches:
                if self._wall_started is None:
                    self._wall_started = time.perf_counter()
                # 新一轮请求开始后，上一次的结束时间不再代表当前墙钟；清空后
                # 实时 stats() 会用 now 作为终点，避免 requests/s 被算高。
                self._wall_finished = None
                with self._stats_lock:
                    self._stats["requests"] += len(batches)
                    self._stats["batches"] += len(batches)
                batch_inputs = [[first_task[key] for key in batch_keys] for batch_keys in batches]
                total_batches = len(batch_inputs)
                total_items = sum(len(batch) for batch in batch_inputs)
                progress = {"done_batches": 0, "done_items": 0}

                def ask_with_progress(batch_tasks: list[tuple[int, str, dict, Any, list[str], Any]]) -> list[dict]:
                    """跑完一批后打印进度，再原样返回结果

                    进度行只读计数、不改 verdict/缓存/预算；即使 stdout 被关闭、管道断开，
                    或日志流由自定义对象接管后抛出普通异常，也吞掉输出异常，避免日志故障
                    反过来中断筛选。线程池的 map 按输入顺序返回结果，但本包装函数在工作
                    线程里完成一批就打印一批，因此慢批次不会拖住其他已完成批次的可见性。
                    """
                    results = self._ask_batch(batch_tasks)
                    with _PROGRESS_LOCK:
                        progress["done_batches"] += 1
                        progress["done_items"] += len(batch_tasks)
                        with self._stats_lock:
                            items_sent = self._stats["items_sent"]
                            cache_hits_total = self._stats["cache_hits"]
                        try:
                            print(
                                f"[LLM 筛选] {self.family}：批次完成 "
                                f"{progress['done_batches']}/{total_batches}，"
                                f"本轮完成 {progress['done_items']}/{total_items} 条，"
                                f"累计送判（已预占） {items_sent} 条，"
                                f"累计缓存命中 {cache_hits_total} 条",
                                flush=True,
                            )
                        except Exception:  # noqa: BLE001 —— 进度输出是附属产物，不能反过来
                            # 影响筛选结果：管道断开、stdout 已关闭、或被日志适配器接管后抛出
                            # 的普通异常都在这里止住；KeyboardInterrupt/SystemExit 仍会传播。
                            # 下一批仍会尝试打印。
                            pass
                    return results

                with ThreadPoolExecutor(max_workers=min(self.workers, len(batch_inputs))) as pool:
                    batch_results = list(pool.map(ask_with_progress, batch_inputs))
                self._wall_finished = time.perf_counter()
                for batch_keys, results in zip(batches, batch_results):
                    for key, result in zip(batch_keys, results):
                        resolved[key] = result
                        self._cache_put(key, result)

            if skipped:
                limit_result = {
                    "extractable": None,
                    "reason": (
                        f"已达 LLM 筛选发送上限 {self.budget.max_items} 条，本条未送模型；"
                        "保留落盘、不进入判定"
                    ),
                    "source": "limit",
                }
                for key in skipped:
                    resolved[key] = dict(limit_result)

            return [resolved[key] for key in keys]

    def _note_record_status(self, status: str) -> None:
        key = {
            SCREENING_TRUE: "true_records",
            SCREENING_FALSE: "false_records",
            SCREENING_ERROR: "error_records",
            SCREENING_LIMIT: "limit_records",
            SCREENING_NO_LLM: "no_llm_records",
        }.get(status)
        if key:
            with self._stats_lock:
                self._stats[key] += 1

    # -- 对外 --------------------------------------------------------------
    def screen_items(self, items: list[dict]) -> list[dict]:
        """筛选已明确定位的句子/词/三元组，替换阶段也复用同一批处理、缓存与预算。

        不再按原始词表找目标：规则允许换入词表之外的词形，但仍需检查该替换词。
        """
        if not items:
            return []
        if not self.enabled:
            return [
                {"index": item["target"].get("index"), "word": item["target"].get("word"),
                 "extractable": None, "grammatical": None, "spatial_coherent": None,
                 "source": "no_llm", "reason": self.disabled_reason}
                for item in items
            ]
        tasks = [
            (i, item["sentence"], item["target"], item.get("tree") or [],
             item.get("filter_methods") or [], item.get("grounding"))
            for i, item in enumerate(items)
        ]
        return [
            {"index": item["target"].get("index"), "word": item["target"].get("word"), **result}
            for item, result in zip(items, self._resolve_tasks(tasks))
        ]

    def _finalize_record(self, row: dict, verdicts: list[dict]) -> str:
        """按逐词结果重算一条记录的行级状态，并在 true 时裁掉 false 节点。

        ``screen_rows`` 与 ``rescreen_rows`` 共用这一处，避免补判入口和主流程对
        source/status/extractable 的口径分叉。
        """
        true_indices = {v["index"] for v in verdicts if verdict_passes(v)}
        false_indices = {v["index"] for v in verdicts if verdict_status(v) == SCREENING_FALSE}
        # 判不出来（调用失败）保留落盘、不进入判定；裁剪 false 父节点时要把它当作要保留的
        # 后代，不能因为父节点被删就把它一起带走。
        unknown_indices = {v["index"] for v in verdicts if verdict_status(v) not in (SCREENING_TRUE, SCREENING_FALSE)}
        sources = {v.get("source") for v in verdicts}
        if sources == {"llm"}:
            source = "llm"
        elif "llm" in sources:
            source = "mixed"
        else:
            source = next(iter(sources), "error")
        aggregate = True if true_indices else False if false_indices and len(false_indices) == len(verdicts) else None
        status = _status_from_verdicts(verdicts, aggregate)
        row["screening"] = {
            "kind": self.kind,
            "source": source,
            "status": status,
            "extractable": aggregate if status in (SCREENING_TRUE, SCREENING_FALSE) else None,
            "verdicts": verdicts,
        }
        # 只有可判定为 true 的记录才需要裁掉其中被判 false 的词；false/error/limit
        # 整条已不会进入判定工作流，保留原始 match_tree 便于复核。
        if status == SCREENING_TRUE and false_indices:
            row["match_tree"] = _prune_tree(
                row.get("match_tree") or [], false_indices, true_indices | unknown_indices
            )
            try:
                from extract import direction_grounding
                from extract import localization_grounding

                # 两类语料各有一个前序整理块；不存在的块会被模块内的形状检查直接跳过。
                localization_grounding.prune_candidates(
                    row, false_indices, true_indices | unknown_indices
                )
                direction_grounding.prune_candidates(
                    row, false_indices, true_indices | unknown_indices
                )
            except Exception as exc:  # noqa: BLE001 —— 整理块缺失/形状异常不影响筛选主流程，
                # 但不能静默：树已按 false 裁过、grounding 没裁会留下两边不一致的证据。
                # 记到该条 screening 块里，事后可查，且不打断整批筛选。
                row["screening"]["prune_error"] = repr(exc)
        self._note_record_status(status)
        return status

    def screen_rows(self, rows: list[dict]) -> list[dict]:
        """对一批命中记录逐词筛选，返回**与输入等长**的记录（false 也保留）

        提示语为空/未启用时给每条补 no_llm 标注后原样返回；启用时每条记录新增
        ``screening.status``（true/false/error/limit/no_llm），供落盘与判定工作流准入。
        """
        if not rows:
            return rows
        if not self.enabled:
            with self._stats_lock:
                self._stats["records"] += len(rows)
            annotate_no_llm(rows, kind=self.kind, reason=self._disabled_reason or None)
            for _ in rows:
                self._note_record_status(SCREENING_NO_LLM)
            return rows
        with self._stats_lock:
            self._stats["records"] += len(rows)

        tasks: list[tuple[int, str, dict, Any, list[str], Any]] = []
        for row_index, row in enumerate(rows):
            sentence = _sentence_text(row)
            tree = row.get("match_tree") or []
            methods = list(row.get("filter_methods") or [])
            # 两类语料各有一个前序整理块；本行只带本类型的那一块。
            grounding = row.get("direction_grounding") or row.get("localization_grounding")
            targets = _target_nodes(row, self._vocab)
            if not targets:
                row["screening"] = {
                    "kind": self.kind,
                    "source": "no_target",
                    "status": SCREENING_ERROR,
                    "extractable": None,
                    "verdicts": [],
                    "reason": "前序步骤没有提取到属于本词表的目标词，未送 LLM",
                }
                self._note_record_status(SCREENING_ERROR)
                continue
            for target in targets:
                tasks.append((row_index, sentence, target, tree, methods, grounding))

        with self._stats_lock:
            self._stats["targets"] += len(tasks)

        results = self._resolve_tasks(tasks)
        by_row: dict[int, list[dict]] = {}
        for task, result in zip(tasks, results):
            row_index, _, target, _, _, _ = task
            verdict = {
                "index": target.get("index"),
                "word": target.get("word"),
                **result,
            }
            by_row.setdefault(row_index, []).append(verdict)
            with self._stats_lock:
                if verdict_passes(verdict):
                    self._stats["extractable"] += 1
                elif verdict_status(verdict) == SCREENING_FALSE:
                    self._stats["not_extractable"] += 1

        kept: list[dict] = []
        for row_index, row in enumerate(rows):
            verdicts = by_row.get(row_index)
            if not verdicts:
                # 没有目标词（或这一行没进任务）：保留，避免因取词失败丢语料
                kept.append(row)
                continue
            self._finalize_record(row, verdicts)
            kept.append(row)
        return kept

    def rescreen_rows(
        self,
        rows: list[dict],
        retry_verdict: Callable[[dict], bool],
    ) -> tuple[list[dict], dict[str, int]]:
        """只重判 ``retry_verdict`` 选中的已有 verdict，并重算整行状态。

        与 ``screen_rows`` 的区别：
        - 目标不是从 match_tree 重新推导全部目标词，而是**逐条复用原 verdict 的
          index/word**；因此 mixed 记录里已经成功的 llm verdict 不会被重跑；
        - 未选中的 verdict 原样保留；
        - 只对真正重判过的行调用 ``_finalize_record``，其余行不动。

        该入口只供显式补判程序使用；筛选器未启用时直接报错，避免把未判记录
        静默降级成 no_llm。
        """
        if not self.enabled:
            raise RuntimeError(f"筛选器未启用，不能补判：{self.disabled_reason or '未知原因'}")
        if not rows:
            return rows, {
                "rows_rescreened": 0,
                "verdicts_retried": 0,
                "verdicts_updated": 0,
                "unmappable_verdicts": 0,
            }

        with self._stats_lock:
            self._stats["records"] += len(rows)

        tasks: list[tuple[int, str, dict, Any, list[str], Any]] = []
        slots: list[tuple[int, int]] = []
        retried_rows: set[int] = set()
        unmappable = 0
        for row_index, row in enumerate(rows):
            block = row.get("screening")
            if not isinstance(block, dict):
                continue
            verdicts = block.get("verdicts")
            if not isinstance(verdicts, list):
                continue
            sentence = _sentence_text(row)
            tree = row.get("match_tree") or []
            methods = list(row.get("filter_methods") or [])
            grounding = row.get("direction_grounding") or row.get("localization_grounding")
            for verdict_index, verdict in enumerate(verdicts):
                if not isinstance(verdict, dict) or not retry_verdict(verdict):
                    continue
                index = verdict.get("index")
                word = verdict.get("word")
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or not isinstance(word, str)
                    or not word
                ):
                    unmappable += 1
                    continue
                tasks.append(
                    (
                        len(tasks),
                        sentence,
                        {"index": index, "word": word},
                        tree,
                        methods,
                        grounding,
                    )
                )
                slots.append((row_index, verdict_index))
                retried_rows.add(row_index)

        with self._stats_lock:
            self._stats["targets"] += len(tasks)

        results = self._resolve_tasks(tasks)
        updated = 0
        for (row_index, verdict_index), result in zip(slots, results):
            verdicts = rows[row_index]["screening"]["verdicts"]
            old = verdicts[verdict_index]
            history = old.get("retry_history")
            if not isinstance(history, list):
                history = []
            if result.get("source") == "llm":
                new_verdict = {
                    "index": old.get("index"),
                    "word": old.get("word"),
                    **result,
                }
                if history:
                    new_verdict["retry_history"] = history
                verdicts[verdict_index] = new_verdict
                updated += 1
            else:
                # 重试再次失败时保留原来的目标错误 verdict，不把原错误身份
                # 覆盖成 timeout/5xx，否则下一次补判就再也选不到这条记录。
                history.append(
                    {
                        "source": result.get("source"),
                        "reason": result.get("reason") or "",
                        "extractable": result.get("extractable"),
                        "grammatical": result.get("grammatical"),
                        "spatial_coherent": result.get("spatial_coherent"),
                    }
                )
                old["retry_history"] = history
                new_verdict = old
            with self._stats_lock:
                if verdict_passes(new_verdict):
                    self._stats["extractable"] += 1
                elif verdict_status(new_verdict) == SCREENING_FALSE:
                    self._stats["not_extractable"] += 1

        for row_index in sorted(retried_rows):
            self._finalize_record(
                rows[row_index], rows[row_index]["screening"]["verdicts"]
            )

        return rows, {
            "rows_rescreened": len(retried_rows),
            "verdicts_retried": len(tasks),
            "verdicts_updated": updated,
            "unmappable_verdicts": unmappable,
        }

    def stats(self) -> dict:
        with self._stats_lock:
            stats = dict(self._stats)
            latency = self._latencies.summary()
            started = self._wall_started
            if started is None:
                wall_seconds = 0.0
            else:
                finished = self._wall_finished if self._wall_finished is not None else time.perf_counter()
                wall_seconds = max(0.0, finished - started)

        requests = int(stats.get("requests", 0))
        failed_requests = int(stats.get("failed_requests", 0))
        invalid_batches = int(stats.get("invalid_batches", 0))
        error_items = int(stats.get("error_items", 0))
        items_sent = int(stats.get("items_sent", 0))
        reported = int(stats.get("usage_reported_requests", 0))
        missing = int(stats.get("usage_missing_requests", 0))
        output_reported = int(stats.get("output_usage_reported_requests", 0))
        output_missing = int(stats.get("output_usage_missing_requests", 0))
        completion_tokens = int(stats.get("completion_tokens", 0))

        stats["performance"] = {
            "completed_requests": requests,
            "failed_requests": failed_requests,
            "invalid_batches": invalid_batches,
            "error_items": error_items,
            "request_wall_s": round(wall_seconds, 4),
            "requests_per_s": round(requests / wall_seconds, 4) if wall_seconds > 0 else None,
            "prompt_tokens": int(stats.get("prompt_tokens", 0)),
            "output_tokens": completion_tokens,
            "total_tokens": int(stats.get("total_tokens", 0)),
            "output_tokens_per_s": (
                round(completion_tokens / wall_seconds, 4)
                if wall_seconds > 0 and output_reported > 0
                else None
            ),
            "usage_reported_requests": reported,
            "usage_missing_requests": missing,
            "usage_coverage": round(reported / (reported + missing), 4) if reported + missing else None,
            "output_usage_reported_requests": output_reported,
            "output_usage_missing_requests": output_missing,
            "output_usage_coverage": (
                round(output_reported / (output_reported + output_missing), 4)
                if output_reported + output_missing
                else None
            ),
            "request_failure_rate": (
                round((failed_requests + invalid_batches) / requests, 4) if requests else None
            ),
            "invalid_batch_rate": round(invalid_batches / requests, 4) if requests else None,
            "item_error_rate": round(error_items / items_sent, 4) if items_sent else None,
            "elapsed_s": latency,
        }
        stats["enabled"] = self.enabled
        stats["workers"] = self.workers
        stats["batch_size"] = self.batch_size
        stats["adaptive_batching"] = self.adaptive_batching
        stats["budget"] = self.budget.stats()
        stats["limit_reached"] = self._limit_warned
        if self.kind:
            stats["kind"] = self.kind
        if self.prompt_path is not None:
            stats["prompt_file"] = str(self.prompt_path)
        if not self.enabled and self._disabled_reason:
            stats["disabled_reason"] = self._disabled_reason
        return stats


def build_screeners(
    generators: Iterable[Any],
    *,
    model_key: str,
    llm: bool = True,
    workers: int | None = None,
    batch_size: int | None = None,
    kind: str | None = None,
) -> dict[str, SentenceScreener]:
    """按规则族建筛选器；键用 family_name，与输出文件一一对应

    ``generators`` 是 sentence_extract.py 里已建好的 ``sentenceFilters.FilterGenerator``：直接复用它们的
    family_name / config_path，避免再按输出文件名反推配置路径。
    """
    screeners: dict[str, SentenceScreener] = {}
    # 多套规则共用一份累计额度：上限是“本次跑批发送给 LLM 的语料条数”，不是每套规则各一份
    budget = ScreenItemBudget(config.SCREEN_MAX_ITEMS)
    for generator in generators:
        family = generator.family_name
        screeners[family] = SentenceScreener(
            family=family,
            config_path=generator.config_path,
            model_key=model_key,
            llm=llm,
            workers=workers,
            batch_size=batch_size,
            kind=kind,
            budget=budget,
        )
    return screeners
